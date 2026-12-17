import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from .camera import Orbit, transform


def load_starts(path):
    path = Path(path)
    starts = json.loads(path.read_text())
    if not isinstance(starts, dict) or not starts:
        raise ValueError("Map each episode name to a seed, saved state or state file.")
    for name, value in starts.items():
        if isinstance(value, str):
            value = json.loads((path.parent / value).read_text())
            starts[name] = value
        if isinstance(value, dict) and value.get("backend") == "isaac":
            continue
        if type(value) is not int or value < 0:
            raise ValueError(f"{name}: expected a nonnegative seed or an Isaac state")
    return starts


@contextmanager
def open_scene(path, *, scene_views=1, device="cuda:0", kit_args=""):
    if scene_views < 1:
        raise ValueError("At least one scene view is required.")
    path = Path(path).resolve()
    spec = json.loads(path.read_text())
    if spec["task"] not in ("croissant", "bottles"):
        raise ValueError("Expected a croissant or bottles scene.")

    from isaaclab.app import launch_simulation
    from isaaclab.sim import SimulationContext
    from isaaclab.utils import instantiate

    from .scene import scene_config, simulation_config

    cfg = simulation_config(spec, device)
    launch = {"require_kit": True, "enable_cameras": True, "device": device, "kit_args": kit_args}
    with launch_simulation(cfg, launch):
        from .physics import initialize
        from .render import CameraRig

        sim = SimulationContext(cfg)
        try:
            sim.require_visual_shapes()
            sim.set_setting("/isaaclab/render/rtx_sensors", True)
            sim.set_setting("/physics/fabricUpdateTransformations", True)
            scene = instantiate(scene_config(path.parent, spec))
            rig = CameraRig(sim, scene, spec, scene_views)
            initialize(sim, scene, spec)
            with rig.start():
                yield Scene(sim, scene, spec, rig)
        finally:
            SimulationContext.clear_instance()


class Arm:
    def __init__(self, robot, spec):
        self.robot = robot
        actuators = robot.cfg.actuators
        names = list(actuators["arm"].joint_names_expr)
        fingers = actuators["gripper" if "gripper" in actuators else "finger"]
        self.indices = [
            robot.joint_names.index(name) for name in names + list(fingers.joint_names_expr)
        ]
        limits = robot.data.joint_pos_limits.torch[0, self.indices].cpu().numpy()
        self.limits = np.array(spec.get("joint_limits", limits[:6]))
        self.stops = limits[6]
        self.drive = spec.get("gripper_range", self.stops)
        if self.stops[1] - self.stops[0] < 0.001:
            raise ValueError("Expected a movable gripper.")

    def apply(self, command):
        targets = command.copy()
        lo, hi = self.drive
        targets[6] = lo + targets[6] * (hi - lo)
        tensor = torch.as_tensor(targets[None], device=self.robot.device, dtype=torch.float32)
        self.robot.actuators.target_command.set_position_index(value=tensor, joint_ids=self.indices)

    def compensate_gravity(self):
        arm = self.indices[:6]
        forces = self.robot.data.gravity_compensation_forces.torch[:, arm]
        self.robot.actuators.target_command.set_effort_index(value=forces, joint_ids=arm)

    def state(self):
        joints = self.robot.data.joint_pos.torch[0, self.indices].cpu().numpy()
        lo, hi = self.stops
        joints[6] = np.clip((joints[6] - lo) / (hi - lo), 0, 1)
        return joints


class Scene:
    def __init__(self, sim, scene, spec, rig):
        self.sim, self.scene, self.spec = sim, scene, spec
        self.dt = spec["dt"]
        self.bimanual = spec["task"] == "bottles"
        names = ("left", "right") if self.bimanual else ("robot",)
        self.arms = [Arm(scene[name], spec) for name in names]
        self.base = transform(spec["assets"][names[0]]["pose"])
        self.base_inverse = np.linalg.inv(self.base)
        self.rig = rig
        self.cameras = rig.names
        self.orbit = Orbit(
            spec["cameras"]["scene_camera"]["pose"], np.array(spec["table"]), self.bimanual
        )
        self.joint_names = {k: list(v.joint_names) for k, v in scene.articulations.items()}
        self.initial = default_state(scene)
        if self.bimanual:
            self.sim.set_setting("/rtx/post/dlss/execMode", spec["dlss_mode"])
        else:
            self.calibrate_gripper()
        self.capture()

    @property
    def stage(self):
        return self.sim.stage

    def calibrate_gripper(self):
        (arm,) = self.arms
        self.restore(self.initial)
        stops = []
        for aperture in (0.0, 1.0):
            arm.apply(np.r_[np.zeros(6), aperture])
            for _ in range(round(1 / self.dt)):
                self.tick()
            stops.append(float(arm.robot.data.joint_pos.torch[0, arm.indices[6]]))
        if not np.isfinite(stops).all() or stops[1] - stops[0] < 0.001:
            raise RuntimeError(f"Could not calibrate gripper stops {stops}")
        arm.stops = stops
        self.restore(self.initial)

    def restore(self, state, command=None):
        self.scene.reset_to(state)
        self.scene.reset()
        for name, robot in self.scene.articulations.items():
            target = robot.actuators.target_command
            pos = state["articulation"][name]["joint_position"]
            target.set_position_index(value=pos)
            target.set_velocity_index(value=torch.zeros_like(pos))
            target.set_effort_index(value=torch.zeros_like(pos))
        if command is not None:
            self.arms[0].apply(np.asarray(command, dtype=float))
        self.scene.write_data_to_sim()
        self.sim.forward()
        self.scene.update(0.0)

    def reset(self, start):
        from .bottles import Bottles
        from .croissant import Croissant

        seed = start if isinstance(start, int) else 0
        if self.bimanual:
            self.task = Bottles(self.spec["goal"], self.spec["bounds"], self.base, seed)
        else:
            self.task = Croissant(self.spec, self.base, seed)
        self.step = 0
        self.time = 0.0
        command = None
        if isinstance(start, int):
            state = default_state(self.scene)
            placements = self.task.sample()
            for name, pose in placements.items():
                group = "articulation" if name in self.joint_names else "rigid_object"
                state[group][name]["root_pose"][0] = torch.tensor(pose, device=self.scene.device)
        else:
            if start.get("backend") != "isaac" or start.get("state_version") != 1:
                raise ValueError("Expected a version 1 Isaac state.")
            if start["joint_names"] != self.joint_names:
                raise ValueError("Saved joint order differs from this scene.")
            state = saved_state(start["scene"], self.initial, self.scene.device)
            self.time = float(start["sim_time"])
            if self.bimanual:
                self.task.stable_since = start["task_state"]["stable_since"]
                self.task.stability_reference = start["task_state"]["stability_reference"]
            else:
                command = start.get("cmd")
        self.restore(state, command)
        return start

    def yaw_bounds(self):
        return self.orbit.bounds

    def set_view(self, view):
        self.set_views([view])

    def set_views(self, views):
        self.rig.move([self.orbit.pose(view) for view in views])

    def capture(self):
        return self.rig.capture(self.base_inverse)

    def state(self):
        return np.concatenate([arm.state() for arm in self.arms]).astype(np.float32)

    def tick(self):
        if self.bimanual:
            for arm in self.arms:
                arm.compensate_gravity()
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(self.dt)

    def boundary(self, step):
        return int(step / (30 * self.dt) + 0.5)

    def advance(self, action):
        from .physics import check_overflow

        commands = np.array(action, dtype=float, copy=True)
        if commands.shape != (7 * len(self.arms),) or not np.isfinite(commands).all():
            raise ValueError("Expected seven finite command values per arm.")
        for arm, command in zip(self.arms, commands.reshape(-1, 7), strict=True):
            command[:6] = np.clip(command[:6], *arm.limits.T)
            command[6] = np.clip(command[6], 0, 1)
            arm.apply(command)
        for _ in range(self.boundary(self.step + 1) - self.boundary(self.step)):
            self.tick()
            self.time += self.dt
            if self.bimanual:
                poses = {name: self.pose(name) for name in self.task.names}
                self.task.update(self.time, poses)
        check_overflow()
        self.step += 1
        if not self.bimanual:
            velocity = self.scene["croissant"].data.root_com_vel_w.torch[0].cpu().numpy()
            opening = float(self.scene["oven"].data.joint_pos.torch[0, 0])
            self.task.update(
                transform(self.pose("oven")), self.pose("croissant")[:3], velocity, opening
            )
        return commands

    def pose(self, name):
        return self.scene[name].data.root_link_pose_w.torch[0].cpu().numpy()

    def success(self):
        return self.task.success


def default_state(scene):
    state = {"articulation": {}, "rigid_object": {}}
    for group, assets in (
        ("articulation", scene.articulations),
        ("rigid_object", scene.rigid_objects),
    ):
        for name, asset in assets.items():
            data = asset.data
            pose = data.default_root_pose.torch.clone()
            pose[:, :3] += scene.env_origins
            values = {"root_pose": pose, "root_velocity": data.default_root_vel.torch.clone()}
            if group == "articulation":
                values["joint_position"] = data.default_joint_pos.torch.clone()
                values["joint_velocity"] = data.default_joint_vel.torch.clone()
            state[group][name] = values
    return state


def saved_state(value, template, device):
    if isinstance(template, dict):
        result = {key: saved_state(value[key], item, device) for key, item in template.items()}
        if "root_pose" in result:
            norm = torch.linalg.vector_norm(result["root_pose"][0, 3:])
            if abs(norm - 1) > 1e-5:
                raise ValueError("Saved root poses must use unit quaternions.")
        return result
    tensor = torch.as_tensor(value, device=device, dtype=template.dtype)
    if tensor.shape != template.shape or not torch.isfinite(tensor).all():
        raise ValueError("Invalid saved simulator state.")
    return tensor
