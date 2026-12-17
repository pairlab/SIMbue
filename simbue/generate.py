import argparse
from pathlib import Path

import h5py
import numpy as np

from simbue_isaac import View, load_starts, open_scene

from .data import new_dataset


def training_views(rng, count, bounds):
    edges = np.linspace(*bounds, count + 1)
    yaw = rng.uniform(edges[:-1], edges[1:])
    return [View(angle, rng.uniform(0, 20), rng.uniform(0.7, 1.2)) for angle in yaw]


class Lighting:
    def __init__(self, stage):
        from pxr import UsdLux

        self.lights = []
        for prim in stage.Traverse():
            if prim.HasAPI(UsdLux.LightAPI):
                light = UsdLux.LightAPI(prim)
                self.lights.append((light, light.GetIntensityAttr().Get()))

    def sample(self, rng):
        for light, intensity in self.lights:
            light.GetIntensityAttr().Set(float(intensity * rng.uniform(0.7, 1.3)))
            light.GetEnableColorTemperatureAttr().Set(True)
            light.GetColorTemperatureAttr().Set(float(rng.uniform(5000, 8500)))


def write_camera(group, name, frame, length, image, pose, intrinsics, policy):
    key = name if "wrist" in name or policy else f"scene_camera_{name}"
    key += "_image_256" if policy else "_image"
    if frame == 0:
        group.create_dataset(f"obs/{key}", (length, 256, 256, 3), dtype=np.uint8)
        camera = group.create_group(f"camera_views/{name}")
        camera.create_dataset("T_base_cam", (length, 4, 4), dtype=np.float32)
        camera["K_256" if policy else "K"] = intrinsics
    group[f"obs/{key}"][frame] = image
    group[f"camera_views/{name}/T_base_cam"][frame] = pose


def write_frame(scene, output, frame, length, *, policy):
    rgb, poses, intrinsics = scene.capture()
    for name, image, pose, K in zip(scene.cameras, rgb, poses, intrinsics, strict=True):
        write_camera(output, name, frame, length, image, pose, K, policy)


def render_policy(scene, commands, output):
    scene.set_view(View())
    states, actions = [], []
    for frame, command in enumerate(commands):
        states.append(scene.state())
        write_frame(scene, output, frame, len(commands), policy=True)
        actions.append(scene.advance(command))
    output["actions_joint_pos"] = np.asarray(actions, dtype=np.float32)
    for i, arm in enumerate(np.split(np.stack(states), len(scene.arms), axis=1)):
        output[f"obs/robot{i}_joint_pos"] = arm[:, :6]
        output[f"obs/robot{i}_gripper_jaw_width"] = arm[:, 6:]


def render_views(scene, commands, output, views, stride, lighting, rng):
    scene.set_views(views)
    length = len(range(0, len(commands), stride))
    for step, command in enumerate(commands):
        if step % stride == 0:
            frame = step // stride
            lighting.sample(rng)
            write_frame(scene, output, frame, length, policy=False)
        scene.advance(command)


def generate(args):
    starts = load_starts(args.starts)
    rng = np.random.default_rng(args.seed)
    if args.output.exists():
        raise FileExistsError(args.output)
    scene_views = args.views if args.mode == "views" else 1
    with (
        open_scene(args.scene, scene_views=scene_views) as scene,
        h5py.File(args.actions) as inputs,
        new_dataset(args.output) as data,
    ):
        if args.mode == "views":
            lighting = Lighting(scene.stage)
        for name, start in starts.items():
            commands = inputs[f"data/{name}/actions_joint_pos"][:]
            expected = (len(commands), 7 * len(scene.arms))
            if not len(commands) or commands.shape != expected:
                raise ValueError(f"{name}: expected a nonempty trajectory with shape {expected}")
            scene.reset(start)
            demo = data.create_group(name)
            if args.mode == "views":
                views = training_views(rng, args.views, scene.yaw_bounds())
                render_views(scene, commands, demo, views, args.stride, lighting, rng)
            else:
                render_policy(scene, commands, demo)
            print(f"{name}  {len(commands)} commands", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Render simulated trajectories at 30 Hz.")
    parser.add_argument("scene", type=Path)
    parser.add_argument("starts", type=Path)
    parser.add_argument("actions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("views", "policy"), default="views")
    parser.add_argument("--views", type=int, default=12)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--seed", type=int, default=10000)
    args = parser.parse_args()
    if args.stride < 1 or args.views < 3:
        parser.error("Use a positive stride and at least three views.")
    if args.mode == "policy" and args.stride != 1:
        parser.error("Policy data requires one observation per command.")
    generate(args)


if __name__ == "__main__":
    main()
