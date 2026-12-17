from contextlib import ExitStack, contextmanager

import numpy as np
import torch
import warp as wp
from isaaclab.renderers import CameraRenderSpec
from isaaclab.sensors.camera import CameraCfg
from isaaclab.sensors.camera.camera_data import CameraData
from isaaclab.sim import PinholeCameraCfg
from isaaclab.sim.views import FrameView
from scipy.spatial.transform import Rotation

from .camera import Calibration
from .scene import renderer


def opengl_orientation(quaternions):
    flip = Rotation.from_quat([1, 0, 0, 0])
    return (Rotation.from_quat(quaternions) * flip).as_quat()


def camera_group(root, camera, calibration, names, cfg, device):
    width, height = calibration.render_size
    intrinsic = calibration.render_K.ravel().tolist()
    spawn = PinholeCameraCfg.from_intrinsic_matrix(intrinsic, width, height)
    if spawn.vertical_aperture is None:
        spawn.vertical_aperture = spawn.horizontal_aperture * height / width
    if camera["parent"]:
        root += "/" + camera["parent"]
    paths = tuple(f"{root}/{name}" for name in names)
    pose = camera["pose"]
    orientation = opengl_orientation(pose[3:]).tolist()
    for path in paths:
        spawn.func(path, spawn, translation=pose[:3], orientation=orientation)
    sensor = CameraCfg(
        prim_path=paths[0], width=width, height=height, data_types=["rgb"], renderer_cfg=cfg
    )
    return CameraRenderSpec(
        cfg=sensor,
        device=device,
        num_instances=len(paths),
        camera_prim_paths=paths,
        view_count=len(paths),
    )


class CameraRig:
    def __init__(self, sim, scene, spec, scene_views):
        self.sim = sim
        self.device = str(scene.device)
        cfg = renderer(spec)
        self.renderer = sim.get_or_create_backend(cfg)
        self.groups = []
        self.names = []
        self.calibrations = []
        intrinsics = []
        roles = ["scene_camera", "left_wrist_camera"]
        if spec["task"] == "bottles":
            roles.append("right_wrist_camera")
        for role in roles:
            camera = spec["cameras"][role]
            names = [role]
            if role == "scene_camera" and scene_views > 1:
                names = [f"view_{i:02d}" for i in range(scene_views)]
            calibration = Calibration(camera, self.device)
            group = camera_group(
                scene.env_prim_paths[0], camera, calibration, names, cfg, self.device
            )
            self.renderer.prepare_cameras(sim.stage, group)
            self.groups.append(group)
            self.names.extend(names)
            self.calibrations.append(calibration)
            intrinsics.extend([calibration.K] * len(names))
        self.intrinsics = np.stack(intrinsics).astype(np.float32)

    @contextmanager
    def start(self):
        self.sim.render_context.ensure_prepare_stage(self.sim.stage, 1)
        self.frames = []
        self.requests = []
        with ExitStack() as resources:
            for group in self.groups:
                frames = FrameView(
                    list(group.camera_prim_paths), device=self.device, stage=self.sim.stage
                )
                resources.callback(frames.close)
                self.frames.append(frames)
                data = CameraData.allocate(
                    data_types=group.cfg.data_types,
                    height=group.cfg.height,
                    width=group.cfg.width,
                    num_views=group.view_count,
                    device=self.device,
                    supported_specs=self.renderer.supported_output_types(),
                )
                product = self.renderer.create_render_data(group)
                resources.callback(self.renderer.cleanup, product)
                self.renderer.set_outputs(product, data.output)
                self.requests.append((self.renderer, product, data))
            yield

    def move(self, poses):
        if len(poses) != self.groups[0].view_count:
            raise ValueError("Expected one pose per scene camera.")
        positions, orientations = map(np.stack, zip(*poses, strict=True))
        self.frames[0].set_world_poses(
            wp.array(positions, dtype=wp.vec3, device=self.device),
            wp.array(opengl_orientation(orientations), dtype=wp.vec4, device=self.device),
        )

    def capture(self, base_inverse):
        self.sim.render()
        self.sim.render_context.render_into_cameras(
            self.requests, self.sim.get_physics_step_count()
        )
        images = [
            calibration.images(data.output["rgb"].torch)
            for calibration, (_, _, data) in zip(self.calibrations, self.requests, strict=True)
        ]
        rgb = torch.cat(images).contiguous().cpu().numpy()
        for name, image in zip(self.names, rgb, strict=True):
            if not np.ptp(image):
                raise RuntimeError(f"Empty render from {name}")
        poses = [torch.cat([x.torch for x in f.get_world_poses()], dim=-1) for f in self.frames]
        transforms = torch.cat(poses).cpu().numpy()
        world = np.tile(np.eye(4), (len(transforms), 1, 1))
        world[:, :3, :3] = Rotation.from_quat(transforms[:, 3:]).as_matrix() * [1, -1, -1]
        world[:, :3, 3] = transforms[:, :3]
        return rgb, (base_inverse @ world).astype(np.float32), self.intrinsics
