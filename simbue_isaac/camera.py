from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F


def transform(pose):
    from scipy.spatial.transform import Rotation

    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    matrix[:3, 3] = pose[:3]
    return matrix


@dataclass(frozen=True)
class View:
    yaw: float = 0
    pitch: float = 0
    distance: float = 1


class Orbit:
    def __init__(self, pose, table, bimanual):
        self.nominal = transform(pose)
        self.origin = self.nominal[:3, 3]
        self.up = table[:3, 2]
        forward = self.nominal[:3, 2]
        height = (table[:3, 3] - self.origin) @ self.up + 0.05
        if abs(forward @ self.up) < 1e-8 or height / (forward @ self.up) <= 0:
            raise ValueError("The scene camera must look towards the tabletop.")
        self.offset = -forward * (height / (forward @ self.up))
        self.pivot = self.origin - self.offset
        x, y = -self.offset @ table[:3, :2]
        azimuth = 0 if bimanual else np.rad2deg(np.arctan2(y, x))
        self.bounds = -90 - azimuth, 90 - azimuth

    def pose(self, view):
        from scipy.spatial.transform import Rotation

        yaw = Rotation.from_rotvec(self.up * np.deg2rad(view.yaw))
        axis = np.cross(self.up, self.offset)
        if np.linalg.norm(axis) < 1e-8 or view.distance <= 0:
            raise ValueError("Camera orbit needs a nonvertical view and positive distance.")
        pitch = Rotation.from_rotvec(-np.deg2rad(view.pitch) * axis / np.linalg.norm(axis))
        delta = yaw * pitch
        position = self.pivot + view.distance * delta.apply(self.offset)
        orientation = delta * Rotation.from_matrix(self.nominal[:3, :3])
        return position, orientation.as_quat()


class Calibration:
    def __init__(self, spec, device):
        import cv2

        width, height = spec["width"], spec["height"]
        side = min(width, height)
        crop = (width - side) // 2, (height - side) // 2
        self.K = np.asarray(spec["K"], dtype=float).copy()
        self.K[:2, 2] -= crop
        self.K[:2] *= 256 / side

        self.render_size = tuple(n + n % 2 for n in spec["render_size"])
        w, h = self.render_size
        focal = spec["render_focal"]
        if min(focal, self.K[0, 0], self.K[1, 1]) <= 0:
            raise ValueError(f"Expected positive focal lengths for {spec['name']}")
        self.render_K = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]])
        self.supersampling = max(1, round(focal / self.K[0, 0]))
        axis = (np.arange(256 * self.supersampling) + 0.5) / self.supersampling
        pixels = np.stack(np.meshgrid(axis, axis), axis=-1)
        coords = cv2.undistortPoints(
            pixels.reshape(-1, 1, 2),
            self.K,
            np.asarray(spec.get("distortion", [0] * 5), float),
            P=self.render_K,
        ).reshape(pixels.shape)
        bounds = np.asarray(self.render_size) - 0.5
        if not ((coords >= 0.5) & (coords <= bounds)).all():
            raise ValueError(f"Render does not cover the calibrated crop of {spec['name']}")
        self.grid = torch.as_tensor(
            2 * coords / self.render_size - 1, dtype=torch.float32, device=device
        )

    def images(self, rgb):
        pixels = rgb[..., :3].movedim(-1, 1).float()
        grid = self.grid.expand(len(rgb), -1, -1, -1)
        images = F.grid_sample(pixels, grid, align_corners=False)
        if self.supersampling > 1:
            images = F.avg_pool2d(images, self.supersampling)
        return images.round().to(torch.uint8).movedim(1, -1)
