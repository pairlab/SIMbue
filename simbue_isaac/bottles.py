import numpy as np
from scipy.spatial.transform import Rotation


def corners(bounds):
    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
        raise ValueError("object bounds must be finite ordered 2x3 metre coordinates")
    return np.array(np.meshgrid(*zip(bounds[0], bounds[1], strict=True))).reshape(3, -1).T


class Bottles:
    def __init__(self, config, bounds, left_base, seed):
        self.config = config
        self.names = tuple(config["objects"])
        if (
            not self.names
            or len(set(self.names)) != len(self.names)
            or set(bounds) != set(self.names)
        ):
            raise ValueError("task objects must match unique configured dynamic objects")
        self.bounds = {name: np.asarray(bounds[name], float) for name in self.names}
        self.vertices = {name: corners(value) for name, value in self.bounds.items()}
        self.base = np.asarray(left_base, float)
        if self.base.shape != (4, 4) or not np.isfinite(self.base).all():
            raise ValueError("task requires a finite left-base world transform")
        reset = config["reset"]
        if reset.get("frame", "left_arm_base") != "left_arm_base":
            raise ValueError("task reset frame must be left_arm_base")
        self.x_range = self._range(reset["center_x_m"], "center_x_m")
        self.y_ranges = {name: self._range(reset["center_y_m"][name], name) for name in self.names}
        self.heading = self._range(reset["cap_heading_deg"], "cap_heading_deg")
        if self.heading[0] < -90 or self.heading[1] > 90:
            raise ValueError("caps must face away from or parallel to the arm bank")
        self.clearance = float(reset.get("object_clearance_m", 0.02))
        self.table_height = float(config["table_height_world_m"])
        self.spawn_clearance = float(reset.get("spawn_clearance_m", 0.003))
        self.support_bounds = np.asarray(config["table_xy_world_m"], float)
        if (
            self.support_bounds.shape != (2, 2)
            or not np.isfinite(self.support_bounds).all()
            or np.any(self.support_bounds[1] <= self.support_bounds[0])
        ):
            raise ValueError("table_xy_world_m must be ordered 2x2 world XY bounds")
        if (
            not np.isfinite([self.clearance, self.table_height, self.spawn_clearance]).all()
            or min(self.clearance, self.spawn_clearance) < 0
        ):
            raise ValueError("reset distances must be finite and nonnegative")
        self.rng = np.random.default_rng(seed)
        self.stable_since = None
        self.stability_reference = None
        self.success = False
        goal = config["success"]
        self.max_tilt = float(goal.get("max_tilt_deg", 15))
        self.max_translation = float(goal.get("max_translation_during_hold_m", 0.01))
        self.max_rotation = float(goal.get("max_rotation_during_hold_deg", 5))
        self.height_tolerance = float(goal.get("support_tolerance_m", 0.015))
        self.hold_seconds = float(goal.get("hold_seconds", 0.5))
        if (
            not np.isfinite(
                [
                    self.max_tilt,
                    self.max_translation,
                    self.max_rotation,
                    self.height_tolerance,
                    self.hold_seconds,
                ]
            ).all()
            or not 0 < self.max_tilt < 90
            or min(
                self.max_translation, self.max_rotation, self.height_tolerance, self.hold_seconds
            )
            <= 0
        ):
            raise ValueError(
                "success tolerances must be finite and positive, with tilt below 90 degrees"
            )

    @staticmethod
    def _range(value, name):
        value = np.asarray(value, float)
        if value.shape != (2,) or not np.isfinite(value).all() or value[1] < value[0]:
            raise ValueError(f"invalid reset range {name}")
        return value

    def sample(self):
        reset = self.config["reset"]
        for _ in range(int(reset.get("max_attempts", 2000))):
            result, centers, radii = {}, [], []
            for name in self.names:
                heading = np.deg2rad(self.rng.uniform(*self.heading))
                roll = self.rng.uniform(-np.pi, np.pi)
                rotation = (
                    self.base[:3, :3]
                    @ (
                        Rotation.from_euler("z", heading)
                        * Rotation.from_euler("y", np.pi / 2)
                        * Rotation.from_euler("z", roll)
                    ).as_matrix()
                )
                local_center = self.bounds[name].mean(0)
                center = self.base @ np.array(
                    [self.rng.uniform(*self.x_range), self.rng.uniform(*self.y_ranges[name]), 0, 1]
                )
                rotated = (self.vertices[name] - local_center) @ rotation.T
                position = center[:3] - rotation @ local_center
                position[2] = (
                    self.table_height
                    - (self.vertices[name] @ rotation.T)[:, 2].min()
                    + self.spawn_clearance
                )
                world_points = self.vertices[name] @ rotation.T + position
                if np.any(world_points[:, :2] < self.support_bounds[0]) or np.any(
                    world_points[:, :2] > self.support_bounds[1]
                ):
                    break
                radius = np.linalg.norm(rotated[:, :2], axis=1).max()
                if any(
                    np.linalg.norm(center[:2] - other) < radius + previous + self.clearance
                    for other, previous in zip(centers, radii, strict=True)
                ):
                    break
                centers.append(center[:2])
                radii.append(radius)
                result[name] = [*position, *Rotation.from_matrix(rotation).as_quat()]
            if len(result) == len(self.names):
                return result
        raise ValueError(
            "reset configuration cannot place all fallen objects with table containment and separation"
        )

    def update(self, sim_time, poses):
        done = []
        for name in self.names:
            pose = np.asarray(poses[name], float)
            rotation = Rotation.from_quat(pose[3:]).as_matrix()
            points = self.vertices[name] @ rotation.T + pose[:3]
            floor = points[:, 2].min()
            done.append(
                bool(
                    rotation[2, 2] >= np.cos(np.deg2rad(self.max_tilt))
                    and abs(floor - self.table_height) <= self.height_tolerance
                    and np.all(points[:, :2] >= self.support_bounds[0])
                    and np.all(points[:, :2] <= self.support_bounds[1])
                )
            )
        if all(done):
            moved = self.stability_reference is None
            if not moved:
                for name in self.names:
                    previous = np.asarray(self.stability_reference[name], float)
                    current = np.asarray(poses[name], float)
                    angle = (
                        Rotation.from_quat(previous[3:]).inv() * Rotation.from_quat(current[3:])
                    ).magnitude()
                    moved |= np.linalg.norm(current[:3] - previous[:3]) > self.max_translation
                    moved |= angle > np.deg2rad(self.max_rotation)
            if self.stable_since is None or moved:
                self.stable_since = float(sim_time)
                self.stability_reference = {
                    name: np.asarray(poses[name], float).tolist() for name in self.names
                }
        else:
            self.stable_since = None
            self.stability_reference = None

        self.success = (
            self.stable_since is not None and sim_time - self.stable_since >= self.hold_seconds
        )
