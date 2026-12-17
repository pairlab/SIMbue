import numpy as np
from scipy.spatial.transform import Rotation


def obb_intersect_2d(pos1, yaw1, half1, pos2, yaw2, half2, expansion=0.01):
    c1, s1 = np.cos(yaw1), np.sin(yaw1)
    c2, s2 = np.cos(yaw2), np.sin(yaw2)
    axes1 = np.array([[c1, s1], [-s1, c1]])
    axes2 = np.array([[c2, s2], [-s2, c2]])
    rotation = axes1 @ axes2.T
    absolute = np.abs(rotation) + 1e-8
    delta = axes1 @ (np.asarray(pos2) - np.asarray(pos1))
    extent1, extent2 = np.abs(half1) + expansion, np.abs(half2) + expansion
    return not (
        np.any(np.abs(delta) > extent1 + absolute @ extent2)
        or np.any(np.abs(delta @ rotation) > extent2 + extent1 @ absolute)
    )


def placements_overlap(first, second, recipe):
    left, right = (recipe["objects"][name] for name in ("croissant", "oven"))
    vertical = first["pos"][2] - second["pos"][2] <= right["top_offset_m"] - left["bottom_offset_m"]
    return bool(
        vertical
        and obb_intersect_2d(
            first["pos"][:2],
            first["yaw"],
            left["half_extents_m"],
            second["pos"][:2],
            second["yaw"],
            right["half_extents_m"],
            recipe["expansion_m"],
        )
    )


class Croissant:
    def __init__(self, spec, base, seed):
        self.recipe = spec["reset"]
        self.base = base
        self.goal = spec["goal"]
        self.rng = np.random.default_rng(seed)
        self.streak = 0
        self.success = False

    def proposal(self, name):
        obj = self.recipe["objects"][name]
        x = self.rng.uniform(*obj["x_range_m"])
        y = self.rng.uniform(*obj["y_range_m"])
        z = self.recipe["table_z_base_m"] + obj["body_height_above_table_m"]
        yaw = self.rng.uniform(*obj["yaw_range_rad"]) if "yaw_range_rad" in obj else obj["yaw_rad"]
        return {"pos": [x, y, z], "yaw": yaw}

    def pose(self, placement):
        xyz = self.base @ [*placement["pos"], 1]
        rotation = Rotation.from_matrix(self.base[:3, :3]) * Rotation.from_euler(
            "z", placement["yaw"]
        )
        return [*xyz[:3], *rotation.as_quat()]

    def sample(self):
        oven = self.proposal("oven")
        for _ in range(self.recipe["max_attempts"]):
            croissant = self.proposal("croissant")
            if not placements_overlap(croissant, oven, self.recipe):
                return {"oven": self.pose(oven), "croissant": self.pose(croissant)}
        raise ValueError("Could not sample a croissant placement clear of the oven.")

    def update(self, oven, position, velocity, opening):
        center = oven[:3, :3] @ self.goal["position"] + oven[:3, 3]
        axes = oven[:3, :3] @ self.goal["rotation"]
        local = axes.T @ (position - center)
        high = np.asarray(self.goal["half_extents"]) + 1e-6
        low = -high - [0, 0, 0.01]
        inside = np.all((low <= local) & (local <= high))
        valid = opening >= self.goal["opening"] and inside and np.linalg.norm(velocity) <= 100
        self.streak = self.streak + 1 if valid else 0
        self.success = self.streak >= self.goal["hold_steps"]
