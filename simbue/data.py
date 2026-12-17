from bisect import bisect_right
from contextlib import contextmanager
from itertools import accumulate
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


@contextmanager
def new_dataset(path):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temporary = Path(folder) / path.name
        with h5py.File(temporary, "x") as output:
            yield output.create_group("data")
        path.hardlink_to(temporary)


def training_episodes(source):
    if "mask/train" in source:
        names = list(source["mask/train"].asstr()[:])
    else:
        names = list(source["data"])
    if not names:
        raise ValueError("The training split contains no episodes.")
    return names


def camera_names(arms):
    return ("scene_camera", "left_wrist_camera", "right_wrist_camera")[: arms + 1]


def robot_state(obs, arms):
    values = []
    for arm in range(arms):
        values.append(obs[f"robot{arm}_joint_pos"][:])
        values.append(obs[f"robot{arm}_gripper_jaw_width"][:])
    return np.concatenate(values, axis=-1).astype(np.float32)


def camera_images(obs, arms, length):
    images = [obs[f"{name}_image_256"] for name in camera_names(arms)]
    if any(image.shape != (length, 256, 256, 3) or image.dtype != np.uint8 for image in images):
        raise ValueError(f"{obs.name}: expected aligned 256x256 uint8 RGB frames")
    return images


class Demonstrations(Dataset):
    def __init__(self, path, horizon=16, *, rgb=False):
        self.rgb = rgb
        self.path = path
        self.horizon = horizon
        self.file = None
        self.states = []
        self.commands = []
        with h5py.File(path, "r") as source:
            demos = source["data"]
            self.names = training_episodes(source)
            first = demos[self.names[0]]
            self.arms = first["actions_joint_pos" if rgb else "actions"].shape[-1] // 7
            self.feature_dim = 512 if rgb else first["features"].shape[-1]
            for name in self.names:
                demo = demos[name]
                if rgb:
                    actions = demo["actions_joint_pos"][:]
                    state = robot_state(demo["obs"], self.arms)
                    camera_images(demo["obs"], self.arms, len(actions))
                else:
                    actions = demo["actions"][:]
                    state = demo["state"][:]
                    expected = (len(actions), self.arms + 1, *first["features"].shape[2:])
                    if demo["features"].shape != expected:
                        raise ValueError(f"{demo.name}: expected features with shape {expected}")
                state = torch.as_tensor(state, dtype=torch.float32)
                actions = torch.as_tensor(actions, dtype=torch.float32)
                if (
                    not len(state)
                    or state.shape != (len(state), 7 * self.arms)
                    or state.shape != actions.shape
                ):
                    raise ValueError(f"{name}: state and actions must have seven values per arm")
                self.states.append(state)
                self.commands.append(actions)
        self.ends = list(accumulate(map(len, self.states)))

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if self.file is None:
            self.file = h5py.File(self.path, "r")
        episode = bisect_right(self.ends, index)
        frame = index - (self.ends[episode - 1] if episode else 0)
        demo = self.file["data"][self.names[episode]]
        commands = self.commands[episode]
        if self.rgb:
            views = [demo["obs"][f"{name}_image_256"][frame] for name in camera_names(self.arms)]
            observation = torch.from_numpy(np.stack(views)).movedim(-1, 1)
        else:
            observation = torch.from_numpy(demo["features"][frame])
        chunk = commands[frame : frame + self.horizon]
        if len(chunk) < self.horizon:
            chunk = torch.cat((chunk, commands[-1:].expand(self.horizon - len(chunk), -1)))
        return observation, self.states[episode][frame], chunk

    def fit_normalizers(self, policy):
        policy.state_norm.fit(torch.cat(self.states))
        targets = []
        for states, commands in zip(self.states, self.commands, strict=True):
            padded = torch.cat((commands, commands[-1:].expand(self.horizon - 1, -1)))
            windows = padded.unfold(0, self.horizon, 1).transpose(1, 2)
            targets.append(windows - policy.joint_offsets(states))
        policy.action_norm.fit(torch.cat(targets))
