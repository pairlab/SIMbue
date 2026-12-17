import argparse
from pathlib import Path

import h5py
import numpy as np
import torch

from .data import (
    camera_images,
    camera_names,
    new_dataset,
    robot_state,
    training_episodes,
)
from .vision import Vision, add_vision_args


@torch.inference_mode()
def cache_episode(demo, output, vision, batch_size, device):
    obs = demo["obs"]
    actions = demo["actions_joint_pos"][:].astype(np.float32)
    if actions.ndim != 2 or actions.shape[1] not in (7, 14) or len(actions) == 0:
        raise ValueError(f"{demo.name}: expected nonempty joint targets with 7 or 14 channels")
    arms = actions.shape[1] // 7
    state = robot_state(obs, arms)
    if state.shape != actions.shape:
        raise ValueError(f"{demo.name}: expected one measured state per action")
    output["state"] = state
    output["actions"] = actions
    cameras = camera_names(arms)
    images = camera_images(obs, arms, len(state))
    if vision.camera is not None:
        names = cameras if vision.renderer is not None else cameras[:1]
        views = [demo["camera_views"][name] for name in names]
        poses = np.stack([view["T_base_cam"][:] for view in views], axis=1)
        poses = torch.as_tensor(poses, device=device, dtype=torch.float32)
        intrinsics = np.stack([view["K_256"][:] for view in views])
        intrinsics = torch.as_tensor(intrinsics, device=device, dtype=torch.float32)
    features = output.create_dataset(
        "features", (len(state), len(images), 256, 768), dtype=np.float16
    )
    for start in range(0, len(state), batch_size):
        batch = slice(start, start + batch_size)
        rgb = np.stack([image[batch] for image in images], axis=1)
        pixels = torch.from_numpy(rgb).movedim(-1, 2).to(device)
        if vision.camera is None:
            tokens = vision(pixels)
        else:
            tokens = vision(pixels, poses[batch], intrinsics.expand(len(pixels), -1, -1, -1))
        values = tokens.half().cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError(f"{demo.name}: nonfinite features in batch at {start}")
        features[batch] = values


def cache(args):
    with h5py.File(args.data, "r") as source, new_dataset(args.output) as data:
        names = training_episodes(source)
        vision = Vision.from_args(args)
        for i, name in enumerate(names, 1):
            cache_episode(
                source["data"][name], data.create_group(name), vision, args.batch_size, args.device
            )
            print(f"episode {i}/{len(names)}  {name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Encode scene and wrist views.")
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    add_vision_args(parser)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Use a positive batch size.")
    cache(args)


if __name__ == "__main__":
    main()
