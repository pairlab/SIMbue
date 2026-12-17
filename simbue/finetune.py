import argparse
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from .data import training_episodes
from .lvsm import LVSM, RenderLoss
from .snap import SNAP


def feature_loss(prediction, target):
    residual = F.normalize(prediction, dim=-1) - F.normalize(target, dim=-1)
    grid = residual.unflatten(1, (16, 16))
    dx = grid.diff(dim=2).abs().mean()
    dy = grid.diff(dim=1).abs().mean()
    return residual.abs().mean() + 0.5 * (dx + dy)


def calibration(matrix, frame):
    return matrix[frame] if matrix.ndim == 3 else matrix[:]


def crop_views(images, intrinsics):
    height, width = images.shape[-2:]
    size = min(height, width)
    top, left = (height - size) // 2, (width - size) // 2
    cropped = images[..., top : top + size, left : left + size]
    intrinsics[..., 0, 2] -= left
    intrinsics[..., 1, 2] -= top
    intrinsics[..., :2, :] *= 256 / size
    if size != 256:
        cropped = (
            F.interpolate(cropped.flatten(0, 1).float(), (256, 256), mode="bicubic", antialias=True)
            .round()
            .clamp(0, 255)
            .byte()
        )
        cropped = cropped.unflatten(0, images.shape[:2])
    return cropped, intrinsics


class SceneViews:
    def __init__(self, source, rng, include_wrists=False):
        self.include_wrists = include_wrists
        self.demos = source["data"]
        self.names = training_episodes(source)
        self.rng = rng

    def sample(self, contexts):
        demo = self.demos[self.names[self.rng.integers(len(self.names))]]
        cameras = demo["camera_views"]
        views = [
            name
            for name in cameras
            if "wrist" not in name.lower() and f"scene_camera_{name}_image" in demo["obs"]
        ]
        if len(views) <= contexts:
            raise ValueError(f"{demo.name}: need at least {contexts + 1} scene views")
        selected = self.rng.choice(views, size=contexts + 1, replace=False).tolist()
        keys = [f"scene_camera_{name}_image" for name in selected]
        if self.include_wrists:
            wrists = ["left_wrist_camera"]
            if "right_wrist_camera" in cameras:
                wrists.append("right_wrist_camera")
            selected.extend(wrists)
            keys.extend(f"{name}_image" for name in wrists)
        images = [demo["obs"][key] for key in keys]
        if not len(images[0]) or any(image.shape != images[0].shape for image in images):
            raise ValueError(f"{demo.name}: expected matching nonempty image sequences")
        frame = self.rng.integers(len(images[0]))
        rgb = np.stack([image[frame] for image in images])
        poses = np.stack([calibration(cameras[name]["T_base_cam"], frame) for name in selected])
        intrinsics = np.stack([calibration(cameras[name]["K"], frame) for name in selected])
        return rgb, poses, intrinsics

    def batch(self, contexts, size, device):
        samples = [self.sample(contexts) for _ in range(size)]
        images, poses, intrinsics = (
            torch.from_numpy(np.stack(values)).to(device) for values in zip(*samples, strict=True)
        )
        rgb, intrinsics = crop_views(images.movedim(-1, 2), intrinsics.float())
        return rgb, poses.float(), intrinsics


def render_lr(step, total):
    warmup = min(500, total // 10)
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + np.cos(np.pi * (step - warmup) / (total - warmup)))


def finetune(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    render = args.model == "lvsm"
    if render:
        model = LVSM.load(args.checkpoint, args.device).train()
        objective = RenderLoss(args.vgg).to(args.device)
        contexts = (1,)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0
        )
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: render_lr(step, args.steps)
        )
    else:
        model = SNAP.load(args.checkpoint, args.device).train()
        objective = feature_loss
        contexts = (1, 2)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-6)

    with h5py.File(args.data, "r") as source:
        views = SceneViews(source, np.random.default_rng(args.seed), include_wrists=render)
        for step in range(1, args.steps + 1):
            optimizer.zero_grad(set_to_none=True)
            total = 0
            for count in contexts:
                batch = views.batch(count, args.batch_size // len(contexts), args.device)
                prediction, target = model.reconstruct(*batch)
                loss = objective(prediction, target) / len(contexts)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at step {step}")
                loss.backward()
                total += loss.detach()
            if render:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if render:
                schedule.step()
            if step == 1 or step % 100 == 0 or step == args.steps:
                print(f"step {step}/{args.steps}  loss {total.item():.5f}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        torch.save(model.state_dict(), output)


def main():
    parser = argparse.ArgumentParser(description="Adapt a visual model to calibrated views.")
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=("snap", "lvsm"), default="snap")
    parser.add_argument("--vgg", type=Path, help="Local VGG19 feature weights for LVSM")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.vgg and args.model != "lvsm":
        parser.error("--vgg is only used for LVSM.")
    if args.steps is None:
        args.steps = 20000 if args.model == "lvsm" else 4000
    if args.steps < 1 or args.batch_size < 1:
        parser.error("Use positive steps and batch size.")
    if args.model == "snap" and args.batch_size % 2:
        parser.error("SNAP uses equal numbers of one- and two-context examples.")
    finetune(args)


if __name__ == "__main__":
    main()
