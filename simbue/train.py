import argparse
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import Demonstrations
from .policy import Policy


def learning_rate(step, total):
    warmup = min(1000, total // 10)
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup - 1)
    return 0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2


def train(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.manual_seed(args.seed)
    dataset = Demonstrations(args.data, rgb=args.resnet18)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        pin_memory=args.device.startswith("cuda"),
    )
    policy = Policy(
        arms=dataset.arms,
        feature_dim=dataset.feature_dim,
        horizon=dataset.horizon,
        resnet18=args.resnet18,
        pretrained=args.resnet18,
    )
    dataset.fit_normalizers(policy)
    policy.to(args.device)
    projections = [*policy.vision.parameters(), *policy.proprioception.parameters(), policy.task]
    if policy.encoder is not None:
        projections.extend(policy.encoder.parameters())
    optimizer = torch.optim.AdamW(
        [{"params": projections, "lr": 2e-4}, {"params": policy.dit.parameters(), "lr": 1e-4}],
        betas=(0.95, 0.999),
        weight_decay=1e-6,
    )
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate(step, args.steps)
    )

    step = 0
    while step < args.steps:
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = policy(*(x.to(args.device, non_blocking=True) for x in batch))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step + 1}")
            loss.backward()
            optimizer.step()
            schedule.step()
            step += 1
            if step == 1 or step % 100 == 0 or step == args.steps:
                print(f"step {step}/{args.steps}  loss {loss.item():.5f}", flush=True)
            if step == args.steps:
                break

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        policy.save(output)


def main():
    parser = argparse.ArgumentParser(
        description="Train a diffusion policy on cached features or RGB demonstrations."
    )
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--resnet18",
        action="store_true",
        help="Train a shared ImageNet ResNet18 on raw demonstrations",
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("Use positive steps and batch size, and a nonnegative worker count.")
    train(args)


if __name__ == "__main__":
    main()
