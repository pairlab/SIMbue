import argparse
import hashlib
import json
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from simbue_isaac import View, load_starts, open_scene

from .policy import Controller, Policy
from .vision import Vision, add_vision_args

VIEWS = {
    "nominal": View(),
    "yaw_m15": View(-15),
    "yaw_m30": View(-30),
    "yaw_m45": View(-45),
    "yaw_m60": View(-60),
    "yaw_p20_pitch_p10": View(20, 10),
    "pitch_p15": View(pitch=15),
    "dolly_1p2": View(distance=1.2),
}


def rollout(scene, vision, controller, device, horizon):
    controller.reset()
    while scene.step < horizon:
        rgb, poses, intrinsics = scene.capture()
        pixels = torch.as_tensor(rgb, device=device).movedim(-1, 1)
        poses = torch.as_tensor(poses, device=device)
        intrinsics = torch.as_tensor(intrinsics, device=device)
        observation = (
            pixels[None]
            if vision is None
            else vision(pixels[None], poses[None], intrinsics[None]).half()
        )
        state = torch.as_tensor(scene.state(), device=device)
        commands = controller(observation, state[None])[0].cpu().numpy()
        for command in commands[: horizon - scene.step]:
            scene.advance(command)
            if scene.success():
                return True
    return False


def summarize(trials):
    starts = {row["start"] for row in trials}
    rates = {}
    for name in VIEWS:
        rows = [row for row in trials if row["view"] == name]
        if not starts or len(rows) != len(starts) or {row["start"] for row in rows} != starts:
            raise ValueError(f"{name}: expected exactly one trial per start")
        rates[name] = sum(row["success"] for row in rows) / len(starts)
    shifted = [rate for name, rate in rates.items() if name != "nominal"]
    return {"success_rate": rates, "shifted_mean": float(np.mean(shifted)), "trials": trials}


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def configuration(args, starts):
    inputs = ("scene", "policy", "snap", "lvsm", "camera", "dino")
    states = json.dumps(list(starts.items()), sort_keys=True).encode()
    return {
        "files": {key: file_digest(getattr(args, key)) for key in inputs if getattr(args, key)},
        "starts": hashlib.sha256(states).hexdigest(),
        "views": {name: asdict(view) for name, view in VIEWS.items()},
        "seed": args.seed,
        "horizon": args.horizon,
    }


def save(path, result, *, create=False):
    with TemporaryDirectory(dir=path.parent) as directory:
        snapshot = Path(directory) / "scores.json"
        snapshot.write_text(json.dumps(result, indent=2) + "\n")
        if create:
            path.hardlink_to(snapshot)
        else:
            snapshot.replace(path)


def resume(path, config, schedule):
    result = json.loads(path.read_text())
    if result.get("config") != config:
        raise ValueError("Inputs or settings changed. Use the original command or a new output.")
    trials = result["trials"]
    if "shifted_mean" in result:
        raise FileExistsError(f"Evaluation already complete: {path}")
    if len(trials) >= len(schedule):
        raise ValueError(f"Invalid number of trials in {path}")
    for index, row in enumerate(trials):
        trial = row["start"], row["view"], row["seed"]
        steps, success = row["steps"], row["success"]
        if (
            trial != schedule[index]
            or type(success) is not bool
            or type(steps) is not int
            or not 1 <= steps <= config["horizon"]
            or (not success and steps != config["horizon"])
        ):
            raise ValueError(f"Invalid trial in {path}")
    return trials


def evaluate(args):
    if args.output.exists() and not args.resume:
        raise FileExistsError(f"{args.output} exists. Use --resume for an interrupted evaluation.")
    starts = load_starts(args.starts)
    if args.limit is not None:
        starts = dict(islice(starts.items(), args.limit))
    schedule = [
        (name, label, args.seed + index) for index, name in enumerate(starts) for label in VIEWS
    ]
    config = configuration(args, starts)
    trials = resume(args.output, config, schedule) if args.resume else []
    controller = Controller(Policy.load(args.policy, args.device))
    if controller.policy.encoder is None:
        vision = Vision.from_args(args)
    else:
        if any((args.snap, args.lvsm, args.camera, args.dino)):
            raise ValueError("ResNet18 policies take observed RGB directly.")
        vision = None

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {"config": config, "trials": trials}
    if not args.resume:
        save(args.output, result, create=True)
    with open_scene(args.scene, device=args.device) as scene:
        for name, label, seed in schedule[len(trials) :]:
            scene.reset(starts[name])
            scene.set_view(VIEWS[label])
            torch.manual_seed(seed)
            goal = rollout(scene, vision, controller, args.device, args.horizon)
            trials.append(
                dict(start=name, view=label, seed=seed, success=bool(goal), steps=scene.step)
            )
            if len(trials) == len(schedule):
                result.update(summarize(trials))
            save(args.output, result)
            print(
                f"{len(trials)}/{len(schedule)}  {name}  {label}  success={goal}  steps={scene.step}",
                flush=True,
            )
        print(f"Mean shifted success {result['shifted_mean']:.1%}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a policy on the eight camera poses.")
    parser.add_argument("scene", type=Path)
    parser.add_argument("starts", type=Path)
    parser.add_argument("policy", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted evaluation.")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N starts.")
    parser.add_argument("--horizon", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--device", default="cuda:0")
    add_vision_args(parser)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("Use a positive number of starts.")
    if args.horizon < 1:
        parser.error("Use a positive command horizon.")
    evaluate(args)


if __name__ == "__main__":
    main()
