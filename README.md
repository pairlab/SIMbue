<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/simbue-logo-dark.svg">
  <img src="./assets/simbue-logo.svg" height="64" alt="SIMbue">
</picture>

# SIMbue: Simulation Imbues Visuomotor Policies with Viewpoint Robustness

Frank&nbsp;Chang<sup>1,2</sup> · Gaurav&nbsp;Mitra<sup>1</sup> · Albert&nbsp;Wilcox<sup>1</sup> · Pranav&nbsp;Somu<sup>1</sup> · Keerthi&nbsp;Kaashyap<sup>1,2</sup> ·
Arda&nbsp;C.&nbsp;Demirtas<sup>2</sup> · Mahbod&nbsp;Tajdini<sup>2</sup> · Martin&nbsp;Orrje<sup>2</sup> · Roham&nbsp;Z.&nbsp;Nobari<sup>2</sup> · Animesh&nbsp;Garg<sup>1,2</sup>

<sup>1</sup>Georgia&nbsp;Institute&nbsp;of&nbsp;Technology &nbsp;&nbsp; <sup>2</sup>microagi

[![Project page](https://img.shields.io/badge/Project-Page-1f6feb)](https://www.pair.toronto.edu/SIMbue-website/)
[![Paper](https://img.shields.io/badge/Paper-coming_soon-8250df)](#citation)
[![arXiv](https://img.shields.io/badge/arXiv-coming_soon-b31b1b?logo=arxiv&logoColor=white)](#citation)
[![Video](https://img.shields.io/badge/Video-watch-e36209)](https://www.pair.toronto.edu/SIMbue-website/#real-robot)
[![Hugging Face dataset](https://img.shields.io/badge/Hugging_Face-Dataset-FFD21E)](https://huggingface.co/datasets/frankchang1000/SIMbue)
[![BibTeX](https://img.shields.io/badge/BibTeX-cite-555555)](#citation)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/teaser-dark.gif">
  <img src="./assets/teaser.gif" width="560" alt="Simulated replay of a bimanual demonstration on the reconstructed table: two robot arms stand two lying bottles upright and return to rest. Blue marks the demonstration camera, orange the new view 55 degrees away.">
</picture>

</div>

SIMbue represents the scene from a fixed virtual camera as the physical
camera moves. SNAP predicts DINOv3 features for that view. LVSM renders
the view in RGB and encodes it with DINOv3. A diffusion policy combines
scene features, wrist views and robot state to predict joint commands.

## Setup

For training and inference, use Python 3.10+ and run `pip install -e '.[vision]'`.
For rendering and evaluation, follow the [Isaac Lab setup](SIMULATION.md#install).

Download the [SIMbue dataset from Hugging Face](https://huggingface.co/datasets/frankchang1000/SIMbue#download)
and link `checkpoints/`, `data/` and `scenes/` into the repository root.
Each directory contains `croissant/` (one arm) and
`bottles/` (two arms). Real and simulated demonstrations of the same task
share the visual models.

| Method | Visual model | Simulation policy |
| --- | --- | --- |
| SNAP | `snap.pt` | `snap_policy.pt` |
| LVSM | `lvsm.pt` | `lvsm_policy.pt` |

Use the weights in each row with `canonical_camera.json` from the same
`checkpoints/<task>/` directory.

## Evaluate a policy

In the simulator environment, run four commands at each of eight camera
poses for one start. This checks the setup. For a full evaluation, remove
`--limit` and `--horizon` and choose a new output path.

```sh
task=croissant
model=checkpoints/$task
python -m simbue.evaluate scenes/$task/scene.json data/$task/evaluation_starts.json \
    "$model/snap_policy.pt" runs/$task/snap_check.json \
    --snap "$model/snap.pt" --camera "$model/canonical_camera.json" \
    --limit 1 --horizon 4 --seed 0
```

The evaluator saves each trial. To continue after an interruption, repeat
the command with `--resume`. See [evaluation](SIMULATION.md#evaluate) for
the bottle task, LVSM and scoring.

## Train a policy

Cache features once per dataset, visual model and virtual camera. Both tasks
provide `real_demonstrations.h5` and `simulation_demonstrations.h5`. Allow
55 GiB for the cache below, or 121 GiB for simulated croissant data.
For bottles, allow 37 GiB for real data and 57 GiB for simulation.

```sh
task=croissant
model=checkpoints/$task
demos=data/$task/real_demonstrations.h5
run=runs/$task/real_snap
python -m simbue.cache "$demos" "$run/features.h5" \
    --snap "$model/snap.pt" --camera "$model/canonical_camera.json"
python -m simbue.train "$run/features.h5" "$run/policy.pt" --steps 19338
```

Use fresh output paths for each run. The paper used 19,338 updates for
real croissant demonstrations and 42,534 for the other datasets.

For LVSM, replace `--snap "$model/snap.pt"` with `--lvsm "$model/lvsm.pt"`.
For observed DINOv3 features, omit both `--snap` and `--camera`. Both
options load DINOv3 through `timm` or accept local weights via `--dino`.

The ResNet18 baseline trains directly on RGB.

```sh
python -m simbue.train "$demos" "runs/$task/real_resnet18.pt" \
    --resnet18 --steps 19338 --batch-size 16
```

## Finetune a visual model

[Render synchronized views](SIMULATION.md#render-trajectories) from the
visual training trajectories. Rebuild the policy feature cache after
finetuning.

```sh
task=croissant
model=checkpoints/$task
run=runs/$task
python -m simbue.finetune "$run/views.h5" "$model/snap.pt" "$run/adapted_snap.pt"
python -m simbue.finetune "$run/views.h5" "$model/lvsm.pt" "$run/adapted_lvsm.pt" \
    --model lvsm --batch-size 2
```

## Inference

This example loads the released SNAP policy. To load your own policy,
use its checkpoint and the visual model and camera that produced its
training features.

```python
from pathlib import Path

import torch

from simbue import Controller, Policy
from simbue.vision import Vision

device = "cuda" if torch.cuda.is_available() else "cpu"
model = Path("checkpoints/croissant")
vision = Vision(snap=model / "snap.pt", camera=model / "canonical_camera.json", device=device)
controller = Controller(Policy.load(model / "snap_policy.pt", device))


@torch.inference_mode()
def predict(rgb, poses, intrinsics, state):
    return controller(vision(rgb, poses, intrinsics).half(), state)
```

Order views as scene, left wrist, then right wrist if present. For `A` arms
and `V = A + 1` views, pass all tensors on the same device.

| Input | Shape | Convention |
| --- | --- | --- |
| `rgb` | `[B, V, 3, 256, 256]` | uint8 RGB |
| `poses` | `[B, V, 4, 4]` | Camera-to-base transform, OpenCV axes, metres |
| `intrinsics` | `[B, V, 3, 3]` | Pixels after cropping and resizing |
| `state` | `[B, 7A]` | Six joint angles and gripper position per arm, left first |

Call `controller.reset()` at the start of each episode. Each query returns
two absolute commands per batch item.

## License

The [MIT License](LICENSE) covers original SIMbue code. Datasets, scenes
and checkpoints have separate terms. See [third-party notices](THIRD_PARTY.md).

## Index

| Task | Where to start |
| --- | --- |
| Generate demonstrations and multiview renders | [Rendering guide](SIMULATION.md#render-trajectories) · [generate.py](simbue/generate.py) |
| Finetune SNAP or LVSM | [finetune.py](simbue/finetune.py) · [snap.py](simbue/snap.py) · [lvsm.py](simbue/lvsm.py) |
| Load demonstrations and cache features | [data.py](simbue/data.py) · [cache.py](simbue/cache.py) |
| Train a diffusion policy | [train.py](simbue/train.py) · [dit.py](simbue/dit.py) · [resnet.py](simbue/resnet.py) |
| Encode observations and predict actions | [vision.py](simbue/vision.py) · [policy.py](simbue/policy.py) |
| Run rollouts and score camera shifts | [evaluate.py](simbue/evaluate.py) |
| Load and reset Isaac scenes | [Simulator guide](SIMULATION.md) · [runtime.py](simbue_isaac/runtime.py) · [scene.py](simbue_isaac/scene.py) |
| Set camera poses and render views | [camera.py](simbue_isaac/camera.py) · [render.py](simbue_isaac/render.py) |
| Check placements and success criteria | [croissant.py](simbue_isaac/croissant.py) · [bottles.py](simbue_isaac/bottles.py) |

## Citation

If you use SIMbue, please cite:

```bibtex
@misc{chang_simbue,
  title         = {{SIMbue}: Simulation Imbues Visuomotor Policies with Viewpoint Robustness},
  author        = {Frank Chang and
                   Gaurav Mitra and
                   Albert Wilcox and
                   Pranav Somu and
                   Keerthi Kaashyap and
                   Arda C. Demirtas and
                   Mahbod Tajdini and
                   Martin Orrje and
                   Roham Z. Nobari and
                   Animesh Garg},
  year          = {YYYY},
  eprint        = {XXXX.XXXXX},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/XXXX.XXXXX}
}
```
