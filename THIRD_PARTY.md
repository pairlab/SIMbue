# Third-party notices

## Code

| Component | Source | Terms |
| --- | --- | --- |
| Diffusion policy | [imitation](https://github.com/pairlab/imitation) (`88d94ee5e1b8`) and [DiT Policy](https://github.com/SudeepDasari/dit-policy) | MIT |
| SNAP and view sampling | [3dlfv](https://github.com/pairlab/3dlfv) (`7e2ea7f3029e`), Keerthi Kaashyap | MIT per package metadata |
| YAM control, camera geometry and task logic | [VLA Benchmark](https://github.com/pairlab/vla-benchmark) (`b3e8afa8138d`) and its bimanual runtime | MIT |

The decoder-only [LVSM](https://github.com/haian-jin/LVSM) reference
implementation is copyright (c) 2025 Haian Jin, licensed under
[CC BY-NC-SA 4.0](https://github.com/haian-jin/LVSM/blob/main/LICENSE.md).
The research pipeline used the [AnyCamVLA fork](https://github.com/heo0224/AnyCamVLA/tree/93836230197c563ce958dc25ec67eda6c176a444).
SIMbue implements single-target rendering with PyTorch attention and
uses torchvision VGG19 for finetuning.

## Models and scenes

The checkpoint bundle includes `NOTICE.md` and the upstream licenses.
[DINOv3 terms](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)
cover Meta's weights embedded in SNAP or loaded separately for LVSM.
The [LVSM checkpoint license](https://huggingface.co/coast01/LVSM/blob/main/LICENSE.md)
is CC BY-NC-SA 4.0.

[Isaac Lab](https://github.com/isaac-sim/IsaacLab) and NVIDIA Isaac Sim
install separately. The scene directories contain the notices for
NVIDIA materials and, where applicable, I2RT Robotics assets.

## MIT License

Copyright (c) 2024 Atharva Mete

Copyright (c) Sudeep Dasari, 2023

Copyright (c) 2026 Albert Wilcox

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
