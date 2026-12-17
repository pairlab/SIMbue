import json
from pathlib import Path

import torch
from torch import nn


class DINO(nn.Module):
    def __init__(self, pretrained=True, weights=None):
        import timm

        super().__init__()
        self.featurizer = timm.create_model(
            "vit_base_patch16_dinov3.lvd1689m",
            pretrained=pretrained and weights is None,
            num_classes=0,
        ).requires_grad_(False)
        if weights is not None:
            state = torch.load(weights, map_location="cpu", weights_only=True)
            self.featurizer.load_state_dict(state)
        mean = torch.tensor([0.485, 0.456, 0.406])
        std = torch.tensor([0.229, 0.224, 0.225])
        self.register_buffer("mean", mean.view(3, 1, 1), persistent=False)
        self.register_buffer("std", std.view(3, 1, 1), persistent=False)

    @torch.no_grad()
    def forward(self, images):
        if images.ndim != 5 or images.shape[2:] != (3, 256, 256) or images.dtype != torch.uint8:
            raise ValueError("Expected uint8 RGB [batch, views, 3, 256, 256].")
        return self.extract(images.float() / 255)

    @torch.no_grad()
    def extract(self, images):
        pixels = images.flatten(0, 1)
        self.featurizer.eval()
        _, layers = self.featurizer.forward_intermediates(
            (pixels - self.mean) / self.std, indices=[11], norm=True, output_fmt="NLC"
        )
        return layers[0].unflatten(0, images.shape[:2])


def load_camera(path, device="cpu"):
    data = json.loads(Path(path).read_text())
    pose = torch.tensor(data["canonical_pose_4x4"], device=device, dtype=torch.float32)
    intrinsics = torch.tensor(data["scene_K256"], device=device, dtype=torch.float32)
    if pose.shape != (4, 4) or intrinsics.shape != (3, 3):
        raise ValueError("Expected a 4x4 camera-to-base pose and 3x3 pixel intrinsics.")
    return pose, intrinsics


def add_vision_args(parser):
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--snap", type=Path)
    models.add_argument("--lvsm", type=Path)
    parser.add_argument("--camera", type=Path, help="Virtual camera JSON for SNAP or LVSM")
    parser.add_argument("--dino", type=Path, help="Local timm ViT-B/16 DINOv3 weights")


class Vision:
    @classmethod
    def from_args(cls, args):
        return cls(
            snap=args.snap, lvsm=args.lvsm, dino=args.dino, camera=args.camera, device=args.device
        )

    def __init__(self, *, snap=None, lvsm=None, dino=None, camera=None, device="cpu"):
        if snap and lvsm:
            raise ValueError("Choose one of SNAP and LVSM.")
        if bool(snap or lvsm) != bool(camera):
            raise ValueError("Use --camera together with --snap or --lvsm.")
        if snap and dino:
            raise ValueError("SNAP includes its own DINOv3 weights.")
        self.camera = load_camera(camera, device) if camera else None
        self.renderer = None
        if snap:
            from .snap import SNAP

            self.encoder = SNAP.load(snap, device)
        else:
            self.encoder = DINO(weights=dino).to(device).eval()
        if lvsm:
            from .lvsm import LVSM

            self.renderer = LVSM.load(lvsm, device)

    @torch.inference_mode()
    def __call__(self, images, poses=None, intrinsics=None):
        if self.camera is None:
            return self.encoder(images)
        if poses is None or intrinsics is None:
            raise ValueError("Canonicalization requires camera poses and intrinsics.")
        if self.renderer is None:
            return self.encoder(images, poses[:, 0], intrinsics[:, 0], self.camera)
        scene = self.renderer(images, poses, intrinsics, self.camera)
        wrists = images[:, 1:].float() / 255
        return self.encoder.extract(torch.cat((scene[:, None], wrists), dim=1))
