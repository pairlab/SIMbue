import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def normalize_cameras(poses):
    center = poses[..., :3, 3].mean(dim=1, keepdim=True)
    axes = poses[..., :3, :3].mean(dim=1)
    forward = F.normalize(axes[..., 2], dim=-1)
    right = F.normalize(torch.linalg.cross(axes[..., 1], forward), dim=-1)
    down = torch.linalg.cross(forward, right)
    basis = torch.stack((right, down, forward), dim=2)
    if (basis.det() < 0.99).any():
        raise ValueError("Camera directions do not define a common reference frame.")
    rotation = basis.mT[:, None] @ poses[..., :3, :3]
    origins = (poses[..., :3, 3] - center) @ basis
    scale = 1.35 * origins.abs().amax(dim=(1, 2), keepdim=True)
    return rotation, origins / scale.clamp_min(1e-6)


def plucker_rays(poses, intrinsics):
    rotation, origins = normalize_cameras(poses)
    axis = torch.arange(256, device=poses.device, dtype=poses.dtype) + 0.5
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    pixels = torch.stack((x, y, torch.ones_like(x))).flatten(1)
    directions = (rotation @ torch.linalg.solve(intrinsics, pixels)).mT
    directions = F.normalize(directions, dim=-1)
    moments = torch.linalg.cross(origins[:, :, None], directions)
    return torch.cat((moments, directions), dim=-1).unflatten(2, (256, 256))


class Patches(nn.Module):
    def forward(self, images):
        patches = images.unflatten(2, (32, 8)).unflatten(4, (32, 8))
        return patches.transpose(3, 4).flatten(4).flatten(1, 3)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_qkv = nn.Linear(768, 3 * 768, bias=False)
        self.q_norm = nn.RMSNorm(64, eps=1e-5)
        self.k_norm = nn.RMSNorm(64, eps=1e-5)
        self.fc = nn.Linear(768, 768, bias=False)

    def forward(self, tokens):
        qkv = self.to_qkv(tokens).unflatten(-1, (3, 12, 64))
        q, k, v = qkv.transpose(1, 3).unbind(2)
        q = self.q_norm(q.float()).to(v.dtype)
        k = self.k_norm(k.float()).to(v.dtype)
        values = F.scaled_dot_product_attention(q, k, v)
        return self.fc(values.transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(768, bias=False)
        self.norm2 = nn.LayerNorm(768, bias=False)
        self.attn = Attention()
        self.mlp = nn.Sequential(
            nn.Linear(768, 3072, bias=False), nn.GELU(), nn.Linear(3072, 768, bias=False)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class LVSM(nn.Module):
    def __init__(self):
        super().__init__()
        self.image_tokenizer = nn.Sequential(Patches(), nn.Linear(576, 768, bias=False))
        self.target_pose_tokenizer = nn.Sequential(Patches(), nn.Linear(384, 768, bias=False))
        self.transformer_input_layernorm = nn.LayerNorm(768, bias=False)
        self.transformer_blocks = nn.ModuleList(Block() for _ in range(24))
        self.image_token_decoder = nn.Sequential(
            nn.LayerNorm(768, bias=False), nn.Linear(768, 192, bias=False), nn.Sigmoid()
        )

    @classmethod
    def load(cls, path, device="cpu"):
        weights = torch.load(path, map_location="cpu", weights_only=True)
        state = {
            key.removeprefix("module.").replace(".mlp.mlp.", ".mlp."): value
            for key, value in weights.get("model", weights).items()
            if not key.removeprefix("module.").startswith("loss_computer.")
        }
        model = cls()
        model.load_state_dict(state)
        return model.to(device).eval()

    def forward(self, images, poses, intrinsics, camera):
        if images.dtype != torch.uint8 or images.shape[2:] != (3, 256, 256):
            raise ValueError("Expected uint8 RGB [batch, views, 3, 256, 256].")
        batch, views = images.shape[:2]
        if poses.shape != (batch, views, 4, 4) or intrinsics.shape != (batch, views, 3, 3):
            raise ValueError("LVSM needs a pose and intrinsics for every scene and wrist image.")
        target_pose, target_k = camera
        cameras = torch.cat((poses, target_pose.expand(batch, 4, 4)[:, None]), dim=1)
        calibration = torch.cat((intrinsics, target_k.expand(batch, 3, 3)[:, None]), dim=1)
        rays = plucker_rays(cameras.float(), calibration.float())
        rgb = images.movedim(2, -1).float() / 127.5 - 1
        context = self.image_tokenizer(torch.cat((rgb, rays[:, :-1]), dim=-1))
        target = self.target_pose_tokenizer(rays[:, -1:])
        x = self.transformer_input_layernorm(torch.cat((context, target), dim=1))
        for block in self.transformer_blocks:
            if self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        pixels = self.image_token_decoder(x[:, -target.size(1) :])
        patches = pixels.reshape(batch, 32, 32, 8, 8, 3)
        return patches.permute(0, 5, 1, 3, 2, 4).reshape(batch, 3, 256, 256).float()

    def reconstruct(self, images, poses, intrinsics):
        camera = poses[:, 0], intrinsics[:, 0]
        prediction = self(images[:, 1:], poses[:, 1:], intrinsics[:, 1:], camera)
        return prediction, images[:, 0].float() / 255


class RenderLoss(nn.Module):
    def __init__(self, weights=None):
        super().__init__()
        from torchvision.models import VGG19_Weights, vgg19

        vgg = vgg19(weights=VGG19_Weights.DEFAULT if weights is None else None)
        if weights is not None:
            vgg.features.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.features = vgg.features[:32].eval().requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, prediction, target):
        features = (torch.cat((prediction, target)) - self.mean) / self.std
        distances = []
        for index, layer in enumerate(self.features):
            features = layer(features)
            if index in (3, 8, 13, 22, 31):
                distances.append(F.l1_loss(*features.chunk(2)))
        return F.mse_loss(prediction, target) + 0.5 * torch.stack(distances).mean()
