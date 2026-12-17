import torch
from torch import nn
from torch.nn import functional as F

from .geometry import PatchPositions, projection
from .vision import DINO


def heads(x):
    return x.unflatten(-1, (-1, 64)).transpose(1, 2)


def expand_heads(x):
    return x.repeat_interleave(2, dim=1)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(1024, 1024, bias=False)
        self.k_proj = nn.Linear(1024, 512, bias=False)
        self.v_proj = nn.Linear(1024, 512, bias=False)
        self.out_proj = nn.Linear(1024, 1024, bias=False)

    def forward(self, query, memory, encode_query, encode_memory, decode):
        q = encode_query(heads(self.q_proj(query)))
        k = encode_memory(heads(self.k_proj(memory)))
        v = encode_memory(heads(self.v_proj(memory)))
        out = F.scaled_dot_product_attention(q, expand_heads(k), expand_heads(v))
        return self.out_proj(decode(out).transpose(1, 2).flatten(2))


class PointwiseAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.v_proj = nn.Linear(1024, 512, bias=False)
        self.out_proj = nn.Linear(1024, 1024, bias=False)

    def forward(self, x):
        values = expand_heads(heads(self.v_proj(x)))
        return self.out_proj(values.transpose(1, 2).flatten(2))


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1024, 2048), nn.GELU(), nn.Dropout(0.0), nn.Linear(2048, 1024)
        )

    def forward(self, x):
        return self.net(x)


class SelfBlock(nn.Module):
    def __init__(self, pointwise=False):
        super().__init__()
        self.norm_attn = nn.LayerNorm(1024)
        self.attn = PointwiseAttention() if pointwise else Attention()
        self.norm_mlp = nn.LayerNorm(1024)
        self.mlp = FeedForward()

    def forward(self, x, encode=None, decode=None):
        h = self.norm_attn(x)
        update = self.attn(h) if encode is None else self.attn(h, h, encode, encode, decode)
        x = x + update
        return x + self.mlp(self.norm_mlp(x))


class CrossBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm_q = nn.LayerNorm(1024)
        self.norm_kv = nn.LayerNorm(1024)
        self.attn = Attention()
        self.norm_mlp = nn.LayerNorm(1024)
        self.mlp = FeedForward()

    def forward(self, x, context, encode_query, encode_memory, decode):
        x = x + self.attn(
            self.norm_q(x), self.norm_kv(context), encode_query, encode_memory, decode
        )
        return x + self.mlp(self.norm_mlp(x))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_tokens = nn.Parameter(torch.randn(1, 8, 1024) * 0.02)
        self.layers = nn.ModuleList(SelfBlock() for _ in range(16))
        self.norm = nn.LayerNorm(1024)

    def forward(self, features):
        positions = PatchPositions(64, features.device)
        registers = self.register_tokens.expand(features.size(0), -1, -1)

        def encode(x):
            return positions.spatial(x, registers.size(1))

        def decode(x):
            return positions.spatial(x, registers.size(1), inverse=True)

        x = torch.cat((registers, features.flatten(1, 2)), dim=1)
        for layer in self.layers:
            x = layer(x, encode, decode)
        return self.norm(x[:, registers.size(1) :])


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.base_query = nn.Parameter(torch.randn(1, 1, 1024) * 0.02)
        self.cross_layers = nn.ModuleList(CrossBlock() for _ in range(7))
        self.self_layers = nn.ModuleList(SelfBlock(pointwise=True) for _ in range(7))

    def forward(self, context, source, target):
        positions = PatchPositions(32, context.device)
        source_inverse = torch.linalg.inv(source)

        def encode_query(x):
            return positions.projective(x, target.transpose(-2, -1))

        def encode_memory(x):
            return positions.projective(x, source_inverse)

        def decode(x):
            return positions.projective(x, target, inverse=True)

        x = self.base_query.expand(context.size(0), 256, -1)
        for cross, pointwise in zip(self.cross_layers, self.self_layers, strict=True):
            x = cross(x, context, encode_query, encode_memory, decode)
            x = pointwise(x)
        return x


class SNAP(DINO):
    def __init__(self):
        super().__init__(pretrained=False)
        self.input_proj = nn.Linear(768, 1024)
        self.backbone = Encoder()
        self.decoder = Decoder()
        self.dino_out_proj = nn.Linear(1024, 769)

    @classmethod
    def load(cls, path, device="cpu"):
        weights = torch.load(path, map_location="cpu", weights_only=True)
        weights = weights.get("state_dict", weights)
        model = cls()
        model.load_state_dict({key: weights[key] for key in model.state_dict()})
        return model.to(device).eval()

    def predict(self, features, poses, intrinsics, target_pose, target_intrinsics):
        reference = poses[:, :1]
        source = projection(intrinsics, poses, reference)
        target = projection(target_intrinsics, target_pose, reference)
        context = self.backbone(self.input_proj(features))
        query = self.decoder(context, source, target)
        return self.dino_out_proj(query)[..., :-1]

    def reconstruct(self, images, poses, intrinsics):
        features = super().forward(images)
        prediction = self.predict(
            features[:, 1:], poses[:, 1:], intrinsics[:, 1:], poses[:, :1], intrinsics[:, :1]
        )
        return prediction, features[:, 0]

    def forward(self, images, scene_pose, scene_intrinsics, camera):
        features = super().forward(images)
        scene = self.predict(
            features[:, :1], scene_pose[:, None], scene_intrinsics[:, None], *camera
        )
        return torch.cat((scene[:, None], features[:, 1:]), dim=1)
