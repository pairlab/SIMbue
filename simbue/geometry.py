import torch
from torch.nn import functional as F


def projection(intrinsics, camera_to_base, reference):
    matrix = F.pad(intrinsics.float(), (0, 1, 0, 1))
    matrix[..., :2, :] /= 256
    matrix[..., :2, 2] -= 0.5
    matrix[..., 3, 3] = 1
    return matrix @ torch.linalg.solve(camera_to_base.float(), reference.float())


class PatchPositions:
    def __init__(self, width, device):
        axis = torch.arange(16, device=device)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        coords = torch.stack((x, y), dim=-1).reshape(256, 2, 1)
        frequencies = 1.5 * 1000 ** (-torch.arange(width // 4, device=device) / (width // 4))
        angles = coords * frequencies
        self.cos = angles.cos()
        self.sin = angles.sin()

    def rotate(self, x, inverse=False):
        patches = x.unflatten(-2, (-1, 256)).unflatten(-1, (2, -1))
        a, b = patches.chunk(2, dim=-1)
        cos = self.cos.to(x.dtype)
        sin = self.sin.to(x.dtype)
        if inverse:
            sin = -sin
        return torch.cat((a * cos + b * sin, b * cos - a * sin), dim=-1).reshape_as(x)

    def spatial(self, x, registers, inverse=False):
        patches = self.rotate(x[:, :, registers:], inverse)
        return torch.cat((x[:, :, :registers], patches), dim=2)

    def projective(self, x, matrix, inverse=False):
        rays, patches = x.chunk(2, dim=-1)
        vectors = rays.unflatten(2, (-1, 256)).unflatten(-1, (-1, 4))
        rays = torch.einsum("bvij,bhvnkj->bhvnki", matrix.to(x.dtype), vectors).reshape_as(rays)
        rays = F.rms_norm(rays, (rays.size(-1),))
        return torch.cat((rays, self.rotate(patches, inverse)), dim=-1)
