import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class ResNet18(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)
        self.backbone = nn.Sequential(*list(model.children())[:-2])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1))

    def forward(self, images):
        if images.ndim != 5 or images.shape[2:] != (3, 256, 256) or images.dtype != torch.uint8:
            raise ValueError("Expected uint8 RGB [batch, views, 3, 256, 256].")
        rgb = images.flatten(0, 1).float() / 255
        features = self.backbone((rgb - self.mean) / self.std)
        patches = features.flatten(2).transpose(1, 2)
        return patches.unflatten(0, images.shape[:2])
