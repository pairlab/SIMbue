import math

import torch
from torch import nn


def position_encoding(length, width, device):
    pairs = torch.arange(0, width, 2, device=device)
    frequencies = torch.exp(pairs * (-math.log(10000) / width))
    angles = torch.arange(length, device=device)[:, None] * frequencies
    return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)


def feed_forward(width):
    return nn.Sequential(
        nn.Linear(width, 2 * width),
        nn.GELU(approximate="tanh"),
        nn.Dropout(0.1),
        nn.Linear(2 * width, width),
    )


class ObservationBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, 4, dropout=0.1, batch_first=True)
        self.mlp = feed_forward(width)
        self.attention_norm = nn.LayerNorm(width)
        self.mlp_norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, positions):
        query = x + positions
        update, _ = self.attention(query, query, x, need_weights=False)
        x = self.attention_norm(x + self.dropout(update))
        return self.mlp_norm(x + self.dropout(self.mlp(x)))


class DecoderBlock(nn.Module):
    def __init__(self, width, cross_attention):
        super().__init__()
        self.cross_attention = cross_attention
        self.attention = nn.MultiheadAttention(width, 4, dropout=0.1, batch_first=True)
        self.mlp = feed_forward(width)
        self.attention_norm = nn.LayerNorm(width)
        self.mlp_norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(0.1)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        with torch.no_grad():
            for gate in (2, 5):
                self.modulation[1].weight.chunk(6)[gate].zero_()
                self.modulation[1].bias.chunk(6)[gate].zero_()

    def forward(self, x, time, context):
        shift, scale, gate, mlp_shift, mlp_scale, mlp_gate = self.modulation(time).chunk(6, dim=-1)
        query = self.attention_norm(x) * scale + shift
        memory = context if self.cross_attention else query
        update, _ = self.attention(query, memory, memory, need_weights=False)
        x = x + gate * self.dropout(update)
        hidden = self.mlp_norm(x) * mlp_scale + mlp_shift
        return x + mlp_gate * self.dropout(self.mlp(hidden))


class DiT(nn.Module):
    def __init__(self, action_dim, horizon, width=512):
        super().__init__()
        self.observation_layers = nn.ModuleList(ObservationBlock(width) for _ in range(4))
        self.action_projection = nn.Sequential(
            nn.Linear(action_dim, action_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(action_dim, width),
        )
        self.action_positions = nn.Parameter(torch.randn(1, horizon, width) * 0.02)
        self.register_buffer("frequencies", torch.exp(torch.arange(128) * (-math.log(10000) / 127)))
        self.time_embedding = nn.Sequential(
            nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.blocks = nn.ModuleList(
            DecoderBlock(width, cross_attention=i % 2 == 0) for i in range(4)
        )
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.output = nn.Linear(width, action_dim)

    def encode(self, observations):
        positions = position_encoding(
            observations.size(1), observations.size(2), observations.device
        )
        context = []
        for layer in self.observation_layers:
            observations = layer(observations, positions)
            context.append(observations)
        return context

    def forward(self, actions, steps, context):
        angles = steps[:, None] * self.frequencies
        time = self.time_embedding(torch.cat((angles.cos(), angles.sin()), dim=-1))[:, None]
        x = self.action_projection(actions) + self.action_positions
        for block, memory in zip(self.blocks, context, strict=True):
            x = block(x, time, memory)
        shift, scale = self.modulation(time + context[-1].mean(dim=1, keepdim=True)).chunk(
            2, dim=-1
        )
        return self.output(x * scale + shift)
