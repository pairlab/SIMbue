import math

import torch
from torch import nn
from torch.nn import functional as F

from .dit import DiT


def cosine_schedule(steps):
    t = torch.linspace(0, 1, steps + 1, dtype=torch.float64)
    power = torch.cos((t + 0.008) / 1.008 * math.pi / 2).square()
    betas = (1 - power[1:] / power[:-1]).clamp_max(0.999).float()
    return (1 - betas).cumprod(0)


class Normalizer(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.register_buffer("low", -torch.ones(shape))
        self.register_buffer("high", torch.ones(shape))

    def fit(self, samples):
        self.low, self.high = torch.quantile(samples, samples.new_tensor([0.01, 0.99]), dim=0)

    def forward(self, values):
        span = self.high - self.low
        return torch.where(span == 0, 0, (values - self.low) * 2 / span - 1)

    def inverse(self, values):
        return (values + 1) * (self.high - self.low) / 2 + self.low


class Policy(nn.Module):
    def __init__(self, arms=1, feature_dim=768, horizon=16, *, resnet18=False, pretrained=False):
        super().__init__()
        if arms not in (1, 2) or horizon < 1:
            raise ValueError("Expected one or two arms and a positive prediction horizon.")
        self.arms = arms
        self.horizon = horizon
        self.encoder = None
        if resnet18:
            from .resnet import ResNet18

            self.encoder = ResNet18(pretrained)
            feature_dim = 512
        self.feature_dim = feature_dim
        self.state_norm = Normalizer(7 * arms)
        self.action_norm = Normalizer((horizon, 7 * arms))
        self.vision = nn.Linear(feature_dim, 512)
        self.proprioception = nn.Sequential(nn.Dropout(0.2), nn.Linear(7 * arms, 512))
        self.task = nn.Parameter(torch.zeros(1, 1, 512))
        self.dit = DiT(7 * arms, horizon)
        self.register_buffer("alpha", cosine_schedule(100))

    def joint_offsets(self, state):
        arms = state.unflatten(-1, (self.arms, 7))
        return F.pad(arms[..., :6], (0, 1)).flatten(-2).unsqueeze(1)

    def encode(self, features, state):
        if self.encoder is not None:
            features = self.encoder(features)
        if features.ndim != 4 or features.size(1) != self.arms + 1:
            raise ValueError("Expected [batch, scene + wrists, patches, feature_dim].")
        if state.shape != (features.size(0), 7 * self.arms):
            raise ValueError("Expected six joints and one gripper measurement per arm.")
        images = self.vision(features.float()).flatten(1, 2)
        robot = self.proprioception(self.state_norm(state))[:, None]
        task = self.task.expand(state.size(0), -1, -1)
        return self.dit.encode(torch.cat((images, robot, task), dim=1))

    def forward(self, features, state, actions):
        if actions.shape != (state.size(0), self.horizon, state.size(1)):
            raise ValueError("Expected an absolute action sequence for every observation.")
        context = self.encode(features, state)
        clean = self.action_norm(actions - self.joint_offsets(state))
        steps = torch.randint(len(self.alpha), (state.size(0),), device=state.device)
        alpha = self.alpha[steps, None, None]
        noise = torch.randn_like(clean)
        noisy = alpha.sqrt() * clean + (1 - alpha).sqrt() * noise
        return F.mse_loss(self.dit(noisy, steps, context), noise)

    @torch.inference_mode()
    def sample(self, features, state, steps=8, generator=None):
        if self.training:
            raise RuntimeError("Call policy.eval() before sampling.")
        if not 1 <= steps <= len(self.alpha):
            raise ValueError("Sampling steps must be between 1 and 100.")
        context = self.encode(features, state)
        x = torch.randn(
            state.size(0), self.horizon, state.size(1), device=state.device, generator=generator
        )
        times = torch.arange(steps - 1, -1, -1, device=x.device) * (len(self.alpha) // steps)
        schedule = torch.cat((self.alpha[times], x.new_ones(1)))
        for i, time in enumerate(times):
            noise = self.dit(x, time.expand(x.size(0)), context)
            alpha, previous = schedule[i], schedule[i + 1]
            clean = (x - (1 - alpha).sqrt() * noise) / alpha.sqrt()
            x = previous.sqrt() * clean.clamp(-3.5, 3.5) + (1 - previous).sqrt() * noise
        return self.action_norm.inverse(x) + self.joint_offsets(state)

    def save(self, path):
        config = {
            "arms": self.arms,
            "feature_dim": self.feature_dim,
            "horizon": self.horizon,
            "resnet18": self.encoder is not None,
        }
        torch.save({"config": config, "weights": self.state_dict()}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        policy = cls(**checkpoint["config"])
        policy.load_state_dict(checkpoint["weights"])
        return policy.to(device).eval()


class Controller:
    def __init__(self, policy, interval=2):
        if interval < 1 or policy.horizon % interval:
            raise ValueError("The query interval must divide the prediction horizon.")
        self.policy = policy
        self.interval = interval
        self.history = []

    def reset(self):
        self.history.clear()

    @torch.inference_mode()
    def __call__(self, features, state):
        self.history.append(self.policy.sample(features, state))
        predictions = torch.stack([chunk[:, : self.interval] for chunk in self.history])
        order = torch.arange(len(self.history), device=state.device)
        weights = torch.softmax(-0.01 * order, dim=0)
        self.history = [
            chunk[:, self.interval :] for chunk in self.history if chunk.size(1) > self.interval
        ]
        return torch.einsum("n,nbtd->btd", weights, predictions)
