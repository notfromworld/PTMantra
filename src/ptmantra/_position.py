import math

import torch
from torch import nn
from torch.nn import functional as F

class AdaptivePosition(nn.Module):
    def __init__(self):
        super().__init__()
        # Unit initialization in log-distance space; training learns the scale.
        # This is not a fixed number of residues or a proximity-decay length.
        self.raw_log_scale = nn.Parameter(torch.tensor(math.log(math.expm1(1.))))

    @property
    def log_scale(self):
        return F.softplus(self.raw_log_scale) + torch.finfo(torch.float32).eps

    def forward(self, offsets, mask):
        if offsets.shape != mask.shape or offsets.ndim < 2:
            raise ValueError('Expected batched coordinates and an equal-shaped mask')
        valid = mask.bool()
        distance = torch.where(valid, offsets.float(), 0.)
        absolute = distance.abs()
        dims = tuple(range(1, offsets.ndim))
        extent = absolute.amax(dim=dims, keepdim=True).clamp_min(1.)
        fraction = absolute / extent
        logarithm = torch.log1p(absolute)
        adaptive = logarithm / (logarithm + self.log_scale)
        side = distance.sign()
        return torch.stack((side * fraction, fraction, side * adaptive, adaptive), -1) * valid[..., None]


def local_offsets():
    return torch.arange(-30, 31, dtype=torch.float32)


class PositionalModulation(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, 128))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h, basis, mask):
        gamma, beta = self.net(basis).float().chunk(2, -1)
        return ((1 + .5 * gamma.tanh()) * h.float() + .5 * beta.tanh()) * mask[..., None]
