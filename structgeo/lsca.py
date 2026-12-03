"""Latent Structural Component Aggregation (LSCA)."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def pool_square_tokens(v, out_grid):
    if out_grid is None or out_grid <= 0:
        return v
    B, N, D = v.shape
    grid = int(round(math.sqrt(N)))
    if grid * grid != N:
        raise ValueError(f"Expected square token grid, got N={N}")
    if out_grid == grid:
        return v
    x = v.transpose(1, 2).reshape(B, D, grid, grid)
    x = F.adaptive_avg_pool2d(x.float(), (out_grid, out_grid))
    return x.flatten(2).transpose(1, 2).contiguous()


class LSCA(nn.Module):
    """Aggregate projected local tokens with learnable, view-shared prototypes."""

    def __init__(self, dim, num_groups=16, assign_tau=0.10, pool_grid=0):
        super().__init__()
        self.dim = dim
        self.num_groups = int(num_groups)
        self.assign_tau = float(assign_tau)
        self.pool_grid = int(pool_grid)
        self.prototypes = nn.Parameter(torch.randn(num_groups, dim) * dim ** -0.5)

    def forward(self, v):
        device_type = "cuda" if v.is_cuda else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            x = pool_square_tokens(v.float(), self.pool_grid)
            x = F.normalize(x, p=2, dim=-1, eps=1e-6)
            proto = F.normalize(self.prototypes.float(), p=2, dim=-1, eps=1e-6)
            logits = (x @ proto.t()).clamp(-1.0, 1.0) / self.assign_tau
            assign = logits.softmax(dim=-1)
            mass = assign.sum(dim=1).clamp_min(1e-6)
            groups = torch.einsum("bnk,bnd->bkd", assign, x) / mass.unsqueeze(-1)
            groups = F.normalize(groups, p=2, dim=-1, eps=1e-6)
            mass_dist = mass / mass.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return groups, assign, mass_dist
