"""Semantic-Spatial Graph Reasoning (S²Graph)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class S2GraphLayer(nn.Module):
    """One graph-attention layer. Semantic edges come from QK similarity;
    spatial edges come from a learnable-scaled negative grid-distance bias."""

    def __init__(self, dim, num_heads=4, mlp_ratio=2.0, edge_mode="both"):
        super().__init__()
        self.edge_mode = edge_mode
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert self.head_dim * num_heads == dim, "dim must be divisible by num_heads"

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        # per-head positive scale on the (negative) spatial distance bias
        self.spatial_scale = nn.Parameter(torch.zeros(num_heads))

        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x, neg_dist):
        # x: [B, N, D]   neg_dist: [N, N]  (== -grid_distance, <=0)
        B, N, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, H, N, hd]
        logits = 0.0
        if self.edge_mode != "spatial":
            logits = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        if self.edge_mode != "semantic":
            bias = F.softplus(self.spatial_scale).view(1, self.num_heads, 1, 1) * neg_dist
            logits = logits + bias
        attn = logits.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


class S2Graph(nn.Module):
    """Refine local tokens through semantic attention and spatial distance bias."""

    def __init__(self, dim, grid=24, num_layers=2, num_heads=4, match_dim=128, edge_mode="both"):
        super().__init__()
        if edge_mode not in {"both", "semantic", "spatial"}:
            raise ValueError(f"Unknown S2Graph edge mode {edge_mode!r}")
        self.grid = grid
        self.layers = nn.ModuleList(
            S2GraphLayer(dim, num_heads=num_heads, edge_mode=edge_mode) for _ in range(num_layers)
        )
        self.out_norm = nn.LayerNorm(dim)
        # projection used by the matching head (kept low-dim for memory)
        self.match_proj = nn.Linear(dim, match_dim)

        # precompute normalized grid L2 distance, store NEGATIVE for use as bias
        coords = torch.stack(torch.meshgrid(
            torch.arange(grid), torch.arange(grid), indexing="ij"), dim=-1).reshape(-1, 2).float()
        dist = torch.cdist(coords, coords)            # [N, N]
        dist = dist / (dist.max() + 1e-6)
        self.register_buffer("neg_dist", -dist, persistent=False)

    def forward(self, nodes):
        # nodes: [B, N, D]  ->  refined nodes (D), match nodes (match_dim, L2-normed)
        x = nodes
        for layer in self.layers:
            x = layer(x, self.neg_dist.to(dtype=x.dtype))
        x = self.out_norm(x)
        device_type = "cuda" if x.is_cuda else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            v = self.match_proj(x.float())
            v = F.normalize(v, p=2, dim=-1, eps=1e-6)
        return x, v.to(dtype=x.dtype)
