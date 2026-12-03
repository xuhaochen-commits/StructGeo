"""Weighted fusion of global, local, and structural component features."""

import torch
import torch.nn as nn


class Fusion(nn.Module):
    """Fuse the global descriptor, S²Graph tokens, and LSCA components."""

    def __init__(self, feat_dim, region_dim, out_dim, num_heads=4,
                 init_weights=(0.5, 0.25, 0.25)):
        super().__init__()
        self.norm_cls = nn.LayerNorm(feat_dim)
        self.norm_graph = nn.LayerNorm(feat_dim)
        self.norm_region = nn.LayerNorm(region_dim)
        self.local_attn = nn.MultiheadAttention(feat_dim, num_heads, batch_first=True)
        self.region_proj = nn.Linear(region_dim, feat_dim)
        self.region_attn = nn.MultiheadAttention(feat_dim, num_heads, batch_first=True)

        self.proj_global = nn.Linear(feat_dim, out_dim)
        self.proj_local = nn.Linear(feat_dim, out_dim)
        self.proj_region = nn.Linear(feat_dim, out_dim)

        weights = torch.tensor(init_weights, dtype=torch.float32)
        weights = weights / weights.sum().clamp_min(1e-6)
        self.branch_logits = nn.Parameter(weights.log())

    def branch_weights(self):
        return self.branch_logits.softmax(dim=0)

    def forward(self, cls, nodes, region_tokens):
        if region_tokens is None:
            raise ValueError("Fusion requires region_tokens")
        c = self.norm_cls(cls).unsqueeze(1)                  # [B,1,D]
        g = self.norm_graph(nodes)                           # [B,N,D]
        r = self.norm_region(region_tokens)                   # [B,K,R]
        r = self.region_proj(r.to(dtype=nodes.dtype))         # [B,K,D]

        local_ref, _ = self.local_attn(c, g, g)
        region_ref, _ = self.region_attn(c, r, r)

        global_feat = self.proj_global(cls)
        local_feat = self.proj_local(local_ref.squeeze(1))
        region_feat = self.proj_region(region_ref.squeeze(1))
        w = self.branch_weights().to(dtype=global_feat.dtype)
        return w[0] * global_feat + w[1] * local_feat + w[2] * region_feat
