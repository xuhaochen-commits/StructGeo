"""StructGeo retrieval model and shared experimental components."""

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .fusion import Fusion
from .lsca import LSCA
from .s2graph import S2Graph


class CLSGraphFusion(nn.Module):
    def __init__(self, feat_dim, out_dim, num_heads=4):
        super().__init__()
        self.cls_to_graph = nn.MultiheadAttention(feat_dim, num_heads, batch_first=True)
        self.graph_to_cls = nn.MultiheadAttention(feat_dim, num_heads, batch_first=True)
        self.norm_cls = nn.LayerNorm(feat_dim)
        self.norm_graph = nn.LayerNorm(feat_dim)

        self.proj_cls = nn.Linear(feat_dim, out_dim)     # baseline path
        self.proj_fuse = nn.Linear(feat_dim, out_dim)    # graph residual path
        # NOTE: gate is NON-zero while proj_fuse is zero-init. If BOTH were zero
        # the multiplicative pair (tanh(gate) * proj_fuse(.)) would deadlock:
        # d/d(gate) ~ proj_fuse(.) = 0 and d/d(proj_fuse) ~ tanh(gate) = 0, so
        # neither ever leaves zero. With gate=0.5 the residual path receives a
        # non-zero gradient (~tanh(0.5)) yet F == baseline at init because
        # proj_fuse outputs 0.
        self.gate = nn.Parameter(torch.full((1,), 0.5))  # scalar gate (non-zero!)

        # zero-init residual path so F == baseline at start
        nn.init.zeros_(self.proj_fuse.weight)
        nn.init.zeros_(self.proj_fuse.bias)

    def forward(self, cls, nodes):
        # cls: [B, D]   nodes: [B, N, D]
        c = self.norm_cls(cls).unsqueeze(1)              # [B, 1, D]
        g = self.norm_graph(nodes)                       # [B, N, D]
        cls_ref, _ = self.cls_to_graph(c, g, g)          # CLS'  [B, 1, D]
        graph_ref, _ = self.graph_to_cls(g, c, c)        # Graph'[B, N, D]
        fused = cls_ref.squeeze(1) + graph_ref.mean(dim=1)  # CLS' + Pool(Graph')

        base = self.proj_cls(cls)
        residual = self.proj_fuse(fused)
        return base + torch.tanh(self.gate) * residual


class SimpleFusion(nn.Module):
    """The most ordinary CLS<->patch fusion: mean-pool the (graph-refined) patch
    nodes and add them to the CLS projection via a gated zero-init residual. NO
    cross-attention. Drop-in alternative to CLSGraphFusion with the SAME signature
    and the same gate=0.5 / zero-init-proj_fuse deadlock-avoidance, so F == baseline
    at init. Used to test whether the cross-attention fusion machinery actually adds
    anything over trivially pooling the graph output into F."""

    def __init__(self, feat_dim, out_dim):
        super().__init__()
        self.proj_cls = nn.Linear(feat_dim, out_dim)     # baseline path
        self.proj_fuse = nn.Linear(feat_dim, out_dim)    # graph residual path
        self.gate = nn.Parameter(torch.full((1,), 0.5))  # non-zero (see CLSGraphFusion)
        nn.init.zeros_(self.proj_fuse.weight)
        nn.init.zeros_(self.proj_fuse.bias)

    def forward(self, cls, nodes):
        # cls: [B, D]   nodes: [B, N, D]  ->  proj_cls(CLS) + gate*proj_fuse(mean(nodes))
        pooled = nodes.mean(dim=1)                        # [B, D]  trivial pooling
        return self.proj_cls(cls) + torch.tanh(self.gate) * self.proj_fuse(pooled)


class VLADPool(nn.Module):
    """Soft-clustering aggregation over the graph match-nodes, adapted from
    Bearing-UAV's CSMG / GLUF (NetVLAD-style soft-assignment + ReLU similarity
    gate, aggregating the FEATURE x_p not the residual, per the paper's
    X*_{k,p} = w_{k,p} rho_{k,p} x_p).

    Operates on the structure-aware graph nodes v (not a raw 2D map). The K
    learnable centroids are SHARED across drone & satellite, so the two views of
    the same place soft-assign to the same prototypes -> implicit cross-view
    alignment with NO pairwise matching. Per-image -> F stays single-tower.

    v: [B, N, dim] (L2-normed nodes) -> [B, K*dim] descriptor."""

    def __init__(self, dim, num_clusters=4, alpha=1.0):
        super().__init__()
        self.K = num_clusters
        self.dim = dim
        self.centroids = nn.Parameter(torch.randn(num_clusters, dim) * dim ** -0.5)
        self.assign = nn.Linear(dim, num_clusters)
        # NetVLAD-style init of the soft-assignment from the centroids
        with torch.no_grad():
            self.assign.weight.copy_(2.0 * alpha * self.centroids)
            self.assign.bias.copy_(-alpha * self.centroids.norm(dim=1))

    def forward(self, v):
        B = v.shape[0]
        soft = self.assign(v).softmax(dim=-1)                       # [B,N,K] assignment
        sim = torch.relu(v @ F.normalize(self.centroids, dim=1, eps=1e-6).t())  # [B,N,K] similarity gate
        d = ((soft * sim).unsqueeze(-1) * v.unsqueeze(2)).sum(dim=1)  # [B,K,dim]
        d = F.normalize(d, dim=2, eps=1e-6)
        return d.reshape(B, self.K * self.dim)                      # [B, K*dim]


class GroupFusionHead(nn.Module):
    def __init__(self, dim, num_groups, out_dim, fusion_type="attn", num_heads=4):
        super().__init__()
        self.fusion_type = fusion_type
        self.norm = nn.LayerNorm(dim)
        if fusion_type == "flat":
            self.query = None
            self.attn = None
            self.proj = nn.Linear(num_groups * dim, out_dim)
        elif fusion_type == "attn":
            self.query = nn.Parameter(torch.randn(1, 1, dim) * dim ** -0.5)
            self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
            self.proj = nn.Linear(dim, out_dim)
        else:
            raise ValueError(f"Unknown group fusion_type={fusion_type!r}")
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, groups):
        groups = self.norm(groups)
        if self.fusion_type == "flat":
            x = groups.reshape(groups.shape[0], -1)
        else:
            q = self.query.expand(groups.shape[0], -1, -1)
            x, _ = self.attn(q, groups, groups)
            x = x.squeeze(1)
        return self.proj(x)


def sinkhorn(log_s, n_iters=3):
    """log_s: [B, N, N] log scores -> doubly-normalized transport T (sum to 1 each way)."""
    log_T = log_s
    for _ in range(n_iters):
        log_T = log_T - torch.logsumexp(log_T, dim=2, keepdim=True)
        log_T = log_T - torch.logsumexp(log_T, dim=1, keepdim=True)
    return log_T.exp()


def graph_match_score(v_u, v_s, tau=0.1, n_iters=3, gamma=1.0):
    """Cross-view graph-matching score used in legacy experiments.

    v_u, v_s : [B, N, match_dim]  (already L2-normalized per node)
    Returns  : [B] match score (higher = better node + structure consistency).
    """
    N = v_u.shape[1]
    S = torch.bmm(v_u, v_s.transpose(1, 2))                 # node similarity [B,N,N]
    T = sinkhorn(S / tau, n_iters=n_iters)                  # soft correspondence
    first = (T * S).sum(dim=(1, 2)) / N                     # first-order (O(1) scale)

    E_u = torch.bmm(v_u, v_u.transpose(1, 2))               # intra-image structure
    E_s = torch.bmm(v_s, v_s.transpose(1, 2))
    TEsTt = torch.bmm(torch.bmm(T, E_s), T.transpose(1, 2)) # T E_s T^T
    second = -((E_u - TEsTt) ** 2).sum(dim=(1, 2)) / (N * N)  # structure consistency
    return first + gamma * second


class StructGeo(nn.Module):
    """Shared-encoder retrieval model with the StructGeo representation modules."""

    def __init__(self, model_name, pretrained=True, img_size=384, out_dim=512,
                 graph_layers=2, graph_heads=4, match_dim=128, struct_dim=128,
                 num_clusters=4, group_k=16, group_assign_tau=0.10,
                 group_pool_grid=0, group_fusion_type="attn",
                 freeze_backbone=False, graph_edge_mode="both"):
        super().__init__()
        self.img_size = img_size
        self.model_name = model_name
        self.freeze_backbone = freeze_backbone
        self.out_dim = out_dim
        self.struct_dim = struct_dim

        create_kwargs = dict(pretrained=pretrained, num_classes=0, global_pool="")
        if "vit" in model_name:
            create_kwargs["img_size"] = img_size
        self.model = timm.create_model(model_name, **create_kwargs)

        feat_dim = getattr(self.model, "num_features", None)
        if feat_dim is None:
            raise ValueError("Cannot find model.num_features")
        self.feat_dim = feat_dim

        if freeze_backbone:
            for p in self.model.parameters():
                p.requires_grad = False

        grid = self._configure_token_layout(img_size)
        # These attribute names are used by existing checkpoint keys.
        self.graph = S2Graph(
            feat_dim, grid=grid, num_layers=graph_layers,
            num_heads=graph_heads, match_dim=match_dim, edge_mode=graph_edge_mode,
        )
        self.fusion = CLSGraphFusion(feat_dim, out_dim, num_heads=graph_heads)
        self.glr_fusion = Fusion(
            feat_dim, match_dim, out_dim, num_heads=graph_heads)
        # ABLATION control: most-plain mean-pool fusion, drop-in alt to self.fusion.
        # Selected at runtime by self.use_simple_fusion (default False -> behaviour
        # and trained checkpoints are unchanged; simple_fusion stays unused).
        self.simple_fusion = SimpleFusion(feat_dim, out_dim)
        self.use_simple_fusion = False
        self.use_glr_fusion = False
        # ABLATION control: feed the fusion head the RAW backbone patch tokens
        # instead of the graph-refined nodes (bypasses the 2 graph-attn layers for
        # the F-path). Separates "graph attention helps" from "any patch pooling
        # into CLS helps". Default False -> behaviour unchanged.
        self.fuse_use_raw_patches = False
        # (A) structural descriptor head: pools the match-node space v into F.
        # zero-init + scalar gate so the structural sub-vector starts at 0
        # (F == baseline at init) and grows in during training.
        # (A') GLUF/CSMG soft-cluster pool: shared centroids -> implicit cross-view
        # alignment. Outputs K*match_dim, projected into the struct sub-vector.
        self.num_clusters = num_clusters
        self.struct_pool = VLADPool(match_dim, num_clusters=num_clusters)
        self.struct_head = nn.Linear(num_clusters * match_dim, struct_dim)
        nn.init.zeros_(self.struct_head.weight)
        nn.init.zeros_(self.struct_head.bias)
        # non-zero gate + zero-init head: breaks the same deadlock as fusion.gate
        # (see CLSGraphFusion). F == baseline at init because struct_head outputs 0,
        # but struct_head now receives a non-zero gradient (~tanh(0.5)).
        self.struct_gate = nn.Parameter(torch.full((1,), 0.5))
        self.enable_struct_descriptor = True

        self.aligned_group_pool = LSCA(
            match_dim, num_groups=group_k,
            assign_tau=group_assign_tau, pool_grid=group_pool_grid)
        self.group_head = GroupFusionHead(
            match_dim, group_k, struct_dim,
            fusion_type=group_fusion_type, num_heads=graph_heads)
        self.group_gate = nn.Parameter(torch.full((1,), 0.5))
        self.enable_group_fusion = False

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    @property
    def embed_dim(self):
        if self.enable_group_fusion or self.enable_struct_descriptor:
            return self.out_dim + self.struct_dim
        return self.out_dim

    @property
    def active_fusion(self):
        """The fusion head currently in use (cross-attn by default; the plain
        mean-pool SimpleFusion when use_simple_fusion is set by the ablation)."""
        if self.use_simple_fusion:
            return self.simple_fusion
        if self.use_glr_fusion:
            return self.glr_fusion
        return self.fusion

    # ---- housekeeping (mirrors TimmModel) ----
    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.model.eval()
        return self

    def get_config(self):
        return timm.data.resolve_model_data_config(self.model)

    def set_grad_checkpointing(self, enable=True):
        if hasattr(self.model, "set_grad_checkpointing"):
            self.model.set_grad_checkpointing(enable)

    def load_compatible_state_dict(self, state_dict):
        current = self.state_dict()
        compatible, skipped = {}, []
        for k, v in state_dict.items():
            if k.startswith("module."):
                k = k[len("module."):]
            if k in current and current[k].shape == v.shape:
                compatible[k] = v
            else:
                skipped.append(k)
        missing, unexpected = self.load_state_dict(compatible, strict=False)
        print(f"[load] matched={len(compatible)} skipped={len(skipped)} "
              f"missing={len(missing)} unexpected={len(unexpected)}")
        return missing, unexpected, skipped

    # ---- core ----
    def _configure_token_layout(self, img_size):
        grid = img_size // 16
        self.num_patches = grid * grid
        return grid

    def _split_tokens(self, img):
        """Backbone -> (cls [B,D], patch nodes [B,576,D]). Robust to register tokens:
        CLS is the first prefix token, patches are the LAST num_patches tokens."""
        f = self.model.forward_features(img)              # [B, 1(+reg)+N, D]
        cls = f[:, 0, :]
        patches = f[:, -self.num_patches:, :].contiguous()
        return cls, patches

    def _embed(self, img, need_groups=False):
        cls, patches = self._split_tokens(img)
        refined, v = self.graph(patches)
        fuse_src = patches if self.fuse_use_raw_patches else refined  # raw vs graph-refined

        group_pack = None
        if self.use_glr_fusion or self.enable_group_fusion or need_groups:
            group_pack = self.aligned_group_pool(v)

        if self.use_glr_fusion:
            z_cls = self.glr_fusion(cls, fuse_src, group_pack[0])
        else:
            z_cls = self.active_fusion(cls, fuse_src)           # [B, out_dim]

        z = z_cls
        if self.enable_group_fusion:
            groups = group_pack[0]
            g_desc = torch.tanh(self.group_gate) * self.group_head(groups)
            z = torch.cat([z_cls, g_desc], dim=1)
        elif self.enable_struct_descriptor:
            # (A) structural descriptor from the match-node space.
            g_pool = self.struct_pool(v)
            g_desc = torch.tanh(self.struct_gate) * self.struct_head(g_pool)
            z = torch.cat([z_cls, g_desc], dim=1)
        device_type = "cuda" if z.is_cuda else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            z = F.normalize(z.float(), p=2, dim=1, eps=1e-6)
        return z.to(dtype=z_cls.dtype), v, group_pack

    def forward(self, img1, img2=None, return_match=False, return_groups=False):
        if img2 is None:
            z, _, _ = self._embed(img1, need_groups=False)
            return z

        z1, v1, group1 = self._embed(img1, need_groups=return_groups)
        z2, v2, group2 = self._embed(img2, need_groups=return_groups)
        out = (z1, z2)
        if return_match:
            out = out + (v1, v2)
        if return_groups:
            g1, a1, m1 = group1
            g2, a2, m2 = group2
            out = out + (g1, g2, a1, a2, m1, m2)
        return out
