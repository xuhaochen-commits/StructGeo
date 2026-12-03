"""Structural Component Consistency Learning (SCCL)."""

import contextlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def pool_graph_tokens(v, out_grid):
    if out_grid is None or out_grid <= 0:
        return v
    B, N, D = v.shape
    grid = int(round(math.sqrt(N)))
    if grid * grid != N:
        raise ValueError(f"Expected square graph token grid, got N={N}")
    if out_grid == grid:
        return v
    x = v.transpose(1, 2).reshape(B, D, grid, grid)
    x = F.adaptive_avg_pool2d(x.float(), (out_grid, out_grid))
    x = x.flatten(2).transpose(1, 2).contiguous()
    return F.normalize(x, p=2, dim=-1, eps=1e-6)


def normalize_overlap_weights(weights, device, dtype, eps=1e-12):
    weights = weights.to(device=device, dtype=dtype).clamp_min(0.0)
    B = weights.shape[0]
    row_sum = weights.sum(dim=1, keepdim=True)
    eye = torch.eye(B, device=device, dtype=dtype)
    weights = torch.where(row_sum > 0.0, weights, eye)
    row_sum = weights.sum(dim=1, keepdim=True).clamp_min(eps)
    return weights / row_sum


class SCCL(nn.Module):
    """Align same-index structural components across views using overlap weights."""

    def __init__(self, dim, num_groups=16, group_tau=0.07, assign_tau=0.10,
                 pool_grid=0, include_semipos=True, lambda_balance=0.02,
                 lambda_entropy=0.005, lambda_proto_div=0.01,
                 lambda_mass_consistency=0.01, use_nce=True,
                 use_balance=True, use_entropy=True, use_proto_div=True,
                 use_mass=True, use_external_groups=False,
                 force_fp32=True, safe_eps=1e-12):
        super().__init__()
        self.dim = dim
        self.num_groups = num_groups
        self.group_tau = float(group_tau)
        self.assign_tau = float(assign_tau)
        self.pool_grid = int(pool_grid)
        self.include_semipos = bool(include_semipos)
        self.lambda_balance = float(lambda_balance)
        self.lambda_entropy = float(lambda_entropy)
        self.lambda_proto_div = float(lambda_proto_div)
        self.lambda_mass_consistency = float(lambda_mass_consistency)
        self.use_nce = bool(use_nce)
        self.use_balance = bool(use_balance)
        self.use_entropy = bool(use_entropy)
        self.use_proto_div = bool(use_proto_div)
        self.use_mass = bool(use_mass)
        self.use_external_groups = bool(use_external_groups)
        self.force_fp32 = bool(force_fp32)
        self.safe_eps = float(safe_eps)
        if self.use_external_groups:
            self.prototypes = None
        else:
            self.prototypes = nn.Parameter(torch.randn(num_groups, dim) * dim ** -0.5)

    def _fp32_context(self, device):
        if not self.force_fp32:
            return contextlib.nullcontext()
        device_type = "cuda" if str(device).startswith("cuda") else "cpu"
        return torch.amp.autocast(device_type=device_type, enabled=False)

    @staticmethod
    def _finite_stats(device, reason):
        z = torch.zeros((), device=device)
        return {
            "loss": z,
            "nce": z.detach(),
            "reg": z.detach(),
            "gap": z.detach(),
            "balance": z.detach(),
            "entropy": z.detach(),
            "proto_div": z.detach(),
            "mass_cons": z.detach(),
            "occ": 0.0,
            "maxp": 0.0,
            "ent": 0.0,
            "usage_std": 0.0,
            "finite": False,
            "bad_reason": reason,
        }

    def _assign(self, v):
        if self.prototypes is None:
            raise RuntimeError("SCCL has no prototypes in external-groups mode")
        v = pool_graph_tokens(v, self.pool_grid)
        v = F.normalize(v.float(), p=2, dim=-1, eps=1e-6)
        proto = F.normalize(self.prototypes.float(), p=2, dim=-1, eps=1e-6)
        logits = (v @ proto.t()).clamp(-1.0, 1.0) / self.assign_tau
        assign = logits.softmax(dim=-1)              # [B, N, K]
        mass = assign.sum(dim=1).clamp_min(1e-6)     # [B, K]
        groups = torch.einsum("bnk,bnd->bkd", assign, v) / mass.unsqueeze(-1)
        groups = F.normalize(groups, p=2, dim=-1, eps=1e-6)
        mass_dist = mass / mass.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return groups, assign, mass_dist

    def _directional_component_nce(self, src, dst, weights):
        B, K, _ = src.shape
        logits = torch.einsum("bkd,cld->bkcl", src, dst).clamp(-1.0, 1.0) / self.group_tau
        den = torch.logsumexp(logits.reshape(B, K, B * K), dim=2)

        target = normalize_overlap_weights(weights, src.device, torch.float32, self.safe_eps)
        log_target = torch.where(
            target > 0.0,
            torch.log(target.clamp_min(self.safe_eps)),
            torch.full_like(target, -1.0e4),
        )
        same_group_logits = torch.diagonal(logits, dim1=1, dim2=3).permute(0, 2, 1)
        pos = torch.logsumexp(same_group_logits + log_target[:, None, :], dim=2)
        loss = (den - pos).mean()

        with torch.no_grad():
            pos_score = (same_group_logits * target[:, None, :]).sum(dim=2)
            pos_mask = target > 0.0
            eye_k = torch.eye(K, device=src.device, dtype=torch.bool)
            mask = pos_mask[:, None, :, None] & eye_k[None, :, None, :]
            neg = logits.masked_fill(mask, -1.0e4).reshape(B, K, B * K).max(dim=2).values
            gap = (pos_score - neg).mean()
        return loss, gap

    def _regularizers(self, assign_q, assign_g, mass_q, mass_g, weights, proto=None):
        assign = torch.cat([assign_q, assign_g], dim=0)
        usage = assign.mean(dim=(0, 1))
        uniform = torch.full_like(usage, 1.0 / self.num_groups)
        balance = self.num_groups * ((usage - uniform) ** 2).sum()

        # Minimize per-token entropy to avoid uniform assignments; balance keeps
        # the confident assignments from collapsing into only a few groups.
        assign_safe = assign.float().clamp_min(self.safe_eps)
        entropy = -(assign_safe * assign_safe.log()).sum(dim=-1)
        entropy = entropy.mean() / math.log(self.num_groups)

        if proto is None:
            proto = self.prototypes
        if proto is not None:
            proto = F.normalize(proto.float(), p=2, dim=-1, eps=1e-6)
            sim = proto @ proto.t()
            eye = torch.eye(self.num_groups, device=sim.device, dtype=torch.bool)
            proto_div = (sim.masked_fill(eye, 0.0) ** 2).sum() / (self.num_groups * (self.num_groups - 1))
        else:
            proto_div = torch.zeros((), device=assign.device)

        if self.use_mass and self.lambda_mass_consistency > 0:
            target = normalize_overlap_weights(weights, mass_q.device, torch.float32, self.safe_eps)
            diff = (mass_q[:, None, :] - mass_g[None, :, :]).pow(2).mean(dim=2)
            mass_cons = (target * diff).sum(dim=1).mean()
        else:
            mass_cons = torch.zeros((), device=mass_q.device)

        with torch.no_grad():
            occ = float((usage > (0.5 / self.num_groups)).sum().item())
            maxp = float(assign.max(dim=-1).values.mean().item())
            ent = float(entropy.item())
            usage_std = float(usage.std(unbiased=False).item())

        reg = torch.zeros((), device=assign.device)
        if self.use_balance:
            reg = reg + self.lambda_balance * balance
        if self.use_entropy:
            reg = reg + self.lambda_entropy * entropy
        if self.use_proto_div:
            reg = reg + self.lambda_proto_div * proto_div
        if self.use_mass:
            reg = reg + self.lambda_mass_consistency * mass_cons
        stats = {
            "balance": balance.detach(),
            "entropy": entropy.detach(),
            "proto_div": proto_div.detach(),
            "mass_cons": mass_cons.detach(),
            "occ": occ,
            "maxp": maxp,
            "ent": ent,
            "usage_std": usage_std,
        }
        return reg, stats

    def forward(self, v_q, v_g, overlap, groups_q=None, groups_g=None,
                assign_q=None, assign_g=None, mass_q=None, mass_g=None, proto=None):
        device = groups_q.device if groups_q is not None else v_q.device
        with self._fp32_context(device):
            if groups_q is None:
                v_q = v_q.float()
                v_g = v_g.float()
                if (not torch.isfinite(v_q).all()) or (not torch.isfinite(v_g).all()):
                    return torch.zeros((), device=device), self._finite_stats(device, "nonfinite_tokens")
                groups_q, assign_q, mass_q = self._assign(v_q)
                groups_g, assign_g, mass_g = self._assign(v_g)
            else:
                required = (groups_q, groups_g, assign_q, assign_g, mass_q, mass_g)
                if any(t is None for t in required):
                    return torch.zeros((), device=device), self._finite_stats(device, "missing_groups")
                groups_q = groups_q.float()
                groups_g = groups_g.float()
                assign_q = assign_q.float()
                assign_g = assign_g.float()
                mass_q = mass_q.float()
                mass_g = mass_g.float()

            tensors = (groups_q, assign_q, mass_q, groups_g, assign_g, mass_g)
            if not all(torch.isfinite(t).all() for t in tensors):
                return torch.zeros((), device=device), self._finite_stats(device, "nonfinite_assign")

            if self.include_semipos:
                weights = overlap.float()
            else:
                B = groups_q.shape[0]
                weights = torch.eye(B, device=groups_q.device, dtype=torch.float32)

            if self.use_nce:
                loss_q2g, gap_q2g = self._directional_component_nce(groups_q, groups_g, weights)
                loss_g2q, gap_g2q = self._directional_component_nce(groups_g, groups_q, weights.t())
                nce = 0.5 * (loss_q2g + loss_g2q)
                gap = 0.5 * (gap_q2g + gap_g2q)
            else:
                nce = torch.zeros((), device=device)
                gap = torch.zeros((), device=device)

            reg, stats = self._regularizers(assign_q, assign_g, mass_q, mass_g, weights, proto=proto)
            total = nce + reg
            if not torch.isfinite(total):
                return torch.zeros((), device=device), self._finite_stats(device, "nonfinite_loss")
            stats.update({
                "loss": total,
                "nce": nce.detach(),
                "reg": reg.detach(),
                "gap": gap.detach(),
                "finite": True,
                "bad_reason": "",
            })
            return total, stats
