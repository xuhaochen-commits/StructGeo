"""
GTA-UAV evaluation. Mirrors Game4Loc's protocol:
    Recall@k, Recall@top1% (top 1% of gallery), mAP, SDM@k, Dis@k.
Single-stage retrieval only (drone vs satellite feature similarity).
"""

import gc
import time

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


def average_precision_from_ranked_hits(hit_mask):
    """
    AP computed from a binary hit mask already sorted by score (best first).
    AP = mean of (precision@k) over all positive ranks.
    Equivalent to sklearn.metrics.average_precision_score(y_true, y_score)
    when y_score is strictly monotonically decreasing.
    """
    hit_mask = np.asarray(hit_mask, dtype=np.float64)
    n_pos = hit_mask.sum()
    if n_pos == 0:
        return 0.0
    cum_tp = np.cumsum(hit_mask)
    ranks = np.arange(1, len(hit_mask) + 1, dtype=np.float64)
    precision_at_rank = cum_tp / ranks
    return float((precision_at_rank * hit_mask).sum() / n_pos)


def _autocast(device):
    device_type = "cuda" if str(device).startswith("cuda") else "cpu"
    return torch.amp.autocast(device_type=device_type, enabled=device_type == "cuda")


def _predict_query(config, model, loader):
    model.eval()
    feats = []
    bar = tqdm(loader, total=len(loader), disable=not config.verbose, desc="Q feat")
    with torch.no_grad():
        for batch in bar:
            img = batch[0] if isinstance(batch, (tuple, list)) else batch
            img = img.to(config.device, non_blocking=True)
            with _autocast(config.device):
                f = model(img)
                if config.normalize_features:
                    f = F.normalize(f, dim=-1, eps=1e-6)
            feats.append(f.detach().to(torch.float32))
    return torch.cat(feats, dim=0)


def sdm(query_loc, k_list, index, gallery_loc_xy_list, s=0.001):
    qx, qy = query_loc
    out = []
    for k in k_list:
        nom = 0.0
        den = 0.0
        for i in range(k):
            gx, gy = gallery_loc_xy_list[index[i]]
            d = np.sqrt((qx - gx) ** 2 + (qy - gy) ** 2)
            nom += (k - i) / np.exp(s * d)
            den += (k - i)
        out.append(nom / den)
    return out


def topk_distance(query_loc, k_list, index, gallery_loc_xy_list):
    qx, qy = query_loc
    out = []
    for k in k_list:
        s = 0.0
        for i in range(k):
            gx, gy = gallery_loc_xy_list[index[i]]
            s += np.sqrt((qx - gx) ** 2 + (qy - gy) ** 2)
        out.append(s / k)
    return out


def evaluate(
    config,
    model,
    query_loader,
    gallery_loader,
    query_list,
    gallery_list,
    pairs_dict,
    query_center_loc_xy_list,
    gallery_center_loc_xy_list,
    ranks_list=(1, 5, 10),
    sdmk_list=(1, 3, 5),
    disk_list=(1, 3, 5),
    cleanup=True,
):
    """
    Args:
        query_list / gallery_list: list of filenames in the same order as the loaders
        pairs_dict[query_name] -> list of positive satellite tile names
    Returns:
        recall@1 (float in [0, 1])
    """
    print("Extract Features and Compute Scores:")
    t0 = time.time()
    qf = _predict_query(config, model, query_loader)
    if not torch.isfinite(qf).all():
        bad = (~torch.isfinite(qf)).sum().item()
        print(f"  [warn] query features contain {bad} non-finite values; replacing with 0")
        qf = torch.nan_to_num(qf, nan=0.0, posinf=0.0, neginf=0.0)

    all_scores = []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(gallery_loader, total=len(gallery_loader), disable=not config.verbose, desc="G feat"):
            img = batch[0] if isinstance(batch, (tuple, list)) else batch
            img = img.to(config.device, non_blocking=True)
            with _autocast(config.device):
                gf = model(img)
                if config.normalize_features:
                    gf = F.normalize(gf, dim=-1, eps=1e-6)
            if not torch.isfinite(gf).all():
                bad = (~torch.isfinite(gf)).sum().item()
                print(f"  [warn] gallery batch features contain {bad} non-finite values; replacing with 0")
                gf = torch.nan_to_num(gf, nan=0.0, posinf=0.0, neginf=0.0)
            scores = (qf @ gf.T).detach().cpu()
            all_scores.append(scores)
    all_scores = torch.cat(all_scores, dim=1).numpy()
    if not np.isfinite(all_scores).all():
        bad = int((~np.isfinite(all_scores)).sum())
        print(f"  [warn] scores contain {bad} non-finite values; setting them to -inf")
        all_scores = np.nan_to_num(all_scores, nan=-np.inf, posinf=-np.inf, neginf=-np.inf)
    print(f"  features done in {time.time() - t0:.1f}s, scores shape={all_scores.shape}")

    gallery_idx = {name: i for i, name in enumerate(gallery_list)}

    query_num = qf.shape[0]
    cmc = np.zeros(len(gallery_list))
    all_ap = []
    sdm_acc = []
    dis_acc = []

    for qi in tqdm(range(query_num), desc="Eval"):
        score = all_scores[qi]
        index = np.argsort(score)[::-1]

        positives = pairs_dict.get(query_list[qi], [])
        pos_idx = np.array([gallery_idx[p] for p in positives if p in gallery_idx], dtype=np.int64)
        if pos_idx.size == 0:
            continue

        hit_mask = np.isin(index, pos_idx)

        if hit_mask.sum() > 0:
            all_ap.append(average_precision_from_ranked_hits(hit_mask))

        first_hit = np.where(hit_mask)[0]
        if first_hit.size > 0:
            cmc[first_hit[0]:] += 1

        sdm_acc.append(sdm(query_center_loc_xy_list[qi], sdmk_list, index, gallery_center_loc_xy_list))
        dis_acc.append(topk_distance(query_center_loc_xy_list[qi], disk_list, index, gallery_center_loc_xy_list))

    cmc = cmc / query_num
    mAP = float(np.mean(all_ap)) if all_ap else 0.0
    sdm_mean = np.mean(np.array(sdm_acc), axis=0) if sdm_acc else np.zeros(len(sdmk_list))
    dis_mean = np.mean(np.array(dis_acc), axis=0) if dis_acc else np.zeros(len(disk_list))

    top1pct = max(1, round(len(gallery_list) * 0.01))

    parts = []
    for r in ranks_list:
        parts.append(f"R@{r}: {cmc[r - 1] * 100:.4f}")
    parts.append(f"R@top1%: {cmc[top1pct] * 100:.4f}")
    parts.append(f"mAP: {mAP * 100:.4f}")
    for k, v in zip(sdmk_list, sdm_mean):
        parts.append(f"SDM@{k}: {v:.4f}")
    for k, v in zip(disk_list, dis_mean):
        parts.append(f"Dis@{k}: {v:.4f}")
    print(" - ".join(parts))

    if cleanup:
        del qf, all_scores
        gc.collect()

    return float(cmc[0])
