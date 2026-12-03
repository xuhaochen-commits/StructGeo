"""
XIAN-Visloc evaluation.

Metrics (matches UCVL paper BEMN table):
    R@1, R@5    — query has a GT in top-K?  (binary, averaged)
    mAP         — standard multi-positive AP per query, averaged
    Dis@1, Dis@5 — haversine distance (meters) between query GT GPS and the
                   CLOSEST of the top-K retrieved gallery tile centers
                   (matches the UCVL Dis@K convention)

Per-flight scoring: each query is only compared with gallery tiles from its OWN flight
(matches UCVL where pairs.csv per flight only references that flight's tile pool).
"""

import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


def _autocast(device):
    device_type = "cuda" if str(device).startswith("cuda") else "cpu"
    return torch.amp.autocast(device_type=device_type, enabled=device_type == "cuda")


def _extract(config, model, loader):
    model.eval()
    feats = []
    with torch.no_grad():
        for img in tqdm(loader, total=len(loader), disable=not config.verbose):
            img = img.to(config.device, non_blocking=True)
            with _autocast(config.device):
                f = model(img)
                if getattr(config, "normalize_features", True):
                    f = F.normalize(f, dim=-1)
            feats.append(f.detach().float().cpu())
    return torch.cat(feats, dim=0)


def _haversine_m(lat1, lon1, lat2, lon2):
    R = 6378137.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return float(2 * R * math.asin(math.sqrt(a)))


def _ap_from_hit_mask(hit_mask):
    n_pos = int(hit_mask.sum())
    if n_pos == 0:
        return 0.0
    cum_tp = np.cumsum(hit_mask.astype(np.float64))
    ranks = np.arange(1, len(hit_mask) + 1, dtype=np.float64)
    return float((cum_tp / ranks * hit_mask).sum() / n_pos)


def evaluate_xian_visloc(
    config,
    model,
    query_loader,
    gallery_loader,
    query_names,
    query_flights,
    query_gps,
    gallery_names,
    gallery_flights,
    gallery_gps,
    gt_dict,
    ranks=(1, 5),
    per_flight=True,
    log_prefix="",
):
    """Returns mean R@1 (float) for best-ckpt selection. Prints full table."""
    t0 = time.time()
    print(f"{log_prefix}[Eval] extracting features ...")
    qf = _extract(config, model, query_loader)
    gf = _extract(config, model, gallery_loader)
    print(f"{log_prefix}[Eval] query={qf.shape}  gallery={gf.shape}  "
          f"feat_ext={time.time()-t0:.1f}s")

    Q = qf.shape[0]
    rank_max = max(ranks)

    # Per-flight gallery index for fast subset scoring.
    flight_to_gidx = {}
    for gi, f in enumerate(gallery_flights):
        flight_to_gidx.setdefault(f, []).append(gi)
    for f in flight_to_gidx:
        flight_to_gidx[f] = np.array(flight_to_gidx[f], dtype=np.int64)

    per_q_rec = {k: np.zeros(Q) for k in ranks}
    per_q_ap = np.zeros(Q)
    per_q_dis = {k: np.full(Q, np.nan) for k in ranks}

    t1 = time.time()
    for qi in tqdm(range(Q), disable=not config.verbose, desc="per-query metrics"):
        qname = query_names[qi]
        qfid = query_flights[qi]
        qlat, qlon = query_gps[qi]

        g_idx_local = flight_to_gidx.get(qfid)
        if g_idx_local is None or len(g_idx_local) == 0:
            continue

        sub_gf = gf[g_idx_local]
        sub_names = [gallery_names[i] for i in g_idx_local]
        sub_gps = [gallery_gps[i] for i in g_idx_local]

        scores = (qf[qi:qi + 1] @ sub_gf.T).numpy().flatten()

        gt_set = set(gt_dict.get(qname, []))
        gt_in_sub = gt_set.intersection(sub_names) if gt_set else set()

        k = min(rank_max, len(scores))
        top_part = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_part[np.argsort(-scores[top_part])]

        for rk in ranks:
            top_names = [sub_names[i] for i in top_idx[:rk]]
            top_gps = [sub_gps[i] for i in top_idx[:rk]]

            if gt_in_sub and any(n in gt_in_sub for n in top_names):
                per_q_rec[rk][qi] = 1.0

            if top_gps:
                dists = [_haversine_m(qlat, qlon, lat, lon) for (lat, lon) in top_gps]
                per_q_dis[rk][qi] = float(min(dists))

        if gt_in_sub:
            full_idx = np.argsort(-scores)
            hit_mask = np.fromiter(
                (sub_names[i] in gt_in_sub for i in full_idx),
                dtype=np.int8, count=len(scores),
            )
            per_q_ap[qi] = _ap_from_hit_mask(hit_mask)

    print(f"{log_prefix}[Eval] per-query loop {time.time()-t1:.1f}s")

    # Aggregate
    overall_rec = {k: float(per_q_rec[k].mean()) for k in ranks}
    overall_ap = float(per_q_ap.mean())
    overall_dis = {}
    for k in ranks:
        valid = ~np.isnan(per_q_dis[k])
        overall_dis[k] = float(per_q_dis[k][valid].mean()) if valid.any() else float("nan")

    if per_flight:
        flights = sorted(set(query_flights), key=lambda x: int(x))
        header = "  ".join(
            [f"{'flight':<8}", f"{'n':>6}"]
            + [f"{'R@'+str(k):>8}" for k in ranks]
            + [f"{'mAP':>8}"]
            + [f"{'Dis@'+str(k):>11}" for k in ranks]
        )
        print(f"\n{log_prefix}===== Per-flight =====")
        print(log_prefix + header)
        print(log_prefix + "-" * len(header))
        for fl in flights:
            mask = np.array([f == fl for f in query_flights])
            n = int(mask.sum())
            recs = {k: float(per_q_rec[k][mask].mean()) for k in ranks}
            ap = float(per_q_ap[mask].mean())
            dis = {}
            for k in ranks:
                hm = mask & ~np.isnan(per_q_dis[k])
                dis[k] = float(per_q_dis[k][hm].mean()) if hm.any() else float("nan")
            row = "  ".join(
                [f"{fl:<8}", f"{n:>6}"]
                + [f"{recs[k]*100:7.2f}%" for k in ranks]
                + [f"{ap*100:7.2f}%"]
                + [f"{dis[k]:9.2f} m" for k in ranks]
            )
            print(log_prefix + row)
        print(log_prefix + "-" * len(header))
        row = "  ".join(
            [f"{'W.MEAN':<8}", f"{Q:>6}"]
            + [f"{overall_rec[k]*100:7.2f}%" for k in ranks]
            + [f"{overall_ap*100:7.2f}%"]
            + [f"{overall_dis[k]:9.2f} m" for k in ranks]
        )
        print(log_prefix + row)

    summary = "  ".join(
        [f"R@{k}={overall_rec[k]*100:.2f}%" for k in ranks]
        + [f"mAP={overall_ap*100:.2f}%"]
        + [f"Dis@{k}={overall_dis[k]:.2f}m" for k in ranks]
    )
    print(f"\n{log_prefix}[Eval]  {summary}")

    return overall_rec[1]
