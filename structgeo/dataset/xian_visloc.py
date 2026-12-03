"""
XIAN-Visloc dataset loader (UCVL paper, AMS + CMS protocols).

Expected layout for prepared data:

    XIAN_Visloc/XIAN_Visloc/{Xian,Weinan}/
        drone/XX/
            drone/XX_NNNN.jpg            # raw drone (490x490 OR 3840x2160)
            XX.csv                        # cols: id, file_name, latitude, longitude [, altitude]
            satellite/                    # AMS_train cuts: 39x39 sliding-window tiles
                XX_NNNNN.tif
                XX_coordinates.csv        # (no header) tile_name, lat, lon
                pairs.csv                 # (no header) drone, sat1, ..., sat20  (-1 padded)
            satellite1_1/                 # CMS_train cuts: 392x392 drone-centered tiles
                XX_NNNNN.tif
                XX_coordinates.csv
                pairs1_1.csv              # 51 cols
            satellite_test/               # AMS test cuts: 392x392 + pairs.csv (top-50)
                XX_NNNNN.tif
                XX_coordinates.csv
                pairs.csv

Per-flight gallery only — each test drone scored against tiles from ITS OWN flight
(matches UCVL protocol where pairs.csv per flight only ever references that flight's
own tile pool).

cv2.imread() returns 3-channel BGR even for the 4-channel (RGBA) TIFs (alpha dropped).
"""

import copy
import math
import os
import random

import albumentations as A
import cv2
import numpy as np
import pandas as pd
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Per-flight space resolution (m/pixel), used to recompute T_d at training
# time for high-quality positive filtering. Copied verbatim from
# UCVL `scripts/XIAN_Visloc_AMS_train.py` -> `space_resolution[]`.
# Indices align with Xian flight ids 01..15.
# ---------------------------------------------------------------------------
_XIAN_SPACE_RES_TRAIN = {
    f"{i:02d}": v for i, v in enumerate(
        [0.32] * 7 + [0.107, 0.126, 0.126, 0.143, 0.134, 0.126, 0.116, 0.134],
        start=1,
    )
}


def _haversine_m(lat1, lon1, lat2, lon2):
    R = 6378137.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return float(2 * R * math.asin(math.sqrt(a)))


def _flight_min_res(data_root, flight_id):
    """min(width, height) of first drone image in this flight."""
    drone_dir = os.path.join(data_root, "drone", flight_id, "drone")
    try:
        sample = sorted(os.listdir(drone_dir))[0]
    except (FileNotFoundError, IndexError):
        return None
    img = cv2.imread(os.path.join(drone_dir, sample))
    if img is None:
        return None
    h, w = img.shape[:2]
    return int(min(h, w))


def _T_d_meters(data_root, flight_id):
    """
    Paper's positive-pair threshold T_d (meters), recomputed at runtime:
        T_d = min(drone_w, drone_h) * space_res(flight) * 0.25 * sqrt(2)
    Matches UCVL preprocessing's `pos_threhold`.
    """
    sr = _XIAN_SPACE_RES_TRAIN.get(flight_id)
    if sr is None:
        return None
    mr = _flight_min_res(data_root, flight_id)
    if mr is None:
        return None
    return mr * sr * 0.25 * math.sqrt(2)


# ----------------------- path / metadata helpers -----------------------

def _fid(name):
    """'01_0001.jpg' -> '01' ;  '16_00123.tif' -> '16'."""
    return os.path.splitext(os.path.basename(name))[0].split("_")[0]


def _drone_path(data_root, flight_id, drone_name):
    return os.path.join(data_root, "drone", flight_id, "drone", drone_name)


def _sat_path(data_root, flight_id, sat_subdir, sat_name):
    return os.path.join(data_root, "drone", flight_id, sat_subdir, sat_name)


def _load_pairs(data_root, flight_id, sat_subdir, pairs_filename):
    """Returns dict {drone_name: [sat_name, ...]} (with -1 padding stripped)."""
    p = os.path.join(data_root, "drone", flight_id, sat_subdir, pairs_filename)
    df = pd.read_csv(p, header=None, dtype=str)
    out = {}
    for _, row in df.iterrows():
        drone = row.iloc[0]
        sats = [s for s in row.iloc[1:].tolist() if s != "-1" and s != "nan" and pd.notna(s)]
        out[drone] = sats
    return out


def _load_drone_gps(data_root, flight_id):
    """Returns dict {drone_name: (lat, lon)}."""
    p = os.path.join(data_root, "drone", flight_id, f"{flight_id}.csv")
    df = pd.read_csv(p)
    out = {}
    for _, row in df.iterrows():
        out[row["file_name"]] = (float(row["latitude"]), float(row["longitude"]))
    return out


def _load_sat_gps(data_root, flight_id, sat_subdir):
    """Returns dict {tile_name: (lat, lon)} from per-sat-subdir XX_coordinates.csv."""
    p = os.path.join(data_root, "drone", flight_id, sat_subdir, f"{flight_id}_coordinates.csv")
    df = pd.read_csv(p, header=None)
    out = {}
    for _, row in df.iterrows():
        out[row[0]] = (float(row[1]), float(row[2]))
    return out


def load_xian_gt(data_root, flights, sat_subdir, pairs_filename):
    """{drone_name: [sat_name, ...]} merged across all in-scope flights."""
    gt = {}
    for f in flights:
        fid = f"{int(f):02d}"
        try:
            gt.update(_load_pairs(data_root, fid, sat_subdir, pairs_filename))
        except FileNotFoundError:
            continue
    return gt


# ----------------------- datasets -----------------------

class XianVislocDatasetTrain(Dataset):
    """
    Expands each row of pairs.csv into (drone, sat) pairs (one per non-(-1) candidate).

    sat_sources: list of source descriptors, each either:
        (sat_subdir, pairs_filename)                       — use ALL candidates
        (sat_subdir, pairs_filename, max_dist_ratio)       — keep only candidates
            whose haversine distance to the drone is < max_dist_ratio * T_d.
            T_d is recomputed per flight (matches UCVL preprocess pos_threhold).
            Set to 0.3 for the high-quality AMS subset described in UCVL paper.

    For paper's "CMS+AMS" combined training: pass
        [("satellite",     "pairs.csv",     0.3),    # high-quality AMS subset
         ("satellite1_1",  "pairs1_1.csv",  None)]   # all CMS (strict 1-to-1)

    NOTE on sat identity: AMS tile "01_00001.tif" (sliding-window) and CMS tile
    "01_00001.tif" (drone-centered) share filenames but are DIFFERENT tiles.
    We disambiguate by sat_key = "{sat_subdir}/{sat_name}" in mutex shuffle.

    TODO (future ablation): the paper also defines a "normal positive set" (dist < T_d)
    used to MASK negatives during InfoNCE. Sample4Geo's mutex shuffle is a coarse
    proxy. Implementing exact masking requires modifying loss / batch sampling.
    """

    def __init__(self, data_root, flights, sat_sources,
                 transforms_query=None, transforms_gallery=None,
                 prob_flip=0.5, shuffle_batch_size=128, pos_weight_min=0.3):
        super().__init__()
        self.data_root = data_root
        # Floor for the GTA-style graded positive weight (see self.pos_weight).
        self.pos_weight_min = float(pos_weight_min)
        self.flights = [f"{int(f):02d}" for f in flights]
        # Normalize each source to a 3-tuple (subdir, pairs_file, max_dist_ratio)
        self.sat_sources = []
        for src in sat_sources:
            if len(src) == 2:
                self.sat_sources.append((src[0], src[1], None))
            elif len(src) == 3:
                self.sat_sources.append((src[0], src[1], src[2]))
            else:
                raise ValueError(f"sat_sources entry must be 2- or 3-tuple, got {src}")
        self.transforms_query = transforms_query
        self.transforms_gallery = transforms_gallery
        self.prob_flip = prob_flip
        self.shuffle_batch_size = shuffle_batch_size

        # pair tuple: (drone_name, dpath, spath, flight_id, sat_key)
        self.pairs = []
        self.pairs_drone2sat = {}
        self.pairs_sat2drone = {}
        # GTA-style graded positive weight, keyed by (drone_name, sat_key) so the
        # tuple arity stays 5 (base __getitem__/shuffle + other scripts unchanged):
        #   AMS / distance-filtered source -> soft weight from GPS distance
        #       w = clamp(1 - dist/cutoff, pos_weight_min, 1), edge candidates softer;
        #   CMS / no-cutoff source         -> drone-centered 1-to-1 -> w = 1.
        self.pos_weight = {}
        missing_drone = missing_sat = 0
        filtered_by_dist = 0
        _size_cache = {}
        per_source_count = {}

        def _valid(p):
            v = _size_cache.get(p)
            if v is None:
                try:
                    v = os.path.getsize(p) > 0
                except OSError:
                    v = False
                _size_cache[p] = v
            return v

        for fid in self.flights:
            for sat_subdir, pairs_filename, max_dist_ratio in self.sat_sources:
                try:
                    pairs_dict = _load_pairs(data_root, fid, sat_subdir, pairs_filename)
                except FileNotFoundError as e:
                    print(f"[XIAN train] WARN skip {fid}/{sat_subdir}: {e}")
                    continue

                # Pre-compute GPS lookups + cutoff only if we need distance filtering.
                cutoff_m = None
                drone_gps_cache = None
                sat_gps_cache = None
                if max_dist_ratio is not None:
                    T_d = _T_d_meters(data_root, fid)
                    if T_d is None:
                        print(f"[XIAN train] WARN no T_d for flight {fid}, skipping dist filter "
                              f"({sat_subdir})")
                    else:
                        cutoff_m = max_dist_ratio * T_d
                        try:
                            drone_gps_cache = _load_drone_gps(data_root, fid)
                            sat_gps_cache = _load_sat_gps(data_root, fid, sat_subdir)
                        except FileNotFoundError as e:
                            print(f"[XIAN train] WARN flight {fid} GPS lookup failed ({e}); "
                                  f"keeping all pairs for {sat_subdir}")
                            cutoff_m = None

                count_before = len(self.pairs)
                for drone, sats in pairs_dict.items():
                    dpath = _drone_path(data_root, fid, drone)
                    if not _valid(dpath):
                        missing_drone += 1
                        continue
                    d_gps = drone_gps_cache.get(drone) if drone_gps_cache else None
                    for s in sats:
                        spath = _sat_path(data_root, fid, sat_subdir, s)
                        if not _valid(spath):
                            missing_sat += 1
                            continue
                        if cutoff_m is not None:
                            s_gps = sat_gps_cache.get(s) if sat_gps_cache else None
                            if d_gps is None or s_gps is None:
                                filtered_by_dist += 1
                                continue
                            dist_m = _haversine_m(d_gps[0], d_gps[1], s_gps[0], s_gps[1])
                            if dist_m > cutoff_m:
                                filtered_by_dist += 1
                                continue
                        sat_key = f"{sat_subdir}/{s}"
                        # graded positive weight (GTA overlap proxy): soft for the
                        # distance-filtered AMS source, w=1 for centered CMS / no-cutoff.
                        if cutoff_m is not None:
                            w = max(self.pos_weight_min, 1.0 - dist_m / cutoff_m)
                        else:
                            w = 1.0
                        self.pairs.append((drone, dpath, spath, fid, sat_key))
                        self.pos_weight[(drone, sat_key)] = float(w)
                        self.pairs_drone2sat.setdefault(drone, []).append(sat_key)
                        self.pairs_sat2drone.setdefault(sat_key, []).append(drone)
                per_source_count[sat_subdir] = per_source_count.get(sat_subdir, 0) + (len(self.pairs) - count_before)

        self.samples = copy.deepcopy(self.pairs)
        per_source_str = "  ".join(f"{k}={v}" for k, v in per_source_count.items())
        src_desc = [f"{s}({'all' if r is None else f'<{r}xT_d'})"
                    for s, _, r in self.sat_sources]
        print(f"[XIAN train] sources={src_desc}  flights={self.flights}  "
              f"pairs={len(self.pairs)}  drones={len(self.pairs_drone2sat)}  "
              f"missing_drone={missing_drone}  missing_sat={missing_sat}  "
              f"filtered_by_dist={filtered_by_dist}")
        print(f"[XIAN train] per-source pairs: {per_source_str}")
        if self.pos_weight:
            wv = np.fromiter(self.pos_weight.values(), dtype=np.float32)
            n_soft = int((wv < 1.0).sum())
            print(f"[XIAN train] pos_weight: min={wv.min():.3f} mean={wv.mean():.3f} "
                  f"max={wv.max():.3f}  graded(<1)={n_soft}/{len(wv)} (floor={self.pos_weight_min})")

    def __getitem__(self, idx):
        drone, dpath, spath, _fid_, _sat_key_ = self.samples[idx]
        q = cv2.cvtColor(cv2.imread(dpath), cv2.COLOR_BGR2RGB)
        g = cv2.cvtColor(cv2.imread(spath), cv2.COLOR_BGR2RGB)

        if np.random.random() < self.prob_flip:
            q = cv2.flip(q, 1)
            g = cv2.flip(g, 1)

        if self.transforms_query is not None:
            q = self.transforms_query(image=q)["image"]
        if self.transforms_gallery is not None:
            g = self.transforms_gallery(image=g)["image"]

        return q, g, os.path.splitext(drone)[0]

    def __len__(self):
        return len(self.samples)

    def shuffle(self):
        """Mutex in-batch: each drone and each sat (by sat_key) appears at most once."""
        print("\n[XIAN] Shuffle dataset...")
        pool = copy.deepcopy(self.pairs)
        random.shuffle(pool)
        drone_seen, sat_seen, used = set(), set(), set()
        batches, current = [], []
        break_counter = 0

        while pool:
            pair = pool.pop(0)
            drone, _, _spath, _fid_, sat_key = pair
            key = (drone, sat_key)
            if drone in drone_seen or sat_key in sat_seen or key in used:
                if key not in used:
                    pool.append(pair)
                break_counter += 1
                if break_counter >= 16384:
                    break
                continue
            current.append(pair)
            used.add(key)
            for s in self.pairs_drone2sat.get(drone, []):
                sat_seen.add(s)
            for d in self.pairs_sat2drone.get(sat_key, []):
                drone_seen.add(d)
            break_counter = 0
            if len(current) >= self.shuffle_batch_size:
                batches.extend(current)
                current = []
                drone_seen.clear()
                sat_seen.clear()

        self.samples = batches
        print(f"[XIAN] After shuffle: {len(self.samples)} / {len(self.pairs)}  "
              f"(break_counter={break_counter})")


class XianVislocDatasetEvalQuery(Dataset):
    """Drone-side eval. Exposes images_name / images_flight / images_gps (parallel lists)."""

    def __init__(self, data_root, flights, transforms=None):
        super().__init__()
        self.data_root = data_root
        self.flights = [f"{int(f):02d}" for f in flights]
        self.transforms = transforms

        self.images_path = []
        self.images_name = []
        self.images_flight = []
        self.images_gps = []
        missing = 0

        for fid in self.flights:
            try:
                drone_gps = _load_drone_gps(data_root, fid)
            except FileNotFoundError as e:
                print(f"[XIAN eval/query] WARN skip flight {fid}: {e}")
                continue
            for name, gps in drone_gps.items():
                p = _drone_path(data_root, fid, name)
                try:
                    if os.path.getsize(p) <= 0:
                        missing += 1
                        continue
                except OSError:
                    missing += 1
                    continue
                self.images_path.append(p)
                self.images_name.append(name)
                self.images_flight.append(fid)
                self.images_gps.append(gps)

        print(f"[XIAN eval/query] flights={self.flights}  queries={len(self.images_path)}  "
              f"missing_file={missing}")

    def __getitem__(self, idx):
        img = cv2.cvtColor(cv2.imread(self.images_path[idx]), cv2.COLOR_BGR2RGB)
        if self.transforms is not None:
            img = self.transforms(image=img)["image"]
        return img

    def __len__(self):
        return len(self.images_path)


class XianVislocDatasetEvalGallery(Dataset):
    """Satellite-side eval. Reads all tiles listed in XX_coordinates.csv per flight."""

    def __init__(self, data_root, flights, sat_subdir, transforms=None):
        super().__init__()
        self.data_root = data_root
        self.flights = [f"{int(f):02d}" for f in flights]
        self.sat_subdir = sat_subdir
        self.transforms = transforms

        self.images_path = []
        self.images_name = []
        self.images_flight = []
        self.images_gps = []
        missing = 0

        for fid in self.flights:
            try:
                sat_gps = _load_sat_gps(data_root, fid, sat_subdir)
            except FileNotFoundError as e:
                print(f"[XIAN eval/gallery] WARN skip flight {fid}: {e}")
                continue
            sat_dir = os.path.join(data_root, "drone", fid, sat_subdir)
            for name, gps in sat_gps.items():
                p = os.path.join(sat_dir, name)
                try:
                    if os.path.getsize(p) <= 0:
                        missing += 1
                        continue
                except OSError:
                    missing += 1
                    continue
                self.images_path.append(p)
                self.images_name.append(name)
                self.images_flight.append(fid)
                self.images_gps.append(gps)

        print(f"[XIAN eval/gallery] flights={self.flights}  sat_subdir={sat_subdir}  "
              f"tiles={len(self.images_path)}  missing_file={missing}")

    def __getitem__(self, idx):
        img = cv2.cvtColor(cv2.imread(self.images_path[idx]), cv2.COLOR_BGR2RGB)
        if self.transforms is not None:
            img = self.transforms(image=img)["image"]
        return img

    def __len__(self):
        return len(self.images_path)


# ----------------------- transforms -----------------------

def get_transforms(img_size, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    """Build transforms with rotation augmentation for both training views."""
    val_transforms = A.Compose([
        A.Resize(img_size[0], img_size[1], interpolation=cv2.INTER_LINEAR_EXACT, p=1.0),
        A.Normalize(mean, std),
        ToTensorV2(),
    ])

    def _aug():
        return [
            A.ImageCompression(quality_lower=90, quality_upper=100, p=0.5),
            A.Resize(img_size[0], img_size[1], interpolation=cv2.INTER_LINEAR_EXACT, p=1.0),
            A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.15, p=0.5),
            A.OneOf([A.AdvancedBlur(p=1.0), A.Sharpen(p=1.0)], p=0.3),
            A.OneOf([
                A.GridDropout(ratio=0.4, p=1.0),
                A.CoarseDropout(
                    max_holes=25,
                    max_height=int(0.2 * img_size[0]),
                    max_width=int(0.2 * img_size[0]),
                    min_holes=10,
                    min_height=int(0.1 * img_size[0]),
                    min_width=int(0.1 * img_size[0]),
                    p=1.0,
                ),
            ], p=0.3),
            A.RandomRotate90(p=1.0),
            A.Normalize(mean, std),
            ToTensorV2(),
        ]

    train_sat_transforms = A.Compose(_aug())
    train_drone_transforms = A.Compose(_aug())
    return val_transforms, train_sat_transforms, train_drone_transforms
