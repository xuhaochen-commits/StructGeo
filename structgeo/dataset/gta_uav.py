"""
GTA-UAV (LR) dataset loader.

Adapted to the layout under ./data/GTA-UAV-LR/:
    drone/                              drone-view images
    satellite/                          satellite tiles (recursive subdirs)
    {same|cross}-area-drone2sate-{train|test}.json   pair meta files

JSON schema (per entry):
    drone_img_dir, drone_img_name, drone_loc_x_y, sate_img_dir,
    pair_pos_sate_img_list, pair_pos_sate_weight_list, pair_pos_sate_loc_x_y_list,
    pair_pos_semipos_sate_img_list, pair_pos_semipos_sate_weight_list,
    pair_pos_semipos_sate_loc_x_y_list,
    drone_metadata

Satellite tile naming: {tile_zoom}_{offset}_{tile_x}_{tile_y}.png
  -> deterministic (x, y) location in the game world (see sate2loc).
"""

import copy
import json
import os
import random

import albumentations as A
import cv2
import numpy as np
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset


SATE_LENGTH = 24576
TILE_LENGTH = 256


def sate2loc(tile_zoom, offset, tile_x, tile_y):
    tile_pix = SATE_LENGTH / (2 ** tile_zoom)
    loc_center_x = (tile_pix * (tile_x + 1 / 2 + offset / TILE_LENGTH)) * 0.45
    loc_center_y = (tile_pix * (tile_y + 1 / 2 + offset / TILE_LENGTH)) * 0.45
    loc_tl_x = (tile_pix * (tile_x + offset / TILE_LENGTH)) * 0.45
    loc_tl_y = (tile_pix * (tile_y + offset / TILE_LENGTH)) * 0.45
    return loc_center_x, loc_center_y, loc_tl_x, loc_tl_y


def _latlon_to_xy(lat, lon):
    """Equirectangular lat/lon -> local planar metres. Self-contained per point
    (uses cos(lat) of the point itself), so two dataset instances over the same
    small region share a consistent frame without any shared reference. Used for
    datasets that provide drone_loc_lat_lon instead of drone_loc_x_y."""
    m_per_deg = 111194.92664  # metres per degree of latitude
    return (lon * m_per_deg * np.cos(np.radians(lat)), lat * m_per_deg)


def _walk_satellite(root_dir):
    dirs, names = [], []
    for root, _, files in os.walk(root_dir):
        for f in files:
            if f.lower().endswith(".png"):
                dirs.append(root)
                names.append(f)
    return dirs, names


class GTAUAVDatasetTrain(Dataset):
    """
    Training dataset for GTA-UAV.

    mode:
        'pos'         -> only strictly positive satellite tiles
        'pos_semipos' -> also include semi-positive (looser overlap) tiles
    """

    def __init__(
        self,
        data_root,
        pairs_meta_file,
        transforms_query=None,
        transforms_gallery=None,
        prob_flip=0.5,
        shuffle_batch_size=128,
        mode="pos_semipos",
        train_ratio=1.0,
        return_weight=False,
    ):
        super().__init__()
        with open(os.path.join(data_root, pairs_meta_file), "r", encoding="utf-8") as f:
            pairs_meta = json.load(f)

        self.data_root = data_root
        self.mode = mode

        self.pairs = []
        self.pairs_drone2sate = {}
        self.pairs_sate2drone = {}

        img_key = f"pair_{mode}_sate_img_list"
        weight_key = f"pair_{mode}_sate_weight_list"

        for entry in pairs_meta:
            drone_dir = entry["drone_img_dir"]
            drone_name = entry["drone_img_name"]
            sate_dir = entry["sate_img_dir"]
            sate_imgs = entry[img_key]
            sate_weights = entry[weight_key]

            drone_path = os.path.join(data_root, drone_dir, drone_name)
            for sate_img, weight in zip(sate_imgs, sate_weights):
                sate_path = os.path.join(data_root, sate_dir, sate_img)
                self.pairs.append((drone_name, drone_path, sate_path, float(weight)))

            full_list = entry["pair_pos_semipos_sate_img_list"]
            for sate_img in full_list:
                self.pairs_drone2sate.setdefault(drone_name, []).append(sate_img)
                self.pairs_sate2drone.setdefault(sate_img, []).append(drone_name)

        self.transforms_query = transforms_query
        self.transforms_gallery = transforms_gallery
        self.prob_flip = prob_flip
        self.shuffle_batch_size = shuffle_batch_size
        self.return_weight = return_weight

        if train_ratio < 1.0:
            random.shuffle(self.pairs)
            keep = max(1, int(train_ratio * len(self.pairs)))
            self.pairs = self.pairs[:keep]

        self.samples = copy.deepcopy(self.pairs)

        print(f"[GTA-UAV train] meta={pairs_meta_file}  mode={mode}  pairs={len(self.pairs)}  drones={len(self.pairs_drone2sate)}")

    def __getitem__(self, index):
        drone_name, drone_path, sate_path, weight = self.samples[index]

        q = cv2.cvtColor(cv2.imread(drone_path), cv2.COLOR_BGR2RGB)
        g = cv2.cvtColor(cv2.imread(sate_path), cv2.COLOR_BGR2RGB)

        if np.random.random() < self.prob_flip:
            q = cv2.flip(q, 1)
            g = cv2.flip(g, 1)

        if self.transforms_query is not None:
            q = self.transforms_query(image=q)["image"]
        if self.transforms_gallery is not None:
            g = self.transforms_gallery(image=g)["image"]

        # Re-use drone basename (no extension) as a string id; trainer only needs uniqueness
        idx = os.path.splitext(drone_name)[0]
        if self.return_weight:
            return q, g, idx, float(weight)
        return q, g, idx

    def __len__(self):
        return len(self.samples)

    def shuffle(self):
        """
        Mutually exclusive sampling: within a single batch, every drone and every
        satellite tile appears at most once, and any (drone, sate) pair that has
        already been used in this epoch is skipped. Mirrors Sample4Geo / Game4Loc.
        """
        print("\n[GTA-UAV] Shuffle dataset...")
        pair_pool = copy.deepcopy(self.pairs)
        random.shuffle(pair_pool)

        drone_seen = set()
        sate_seen = set()
        used_pairs = set()
        batches = []
        current = []
        break_counter = 0

        while pair_pool:
            pair = pair_pool.pop(0)
            drone_name, drone_path, sate_path, weight = pair
            sate_name = os.path.basename(sate_path)

            pair_key = (drone_name, sate_name)
            if drone_name in drone_seen or sate_name in sate_seen or pair_key in used_pairs:
                if pair_key not in used_pairs:
                    pair_pool.append(pair)
                break_counter += 1
                if break_counter >= 16384:
                    break
                continue

            current.append(pair)
            used_pairs.add(pair_key)

            for s in self.pairs_drone2sate.get(drone_name, []):
                sate_seen.add(s)
            for d in self.pairs_sate2drone.get(sate_name, []):
                drone_seen.add(d)

            break_counter = 0
            if len(current) >= self.shuffle_batch_size:
                batches.extend(current)
                current = []
                drone_seen.clear()
                sate_seen.clear()

        self.samples = batches
        print(f"[GTA-UAV] After shuffle: {len(self.samples)} / {len(self.pairs)}  (break_counter={break_counter})")


class GTAUAVDatasetEval(Dataset):
    """
    Eval dataset for GTA-UAV. Single view (drone OR satellite).

    view: 'drone' or 'sate'
    mode: 'pos' or 'pos_semipos' -- which GT relation to use when building
          the pairs_drone2sate_dict that is returned to the eval routine.
    query_mode: 'D2S' (default) -- drone-to-satellite retrieval.
    """

    def __init__(
        self,
        data_root,
        pairs_meta_file,
        view,
        sate_img_dir="satellite",
        mode="pos",
        query_mode="D2S",
        pairs_sate2drone_dict=None,
        transforms=None,
    ):
        super().__init__()
        with open(os.path.join(data_root, pairs_meta_file), "r", encoding="utf-8") as f:
            pairs_meta = json.load(f)

        self.data_root = data_root
        self.view = view
        self.transforms = transforms

        self.images_path = []
        self.images_name = []
        self.images_center_loc_xy = []
        self.images_topleft_loc_xy = []

        self.pairs_drone2sate_dict = {}
        self.pairs_sate2drone_dict = {}
        self.pairs_match_set = set()

        # For metadata that uses lat/lon instead of x_y, build a
        # sate-name -> (lat,lon) map from the json so the sate view can place tiles
        # in the SAME local-metre frame as the drone (sate2loc is GTA-world only).
        sate_latlon = {}
        for entry in pairs_meta:
            for ik, lk in (("pair_pos_sate_img_list", "pair_pos_sate_loc_lat_lon_list"),
                           ("pair_pos_semipos_sate_img_list", "pair_pos_semipos_sate_loc_lat_lon_list")):
                for n, ll in zip(entry.get(ik, []) or [], entry.get(lk, []) or []):
                    sate_latlon.setdefault(n, ll)

        if view == "drone":
            img_key = f"pair_{mode}_sate_img_list"
            for entry in pairs_meta:
                drone_name = entry["drone_img_name"]
                drone_dir = entry["drone_img_dir"]
                # prefer native x_y; fall back to lat/lon -> local metres
                drone_xy = entry.get("drone_loc_x_y")
                if drone_xy is None:
                    drone_xy = _latlon_to_xy(*entry["drone_loc_lat_lon"])
                sate_list = entry[img_key]
                self.pairs_drone2sate_dict[drone_name] = []
                for s in sate_list:
                    self.pairs_drone2sate_dict.setdefault(drone_name, []).append(s)
                    self.pairs_sate2drone_dict.setdefault(s, []).append(drone_name)
                    self.pairs_match_set.add((drone_name, s))
                if sate_list:
                    self.images_path.append(os.path.join(data_root, drone_dir, drone_name))
                    self.images_name.append(drone_name)
                    self.images_center_loc_xy.append((drone_xy[0], drone_xy[1]))

        elif view == "sate":
            sate_root = os.path.join(data_root, sate_img_dir)
            sate_dirs, sate_imgs = _walk_satellite(sate_root)
            allow_set = None
            if query_mode != "D2S" and pairs_sate2drone_dict is not None:
                allow_set = set(pairs_sate2drone_dict.keys())
            for sd, sname in zip(sate_dirs, sate_imgs):
                if allow_set is not None and sname not in allow_set:
                    continue
                self.images_path.append(os.path.join(sd, sname))
                self.images_name.append(sname)
                if sname in sate_latlon:
                    # Convert to the same metric coordinate frame as the drone.
                    cx, cy = _latlon_to_xy(*sate_latlon[sname])
                    tlx, tly = cx, cy
                else:
                    stem = sname.replace(".png", "")
                    try:
                        tz, off, tx, ty = stem.split("_")
                        tz, off, tx, ty = int(tz), int(off), int(tx), int(ty)
                        cx, cy, tlx, tly = sate2loc(tz, off, tx, ty)
                    except Exception:
                        cx, cy, tlx, tly = 0.0, 0.0, 0.0, 0.0
                self.images_center_loc_xy.append((cx, cy))
                self.images_topleft_loc_xy.append((tlx, tly))
        else:
            raise ValueError(f"Unsupported view: {view}")

        print(f"[GTA-UAV eval] view={view}  meta={pairs_meta_file}  images={len(self.images_path)}")

    def __getitem__(self, index):
        img = cv2.cvtColor(cv2.imread(self.images_path[index]), cv2.COLOR_BGR2RGB)
        if self.transforms is not None:
            img = self.transforms(image=img)["image"]
        return img

    def __len__(self):
        return len(self.images_path)


def get_transforms(img_size, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), sat_rot=True):
    val_transforms = A.Compose([
        A.Resize(img_size[0], img_size[1], interpolation=cv2.INTER_LINEAR_EXACT, p=1.0),
        A.Normalize(mean, std),
        ToTensorV2(),
    ])

    rot_p = 1.0 if sat_rot else 0.0

    train_sat_transforms = A.Compose([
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
        A.RandomRotate90(p=rot_p),
        A.Normalize(mean, std),
        ToTensorV2(),
    ])

    train_drone_transforms = A.Compose([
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
    ])

    return val_transforms, train_sat_transforms, train_drone_transforms
