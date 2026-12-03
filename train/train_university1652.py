"""
University-1652 Drone <-> Satellite training for PGM-Geo + GroupCV.

Aligned with train_gta_cross_area.py:
    - same DINOv3 StructGeo model
    - same reversible experiment presets
    - WeightedInfoNCE on image descriptors
    - same GroupCV loss and GLR fusion options

Dataset protocol:
    train: University-Release/train/drone <-> train/satellite
    eval : University-Release/test/query_drone -> test/gallery_satellite

Only Drone <-> Satellite is used. Street and Google folders are ignored.
"""

import os

os.environ.setdefault("NCCL_P2P_DISABLE", "1")
os.environ.setdefault("NCCL_IB_DISABLE", "1")

import copy
import math
import random
import re
import shutil
import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

from structgeo.dataset.gta_uav import get_transforms
from eval.metrics.university import evaluate
from structgeo.loss import WeightedInfoNCE
from structgeo.structgeo import StructGeo
from structgeo.sccl import SCCL
from structgeo.utils import Logger, setup_system
from .train_gta_cross_area import (
    Meter,
    _unwrap,
    apply_ablation,
    apply_experiment_preset,
    build_photometric_drone,
    compute_match_loss,
    env_bool,
    env_float,
    env_int,
    get_logit_scale,
    get_model_group_prototypes,
    group_ablation_tag,
    group_lambda_ratio,
    tensors_are_finite,
)


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def _read_rgb(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _collect_class_images(root):
    data = {}
    for class_id in sorted(os.listdir(root)):
        class_dir = os.path.join(root, class_id)
        if not os.path.isdir(class_dir):
            continue
        files = [
            f for f in os.listdir(class_dir)
            if os.path.isfile(os.path.join(class_dir, f))
            and f.lower().endswith(IMAGE_EXTENSIONS)
        ]
        files.sort(key=lambda x: x.lower())
        if files:
            data[class_id] = [os.path.join(class_dir, f) for f in files]
    return data


class U1652DroneSatelliteTrain(Dataset):
    """All positive Drone <-> Satellite pairs from the common train IDs."""

    def __init__(
        self,
        drone_root,
        satellite_root,
        transforms_gallery=None,
        prob_flip=0.5,
        shuffle_batch_size=128,
        img_size=384,
        photometric_drone=None,
    ):
        super().__init__()
        self.drone_root = drone_root
        self.satellite_root = satellite_root
        self.transforms_gallery = transforms_gallery
        self.prob_flip = float(prob_flip)
        self.shuffle_batch_size = int(shuffle_batch_size)
        self.img_size = int(img_size)
        self.photometric_drone = photometric_drone

        drone = _collect_class_images(drone_root)
        satellite = _collect_class_images(satellite_root)
        ids = sorted(set(drone) & set(satellite))
        self.ids = ids

        self.pairs = []
        for class_id in ids:
            for drone_path in drone[class_id]:
                for satellite_path in satellite[class_id]:
                    self.pairs.append((int(class_id), drone_path, satellite_path))

        if not self.pairs:
            raise ValueError(
                "No U1652 train pairs found. Check train/drone and train/satellite paths."
            )

        self.samples = copy.deepcopy(self.pairs)
        print(
            f"[U1652 train] ids={len(ids)} pairs={len(self.pairs)} "
            f"drone_root={drone_root} satellite_root={satellite_root}"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        class_id, drone_path, satellite_path = self.samples[index]
        q = _read_rgb(drone_path)
        g = _read_rgb(satellite_path)

        if np.random.random() < self.prob_flip:
            q = cv2.flip(q, 1)
            g = cv2.flip(g, 1)

        q = cv2.resize(q, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR_EXACT)
        q_t = self.photometric_drone(image=q)["image"]
        g_t = self.transforms_gallery(image=g)["image"]
        return q_t, g_t, int(class_id)

    def shuffle(self):
        """One class ID at most once per batch to avoid in-batch false negatives."""
        print("\n[U1652] Shuffle dataset...")
        by_id = {}
        for pair in self.pairs:
            by_id.setdefault(pair[0], []).append(pair)
        for bucket in by_id.values():
            random.shuffle(bucket)

        active = [class_id for class_id, bucket in by_id.items() if bucket]
        batches = []
        batch_size = self.shuffle_batch_size

        while len(active) >= batch_size:
            chosen = random.sample(active, batch_size)
            for class_id in chosen:
                batches.append(by_id[class_id].pop())
            active = [class_id for class_id in active if by_id[class_id]]

        self.samples = batches
        print(f"[U1652] After shuffle: {len(self.samples)} / {len(self.pairs)}")


class U1652EvalDataset(Dataset):
    def __init__(self, data_root, transforms=None, sample_ids=None, gallery_n=-1):
        super().__init__()
        data = _collect_class_images(data_root)
        # Keep extra gallery IDs as normal distractors. The University evaluator
        # treats label -1 as junk, so sample_ids is accepted only for API parity.
        _ = sample_ids
        self.transforms = transforms
        self.images = []
        self.labels = []
        self.sample_ids = []

        for class_id in sorted(data):
            files = data[class_id]
            if gallery_n is not None and gallery_n > 0:
                files = files[:gallery_n]
            for path in files:
                self.images.append(path)
                self.labels.append(int(class_id))
                self.sample_ids.append(class_id)

        if not self.images:
            raise ValueError(f"No U1652 eval images found in {data_root}")
        print(f"[U1652 eval] root={data_root} images={len(self.images)} ids={len(set(self.sample_ids))}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        img = _read_rgb(self.images[index])
        if self.transforms is not None:
            img = self.transforms(image=img)["image"]
        return img, int(self.labels[index])

    def get_sample_ids(self):
        return set(self.sample_ids)


def make_u1652_collate(use_graded_weight=True):
    def collate(batch):
        qs, gs, ids = zip(*batch)
        q = torch.stack(qs, 0)
        g = torch.stack(gs, 0)
        labels = torch.tensor(ids, dtype=torch.long)
        batch_size = len(batch)
        overlap = torch.zeros(batch_size, batch_size, dtype=torch.float32)
        if use_graded_weight:
            same = labels[:, None].eq(labels[None, :])
            overlap[same] = 1.0
        else:
            overlap.fill_diagonal_(1.0)
        return q, g, overlap

    return collate


@dataclass
class Configuration:
    # ---- rollback / experiment interface ----
    experiment_mode: str = os.environ.get("PGM_EXPERIMENT_MODE", "groupcv_v6_glr")

    # ---- model ----
    model: str = "vit_base_patch16_dinov3.lvd1689m"
    img_size: int = 384
    out_dim: int = 512
    freeze_backbone: bool = False
    freeze_blocks: int = 0

    # ---- baseline switches, aligned with GTA GroupCV script ----
    use_graph: bool = True
    use_match: bool = False
    use_second_order: bool = True
    inject_struct: bool = False
    use_graded_weight: bool = True
    use_fusion: bool = True
    use_simple_fusion: bool = False
    use_simple_fusion_raw: bool = False
    use_glr_fusion: bool = env_bool("PGM_USE_GLR_FUSION", False)

    # ---- PGM graph / matching head ----
    graph_layers: int = 2
    graph_heads: int = 4
    match_dim: int = 128
    lambda_match: float = 0.2
    lambda_match_decay_epochs: float = 1000.0
    match_tau: float = 0.1
    match_iters: int = 3
    match_gamma: float = 1.0

    # ---- SCCL ----
    use_group_cv: bool = True
    group_use_model_pool: bool = env_bool("PGM_GROUP_USE_MODEL_POOL", False)
    use_group_fusion: bool = env_bool("PGM_USE_GROUP_FUSION", False)
    group_fusion_type: str = os.environ.get("PGM_GROUP_FUSION_TYPE", "attn").strip().lower()
    group_k: int = env_int("PGM_GROUP_K", 16)
    group_tau: float = env_float("PGM_GROUP_TAU", 0.07)
    group_assign_tau: float = env_float("PGM_GROUP_ASSIGN_TAU", 0.10)
    group_pool_grid: int = env_int("PGM_GROUP_POOL_GRID", 0)
    group_include_semipos: bool = env_bool("PGM_GROUP_INCLUDE_SEMIPOS", True)
    lambda_group: float = env_float("PGM_LAMBDA_GROUP", 0.05)
    group_warmup_epochs: float = env_float("PGM_GROUP_WARMUP_EPOCHS", 0.5)
    lambda_balance: float = env_float("PGM_LAMBDA_BALANCE", 0.02)
    lambda_entropy: float = env_float("PGM_LAMBDA_ENTROPY", 0.005)
    lambda_proto_div: float = env_float("PGM_LAMBDA_PROTO_DIV", 0.01)
    lambda_mass_consistency: float = env_float("PGM_LAMBDA_MASS_CONSISTENCY", 0.01)
    group_use_nce: bool = env_bool("PGM_GROUP_USE_NCE", True)
    group_use_balance: bool = env_bool("PGM_GROUP_USE_BALANCE", True)
    group_use_entropy: bool = env_bool("PGM_GROUP_USE_ENTROPY", True)
    group_use_proto_div: bool = env_bool("PGM_GROUP_USE_PROTO_DIV", True)
    group_use_mass: bool = env_bool("PGM_GROUP_USE_MASS", False)
    group_force_fp32: bool = env_bool("PGM_GROUP_FORCE_FP32", True)
    group_safe_eps: float = env_float("PGM_GROUP_SAFE_EPS", 1e-12)
    group_skip_nonfinite: bool = env_bool("PGM_GROUP_SKIP_NONFINITE", True)
    group_decay_start_epoch: int = env_int("PGM_GROUP_DECAY_START_EPOCH", 10)
    group_decay_epochs: int = env_int("PGM_GROUP_DECAY_EPOCHS", 8)
    group_min_lambda_ratio: float = env_float("PGM_GROUP_MIN_LAMBDA_RATIO", 0.25)

    weighted_k: float = 5.0

    # ---- training ----
    mixed_precision: bool = True
    custom_sampling: bool = True
    seed: int = 1
    epochs: int = env_int("PGM_EPOCHS", 25)
    batch_size: int = 128
    verbose: bool = True
    gpu_ids: tuple = (0, 1)
    clip_grad: float = 100.0
    clip_grad_norm: float = env_float("PGM_CLIP_GRAD_NORM", 5.0)
    grad_checkpointing: bool = True

    # ---- eval ----
    batch_size_eval: int = 128
    eval_every_n_epoch: int = 1
    normalize_features: bool = True
    eval_gallery_n: int = -1

    # ---- LR ----
    lr: float = env_float("PGM_LR", 3e-5)
    warmup_epochs: float = 0.5

    # ---- dataset roots ----
    data_root: str = "./data/University-1652/"
    release_dir: str = "University-Release"
    train_query_dir: str = "train/drone"
    train_gallery_dir: str = "train/satellite"
    query_dir_test: str = "test/query_drone"
    gallery_dir_test: str = "test/gallery_satellite"
    prob_flip: float = 0.5

    # ---- save ----
    model_path: str = (
        os.environ.get("PGM_MODEL_PATH")
        or "./checkpoint/runs/university1652"
    )
    checkpoint_start: str = os.environ.get("PGM_CHECKPOINT_START")
    logit_scale_max: float = env_float("PGM_LOGIT_SCALE_MAX", 100.0)
    stop_on_eval_collapse: bool = env_bool("PGM_STOP_ON_EVAL_COLLAPSE", False)
    eval_collapse_ratio: float = env_float("PGM_EVAL_COLLAPSE_RATIO", 0.5)
    rollback_on_eval_drop: bool = env_bool("PGM_ROLLBACK_ON_EVAL_DROP", True)
    eval_rollback_drop: float = env_float("PGM_EVAL_ROLLBACK_DROP", 0.02)
    rollback_lr_factor: float = env_float("PGM_ROLLBACK_LR_FACTOR", 0.5)
    rollback_group_factor: float = env_float("PGM_ROLLBACK_GROUP_FACTOR", 0.5)
    max_rollbacks: int = env_int("PGM_MAX_ROLLBACKS", 4)
    max_step_loss: float = env_float("PGM_MAX_STEP_LOSS", 3.0)
    max_step_loss_warmup_epochs: float = env_float("PGM_MAX_STEP_LOSS_WARMUP_EPOCHS", 1.0)

    num_workers: int = 0 if os.name == "nt" else 4
    device: str = "cuda:0" if torch.cuda.is_available() else "cpu"
    cudnn_benchmark: bool = True
    cudnn_deterministic: bool = False


config = Configuration()


def _u1652_path(*parts):
    return os.path.join(config.data_root, config.release_dir, *parts)


def save_state_dict_or_warn(state_dict, path):
    tmp_path = f"{path}.tmp"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(state_dict, tmp_path)
        os.replace(tmp_path, path)
        return True
    except (OSError, RuntimeError) as exc:
        print(f"[save warning] failed to save checkpoint: {path}")
        print(f"[save warning] {type(exc).__name__}: {exc}")
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError as cleanup_exc:
            print(f"[save warning] failed to remove partial tmp: {cleanup_exc}")
        return False


def clamp_logit_scale(model, max_value):
    if max_value is None or max_value <= 0:
        return
    with torch.no_grad():
        _unwrap(model).logit_scale.clamp_(max=math.log(float(max_value)))


def parse_score_from_checkpoint(path):
    if not path:
        return 0.0
    match = re.search(r"(?:weights_e\d+|(?:weights_)?university1652)_([0-9.]+)\.pth$", os.path.basename(path))
    if not match:
        return 0.0
    try:
        return float(match.group(1))
    except ValueError:
        return 0.0


def load_checkpoint_into_model(model, path):
    state = torch.load(path, map_location="cpu")
    _unwrap(model).load_compatible_state_dict(state)


def apply_runtime_lr_scale(optimizer, scale):
    if scale == 1.0:
        return
    for group in optimizer.param_groups:
        group["lr"] *= scale


def main():
    preset_tag = apply_experiment_preset(config)
    save_time = time.strftime("%H%M%S")
    if config.use_group_cv:
        tag = f"{preset_tag}_g{config.group_k}_lg{config.lambda_group:g}{group_ablation_tag(config)}"
    else:
        tag = preset_tag
    model_path = "{}/{}/{}_{}".format(config.model_path, config.model, save_time, tag)
    os.makedirs(model_path, exist_ok=True)
    shutil.copyfile(os.path.abspath(__file__), f"{model_path}/{os.path.basename(__file__)}")
    sys.stdout = Logger(os.path.join(model_path, "log.txt"))

    setup_system(
        seed=config.seed,
        cudnn_benchmark=config.cudnn_benchmark,
        cudnn_deterministic=config.cudnn_deterministic,
    )

    print("Model:", config.model)
    print("Experiment:", config.experiment_mode, "->", preset_tag)
    print("Dataset: University-1652 Drone -> Satellite only")
    print("CUDA visible:", os.environ.get("CUDA_VISIBLE_DEVICES"), "| #GPUs:", torch.cuda.device_count())

    model = StructGeo(
        config.model,
        pretrained=True,
        img_size=config.img_size,
        out_dim=config.out_dim,
        graph_layers=config.graph_layers,
        graph_heads=config.graph_heads,
        match_dim=config.match_dim,
        group_k=config.group_k,
        group_assign_tau=config.group_assign_tau,
        group_pool_grid=config.group_pool_grid,
        group_fusion_type=config.group_fusion_type,
        freeze_backbone=config.freeze_backbone,
    )
    if not config.freeze_backbone and config.freeze_blocks > 0:
        bb = model.model
        for p in bb.patch_embed.parameters():
            p.requires_grad = False
        n = min(config.freeze_blocks, len(bb.blocks))
        for i in range(n):
            for p in bb.blocks[i].parameters():
                p.requires_grad = False
        print(f"[freeze] patch_embed + blocks[0:{n}] frozen ({len(bb.blocks)} total)")

    if config.checkpoint_start is not None:
        print("Start from:", config.checkpoint_start)
        model.load_compatible_state_dict(torch.load(config.checkpoint_start, map_location="cpu"))

    data_config = model.get_config()
    mean, std = data_config["mean"], data_config["std"]
    if config.grad_checkpointing:
        model.set_grad_checkpointing(True)
    model = model.to(config.device)
    if torch.cuda.device_count() > 1 and len(config.gpu_ids) > 1:
        model = torch.nn.DataParallel(model, device_ids=config.gpu_ids)

    use_match, inject_struct, fusion_path, gamma = apply_ablation(model, config)
    use_group = config.use_graph and config.use_group_cv and config.lambda_group > 0
    use_model_groups = use_group and config.group_use_model_pool
    sccl_loss = None
    if use_group:
        sccl_loss = SCCL(
            dim=config.match_dim,
            num_groups=config.group_k,
            group_tau=config.group_tau,
            assign_tau=config.group_assign_tau,
            pool_grid=config.group_pool_grid,
            include_semipos=config.group_include_semipos,
            lambda_balance=config.lambda_balance,
            lambda_entropy=config.lambda_entropy,
            lambda_proto_div=config.lambda_proto_div,
            lambda_mass_consistency=config.lambda_mass_consistency,
            use_nce=config.group_use_nce,
            use_balance=config.group_use_balance,
            use_entropy=config.group_use_entropy,
            use_proto_div=config.group_use_proto_div,
            use_mass=config.group_use_mass,
            use_external_groups=config.group_use_model_pool,
            force_fp32=config.group_force_fp32,
            safe_eps=config.group_safe_eps,
        ).to(config.device)

    print("\n" + "=" * 72)
    print("EXPERIMENT PANEL")
    print(f"  mode              = {config.experiment_mode}")
    print(f"  use_graph         = {config.use_graph}")
    print(f"  use_match         = {config.use_match} -> effective {use_match}")
    print(f"  use_second_order  = {config.use_second_order} -> gamma {gamma}")
    print(f"  inject_struct     = {config.inject_struct} -> effective {inject_struct}")
    print(f"  fusion_path       = {fusion_path}")
    print(f"  glr_fusion        = {config.use_glr_fusion}")
    print(f"  group_model_pool  = {config.group_use_model_pool}")
    print(f"  group_fusion      = {config.use_group_fusion}")
    print(f"  group_fusion_type = {config.group_fusion_type}")
    print(f"  use_graded_weight = {config.use_graded_weight}")
    print(f"  use_group_cv      = {config.use_group_cv} -> effective {use_group}")
    print(f"  logit_scale_max   = {config.logit_scale_max}")
    print(f"  clip_grad_norm    = {config.clip_grad_norm}")
    print(f"  step_loss_guard   = max={config.max_step_loss} warmup_epochs={config.max_step_loss_warmup_epochs}")
    print(f"  rollback_on_drop  = {config.rollback_on_eval_drop} drop={config.eval_rollback_drop}")
    print(
        f"  rollback_factors  = lr*{config.rollback_lr_factor} "
        f"group*{config.rollback_group_factor} max={config.max_rollbacks}"
    )
    print(f"  stop_on_collapse  = {config.stop_on_eval_collapse} ratio={config.eval_collapse_ratio}")
    if use_group:
        print(
            f"  GroupCV           = K={config.group_k} lambda={config.lambda_group} "
            f"tau={config.group_tau} assign_tau={config.group_assign_tau} "
            f"pool={config.group_pool_grid} semipos={config.group_include_semipos}"
        )
        print(f"  GroupCV source    = {'model_groups' if config.group_use_model_pool else 'loss_internal_groups'}")
        print(
            f"  GroupCV switches  = nce={config.group_use_nce} "
            f"balance={config.group_use_balance} entropy={config.group_use_entropy} "
            f"proto_div={config.group_use_proto_div} mass={config.group_use_mass}"
        )
        print(
            f"  GroupCV stability = fp32={config.group_force_fp32} "
            f"eps={config.group_safe_eps:g} skip_bad={config.group_skip_nonfinite} "
            f"decay_start={config.group_decay_start_epoch} "
            f"decay_epochs={config.group_decay_epochs} "
            f"min_ratio={config.group_min_lambda_ratio}"
        )
    print(f"  lambda_match={config.lambda_match}")
    print("=" * 72)

    n_model_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_group_train = sum(p.numel() for p in sccl_loss.parameters()) if sccl_loss is not None else 0
    print(
        f"Trainable params: model={n_model_train/1e6:.1f}M "
        f"groupcv={n_group_train/1e6:.3f}M total={(n_model_train + n_group_train)/1e6:.1f}M"
    )

    img_size = (config.img_size, config.img_size)
    val_transforms, train_sat_t, _train_drone_t = get_transforms(
        img_size, mean=mean, std=std, sat_rot=True
    )
    photometric_drone = build_photometric_drone(config.img_size, mean, std)

    train_set = U1652DroneSatelliteTrain(
        drone_root=_u1652_path(config.train_query_dir),
        satellite_root=_u1652_path(config.train_gallery_dir),
        transforms_gallery=train_sat_t,
        prob_flip=config.prob_flip,
        shuffle_batch_size=config.batch_size,
        img_size=config.img_size,
        photometric_drone=photometric_drone,
    )
    if config.custom_sampling:
        train_set.shuffle()
    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=not config.custom_sampling,
        pin_memory=True,
        drop_last=True,
        collate_fn=make_u1652_collate(config.use_graded_weight),
    )

    query_set = U1652EvalDataset(
        data_root=_u1652_path(config.query_dir_test),
        transforms=val_transforms,
    )
    query_loader = DataLoader(
        query_set,
        batch_size=config.batch_size_eval,
        num_workers=config.num_workers,
        shuffle=False,
        pin_memory=True,
    )
    gallery_set = U1652EvalDataset(
        data_root=_u1652_path(config.gallery_dir_test),
        transforms=val_transforms,
        sample_ids=query_set.get_sample_ids(),
        gallery_n=config.eval_gallery_n,
    )
    gallery_loader = DataLoader(
        gallery_set,
        batch_size=config.batch_size_eval,
        num_workers=config.num_workers,
        shuffle=False,
        pin_memory=True,
    )
    print("Train pairs:", len(train_set), "| Query:", len(query_set), "| Gallery:", len(gallery_set))

    retrieval_loss = WeightedInfoNCE(k=config.weighted_k, device=config.device)
    scaler = GradScaler(init_scale=2.0 ** 10) if config.mixed_precision else None

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if sccl_loss is not None:
        trainable_params += list(sccl_loss.parameters())
    optimizer = torch.optim.AdamW(trainable_params, lr=config.lr)

    steps = len(train_loader) * config.epochs
    warm = int(len(train_loader) * config.warmup_epochs)
    group_warm_steps = max(1, int(len(train_loader) * config.group_warmup_epochs))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warm, num_training_steps=steps
    )

    best = parse_score_from_checkpoint(config.checkpoint_start)
    best_ckpt_path = config.checkpoint_start if best > 0.0 else None
    rollback_count = 0
    runtime_lr_scale = 1.0
    runtime_group_scale = 1.0
    if best_ckpt_path is not None:
        print(f"[resume best] parsed R@1={best:.4f} from {best_ckpt_path}")
    for epoch in range(1, config.epochs + 1):
        print("\n{}[Epoch {}]{}".format(30 * "-", epoch, 30 * "-"))
        cur_lambda_match = config.lambda_match * max(
            0.0, 1.0 - (epoch - 1) / max(config.lambda_match_decay_epochs, 1e-6)
        )
        if use_match:
            print(f"  lambda_match(epoch {epoch}) = {cur_lambda_match:.4f}")
        if use_group:
            print(f"  lambda_group target={config.lambda_group:.4f}, warmup_steps={group_warm_steps}")

        model.train()
        if sccl_loss is not None:
            sccl_loss.train()

        running = Meter()
        mrun = Meter()
        mgap = Meter()
        grun = Meter()
        gnce = Meter()
        ggap = Meter()
        gbal = Meter()
        gent = Meter()
        gdiv = Meter()
        gmass = Meter()
        gocc = Meter()
        gmaxp = Meter()
        bad_steps = 0
        optimizer.zero_grad(set_to_none=True)
        bar = tqdm(train_loader, total=len(train_loader)) if config.verbose else train_loader

        for step, (q, g, overlap) in enumerate(bar):
            global_step = (epoch - 1) * len(train_loader) + step + 1
            epoch_float = (epoch - 1) + step / max(1, len(train_loader))
            cur_lambda_group = (
                config.lambda_group
                * min(1.0, global_step / group_warm_steps)
                * group_lambda_ratio(epoch, config)
                * runtime_group_scale
            )
            q = q.to(config.device, non_blocking=True)
            g = g.to(config.device, non_blocking=True)
            overlap = overlap.to(config.device, non_blocking=True)
            ctx = torch.cuda.amp.autocast() if scaler else torch.enable_grad()
            skip_step = False
            with ctx:
                need_tokens = use_match or use_group
                out = model(q, g, return_match=need_tokens, return_groups=use_model_groups)
                z1, z2 = out[0], out[1]
                cursor = 2
                if need_tokens:
                    v1, v2 = out[cursor], out[cursor + 1]
                    cursor += 2
                if use_model_groups:
                    groups1, groups2 = out[cursor], out[cursor + 1]
                    assign1, assign2 = out[cursor + 2], out[cursor + 3]
                    mass1, mass2 = out[cursor + 4], out[cursor + 5]

                finite_list = [z1, z2]
                if need_tokens:
                    finite_list.extend([v1, v2])
                if use_model_groups:
                    finite_list.extend([groups1, groups2, assign1, assign2, mass1, mass2])
                if not tensors_are_finite(*tuple(finite_list)):
                    bad_steps += 1
                    if config.group_skip_nonfinite:
                        optimizer.zero_grad(set_to_none=True)
                        skip_step = True
                    else:
                        loss = z1.new_tensor(float("nan"))

                if not skip_step:
                    logit_scale = get_logit_scale(model)
                    loss = retrieval_loss(
                        z1, z2, logit_scale, positive_weights=torch.diagonal(overlap),
                    )

                    if use_match:
                        m_loss, m_gap = compute_match_loss(
                            z1.float(), z2.float(), v1.float(), v2.float(), config, gamma
                        )
                        loss = loss + cur_lambda_match * m_loss
                        mrun.update(m_loss.item())
                        mgap.update(m_gap.item())

            if skip_step:
                continue

            if use_group:
                if use_model_groups:
                    g_loss, g_stats = sccl_loss(
                        v1, v2, overlap,
                        groups_q=groups1, groups_g=groups2,
                        assign_q=assign1, assign_g=assign2,
                        mass_q=mass1, mass_g=mass2,
                        proto=get_model_group_prototypes(model),
                    )
                else:
                    g_loss, g_stats = sccl_loss(v1, v2, overlap)
                if not g_stats.get("finite", True):
                    bad_steps += 1
                    if config.group_skip_nonfinite:
                        optimizer.zero_grad(set_to_none=True)
                        continue
                loss = loss + cur_lambda_group * g_loss
                grun.update(g_loss.item())
                gnce.update(g_stats["nce"].item())
                ggap.update(g_stats["gap"].item())
                gbal.update(g_stats["balance"].item())
                gent.update(g_stats["ent"])
                gdiv.update(g_stats["proto_div"].item())
                gmass.update(g_stats["mass_cons"].item())
                gocc.update(g_stats["occ"])
                gmaxp.update(g_stats["maxp"])

            if not torch.isfinite(loss):
                bad_steps += 1
                if config.group_skip_nonfinite:
                    optimizer.zero_grad(set_to_none=True)
                    continue

            if (
                config.max_step_loss > 0
                and epoch_float >= config.max_step_loss_warmup_epochs
                and float(loss.detach().float().item()) > config.max_step_loss
            ):
                bad_steps += 1
                optimizer.zero_grad(set_to_none=True)
                if config.verbose:
                    bar.set_postfix(
                        L=f"skip>{config.max_step_loss:g}",
                        avg=f"{running.avg:.3f}",
                        bad=bad_steps,
                        lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                    )
                continue

            if scaler:
                scaler.scale(loss).backward()
                if config.clip_grad_norm:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, config.clip_grad_norm)
                elif config.clip_grad:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_value_(trainable_params, config.clip_grad)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if config.clip_grad_norm:
                    torch.nn.utils.clip_grad_norm_(trainable_params, config.clip_grad_norm)
                elif config.clip_grad:
                    torch.nn.utils.clip_grad_value_(trainable_params, config.clip_grad)
                optimizer.step()
            clamp_logit_scale(model, config.logit_scale_max)
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            apply_runtime_lr_scale(optimizer, runtime_lr_scale)
            running.update(loss.item())

            if config.verbose:
                bar.set_postfix(
                    L=f"{loss.item():.4f}",
                    avg=f"{running.avg:.3f}",
                    g=f"{grun.avg:.3f}",
                    gn=f"{gnce.avg:.3f}",
                    gg=f"{ggap.avg:.3f}",
                    occ=f"{gocc.avg:.1f}",
                    mx=f"{gmaxp.avg:.2f}",
                    lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                )

        print(
            f"Epoch {epoch}  loss={running.avg:.4f}  "
            f"match_loss={mrun.avg:.4f}  pos-neg_gap={mgap.avg:.4f}  "
            f"group_loss={grun.avg:.4f}  group_nce={gnce.avg:.4f}  "
            f"group_gap={ggap.avg:.4f}  bal={gbal.avg:.4f}  ent={gent.avg:.4f}  "
            f"div={gdiv.avg:.4f}  mass={gmass.avg:.4f}  occ={gocc.avg:.2f}  "
            f"maxp={gmaxp.avg:.4f}  lambda_group_eff={cur_lambda_group:.4f}  "
            f"bad_steps={bad_steps}  logit_scale={get_logit_scale(model).item():.2f}  "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )

        if epoch % config.eval_every_n_epoch == 0 or epoch == config.epochs:
            print("[Evaluate U1652 D2S]")
            r1 = evaluate(
                config=config,
                model=model,
                query_loader=query_loader,
                gallery_loader=gallery_loader,
            )
            r1_value = float(r1.item() if torch.is_tensor(r1) else r1)
            if (
                config.stop_on_eval_collapse
                and best > 0.0
                and r1_value < best * config.eval_collapse_ratio
            ):
                print(
                    f"[collapse guard] R@1 dropped from best {best:.4f} to {r1_value:.4f}; "
                    "stopping to keep the best checkpoint."
                )
                break
            if (
                config.rollback_on_eval_drop
                and best_ckpt_path is not None
                and r1_value < best - config.eval_rollback_drop
            ):
                rollback_count += 1
                print(
                    f"[rollback] R@1 dropped from best {best:.4f} to {r1_value:.4f}; "
                    f"loading {best_ckpt_path}"
                )
                load_checkpoint_into_model(model, best_ckpt_path)
                optimizer.state.clear()
                runtime_lr_scale *= config.rollback_lr_factor
                runtime_group_scale *= config.rollback_group_factor
                apply_runtime_lr_scale(optimizer, runtime_lr_scale)
                print(
                    f"[rollback] optimizer state cleared, lr_scale={runtime_lr_scale:.4f}, "
                    f"group_scale={runtime_group_scale:.4f}, count={rollback_count}"
                )
                if rollback_count >= config.max_rollbacks:
                    print("[rollback] max rollbacks reached; stopping with best checkpoint kept.")
                    break
                if config.custom_sampling:
                    train_set.shuffle()
                continue
            if r1_value > best:
                best = r1_value
                ckpt = _unwrap(model).state_dict()
                ckpt_path = f"{model_path}/weights_university1652_{r1_value:.4f}.pth"
                if save_state_dict_or_warn(ckpt, ckpt_path):
                    best_ckpt_path = ckpt_path
                    print(f"[new best] R@1={r1_value:.4f} saved -> {ckpt_path}")
                else:
                    print(f"[new best] R@1={r1_value:.4f} but checkpoint was NOT saved")
            else:
                print(f"R@1={r1_value:.4f}  (best so far = {best:.4f})")

        if config.custom_sampling:
            train_set.shuffle()

    print(f"\n[{tag}] Best R@1 = {best:.4f}")


if __name__ == "__main__":
    main()
