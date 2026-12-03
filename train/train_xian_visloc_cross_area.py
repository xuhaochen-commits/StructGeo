"""Train StructGeo on XIAN-VisLoc with AMS+CMS and select checkpoints for both AMS test splits."""

import os

os.environ.setdefault("NCCL_P2P_DISABLE", "1")
os.environ.setdefault("NCCL_IB_DISABLE", "1")

import shutil
import sys
import time
from dataclasses import dataclass

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

from structgeo.dataset.xian_visloc import (
    XianVislocDatasetEvalGallery,
    XianVislocDatasetEvalQuery,
    XianVislocDatasetTrain,
    get_transforms,
    load_xian_gt,
)
from eval.metrics.xian_visloc import evaluate_xian_visloc
from structgeo.loss import WeightedInfoNCE
from structgeo.structgeo import StructGeo, graph_match_score
from structgeo.sccl import SCCL
from structgeo.utils import Logger, setup_system


PROTOCOL = "AMSCMS_groupcv_glr"

HIGH_QUALITY_AMS_RATIO = 0.3
TRAIN_SAT_SOURCES = [
    ("satellite", "pairs.csv", HIGH_QUALITY_AMS_RATIO),
    ("satellite1_1", "pairs1_1.csv", None),
]
TRAIN_FLIGHTS = tuple(f"{i:02d}" for i in range(1, 16))

VAL_SAT_SUBDIR = "satellite_test"
VAL_PAIRS_FILE = "pairs.csv"
VAL_FLIGHTS = tuple(f"{i:02d}" for i in range(16, 20))

CROSS_SAT_SUBDIR = "satellite_test"
CROSS_PAIRS_FILE = "pairs.csv"
CROSS_FLIGHTS = ("01", "02")


def env_bool(name, default):
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    value = value.strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Invalid boolean env {name}={value!r}")


def env_int(name, default):
    value = os.environ.get(name)
    return int(value) if value is not None else int(default)


def env_float(name, default):
    value = os.environ.get(name)
    return float(value) if value is not None else float(default)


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
    vit_pool_mode: str = "cls"

    # ---- baseline switches, kept aligned with GTA GroupCV script ----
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

    # ---- GroupCV loss, aligned to GTA groupcv_v6_glr defaults ----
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
    pos_weight_min: float = 0.3
    label_smoothing: float = 0.1

    # ---- training ----
    mixed_precision: bool = True
    custom_sampling: bool = True
    seed: int = 1
    epochs: int = 25
    batch_size: int = 128
    verbose: bool = True
    gpu_ids: tuple = (0,)
    clip_grad: float = 100.0
    grad_checkpointing: bool = True

    # ---- eval ----
    batch_size_eval: int = 128
    eval_every_n_epoch: int = 1
    normalize_features: bool = True

    # ---- LR ----
    lr: float = env_float("PGM_LR", 5e-5)
    warmup_epochs: float = env_float("PGM_WARMUP_EPOCHS", 0.5)

    # ---- dataset roots ----
    xian_root: str = "./data/XIAN_Visloc/XIAN_Visloc/Xian"
    weinan_root: str = "./data/XIAN_Visloc/XIAN_Visloc/Weinan"
    prob_flip: float = 0.5

    # ---- save / load ----
    model_path: str = (
        "./checkpoint/runs/xian_visloc"
    )
    checkpoint_start: str = os.environ.get("PGM_CHECKPOINT_START")

    num_workers: int = 0 if os.name == "nt" else 4
    device: str = "cuda:0" if torch.cuda.is_available() else "cpu"
    cudnn_benchmark: bool = True
    cudnn_deterministic: bool = False


config = Configuration()


def apply_experiment_preset(cfg):
    """Keep XIAN switches aligned with GTA's reversible experiment modes."""
    if cfg.experiment_mode == "baseline_232924":
        cfg.use_graph = True
        cfg.use_match = False
        cfg.use_second_order = True
        cfg.inject_struct = False
        cfg.use_graded_weight = True
        cfg.use_fusion = True
        cfg.use_simple_fusion = False
        cfg.use_simple_fusion_raw = False
        cfg.use_glr_fusion = False
        cfg.use_group_cv = False
        cfg.group_use_model_pool = False
        cfg.use_group_fusion = False
        return "baseline_232924"

    if cfg.experiment_mode in {
        "groupcv_v1",
        "groupcv_v2",
        "groupcv_v3",
        "groupcv_v4",
        "groupcv_v5",
        "groupcv_v6_glr",
    }:
        cfg.use_graph = True
        cfg.use_match = False
        cfg.use_second_order = True
        cfg.inject_struct = False
        cfg.use_graded_weight = True
        cfg.use_fusion = True
        cfg.use_simple_fusion = False
        cfg.use_simple_fusion_raw = False
        if "PGM_USE_GLR_FUSION" not in os.environ:
            cfg.use_glr_fusion = cfg.experiment_mode == "groupcv_v6_glr"
        cfg.use_group_cv = True
        if cfg.experiment_mode == "groupcv_v1":
            cfg.group_use_model_pool = False
            cfg.use_group_fusion = False
            cfg.group_force_fp32 = False
            cfg.group_skip_nonfinite = False
            cfg.group_decay_start_epoch = 10 ** 9
            cfg.group_decay_epochs = 1
            cfg.group_min_lambda_ratio = 1.0
            return "groupcv_v1"
        if cfg.experiment_mode == "groupcv_v2":
            cfg.group_use_model_pool = False
            cfg.use_group_fusion = False
            return "groupcv_v2"
        if "PGM_GROUP_USE_MODEL_POOL" not in os.environ:
            cfg.group_use_model_pool = cfg.experiment_mode in {
                "groupcv_v3",
                "groupcv_v5",
                "groupcv_v6_glr",
            }
        if "PGM_USE_GROUP_FUSION" not in os.environ:
            cfg.use_group_fusion = cfg.experiment_mode == "groupcv_v3"
        if cfg.experiment_mode in {"groupcv_v4", "groupcv_v5", "groupcv_v6_glr"}:
            cfg.group_use_nce = True
            cfg.group_use_balance = True
            cfg.group_use_entropy = True
            cfg.group_use_proto_div = True
            cfg.group_use_mass = False
            cfg.group_force_fp32 = True
            cfg.group_skip_nonfinite = True
            if "PGM_GROUP_DECAY_START_EPOCH" not in os.environ:
                cfg.group_decay_start_epoch = 16
            if "PGM_GROUP_DECAY_EPOCHS" not in os.environ:
                cfg.group_decay_epochs = 6
            if "PGM_GROUP_MIN_LAMBDA_RATIO" not in os.environ:
                cfg.group_min_lambda_ratio = 0.25
            return cfg.experiment_mode
        return "groupcv_v3"

    raise ValueError(f"Unknown experiment_mode={cfg.experiment_mode!r}")


class XianWeightedDataset(XianVislocDatasetTrain):
    def __init__(
        self,
        *args,
        img_size=384,
        photometric_drone=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.img_size = img_size
        self.photometric_drone = photometric_drone

    def __getitem__(self, idx):
        drone, dpath, spath, _fid_, sat_key = self.samples[idx]
        q = cv2.cvtColor(cv2.imread(dpath), cv2.COLOR_BGR2RGB)
        g = cv2.cvtColor(cv2.imread(spath), cv2.COLOR_BGR2RGB)
        if np.random.random() < self.prob_flip:
            q = cv2.flip(q, 1)
            g = cv2.flip(g, 1)

        q = cv2.resize(q, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR_EXACT)
        q_t = self.photometric_drone(image=q)["image"]
        g_t = self.transforms_gallery(image=g)["image"]
        w0 = self.pos_weight.get((drone, sat_key), 1.0)
        return q_t, g_t, float(w0)


def make_overlap_batch(batch):
    qs, gs, w0s = zip(*batch)
    q = torch.stack(qs, 0)
    g = torch.stack(gs, 0)
    batch_size = len(batch)
    overlap = torch.zeros(batch_size, batch_size, dtype=torch.float32)
    for idx in range(batch_size):
        overlap[idx, idx] = float(w0s[idx])
    return q, g, overlap


def build_photometric_drone(img_size, mean, std):
    return A.Compose([
        A.ImageCompression(quality_lower=90, quality_upper=100, p=0.5),
        A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.15, p=0.5),
        A.OneOf([A.AdvancedBlur(p=1.0), A.Sharpen(p=1.0)], p=0.3),
        A.OneOf([
            A.GridDropout(ratio=0.4, p=1.0),
            A.CoarseDropout(
                max_holes=25,
                max_height=int(0.2 * img_size),
                max_width=int(0.2 * img_size),
                min_holes=10,
                min_height=int(0.1 * img_size),
                min_width=int(0.1 * img_size),
                p=1.0,
            ),
        ], p=0.3),
        A.RandomRotate90(p=1.0),
        A.Normalize(mean, std),
        ToTensorV2(),
    ])


def _unwrap(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def apply_ablation(model, cfg):
    m = _unwrap(model)

    m.use_simple_fusion = bool(cfg.use_simple_fusion or cfg.use_simple_fusion_raw)
    if hasattr(m, "use_glr_fusion"):
        m.use_glr_fusion = bool(cfg.use_graph and cfg.use_glr_fusion)
    m.fuse_use_raw_patches = bool(cfg.use_simple_fusion_raw)

    inject_struct = cfg.use_graph and cfg.inject_struct
    use_match = cfg.use_graph and cfg.use_match and cfg.lambda_match > 0
    gamma = cfg.match_gamma if cfg.use_second_order else 0.0
    use_model_group_pool = (
        cfg.use_graph and cfg.use_group_cv and cfg.group_use_model_pool and cfg.lambda_group > 0
    )
    use_group_fusion = cfg.use_graph and cfg.use_group_fusion
    use_glr_fusion = cfg.use_graph and cfg.use_glr_fusion
    fusion_path = cfg.use_graph and (
        cfg.use_fusion or cfg.use_simple_fusion or cfg.use_simple_fusion_raw or use_glr_fusion
    )

    for fusion_module in (
        getattr(m, "fusion", None),
        getattr(m, "simple_fusion", None),
        getattr(m, "glr_fusion", None),
    ):
        if fusion_module is not None and fusion_module is not m.active_fusion:
            for p in fusion_module.parameters():
                p.requires_grad_(False)

    if not inject_struct:
        if hasattr(m, "enable_struct_descriptor"):
            m.enable_struct_descriptor = False
        with torch.no_grad():
            m.struct_gate.zero_()
        m.struct_gate.requires_grad_(False)
        for p in m.struct_pool.parameters():
            p.requires_grad_(False)
        for p in m.struct_head.parameters():
            p.requires_grad_(False)
    elif hasattr(m, "enable_struct_descriptor"):
        m.enable_struct_descriptor = True

    if not fusion_path:
        if hasattr(m.active_fusion, "gate"):
            with torch.no_grad():
                m.active_fusion.gate.zero_()
            m.active_fusion.gate.requires_grad_(False)
        for name, p in m.active_fusion.named_parameters():
            if not (name.startswith("proj_cls") or name.startswith("proj_global")):
                p.requires_grad_(False)

    if not cfg.use_graph:
        for p in m.graph.parameters():
            p.requires_grad_(False)

    if hasattr(m, "enable_group_fusion"):
        m.enable_group_fusion = bool(use_group_fusion)
    if hasattr(m, "aligned_group_pool") and not (
        use_model_group_pool or use_group_fusion or use_glr_fusion
    ):
        for p in m.aligned_group_pool.parameters():
            p.requires_grad_(False)
    if hasattr(m, "group_gate") and not use_group_fusion:
        with torch.no_grad():
            m.group_gate.zero_()
        m.group_gate.requires_grad_(False)
        for p in m.group_head.parameters():
            p.requires_grad_(False)

    return use_match, inject_struct, fusion_path, gamma


def get_logit_scale(model):
    return _unwrap(model).logit_scale.exp()


def compute_match_loss(z1, z2, v1, v2, cfg, gamma):
    with torch.no_grad():
        sim = z1 @ z2.T
        batch_size = sim.shape[0]
        eye = torch.eye(batch_size, device=sim.device, dtype=torch.bool)
        sim_masked = sim.masked_fill(eye, -1e4)
        neg_idx = sim_masked.argmax(dim=1)
    v2_neg = v2[neg_idx]
    match_pos = graph_match_score(v1, v2, tau=cfg.match_tau, n_iters=cfg.match_iters, gamma=gamma)
    match_neg = graph_match_score(
        v1, v2_neg, tau=cfg.match_tau, n_iters=cfg.match_iters, gamma=gamma
    )
    diff = match_pos - match_neg
    loss = F.softplus(-diff)
    return loss.mean(), diff.mean().detach()


def group_lambda_ratio(epoch, cfg):
    if epoch < cfg.group_decay_start_epoch:
        return 1.0
    span = max(1, int(cfg.group_decay_epochs))
    t = min(1.0, (epoch - cfg.group_decay_start_epoch + 1) / span)
    return 1.0 - (1.0 - float(cfg.group_min_lambda_ratio)) * t


def tensors_are_finite(*tensors):
    return all(torch.isfinite(t).all().item() for t in tensors)


def get_model_group_prototypes(model):
    m = _unwrap(model)
    return m.aligned_group_pool.prototypes if hasattr(m, "aligned_group_pool") else None


def group_ablation_tag(cfg):
    flags = (
        f"n{int(cfg.group_use_nce)}"
        f"b{int(cfg.group_use_balance)}"
        f"e{int(cfg.group_use_entropy)}"
        f"d{int(cfg.group_use_proto_div)}"
        f"m{int(cfg.group_use_mass)}"
    )
    tag = "" if flags == "n1b1e1d1m1" else f"_{flags}"
    if cfg.group_use_model_pool or cfg.use_group_fusion:
        tag += f"_mp{int(cfg.group_use_model_pool)}gf{int(cfg.use_group_fusion)}"
    if cfg.use_group_fusion:
        tag += f"_gft{cfg.group_fusion_type}"
    if getattr(cfg, "use_glr_fusion", False):
        tag += "_glr1"
    return tag


class Meter:
    def __init__(self):
        self.sum = 0.0
        self.n = 0

    def update(self, value):
        self.sum += float(value)
        self.n += 1

    @property
    def avg(self):
        return self.sum / max(self.n, 1)


def _eval(model, q_set, q_loader, g_set, g_loader, gt, prefix, per_flight):
    return evaluate_xian_visloc(
        config=config,
        model=model,
        query_loader=q_loader,
        gallery_loader=g_loader,
        query_names=q_set.images_name,
        query_flights=q_set.images_flight,
        query_gps=q_set.images_gps,
        gallery_names=g_set.images_name,
        gallery_flights=g_set.images_flight,
        gallery_gps=g_set.images_gps,
        gt_dict=gt,
        ranks=(1, 5),
        per_flight=per_flight,
        log_prefix=prefix,
    )


def main():
    preset_tag = apply_experiment_preset(config)
    save_time = time.strftime("%H%M%S")
    if config.use_group_cv:
        tag = f"{preset_tag}_g{config.group_k}_lg{config.lambda_group:g}{group_ablation_tag(config)}"
    else:
        tag = preset_tag
    out_dir = "{}/{}/{}/{}_{}".format(config.model_path, config.model, PROTOCOL, save_time, tag)
    os.makedirs(out_dir, exist_ok=True)
    shutil.copyfile(os.path.abspath(__file__), f"{out_dir}/{os.path.basename(__file__)}")
    sys.stdout = Logger(os.path.join(out_dir, "log.txt"))

    setup_system(
        seed=config.seed,
        cudnn_benchmark=config.cudnn_benchmark,
        cudnn_deterministic=config.cudnn_deterministic,
    )

    print(f"Protocol: {PROTOCOL}")
    print(f"Model:    {config.model}")
    print("Experiment:", config.experiment_mode, "->", preset_tag)
    print(f"Train flights ({len(TRAIN_FLIGHTS)}): {TRAIN_FLIGHTS}")
    print(f"Val same-area ({len(VAL_FLIGHTS)}): {VAL_FLIGHTS}")
    print(f"Test cross ({len(CROSS_FLIGHTS)}): {CROSS_FLIGHTS} (Weinan)")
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

    data_config = model.get_config()
    mean, std = data_config["mean"], data_config["std"]
    if config.grad_checkpointing:
        model.set_grad_checkpointing(True)
    if config.checkpoint_start is not None:
        print("Start from:", config.checkpoint_start)
        model.load_compatible_state_dict(torch.load(config.checkpoint_start, map_location="cpu"))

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
    print(f"  graph_layers      = {config.graph_layers}")
    print(f"  use_match         = {config.use_match} -> effective {use_match}")
    print(f"  use_second_order  = {config.use_second_order} -> gamma {gamma}")
    print(f"  inject_struct     = {config.inject_struct} -> effective {inject_struct}")
    print(f"  fusion_path       = {fusion_path}")
    print(f"  glr_fusion        = {config.use_glr_fusion}")
    if config.use_glr_fusion and hasattr(_unwrap(model).glr_fusion, "branch_weights"):
        with torch.no_grad():
            weights = _unwrap(model).glr_fusion.branch_weights().detach().cpu().tolist()
        print(f"  GLR init weights  = global:{weights[0]:.3f} local:{weights[1]:.3f} region:{weights[2]:.3f}")
    print(f"  group_model_pool  = {config.group_use_model_pool}")
    print(f"  group_fusion      = {config.use_group_fusion}")
    print(f"  group_fusion_type = {config.group_fusion_type}")
    print(f"  use_graded_weight = {config.use_graded_weight}")
    print(f"  use_group_cv      = {config.use_group_cv} -> effective {use_group}")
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
    val_t, train_sat_t, _train_drone_t = get_transforms(img_size, mean=mean, std=std)
    photometric_drone = build_photometric_drone(config.img_size, mean, std)

    train_set = XianWeightedDataset(
        data_root=config.xian_root,
        flights=TRAIN_FLIGHTS,
        sat_sources=TRAIN_SAT_SOURCES,
        transforms_query=None,
        transforms_gallery=train_sat_t,
        prob_flip=config.prob_flip,
        shuffle_batch_size=config.batch_size,
        pos_weight_min=config.pos_weight_min,
        img_size=config.img_size,
        photometric_drone=photometric_drone,
    )
    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=not config.custom_sampling,
        pin_memory=True,
        drop_last=True,
        collate_fn=make_overlap_batch,
    )

    val_q = XianVislocDatasetEvalQuery(config.xian_root, VAL_FLIGHTS, transforms=val_t)
    val_q_loader = DataLoader(
        val_q,
        batch_size=config.batch_size_eval,
        num_workers=config.num_workers,
        shuffle=False,
        pin_memory=True,
    )
    val_g = XianVislocDatasetEvalGallery(
        config.xian_root, VAL_FLIGHTS, sat_subdir=VAL_SAT_SUBDIR, transforms=val_t
    )
    val_g_loader = DataLoader(
        val_g,
        batch_size=config.batch_size_eval,
        num_workers=config.num_workers,
        shuffle=False,
        pin_memory=True,
    )
    cross_q = XianVislocDatasetEvalQuery(config.weinan_root, CROSS_FLIGHTS, transforms=val_t)
    cross_q_loader = DataLoader(
        cross_q,
        batch_size=config.batch_size_eval,
        num_workers=config.num_workers,
        shuffle=False,
        pin_memory=True,
    )
    cross_g = XianVislocDatasetEvalGallery(
        config.weinan_root, CROSS_FLIGHTS, sat_subdir=CROSS_SAT_SUBDIR, transforms=val_t
    )
    cross_g_loader = DataLoader(
        cross_g,
        batch_size=config.batch_size_eval,
        num_workers=config.num_workers,
        shuffle=False,
        pin_memory=True,
    )

    print(f"\nTrain pairs : {len(train_set.pairs)}")
    print(f"Val queries : {len(val_q)}   gallery: {len(val_g)}")
    print(f"Cross queries: {len(cross_q)}  gallery: {len(cross_g)}")

    val_gt = load_xian_gt(config.xian_root, VAL_FLIGHTS, VAL_SAT_SUBDIR, VAL_PAIRS_FILE)
    cross_gt = load_xian_gt(config.weinan_root, CROSS_FLIGHTS, CROSS_SAT_SUBDIR, CROSS_PAIRS_FILE)

    retrieval_loss = WeightedInfoNCE(
        label_smoothing=config.label_smoothing, k=config.weighted_k, device=config.device,
    )

    scaler = GradScaler(init_scale=2.0 ** 10) if config.mixed_precision else None
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if sccl_loss is not None:
        trainable_params += list(sccl_loss.parameters())
    optimizer = torch.optim.AdamW(trainable_params, lr=config.lr)

    if config.custom_sampling:
        train_set.shuffle()
    steps = len(train_loader) * config.epochs
    warm = int(len(train_loader) * config.warmup_epochs)
    group_warm_steps = max(1, int(len(train_loader) * config.group_warmup_epochs))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warm, num_training_steps=steps
    )
    print(
        f"train_steps={steps}  warmup_steps={warm}  group_warmup_steps={group_warm_steps}  "
        f"lr={config.lr:g}  warmup_epochs={config.warmup_epochs:g}"
    )

    best_same_score = -1.0
    best_same_epoch = -1
    best_same_ckpt_path = None
    best_cross_score = -1.0
    best_cross_epoch = -1
    best_cross_ckpt_path = None

    for epoch in range(1, config.epochs + 1):
        print(f"\n{'-' * 30}[Epoch {epoch}]{'-' * 30}")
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
        nb = 0
        optimizer.zero_grad(set_to_none=True)
        bar = tqdm(train_loader, total=len(train_loader)) if config.verbose else train_loader

        for step, (q, g, overlap) in enumerate(bar):
            global_step = (epoch - 1) * len(train_loader) + step + 1
            cur_lambda_group = (
                config.lambda_group
                * min(1.0, global_step / group_warm_steps)
                * group_lambda_ratio(epoch, config)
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
                        v1,
                        v2,
                        overlap,
                        groups_q=groups1,
                        groups_g=groups2,
                        assign_q=assign1,
                        assign_g=assign2,
                        mass_q=mass1,
                        mass_g=mass2,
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

            if scaler:
                scaler.scale(loss).backward()
                if config.clip_grad:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_value_(trainable_params, config.clip_grad)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if config.clip_grad:
                    torch.nn.utils.clip_grad_value_(trainable_params, config.clip_grad)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            running.update(loss.item())
            nb += 1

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

        lambda_group_eff = cur_lambda_group if use_group and len(train_loader) > 0 else 0.0
        print(
            f"Epoch {epoch}  loss={running.avg:.4f}  "
            f"match_loss={mrun.avg:.4f}  pos-neg_gap={mgap.avg:.4f}  "
            f"group_loss={grun.avg:.4f}  group_nce={gnce.avg:.4f}  "
            f"group_gap={ggap.avg:.4f}  bal={gbal.avg:.4f}  ent={gent.avg:.4f}  "
            f"div={gdiv.avg:.4f}  mass={gmass.avg:.4f}  occ={gocc.avg:.2f}  "
            f"maxp={gmaxp.avg:.4f}  lambda_group_eff={lambda_group_eff:.4f}  "
            f"bad_steps={bad_steps}  lr={optimizer.param_groups[0]['lr']:.2e}"
        )

        # XIAN comparison needs both splits after every epoch.
        state_for_save = None

        print("\n[Val same-area]")
        same_r1 = _eval(
            model,
            val_q,
            val_q_loader,
            val_g,
            val_g_loader,
            val_gt,
            "[VAL same] ",
            per_flight=False,
        )
        if same_r1 > best_same_score:
            best_same_score = same_r1
            best_same_epoch = epoch
            state_for_save = _unwrap(model).state_dict()
            best_same_ckpt_path = f"{out_dir}/weights_xian_visloc_same_area.pth"
            torch.save(state_for_save, best_same_ckpt_path)
            print(
                f"[Val same] new best R@1={same_r1:.4f} "
                f"at epoch {epoch} -> {best_same_ckpt_path}"
            )
        else:
            print(f"[Val same] R@1={same_r1:.4f}  (best so far={best_same_score:.4f})")

        print("\n[Val cross-area]")
        cross_r1 = _eval(
            model,
            cross_q,
            cross_q_loader,
            cross_g,
            cross_g_loader,
            cross_gt,
            "[VAL cross] ",
            per_flight=False,
        )
        if cross_r1 > best_cross_score:
            best_cross_score = cross_r1
            best_cross_epoch = epoch
            if state_for_save is None:
                state_for_save = _unwrap(model).state_dict()
            best_cross_ckpt_path = f"{out_dir}/weights_xian_visloc_cross_area.pth"
            torch.save(state_for_save, best_cross_ckpt_path)
            print(
                f"[Val cross] new best R@1={cross_r1:.4f} "
                f"at epoch {epoch} -> {best_cross_ckpt_path}"
            )
        else:
            print(f"[Val cross] R@1={cross_r1:.4f}  (best so far={best_cross_score:.4f})")

        if config.custom_sampling:
            train_set.shuffle()

    state = _unwrap(model).state_dict()
    torch.save(state, f"{out_dir}/weights_end.pth")

    print("\n" + "=" * 80)
    print(
        "Final test on separate best ckpts "
        f"(same epoch {best_same_epoch}, R@1={best_same_score:.4f}; "
        f"cross epoch {best_cross_epoch}, R@1={best_cross_score:.4f})"
    )
    print("=" * 80)
    target = _unwrap(model)

    print("\n[TEST same-area]")
    if best_same_ckpt_path is not None and os.path.exists(best_same_ckpt_path):
        target.load_state_dict(torch.load(best_same_ckpt_path, map_location="cpu"))
        print(f"Loaded same-best {best_same_ckpt_path}")
    else:
        print("WARN: no same-best ckpt found; running same-area test on final-epoch weights")
    _eval(model, val_q, val_q_loader, val_g, val_g_loader, val_gt, "[TEST same] ", per_flight=True)

    print("\n[TEST cross-area]")
    if best_cross_ckpt_path is not None and os.path.exists(best_cross_ckpt_path):
        target.load_state_dict(torch.load(best_cross_ckpt_path, map_location="cpu"))
        print(f"Loaded cross-best {best_cross_ckpt_path}")
    else:
        print("WARN: no cross-best ckpt found; running cross-area test on current weights")
    _eval(
        model,
        cross_q,
        cross_q_loader,
        cross_g,
        cross_g_loader,
        cross_gt,
        "[TEST cross] ",
        per_flight=True,
    )


if __name__ == "__main__":
    main()
