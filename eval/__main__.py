"""Evaluate a StructGeo checkpoint on a paper benchmark."""

import argparse
from importlib import import_module
from pathlib import Path

import torch
from torch.utils.data import DataLoader


BENCHMARKS = {
    "gta-cross": ("train.train_gta_cross_area", "weights_gta_cross_area.pth"),
    "gta-same": ("train.train_gta_same_area", "weights_gta_same_area.pth"),
    "xian-cross": ("train.train_xian_visloc_cross_area", "weights_xian_visloc_cross_area.pth"),
    "xian-same": ("train.train_xian_visloc_same_area", "weights_xian_visloc_same_area.pth"),
    "u1652": ("train.train_university1652", "weights_university1652.pth"),
}


def make_loader(config, dataset):
    return DataLoader(
        dataset,
        batch_size=config.batch_size_eval,
        num_workers=config.num_workers,
        shuffle=False,
        pin_memory=config.device.startswith("cuda"),
    )


def evaluate_gta(train, config, model, transforms, root):
    dataset_args = dict(sate_img_dir=config.sate_img_dir, mode=config.test_mode,
                        query_mode=config.query_mode, transforms=transforms)
    query = train.GTAUAVDatasetEval(root, config.test_pairs_meta, view="drone", **dataset_args)
    gallery = train.GTAUAVDatasetEval(
        root, config.test_pairs_meta, view="sate",
        pairs_sate2drone_dict=query.pairs_sate2drone_dict, **dataset_args,
    )
    train.evaluate(
        config=config, model=model,
        query_loader=make_loader(config, query), gallery_loader=make_loader(config, gallery),
        query_list=query.images_name, gallery_list=gallery.images_name,
        pairs_dict=query.pairs_drone2sate_dict,
        query_center_loc_xy_list=query.images_center_loc_xy,
        gallery_center_loc_xy_list=gallery.images_center_loc_xy,
    )


def evaluate_xian(train, config, model, transforms, root, cross_area):
    if cross_area:
        root = root or config.weinan_root
        flights, tiles, pairs = train.CROSS_FLIGHTS, train.CROSS_SAT_SUBDIR, train.CROSS_PAIRS_FILE
    else:
        root = root or config.xian_root
        flights, tiles, pairs = train.VAL_FLIGHTS, train.VAL_SAT_SUBDIR, train.VAL_PAIRS_FILE

    query = train.XianVislocDatasetEvalQuery(root, flights, transforms=transforms)
    gallery = train.XianVislocDatasetEvalGallery(root, flights, sat_subdir=tiles, transforms=transforms)
    train.evaluate_xian_visloc(
        config=config, model=model,
        query_loader=make_loader(config, query), gallery_loader=make_loader(config, gallery),
        query_names=query.images_name, query_flights=query.images_flight, query_gps=query.images_gps,
        gallery_names=gallery.images_name, gallery_flights=gallery.images_flight,
        gallery_gps=gallery.images_gps,
        gt_dict=train.load_xian_gt(root, flights, tiles, pairs),
    )


def evaluate_university(train, config, model, transforms, root):
    root = Path(root)
    release = root / config.release_dir
    if release.is_dir():
        root = release
    directions = (
        ("UAV to satellite", config.query_dir_test, config.gallery_dir_test),
        ("Satellite to UAV", "test/query_satellite", "test/gallery_drone"),
    )
    for direction, query_dir, gallery_dir in directions:
        print(f"\n[University-1652 | {direction}]")
        query = train.U1652EvalDataset(root / query_dir, transforms=transforms)
        gallery = train.U1652EvalDataset(
            root / gallery_dir, transforms=transforms,
            sample_ids=query.get_sample_ids(), gallery_n=config.eval_gallery_n,
        )
        train.evaluate(
            config=config, model=model,
            query_loader=make_loader(config, query), gallery_loader=make_loader(config, gallery),
        )


def main(benchmark=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if benchmark is None:
        parser.add_argument("benchmark", choices=BENCHMARKS)
    else:
        parser.set_defaults(benchmark=benchmark)
    parser.add_argument("--ckpt", type=Path, help="Override the benchmark checkpoint in checkpoint/.")
    parser.add_argument("--data-root", help="Dataset root or the Xian/Weinan directory for XIAN-VisLoc.")
    parser.add_argument("--device", help="PyTorch device, such as cpu or cuda:0.")
    args = parser.parse_args()

    train_module, filename = BENCHMARKS[args.benchmark]
    checkpoint_path = args.ckpt or Path("checkpoint") / filename
    if not checkpoint_path.is_file():
        parser.error(f"Checkpoint file is missing: {checkpoint_path}. Use --ckpt to supply its path.")

    train = import_module(train_module)
    config = train.Configuration()
    if args.device:
        config.device = args.device
    train.apply_experiment_preset(config)
    model = train.StructGeo(
        config.model, pretrained=False, img_size=config.img_size, out_dim=config.out_dim,
        graph_layers=config.graph_layers, graph_heads=config.graph_heads, match_dim=config.match_dim,
        group_k=config.group_k, group_assign_tau=config.group_assign_tau,
        group_pool_grid=config.group_pool_grid, group_fusion_type=config.group_fusion_type,
        freeze_backbone=config.freeze_backbone,
    )
    train.apply_ablation(model, config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
    model = model.to(config.device).eval()

    data_config = model.get_config()
    transforms, _, _ = train.get_transforms(
        (config.img_size, config.img_size), mean=data_config["mean"], std=data_config["std"],
    )
    if args.benchmark.startswith("gta-"):
        evaluate_gta(train, config, model, transforms, args.data_root or config.data_root)
    elif args.benchmark.startswith("xian-"):
        evaluate_xian(train, config, model, transforms, args.data_root, args.benchmark == "xian-cross")
    else:
        evaluate_university(train, config, model, transforms, args.data_root or config.data_root)


if __name__ == "__main__":
    main()
