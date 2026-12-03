# StructGeo

StructGeo implements cross-view retrieval for UAV-to-satellite geo-localization. The Python package is `structgeo`.

## Paper modules

| Module | Implementation | Role |
| --- | --- | --- |
| S²Graph | [s2graph.py](structgeo/s2graph.py) | Refines patch representations through semantic and spatial relations. |
| LSCA | [lsca.py](structgeo/lsca.py) | Aggregates local representations into structural components using shared prototypes. |
| SCCL | [sccl.py](structgeo/sccl.py) | Aligns same-index structural components across views during training. |
| Fusion | [fusion.py](structgeo/fusion.py) | Combines global, local, and structural component features for retrieval. |

[structgeo.py](structgeo/structgeo.py) assembles the retrieval model. Dataset loaders, training utilities, and evaluation code support the experiment scripts.

## Paper benchmarks

| Dataset | Protocol | Training script | Evaluation script | Checkpoint in `checkpoint/` |
| --- | --- | --- | --- | --- |
| GTA-UAV-LR | Cross-area | [train_gta_cross_area.py](train/train_gta_cross_area.py) | [eval_gta_cross_area.py](eval/eval_gta_cross_area.py) | `weights_gta_cross_area.pth` |
| GTA-UAV-LR | Same-area | [train_gta_same_area.py](train/train_gta_same_area.py) | [eval_gta_same_area.py](eval/eval_gta_same_area.py) | `weights_gta_same_area.pth` (truncated) |
| XIAN-VisLoc | Cross-area AMS evaluation | [train_xian_visloc_cross_area.py](train/train_xian_visloc_cross_area.py) | [eval_xian_visloc_cross_area.py](eval/eval_xian_visloc_cross_area.py) | `weights_xian_visloc_cross_area.pth` |
| XIAN-VisLoc | Same-area AMS evaluation | [train_xian_visloc_same_area.py](train/train_xian_visloc_same_area.py) | [eval_xian_visloc_same_area.py](eval/eval_xian_visloc_same_area.py) | `weights_xian_visloc_same_area.pth` |
| University-1652 | UAV-to-satellite and satellite-to-UAV evaluation | [train_university1652.py](train/train_university1652.py) | [eval_university1652.py](eval/eval_university1652.py) | `weights_university1652.pth` |

The training scripts in the table default to the full-model preset `groupcv_v6_glr`. It uses WInfoNCE on image descriptors and SCCL on the LSCA components.

Both XIAN-VisLoc scripts use the same AMS+CMS training protocol and select a checkpoint for each evaluation split.

## Training and evaluation

The dependencies were tested with Python 3.11, PyTorch 2.6.0, and torchvision 0.21.0 using the CUDA 12.4 builds. For CUDA training, install a matching PyTorch and torchvision pair for your CUDA setup. [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/#v260)

Install the project dependencies with `python -m pip install -r requirements.txt`.

Run training from the repository root with `python -m train.<module>`. For example, run `python -m train.train_gta_cross_area` for the GTA-UAV-LR cross-area split.

Run evaluation from the repository root with `python -m eval.<module>`. Each entry point selects the checkpoint listed in the table by default.

```bash
python -m eval.eval_gta_cross_area
python -m eval.eval_xian_visloc_same_area
python -m eval.eval_university1652
```

University-1652 evaluation reports both retrieval directions. Use `--ckpt` to supply a checkpoint and `--data-root` to select a local dataset directory. For XIAN-VisLoc, pass the `Xian` or `Weinan` subdirectory for the selected split. Use `--device cpu` or `--device cuda:0` to select a device.

Use `python -m eval --help` to list the benchmarks accepted by the unified evaluation command. Training and standalone evaluation share the implementations in [eval/metrics/](eval/metrics/).

The saved GTA-UAV-LR same-area checkpoint `checkpoint/weights_gta_same_area.pth` for the reported 89.75% R@1 is truncated and cannot be loaded.

## Local paths

Run the Python scripts from the repository root. Default paths for datasets, checkpoints, and outputs are relative to that directory. Dataset directories can be symlinks to existing local datasets.

| Dataset | Default location |
| --- | --- |
| GTA-UAV-LR | `data/GTA-UAV-LR/` |
| University-1652 | `data/University-1652/` |
| XIAN-VisLoc | `data/XIAN_Visloc/XIAN_Visloc/` |

Use prepared AMS and CMS tiles for XIAN-VisLoc. The expected directory layout is documented in [the dataset loader](structgeo/dataset/xian_visloc.py).

The XIAN-VisLoc dataset and its preprocessing protocol come from Bi et al. (2026). [UAV coarse visual localization in large-scale continuous scenes](https://doi.org/10.1016/j.isprsjprs.2026.04.054) · [Official UCVL repository](https://github.com/VERYBC/UCVL)

New training runs write under `checkpoint/runs/`. If your data are stored elsewhere, use symlinks or set the dataset root in the corresponding training configuration.
