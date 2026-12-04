<h3 align="center">StructGeo: Beyond Element Similarity via Scene Structure Consistency<br>for UAV-Satellite Geo-Localization</h3>

<p align="center">
  By Xuhao Chen<sup>1</sup>,&nbsp;
  Zhiwei Wei<sup>2</sup>,&nbsp;
  Yuanben Zhang<sup>3</sup>,&nbsp;
  Mugen Peng<sup>1</sup>,&nbsp;
  Wenjia Xu<sup>1,†</sup>
</p>

<p align="center">
  <sup>1</sup> State Key Laboratory of Networking and Switching Technology, Beijing University of Posts and Telecommunications<br>
  <sup>2</sup> School of Geographic Sciences, Hunan Normal University<br>
  <sup>3</sup> Aerospace Information Research Institute, Chinese Academy of Sciences
</p>

<p align="center"><sup>†</sup> Corresponding author.</p>

<p align="center"><strong>AAAI 2027</strong></p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#getting-started">Getting Started</a> ·
  <a href="#training">Training</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#citation">Citation</a>
</p>

## News

- StructGeo was accepted to **AAAI 2027**. 🎉
- The model implementation, training scripts, and evaluation scripts are available in this repository.

## Overview

UAV-satellite geo-localization estimates where a UAV image was taken by retrieving the corresponding satellite imagery. Buildings, roads, and textures can look different from the two viewpoints, and similar elements recur in different places. StructGeo uses how scene elements are arranged and related to recognize the same location across views.

![StructGeo framework showing the shared encoder, S²Graph, LSCA, SCCL, and Fusion](assets/overview.png)

- **S²Graph (Semantic-Spatial Graph Reasoning)** models semantic interactions and spatial relations among patch tokens. [Implementation](structgeo/s2graph.py)
- **LSCA (Latent Structural Component Aggregation)** groups relation-enhanced patches into structural components using prototypes shared across UAV and satellite views. [Implementation](structgeo/lsca.py)
- **SCCL (Structural Component Consistency Learning)** aligns components associated with the same prototype in matched UAV-satellite images during training. [Implementation](structgeo/sccl.py)
- **Fusion** combines global features, relation-enhanced local features, and structural components into a 512-dimensional retrieval descriptor. [Implementation](structgeo/fusion.py)

The paper evaluates StructGeo on GTA-UAV, XIAN-VisLoc, and University-1652. On XIAN-VisLoc cross-area, StructGeo reduces the top-1 localization error (Dis@1) from 632.05 m to 285.42 m, a 54.8% reduction relative to the strongest baseline in the paper for this metric.

## Getting Started

The dependencies were tested with Python 3.11, PyTorch 2.6.0, and torchvision 0.21.0 using the CUDA 12.4 builds. For CUDA training, install a matching PyTorch and torchvision pair for your CUDA setup. [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/#v260)

```bash
git clone https://github.com/xuhaochen-commits/StructGeo.git
cd StructGeo
python -m pip install -r requirements.txt
```

Run training and evaluation from the repository root. Place the datasets in the following directories or create symbolic links to your existing copies.

| Dataset | Default location |
| --- | --- |
| GTA-UAV-LR | `data/GTA-UAV-LR/` |
| XIAN-VisLoc | `data/XIAN_Visloc/XIAN_Visloc/` |
| University-1652 | `data/University-1652/` |

XIAN-VisLoc training uses prepared AMS and CMS tiles. The dataset and preprocessing protocol follow Bi et al. (2026). [Expected directory layout](structgeo/dataset/xian_visloc.py) · [Dataset paper](https://doi.org/10.1016/j.isprsjprs.2026.04.054) · [Official UCVL repository](https://github.com/VERYBC/UCVL)

## Training

The default full-model preset is `groupcv_v6_glr`. It uses Weighted InfoNCE (WInfoNCE) on the fused retrieval descriptors and SCCL on the structural components.

```bash
python -m train.train_gta_cross_area
python -m train.train_gta_same_area
python -m train.train_xian_visloc_cross_area
python -m train.train_xian_visloc_same_area
python -m train.train_university1652
```

The two XIAN-VisLoc entry points use the same AMS+CMS training protocol. The same-area and cross-area checkpoints are selected using their respective evaluation splits. Training outputs are saved under `checkpoint/runs/`.

## Evaluation

The table lists the paired training and evaluation scripts and the default checkpoint filename. Put the checkpoint in `checkpoint/`, or pass its path with `--ckpt`.

| Dataset | Protocol | Training script | Evaluation script | Checkpoint |
| --- | --- | --- | --- | --- |
| GTA-UAV-LR | Cross-area | [train_gta_cross_area.py](train/train_gta_cross_area.py) | [eval_gta_cross_area.py](eval/eval_gta_cross_area.py) | `weights_gta_cross_area.pth` |
| GTA-UAV-LR | Same-area | [train_gta_same_area.py](train/train_gta_same_area.py) | [eval_gta_same_area.py](eval/eval_gta_same_area.py) | `weights_gta_same_area.pth` |
| XIAN-VisLoc | Cross-area AMS | [train_xian_visloc_cross_area.py](train/train_xian_visloc_cross_area.py) | [eval_xian_visloc_cross_area.py](eval/eval_xian_visloc_cross_area.py) | `weights_xian_visloc_cross_area.pth` |
| XIAN-VisLoc | Same-area AMS | [train_xian_visloc_same_area.py](train/train_xian_visloc_same_area.py) | [eval_xian_visloc_same_area.py](eval/eval_xian_visloc_same_area.py) | `weights_xian_visloc_same_area.pth` |
| University-1652 | UAV-to-satellite and satellite-to-UAV | [train_university1652.py](train/train_university1652.py) | [eval_university1652.py](eval/eval_university1652.py) | `weights_university1652.pth` |

```bash
python -m eval.eval_gta_cross_area
python -m eval.eval_xian_visloc_same_area
python -m eval.eval_university1652
```

## Citation

```bibtex
@inproceedings{chen2027structgeo,
  title     = {{StructGeo}: Beyond Element Similarity via Scene Structure Consistency for {UAV}-Satellite Geo-Localization},
  author    = {Chen, Xuhao and Wei, Zhiwei and {Zhang Yuanben} and Peng, Mugen and Xu, Wenjia},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
