<div align="center">

# S³O: Selective Spatial-Spectral Operator for Cross-Scale Fusion

[![Findings of CVPR 2026](https://img.shields.io/badge/CVPR_2026-Findings-e4372e?style=flat-square)](https://openaccess.thecvf.com/content/CVPR2026F/html/Pei_S3O_Selective_Spatial-Spectral_Operator_for_Cross-Scale_Fusion_CVPRF_2026_paper.html)
[![Paper](https://img.shields.io/badge/Paper-CVF_Open_Access-1f6feb?style=flat-square)](https://openaccess.thecvf.com/content/CVPR2026F/html/Pei_S3O_Selective_Spatial-Spectral_Operator_for_Cross-Scale_Fusion_CVPRF_2026_paper.html)
[![Checkpoints](https://img.shields.io/badge/Checkpoints-Hugging_Face-ffcc4d?style=flat-square)](https://huggingface.co/pei2333/S3O)
[![License: MIT](https://img.shields.io/badge/License-MIT-7fbf3f?style=flat-square)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)

**Jieyuan Pei**¹\*, Wei Li¹\*, Zhuoxuan Li², Junwei Zhu¹,
Meiyi Lu¹, Jiawei Jiang¹, Chenyu Wang¹, Jianwei Zheng¹†

¹ Zhejiang University of Technology &nbsp;&nbsp; ² Tongji University
&nbsp;&nbsp; \* Equal contribution &nbsp;&nbsp; † Corresponding author
(`zjw@zjut.edu.cn`)

</div>

Official PyTorch implementation of **S³O**, a selective spatial-spectral
operator for cross-scale hyperspectral image (HSI) and multispectral image
(MSI) fusion, accepted to **Findings of CVPR 2026**.

> **TL;DR.** A cheap separable Star interaction handles most pixels; a
> parameter-free interaction score sends only the hard locations to a shared
> enhancement head. S³O gains 0.3–0.4 dB over the strongest baselines on CAVE
> and Harvard and up to 1.2–1.4 dB on Chikusei under comparable FLOPs, runs up
> to 4× cheaper than heavy Transformer / Mamba-style models, and transfers to
> unseen resolutions without retraining (from the paper's abstract).

<p align="center">
  <img src="assets/pipeline.png" alt="Overview of the S3O backbone and the S3O block with the hard-location selection mechanism" width="100%"/>
</p>

<p align="center"><em>Figure 1. Overview of the proposed S³O Backbone and
the S³O Block with the hard-location selection mechanism.</em></p>

## Overview

S³O fuses a low-resolution hyperspectral image (LR-HSI) with a
high-resolution multispectral / RGB image (HR-MSI) to recover a
high-resolution hyperspectral image (HR-HSI). It is built around two ideas:

- A **factorized spatial-spectral state-space backbone** that achieves
  continuous-discrete equivalence and therefore generalizes across spatial
  scales unseen during training.
- A **selective hard-location enhancement** mechanism that uses an intrinsic
  spatial-spectral non-separability score to route only the difficult tokens
  through a heavier refinement branch, keeping the average compute close to
  a separable operator.

S³O is evaluated on the **CAVE**, **Harvard**, and **Chikusei** benchmarks
at multiple scaling factors, with a strong emphasis on cross-scale
generalization (training at one scale, evaluating at others).

<p align="center">
  <img src="assets/teaser.png" alt="PSNR vs Params/GFLOPs comparison and spectral feature analysis" width="85%"/>
</p>

<p align="center"><em>Figure 2. (Left) PSNR versus Params / GFLOPs trade-off
on CAVE x4. (Right) Relative log-amplitudes of spectral feature maps between
the reconstructed image and the ground truth.</em></p>

## Results

PSNR (dB) from Table 1 of the paper (in-distribution scales), higher is
better. Parameters and FLOPs are the values reported for CAVE; SAM, ERGAS,
SSIM and the cross-scale results are in the paper.

| Method | Params (M) | FLOPs (G) | CAVE ×4 | CAVE ×8 | Harvard ×4 | Harvard ×8 | Chikusei ×4 | Chikusei ×8 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| DHIF (2022) | 22.39 | 3468.93 | 52.01 | 50.18 | 48.26 | 47.97 | 42.71 | 42.10 |
| PSRT (2023) | 0.26 | 67.23 | 51.43 | 49.23 | 48.21 | 47.17 | 44.60 | 42.05 |
| DSPNet (2023) | 6.06 | 422.19 | 52.08 | 50.23 | 48.84 | 48.00 | 39.19 | 41.95 |
| MIMO (2024) | 4.98 | 98.08 | 51.60 | 49.30 | 48.91 | 48.11 | 44.62 | 41.60 |
| KNLConv (2024) | 1.32 | 170.90 | 51.92 | 48.66 | 48.73 | 47.89 | 43.48 | 42.00 |
| OTIAS (2025) | 2.99 | 558.22 | 52.43 | 49.94 | 49.08 | 46.77 | 43.78 | 42.20 |
| SRLFNet (2025) | 1.33 | 81.22 | 52.05 | 49.97 | 49.02 | 47.41 | 44.15 | 42.05 |
| **S³O** | 1.40 | 79.10 | **52.77** | **50.30** | **49.28** | **49.22** | **46.02** | **42.40** |

> Pull requests, bug reports, and reproduction notes are welcome.

---

## Project Layout

<details>
<summary>Show the file tree</summary>

```
S3O-release/
├── configs/
│   └── datasets.yaml          # Dataset path configuration
├── data/
│   ├── CAVE_Dataset.py        # CAVE dataset loader
│   ├── Harvard_Dataset.py     # Harvard dataset loader
│   ├── Chikusei_Dataset.py    # Chikusei dataset loader (HDF5)
│   └── Pypher.py              # Embedded PyPHER (BSD), used for psf2otf
├── models/
│   ├── s3o_backbone.py        # Spatial-Spectral SSM backbone (Block, S3OBackbone)
│   └── s3o_models.py          # Dataset-specific wrappers (S3OCaveModel, ...)
├── scripts/
│   ├── setup_datasets.py      # Write/update configs/datasets.yaml from CLI args
│   └── run_all_s3o.sh         # Convenience launcher for sequential training
├── train/
│   ├── train_cave.py          # Training entry point for CAVE
│   ├── train_harvard.py       # Training entry point for Harvard
│   └── train_chikusei.py      # Training entry point for Chikusei
├── test/
│   ├── test_cave.py           # Evaluation entry point for CAVE
│   ├── test_harvard.py        # Evaluation entry point for Harvard
│   └── test_chikusei.py       # Evaluation entry point for Chikusei
├── utils/
│   ├── config.py              # YAML / path helpers
│   ├── data_utils.py          # Dataset loading helpers
│   ├── metrics.py             # PSNR / SSIM / SAM / ERGAS and FFT helpers
│   └── SSIM.py                # Differentiable SSIM module
├── demo.py                    # Single-image inference demo
├── requirements.txt           # Minimal pip requirements
├── requirements_conda.txt     # Frozen conda environment for full reproducibility
├── LICENSE                    # MIT
└── CITATION.cff               # Machine-readable citation metadata
```

</details>

---

## Environment Setup

S³O depends on PyTorch, [Mamba SSM](https://github.com/state-spaces/mamba)
(``mamba-ssm``), ``causal-conv1d``, ``timm``, and a few standard image / data
libraries. The minimal install is:

```bash
conda create -n s3o python=3.10 -y
conda activate s3o
pip install -r requirements.txt
```

`requirements_conda.txt` is a frozen export of the exact conda environment
used by the authors. Use it only if you want byte-for-byte reproducibility:

```bash
conda create -n s3o --file requirements_conda.txt
```

> **Note.** `mamba-ssm` and `causal-conv1d` require a CUDA toolchain at
> install time. If your machine cannot build them locally, install the
> matching prebuilt wheels from the upstream releases.

---

## Datasets

S³O is evaluated on three standard HSI super-resolution benchmarks. Download
each dataset from its official source and arrange it as below (paths can be
customized via `configs/datasets.yaml`).

| Dataset  | Bands | Image size  | Layout                                                          |
|----------|-------|-------------|-----------------------------------------------------------------|
| CAVE     | 31    | 512 x 512   | `<root>/HSI/{name}.mat`, `<root>/RGB/{name}.mat`, `Train.txt` / `Test.txt` |
| Harvard  | 31    | 1040 x 1392 | `<root>/{i}.mat` with keys `HS` (HSI) and `HRMS` (RGB)          |
| Chikusei | 128   | 512 x 512   | `train_Chikusei.h5` / `test_Chikusei.h5` with `GT` and `RGB` datasets |

For CAVE, the 20 training and 12 test scenes are listed in `data/splits/CAVE/Train.txt` and `Test.txt`; put each
file in the matching folder. Each `HSI/{name}.mat` holds `hsi`, the 31 PNG bands of the scene divided by 65535
(`watercolors` is stored in 8 bits and divided by 255), and each `RGB/{name}.mat` holds `rgb`, an RGB image
synthesized from it with a camera spectral response. The LR-HSI is not stored: the loaders make it on the fly.

### Configure dataset paths

You can either edit `configs/datasets.yaml` directly or run the helper:

```bash
python scripts/setup_datasets.py \
  --cave-train     /path/to/CAVE/Train \
  --cave-test      /path/to/CAVE/Test \
  --harvard-train  /path/to/Harvard/Train \
  --harvard-test   /path/to/Harvard/Test \
  --chikusei-train /path/to/train_Chikusei.h5 \
  --chikusei-test  /path/to/test_Chikusei.h5
```

Every train/test entry point accepts `--dataset_config <path>` to override the
default YAML location.

---

## Training

### CAVE (x4)

```bash
python train/train_cave.py \
  --dataset_config configs/datasets.yaml \
  --log_root ./experiments \
  --sf 4 \
  --epochs 1000
```

`--gamma` defaults to 0.8, the learning-rate decay of the CAVE ×4 model in Table 1.

### Harvard (x4)

```bash
python train/train_harvard.py \
  --dataset_config configs/datasets.yaml \
  --log_root ./experiments \
  --sf 4 \
  --epochs 1000
```

### Chikusei (x8)

```bash
python train/train_chikusei.py \
  --dataset_config configs/datasets.yaml \
  --log_root ./experiments \
  --sf 8 \
  --epochs 200
```

You can run all three sequentially with:

```bash
bash scripts/run_all_s3o.sh configs/datasets.yaml ./experiments
```

Each training run writes:

- `experiments/S3O_<DATASET>/<sf>/checkpoint/`  - per-epoch and best checkpoint
- `experiments/S3O_<DATASET>/<sf>/tensorboard/` - TensorBoard scalars
- `experiments/S3O_<DATASET>/<sf>/logs/`        - plain-text training log

The CAVE and Harvard pipelines automatically run a cross-scale evaluation
after training (set `--no_cross_scale` to disable).

---

## Evaluation

Each test script loads a checkpoint, runs inference at the requested scale,
and prints PSNR / SSIM / SAM / ERGAS averages. Pass `--save_results` to also
save per-image `.mat` files plus a `summary.txt` under the chosen output
directory.

```bash
# CAVE x4
python test/test_cave.py \
  --checkpoint experiments/S3O_CAVE/4/checkpoint/BestModel.pth \
  --dataset_config configs/datasets.yaml \
  --sf 4

# Harvard x4
python test/test_harvard.py \
  --checkpoint experiments/S3O_Harvard/4/checkpoint/BestModel.pth \
  --dataset_config configs/datasets.yaml \
  --sf 4

# Chikusei x8
python test/test_chikusei.py \
  --checkpoint experiments/S3O_Chikusei/8/checkpoint/BestModel.pth \
  --dataset_config configs/datasets.yaml \
  --sf 8
```

---

## Pretrained Checkpoints

CAVE ×4 and ×8 checkpoints are on Hugging Face: [pei2333/S3O](https://huggingface.co/pei2333/S3O). They were
retrained with `train/train_cave.py` as released (the CAVE command under Training, with `--sf 4` or `--sf 8`).

| Scale | `BestModel.pth` PSNR | `model_1000.pth` PSNR | Table 1 |
|-------|----------------------|-----------------------|---------|
| ×4    | 52.74                | 52.72                 | 52.77   |
| ×8    | 50.37                | 50.27                 | 50.30   |

`BestModel.pth` is the checkpoint `train_cave.py` keeps (best mean PSNR on the test images, checked every two
epochs); `model_1000.pth` is the last epoch. The model card gives SSIM, SAM and ERGAS and holds the training logs and
test outputs.

```bash
python test/test_cave.py \
  --checkpoint /path/to/cave_x4/BestModel.pth \
  --dataset_config configs/datasets.yaml \
  --sf 4
```

---

## Single-Image Demo

`demo.py` loads a trained CAVE checkpoint and runs S³O on a single
HSI / RGB pair. The script applies the same Gaussian blur + downsampling
degradation used during training to produce the LR-HSI input.

```bash
python demo.py \
  --checkpoint /path/to/BestModel.pth \
  --hsi_path   /path/to/sample_hsi.mat \
  --rgb_path   /path/to/sample_rgb.mat \
  --sf 4 \
  --compute_metrics \
  --output sr_result.mat
```

---

## Implementation Notes

The released code is the reference. Where the supplementary material describes the setup differently, follow
the code:

- CAVE uses 20 training and 12 test scenes (the supplementary says 22 and 10).
- The LR-HSI is an s×s Gaussian blur with σ = 2, applied by FFT with a circular boundary, followed by taking
  every s-th pixel starting at index s/2−1. There is no bicubic downsampling.
- CAVE bands are not normalized by their maxima: the HSI is the PNG values divided by 65535.
- Training runs in FP32 without gradient clipping.
- An epoch is 20,000 random 64×64 crops, i.e. 400 iterations at batch size 50.
- `train_cave.py` keeps the checkpoint with the best mean PSNR on the test images, evaluated every two epochs
  (`BestModel.pth`); `test_cave.py` reports that checkpoint.

---

## Repository Notes

- `data/Pypher.py` is an embedded copy of [PyPHER](https://github.com/aboucaud/pypher)
  by Alexandre Boucaud (BSD license). The original copyright header is
  preserved in the file. Only `psf2otf` and a few helpers are used.
- `utils/SSIM.py` is a standard differentiable SSIM implementation.
- `utils/metrics.py` keeps several legacy commented-out variants of PSNR / SSIM
  helpers from earlier development; they are not used by the released
  pipeline but are kept for reference.

## License

Released under the MIT License. See [`LICENSE`](LICENSE) for the full text.

The embedded PyPHER source in `data/Pypher.py` retains its original BSD
license (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)). The S³O code does not incorporate any other third-party source
beyond the dependencies listed in `requirements.txt`.

## Citation

If you find this work useful, please cite our paper. Machine-readable
citation metadata is also provided in [`CITATION.cff`](CITATION.cff).

```bibtex
@inproceedings{pei2026s3o,
  title     = {{S$^3$O}: Selective Spatial-Spectral Operator for Cross-Scale Fusion},
  author    = {Pei, Jieyuan and Li, Wei and Li, Zhuoxuan and Zhu, Junwei and
               Lu, Meiyi and Jiang, Jiawei and Wang, Chenyu and Zheng, Jianwei},
  booktitle = {Findings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026}
}
```

## Contact

For questions about the code or paper, please open a GitHub issue or contact
the corresponding author Jianwei Zheng (`zjw@zjut.edu.cn`).
