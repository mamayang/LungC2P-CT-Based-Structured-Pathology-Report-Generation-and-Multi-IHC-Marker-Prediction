# Tumour Segmentation — Reproducibility Guide

This directory covers the automated tumour-segmentation module in *LungC2P*.  
**This repository does not vendor the three segmentation frameworks.** To reproduce the experiments, clone the official codebases into the subfolders below and train / run inference with the hyperparameters listed here.

Masks used in the LungC2P main pipeline (slice selection and VLM report generation) come from the **nnU-Net v2** 5-fold ensemble.  
Dune-AI and Swin UNETR are used only for segmentation performance comparison against nnU-Net (Supplementary Table S4).

---

## nnU-Net Weights (Released)

Checkpoint files are large and are **not** shipped with this Git repository. Download them from:

**Google Drive:**  
https://drive.google.com/drive/folders/1_ddM9Ajr9M99-IUmu5xIyb3zZr74V6Du

Drive folder contents:

| Item | Description |
|------|-------------|
| `fold_0` … `fold_4` / `checkpoint_best.pth` | Best checkpoint per fold (required; ~5 × 1.08 GB) |
| `dataset.json` | Dataset metadata |
| `plans.json` | ResEnc-L / `3d_fullres` plans |
| `dataset_fingerprint.json` | Fingerprint statistics |
| `splits_final.json` | Patient-level 5-fold split (439 cases) |


## Directory Layout

Place official code and weights as follows (keep these folder names):

```text
preprocessing/tumor_seg/
  README.md                 # this guide
  configs/                  # lightweight configs matching the paper (shipped)
    splits_final.json
    dataset.json
    plans.json
    dataset_fingerprint.json
  nnunet_v2/                # ← clone official nnU-Net v2 here
  dune_ai/                  # ← clone official Dune-AI here
  swin_unetr/               # ← clone Swin UNETR / MONAI-related code here
  weights/
    nnunet/                 # ← place Drive-downloaded nnU-Net weights here
      fold_0/checkpoint_best.pth
      fold_1/checkpoint_best.pth
      fold_2/checkpoint_best.pth
      fold_3/checkpoint_best.pth
      fold_4/checkpoint_best.pth
      dataset.json
      plans.json
      dataset_fingerprint.json
      splits_final.json
```

---

## Official Code Download

### 1. nnU-Net v2 (final model used in LungC2P)

- Repository: https://github.com/MIC-DKFZ/nnUNet  
- Install docs: https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/getting-started/installation-and-setup.md  

```bash
cd preprocessing/tumor_seg
git clone https://github.com/MIC-DKFZ/nnUNet.git nnunet_v2
pip install -e ./nnunet_v2
# or: pip install nnunetv2
```

### 2. Dune-AI

- Repository: https://github.com/primakov/DuneAI-Automated-detection-and-segmentation-of-non-small-cell-lung-cancer-computed-tomography-images  
- Paper: Primakov et al., *Nature Communications*, 2022  

```bash
cd preprocessing/tumor_seg
git clone https://github.com/primakov/DuneAI-Automated-detection-and-segmentation-of-non-small-cell-lung-cancer-computed-tomography-images.git dune_ai
```

### 3. Swin UNETR

- Main repo: https://github.com/Project-MONAI/research-contributions/tree/main/SwinUNETR  
- Self-supervised pretraining: https://github.com/Project-MONAI/research-contributions/tree/main/SwinUNETR/Pretrain  
- MONAI: https://github.com/Project-MONAI/MONAI  

```bash
cd preprocessing/tumor_seg
git clone https://github.com/Project-MONAI/research-contributions.git swin_unetr
# training-related code lives under swin_unetr/SwinUNETR/
pip install monai
```

Download the pretrained backbone (`model_swinvit.pt`) following the MONAI / research-contributions documentation. Do not confuse it with the nnU-Net segmentation weights released for this paper.


## Training / Inference Hyperparameters

### A. nnU-Net v2 (LungC2P final segmenter)

| Item | Value |
|------|-------|
| Dataset ID / name | `4` / `Dataset004_LungGTV` |
| Trainer | `nnUNetTrainer` |
| Plans | `nnUNetResEncUNetLPlans` (Residual Encoder Large) |
| Configuration | `3d_fullres` |
| Patch size | `[80, 256, 256]` |
| Batch size | `2` |
| Plans spacing | `[3.0, 1.171875, 1.171875]` |
| Normalisation | `CTNormalization` |
| Optimiser | SGD, lr `0.01`, momentum `0.99`, weight decay `3e-05`, PolyLR |
| Epochs | `1000` (nnU-Net default) |
| Loss | Dice + CE (deep supervision) |
| Hardware reference | NVIDIA RTX 4090 |

**Training** (prepare `nnUNet_raw` / `nnUNet_preprocessed` per nnU-Net conventions first):

```bash
nnUNetv2_plan_and_preprocess -d 4 -pl nnUNetPlannerResEncL
nnUNetv2_train 4 3d_fullres 0 -p nnUNetResEncUNetLPlans
nnUNetv2_train 4 3d_fullres 1 -p nnUNetResEncUNetLPlans
nnUNetv2_train 4 3d_fullres 2 -p nnUNetResEncUNetLPlans
nnUNetv2_train 4 3d_fullres 3 -p nnUNetResEncUNetLPlans
nnUNetv2_train 4 3d_fullres 4 -p nnUNetResEncUNetLPlans
```

**Inference** (paper pipeline: 5-fold ensemble):

```bash
nnUNetv2_predict \
  -i <imagesTs_or_cases> \
  -o <output_masks> \
  -d 4 \
  -tr nnUNetTrainer \
  -p nnUNetResEncUNetLPlans \
  -c 3d_fullres \
  -f 0 1 2 3 4
```

Install the files from `weights/nnunet/` into the nnU-Net results layout, for example:

```text
nnUNet_results/Dataset004_LungGTV/nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres/
  fold_0/checkpoint_best.pth
  fold_1/checkpoint_best.pth
  fold_2/checkpoint_best.pth
  fold_3/checkpoint_best.pth
  fold_4/checkpoint_best.pth
  plans.json
  dataset.json
  dataset_fingerprint.json
```

### B. Dune-AI (comparison)

When fine-tuning on the official codebase, align with:

| Item | Value |
|------|-------|
| Split | `configs/splits_final.json` |
| Epochs | `50` |
| Batch size | `8` |
| Learning rate | `1e-4` (warmup `3e-5` × 5 epochs) |
| Loss | `tversky_bce` (α=0.7, β=0.3) |
| Window width / level | `1500 / -600` |
| Input size | `512` |
| Inference threshold | `0.99` |
| Initialisation | Fine-tune from official `weights_v7` (recommended) |

### C. Swin UNETR (comparison)

| Item | Value |
|------|-------|
| Implementation | MONAI `SwinUNETR` |
| Pretraining | `model_swinvit.pt` (SSL backbone) |
| Split | `configs/splits_final.json` |
| Epochs | `100` |
| Optimiser | AdamW, lr `1e-4`, weight decay `1e-4`, warmup `5` |
| Loss | DiceFocal |
| ROI / patches | `(128, 128, 64)`; `4` patches per case per epoch; pos:neg = `2:1` |
| Spacing | `1 × 1 × 1 mm` |
| HU window | WW/WL = `1500 / -650` |
| Random seed | `42` |


