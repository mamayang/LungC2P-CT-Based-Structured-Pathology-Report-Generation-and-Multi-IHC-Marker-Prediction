# LungPathGpt_for_train

Standalone CT-to-pathology **training** package, symmetric to `LungPathGpt_for_test`.

## What it does

1. Preprocesses CT + tumor mask slices (largest-mask centre + contiguous neighbours; crop without zeroing outside the mask)
2. Resizes / square-pads slices
3. Builds labeled train/val JSON (`QAdata.json` / `QAtest.json`) from Excel
4. Runs LoRA SFT with `swift sft`
5. Writes checkpoints under `Result/llava/...`

## Directory layout

```text
for_upload/
  cli.py / main.py / core.py        # CLI and train/eval orchestration
  train.py / dpo_train.py / aw_dpo_train.py
  aw_dpo/                           # AW-DPO field weights + custom trainer
  preprocessing/                    # CT slices, resize, dataset builders
    tumor_seg/                      # tumour segmentation reproducibility hub
  utils/                            # JSON/path/pipeline helpers
  run_scripts/                      # all bash launchers
  configs/                          # DeepSpeed configs
  sitecustomize.py                  # must stay at package root
```

## Tumour segmentation (external codes)

This package does **not** vendor nnU-Net / Dune-AI / Swin UNETR source trees.
Clone the official repos into `preprocessing/tumor_seg/` and follow
[`preprocessing/tumor_seg/README.md`](preprocessing/tumor_seg/README.md) for links,
5-fold settings, hyperparameters, and where to place the released nnU-Net weights.
LungC2P uses the **nnU-Net v2** 5-fold ensemble masks in the downstream VLM pipeline.

## Supported backbones

- LLaVA 1.6 (`llava16`)
- InternVL3 (`internvl3`)
- Qwen2-VL (`qwen2vl`)
- DeepSeek-VL-7B-Chat (`deepseekvl`)

Launchers live in `run_scripts/`. All SFT launchers default to the same
hospital split as the LLaVA manuscript run (train/val = Henan + HenanSCLC pooled
4:1, OOD test = ZJH); override with `TRAIN_HOSPITALS` / `TEST_HOSPITALS`.

```bash
bash run_scripts/run_llava16_train_Manuscript.sh
bash run_scripts/run_llava16_train_Manuscript_dpo.sh
bash run_scripts/run_llava16_train_Manuscript_awdpo.sh
bash run_scripts/run_internvl3_train_parameter-v2.sh
bash run_scripts/run_qwen2vl_train.sh
bash run_scripts/run_deepseekvl1_train.sh
```

## Expected input layout

`--dataset_root` must point to the `Original` directory itself (e.g. `dataset/Original` or `data/Original`).

### Layout A (your current style, recommended)

```text
dataset/
  Original/
    hospital_name/
      image/
        Case_001.nrrd
        Case_002.nrrd
      label/
        Case_001.nrrd
        Case_002.nrrd
    ID_Pathological_results.xlsx   # or per-hospital xlsx with id/text columns
  Auto_preprocessed/               # auto-generated
    hospital_name/
      Case_001/
        slice_data/
        resized_data/
  dataset_outputs/
    train/
      QAdata.json
      QAtest.json
```

CT and mask are paired by the same filename under `image/` and `label/`. Case id is the file stem (e.g. `Case_001`).

### Layout B (per-case folders)

```text
Original/
  hospital_name/
    Case_001/
      image.nrrd
      DL_mask.nrrd
```

Excel must contain matching `id` (case name like `Case_001`) and `text` (pathology report) columns. Empty/short responses are skipped.


## Dependencies

- Python >= 3.10
- `numpy`, `Pillow`, `openpyxl`, `SimpleITK`
- [ms-swift](https://github.com/modelscope/ms-swift) (`swift` CLI on PATH)
- GPU + DeepSpeed for the default ZeRO-3 LLaVA run

Place the base model under e.g. `model/llava-hf/llava-1___5-7b-hf` (or pass `--model_path`).

## Run

From this package root:

```bash
# Full pipeline: preprocess ? dataset ? LoRA SFT
python -m cli --dataset_root dataset/Original --workspace_root . \
  --model_path model/llava-hf/llava-1___5-7b-hf \
  --output_dir Result/llava/train_run \
  --cuda_devices 0,1 --nproc_per_node 2

# Only build QAdata.json / QAtest.json (no training)
python -m cli --dataset_root dataset/Original --workspace_root . \
  --model_path model/llava-hf/llava-1___5-7b-hf \
  --skip_train
```

### Useful options

| Flag | Default | Meaning |
|------|---------|---------|
| `--max_slices` | 12 (effective cap 7) | Contiguous window around the largest tumour-mask slice (up to 7) |
| `--max_slices_test` | 6 | Max slices per val case |
| `--test_hospitals` | (empty) | Named hospitals as val set; empty -> mixed 4:1 split |
| `--learning_rate` | 5e-4 | LoRA LR |
| `--lora_rank` | 16 | LoRA rank |
| `--num_train_epochs` | 8 | Epochs |
| `--max_length` | 8096 | Sequence length |
| `--deepspeed` | (empty) | DeepSpeed stage, e.g. `zero2` / `zero3` |
| `--exclude_excel` | | Optional Excel listing empty cases to drop |

## Outputs

- Dataset: `data/dataset_outputs/train/QAdata.json`, `QAtest.json`
- Train log / manifest: `lungpathgpt_intermediate/train/train_manifest.json`
- Checkpoints: `Result/llava/train_run/checkpoint-*`
- Request/result JSON: `Result/Train_pipeline/{requests,outputs}/`

## Use with LungPathGpt_for_test

Point infer `--adapters_path` at a checkpoint from this package:

```bash
cd ../LungPathGpt_for_test
python -m cli --dataset_root data/Original --workspace_root . \
  --adapters_path ../LungPathGpt_for_train/Result/llava/train_run/checkpoint-XXXX
```

## AW-DPO implementation in this upload

This upload implements the manuscript's Eq. S14 directly rather than the earlier
weighted-resampling approximation:

- Each preference pair carries its Eq. S14 pair weight in the `margin` field.
- `aw_dpo/custom_trainer.py` registers `AWDPOTrainer`, which multiplies each
  per-sample DPO loss by that pair weight before the batch mean.
- `sitecustomize.py` registers this trainer with ms-swift's `TrainerFactory`.
- `aw_dpo_train.py` defaults to `--aw_weighting direct`, writes all original
  pairs with their pair weights, and no longer resamples the preference set.

Field-level losses are accumulated from the ordinary training forward passes
(Supplementary Eq. S5-S7): `AWDPOTrainer` reuses the per-token log-probs that
DPO already computes for the policy and reference models, builds field value
masks from the completion tokens, and accumulates detached, unweighted field
DPO losses. No extra probe forward and no monitoring subset are used. The
trainer writes the epoch's mean field losses to `<epoch_output>/aw_field_losses.json`;
`aw_dpo_train.py` reads that file at the epoch boundary to update field weights.
The older epoch-end probe remains only as a fallback when the in-forward export
is unavailable.

Manuscript-aligned defaults (hospital split: Henan+HenanSCLC train/val, ZJH external,
applied by every SFT launcher — LLaVA, InternVL3, Qwen2-VL, DeepSeek-VL):

- SFT: 4 GPUs, 3 epochs, 7 slices, LR `1e-4`, batch 1 × accum 8 (effective 32), ZeRO-3
- DPO / AW-DPO: same preference pairs and train hyperparams — 3 GPUs, 3 epochs,
  7 slices, LR `1e-5`, β `0.1`, `rpo_alpha=0`, batch 1 × accum 8 (effective 24),
  `max_length=10240`, ZeRO-3; AW-DPO additionally uses field/pair weights
  (α `0.5`, clip `[0.3, 1.5]`)

Aligned with the manuscript LLaVA run:

- `model_type=llava1_6_mistral_hf`
- LoRA on `all-linear`, rank 8, alpha 16, dropout 0.05
- SFT LR `1e-4`; DPO/AW-DPO LR `1e-5`
- `max_length=10240`, DeepSpeed ZeRO-3
