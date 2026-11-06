# LungPathGpt_for_train

Standalone CT-to-pathology **training** package, symmetric to `LungPathGpt_for_test`.

## What it does

1. Preprocesses CT + tumor mask slices
2. Resizes / square-pads slices
3. Builds labeled train/val JSON (`QAdata.json` / `QAtest.json`) from Excel
4. Runs LoRA SFT with `swift sft`
5. Writes checkpoints under `Result/llava/...`

## Supported backbones

- LLaVA 1.6 (`llava16`)
- InternVL3 (`internvl3`)
- Qwen2-VL (`qwen2vl`)
- DeepSeek-VL-7B-Chat (`deepseekvl`)

Launchers: `run_llava16_train_Manuscript.sh`, `run_internvl3_train.sh`,
`run_qwen2vl_train.sh`, and `run_deepseekvl1_train.sh`.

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
| `--max_slices` | 12 | Max slices per train case (by lesion area) |
| `--max_slices_test` | 6 | Max slices per val case |
| `--test_hospitals` | (empty) | Named hospitals as val set; empty ? mixed 4:1 split |
| `--learning_rate` | 5e-4 | LoRA LR (matches prior best LLaVA run) |
| `--lora_rank` | 16 | LoRA rank |
| `--num_train_epochs` | 8 | Epochs |
| `--max_length` | 8096 | Sequence length |
| `--deepspeed` | zero3 | DeepSpeed stage |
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

Manuscript-aligned defaults: SFT uses 4 GPUs, 3 epochs, 7 slices; AW-DPO uses
3 GPUs, 3 epochs, 8 gradient-accumulation steps, 7 slices, and ZeRO stage 3.

Aligned with the previous successful LLaVA run:

- `model_type=llava1_5_hf`
- LoRA on `all-linear`, rank 16, alpha 32
- LR `5e-4`, epochs 8, batch 1, grad accum 2
- `max_length=8096`, DeepSpeed ZeRO-3
- System prompt: ??????? / ??????
