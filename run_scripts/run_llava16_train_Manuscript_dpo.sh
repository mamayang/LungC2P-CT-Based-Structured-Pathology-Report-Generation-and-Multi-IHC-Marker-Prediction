#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec /usr/bin/env bash "$0" "$@"
fi
set -euo pipefail

# LLaVA-1.6 vanilla DPO (Manuscript / hospital-split setting).
#   policy init + ref = hospital SFT LoRA (ZJH held out as external test)
#   1) Build preference pairs via dpo_dataset_builder.py:
#        train <- stage-1 train xlsx; val <- stage-1 val xlsx (not a random split)
#   2) swift DPO: python dpo_train.py
#
# Manuscript defaults match main-text DPO (same as AW-DPO except equal pair weights):
#   7 slices, 3 epochs, 3 GPUs, batch 1 x accum 8 (effective 24), lr 1e-5,
#   beta 0.1, rpo_alpha 0, max_length 10240, ZeRO-3, seed 42.
#
# Usage:
#   bash run_scripts/run_llava16_train_Manuscript_dpo.sh
#   PREFERENCE_XLSX=/path/to/hospital_sft_preds.xlsx bash run_scripts/run_llava16_train_Manuscript_dpo.sh
#   ADAPTER_PATH=/path/to/checkpoint-170 bash run_scripts/run_llava16_train_Manuscript_dpo.sh
#   SKIP_BUILD=0 bash run_scripts/run_llava16_train_Manuscript_dpo.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${WORKSPACE_ROOT}"
export PYTHONPATH="${WORKSPACE_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

BACKBONE="llava16"
MODEL_PATH="${MODEL_PATH:-${WORKSPACE_ROOT}/model/llava-v1.6-mistral-7b-hf}"
MODEL_TYPE="${MODEL_TYPE:-llava1_6_mistral_hf}"
# Manuscript: up to 7 tumour-focused slices (same as SFT / AW-DPO).
MAX_SLICES="${MAX_SLICES:-7}"
MAX_SLICES_TEST="${MAX_SLICES_TEST:-${MAX_SLICES}}"
# Preference xlsx/jsonl from stage-1 SFT eval at the same slice count.
STAGE_1_USE_SLICE="${STAGE_1_USE_SLICE:-7}"

# Preference source: hospital-SFT stage-1 predictions (GT chosen / SFT rejected).
# Train pairs from train-split xlsx; val pairs from val-split xlsx (same as AW-DPO).
PREFERENCE_XLSX="${PREFERENCE_XLSX:-${WORKSPACE_ROOT}/Result/llava16/eval_run/dataset_split/llava16_eval_train_dataset_max_slice_${STAGE_1_USE_SLICE}_hospital.jsonl.xlsx}"
XLSX_SHEET="${XLSX_SHEET:-Case Detail}"
IMAGES_JSONL="${IMAGES_JSONL:-${WORKSPACE_ROOT}/Result/llava16/eval_run/dataset_split/llava16_eval_train_dataset_max_slice_${STAGE_1_USE_SLICE}_hospital.jsonl}"
VAL_PREFERENCE_XLSX="${VAL_PREFERENCE_XLSX:-${WORKSPACE_ROOT}/Result/llava16/eval_run/dataset_split/llava16_eval_val_dataset_max_slice_${STAGE_1_USE_SLICE}_hospital.jsonl.xlsx}"
VAL_IMAGES_JSONL="${VAL_IMAGES_JSONL:-${WORKSPACE_ROOT}/Result/llava16/eval_run/dataset_split/llava16_eval_val_dataset_max_slice_${STAGE_1_USE_SLICE}_hospital.jsonl}"

# Continue from hospital SFT LoRA (ZJH-external setting)
ADAPTER_PATH="${ADAPTER_PATH:-${WORKSPACE_ROOT}/Result/llava16/train_run_hospital/v0-20260921-141257/checkpoint-270}"
REF_ADAPTERS_PATH="${REF_ADAPTERS_PATH:-${ADAPTER_PATH}}"

DPO_DATA_DIR="${DPO_DATA_DIR:-${WORKSPACE_ROOT}/dataset/dataset_outputs/dpo_hospital}"
TRAIN_JSONL="${TRAIN_JSONL:-${DPO_DATA_DIR}/llava16_dpo_hospital_train_max_slice_${MAX_SLICES}.jsonl}"
VAL_JSONL="${VAL_JSONL:-${DPO_DATA_DIR}/llava16_dpo_hospital_val_max_slice_${MAX_SLICES}.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-${WORKSPACE_ROOT}/Result/llava16/dpo_run_hospital/llava16_dpo_hospital_max_slice_${MAX_SLICES}}"

CUDA_DEVICES="${CUDA_DEVICES:-0,1,2}"
NPROC_PER_NODE="${NPROC_PER_NODE:-3}"
MAX_LENGTH="${MAX_LENGTH:-10240}"
TRUNCATION_STRATEGY="${TRUNCATION_STRATEGY:-right}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-3}"
LEARNING_RATE="${LEARNING_RATE:-1e-5}"
LORA_RANK="${LORA_RANK:-8}"
LORA_ALPHA="${LORA_ALPHA:-16}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
EVAL_STEPS="${EVAL_STEPS:-10}"
SAVE_STEPS="${SAVE_STEPS:-10}"
EARLY_STOP_INTERVAL="${EARLY_STOP_INTERVAL:-10}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
DEEPSPEED="${DEEPSPEED:-zero3}"
BETA="${BETA:-0.1}"
RPO_ALPHA="${RPO_ALPHA:-0}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"
SEED="${SEED:-42}"
SKIP_BUILD="${SKIP_BUILD:-1}"

LOG_DIR="${WORKSPACE_ROOT}/logs"
mkdir -p "${LOG_DIR}" "${DPO_DATA_DIR}" "${OUTPUT_DIR}"
LOG_FILE="${LOG_DIR}/llava16_dpo_hospital_$(date +%Y%m%d_%H%M%S).log"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_CUDNN_V8_API_DISABLED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_COMPILE_DISABLE=1
export TORCHDYNAMO_DISABLE=1
export MASTER_PORT="${MASTER_PORT:-29510}"
DATALOADER_WORKERS="${DATALOADER_WORKERS:-0}"
DATASET_NUM_PROC="${DATASET_NUM_PROC:-1}"

log_startup_info() {
  echo "[INFO] workspace_root=${WORKSPACE_ROOT}"
  echo "[INFO] setting=hospital-split (ZJH external, vanilla DPO)"
  echo "[INFO] max_slices(train truncate)=${MAX_SLICES} stage_1_use_slice(source xlsx/jsonl)=${STAGE_1_USE_SLICE}"
  echo "[INFO] model_path=${MODEL_PATH}"
  echo "[INFO] adapters=${ADAPTER_PATH}"
  echo "[INFO] ref_adapters=${REF_ADAPTERS_PATH}"
  echo "[INFO] preference_xlsx(train)=${PREFERENCE_XLSX}"
  echo "[INFO] preference_xlsx(val, evalloss only)=${VAL_PREFERENCE_XLSX}"
  echo "[INFO] xlsx_sheet=${XLSX_SHEET}"
  echo "[INFO] images_jsonl(train)=${IMAGES_JSONL}"
  echo "[INFO] images_jsonl(val)=${VAL_IMAGES_JSONL}"
  echo "[INFO] dpo_data_dir=${DPO_DATA_DIR}"
  echo "[INFO] output_dir=${OUTPUT_DIR}"
  echo "[INFO] cuda_devices=${CUDA_DEVICES}"
  echo "[INFO] nproc_per_node=${NPROC_PER_NODE}"
  echo "[INFO] beta=${BETA} rpo_alpha=${RPO_ALPHA}"
  echo "[INFO] max_samples=${MAX_SAMPLES}"
  echo "[INFO] epochs=${NUM_TRAIN_EPOCHS} lr=${LEARNING_RATE} warmup_ratio=${WARMUP_RATIO:-0.05}"
  echo "[INFO] deepspeed=${DEEPSPEED:-none}"
  echo "[INFO] start_time=$(date +%Y-%m-%d\ %H:%M:%S)"
}

log_startup_info | tee "${LOG_FILE}"

if [[ ! -e "${ADAPTER_PATH}" ]]; then
  echo "[ERROR] ADAPTER_PATH does not exist: ${ADAPTER_PATH}" | tee -a "${LOG_FILE}"
  exit 1
fi
if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "[ERROR] MODEL_PATH does not exist: ${MODEL_PATH}" | tee -a "${LOG_FILE}"
  exit 1
fi

if [[ "${SKIP_BUILD}" != "1" ]]; then
  if [[ ! -f "${PREFERENCE_XLSX}" ]]; then
    echo "[ERROR] PREFERENCE_XLSX does not exist: ${PREFERENCE_XLSX}" | tee -a "${LOG_FILE}"
    exit 1
  fi
  if [[ ! -f "${VAL_PREFERENCE_XLSX}" ]]; then
    echo "[ERROR] VAL_PREFERENCE_XLSX does not exist: ${VAL_PREFERENCE_XLSX}" | tee -a "${LOG_FILE}"
    exit 1
  fi
  MAX_SAMPLES_ARGS=()
  if [[ "${MAX_SAMPLES}" != "0" ]]; then
    MAX_SAMPLES_ARGS=(--max_samples "${MAX_SAMPLES}")
  fi
  # step 1: TRAIN pairs from stage-1 train xlsx (val_ratio=0 -> all go to train)
  echo "[INFO] building hospital DPO TRAIN pairs from: ${PREFERENCE_XLSX}" | tee -a "${LOG_FILE}"
  python -m preprocessing.dpo_dataset_builder \
    --workspace_root "${WORKSPACE_ROOT}" \
    --output_dir "${DPO_DATA_DIR}" \
    --max_slices "${MAX_SLICES}" \
    --val_ratio 0 \
    --seed "${SEED}" \
    --input_xlsx "${PREFERENCE_XLSX}" \
    --xlsx_sheet "${XLSX_SHEET}" \
    --images_jsonl "${IMAGES_JSONL}" \
    --train_name "$(basename "${TRAIN_JSONL}")" \
    --val_name "_tmp_empty.jsonl" \
    "${MAX_SAMPLES_ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"
  # step 2: VAL pairs from stage-1 val xlsx (val_ratio=1 -> all go to val).
  # NOTE: the external TEST set (ZJH) is NEVER turned into pairs.
  echo "[INFO] building hospital DPO VAL pairs from: ${VAL_PREFERENCE_XLSX}" | tee -a "${LOG_FILE}"
  python -m preprocessing.dpo_dataset_builder \
    --workspace_root "${WORKSPACE_ROOT}" \
    --output_dir "${DPO_DATA_DIR}" \
    --max_slices "${MAX_SLICES}" \
    --val_ratio 1 \
    --seed "${SEED}" \
    --input_xlsx "${VAL_PREFERENCE_XLSX}" \
    --xlsx_sheet "${XLSX_SHEET}" \
    --images_jsonl "${VAL_IMAGES_JSONL}" \
    --train_name "_tmp_empty.jsonl" \
    --val_name "$(basename "${VAL_JSONL}")" \
    "${MAX_SAMPLES_ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"
  rm -f "${DPO_DATA_DIR}/_tmp_empty.jsonl"
fi

if [[ ! -f "${TRAIN_JSONL}" || ! -f "${VAL_JSONL}" ]]; then
  echo "[ERROR] missing train/val jsonl after build: ${TRAIN_JSONL} / ${VAL_JSONL}" | tee -a "${LOG_FILE}"
  exit 1
fi

TRAIN_CMD=(
  python dpo_train.py
  --workspace_root "${WORKSPACE_ROOT}"
  --model_path "${MODEL_PATH}"
  --model_type "${MODEL_TYPE}"
  --adapters_path "${ADAPTER_PATH}"
  --ref_adapters_path "${REF_ADAPTERS_PATH}"
  --train_dataset "${TRAIN_JSONL}"
  --val_dataset "${VAL_JSONL}"
  --output_dir "${OUTPUT_DIR}"
  --cuda_devices "${CUDA_DEVICES}"
  --nproc_per_node "${NPROC_PER_NODE}"
  --max_length "${MAX_LENGTH}"
  --truncation_strategy "${TRUNCATION_STRATEGY}"
  --num_train_epochs "${NUM_TRAIN_EPOCHS}"
  --learning_rate "${LEARNING_RATE}"
  --lora_rank "${LORA_RANK}"
  --lora_alpha "${LORA_ALPHA}"
  --per_device_train_batch_size "${BATCH_SIZE}"
  --per_device_eval_batch_size "${BATCH_SIZE}"
  --gradient_accumulation_steps "${GRAD_ACCUM}"
  --torch_dtype "${TORCH_DTYPE}"
  --dataloader_num_workers "${DATALOADER_WORKERS}"
  --dataset_num_proc "${DATASET_NUM_PROC}"
  --eval_steps "${EVAL_STEPS}"
  --save_steps "${SAVE_STEPS}"
  --beta "${BETA}"
  --rpo_alpha "${RPO_ALPHA}"
  --warmup_ratio "${WARMUP_RATIO:-0.05}"
)
if [[ -n "${EARLY_STOP_INTERVAL}" ]]; then
  TRAIN_CMD+=(--early_stop_interval "${EARLY_STOP_INTERVAL}")
fi
if [[ -n "${DEEPSPEED}" ]]; then
  TRAIN_CMD+=(--deepspeed "${DEEPSPEED}")
fi

echo "[INFO] launching hospital vanilla-DPO train: ${TRAIN_CMD[*]}" | tee -a "${LOG_FILE}"
nohup "${TRAIN_CMD[@]}" >> "${LOG_FILE}" 2>&1 &
PID=$!
echo "[INFO] started background job pid=${PID}, log=${LOG_FILE}" | tee -a "${LOG_FILE}"
