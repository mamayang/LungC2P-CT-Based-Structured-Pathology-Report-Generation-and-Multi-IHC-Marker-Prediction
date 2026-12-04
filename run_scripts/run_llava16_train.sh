#!/usr/bin/env bash
set -euo pipefail

# LLaVA-1.6-Mistral-7B training launcher
# Same QAtest works for InternVL3 eval_loss; LLaVA anyres can still emit
# non-finite CE on some eval batches. Do NOT drop loss to None under DDP
# (hangs Val near the end). sitecustomize zeros non-finite eval losses;
# early stop uses token_acc. ZeRO-3 for 4-GPU memory; if eval hangs/nan, try DEEPSPEED="".

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${WORKSPACE_ROOT}"
export PYTHONPATH="${WORKSPACE_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
DATASET_ROOT="${WORKSPACE_ROOT}/dataset/Original"
BACKBONE="llava16"
MODEL_PATH="${WORKSPACE_ROOT}/model/llava-v1.6-mistral-7b-hf"
CUDA_DEVICES="0,1,2,3"
NPROC_PER_NODE="4"
MAX_LENGTH="10240"
MAX_SLICES="${MAX_SLICES:-6}"
MAX_SLICES_TEST="${MAX_SLICES_TEST:-6}"
TRUNCATION_STRATEGY="right"
NUM_TRAIN_EPOCHS="10"
LEARNING_RATE="1e-4"
LORA_RANK="8"
LORA_ALPHA="16"
BATCH_SIZE="1"
GRAD_ACCUM="8"
EVAL_STEPS="10"
SAVE_STEPS="10"
EARLY_STOP_INTERVAL="10"
# Set to "1" to skip NRRD slice extraction/resize and reuse Auto_preprocessed slices.
SKIP_PREPROCESS=""
TORCH_DTYPE="bfloat16"
DEEPSPEED="zero3"
OUTPUT_DIR="${WORKSPACE_ROOT}/Result/llava16/train_run"
LOG_DIR="${WORKSPACE_ROOT}/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/llava16_train_$(date +%Y%m%d_%H%M%S).log"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
# Avoid CUDA_LAUNCH_BLOCKING=1 here: slows Val a lot and masks real hangs.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_CUDNN_V8_API_DISABLED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_COMPILE_DISABLE=1
export TORCHDYNAMO_DISABLE=1
export MASTER_PORT="${MASTER_PORT:-29500}"
DATALOADER_WORKERS="0"
DATASET_NUM_PROC="1"

cat > "${LOG_FILE}" <<EOF
[INFO] workspace_root=${WORKSPACE_ROOT}
[INFO] dataset_root=${DATASET_ROOT}
[INFO] backbone=${BACKBONE}
[INFO] model_path=${MODEL_PATH}
[INFO] cuda_devices=${CUDA_DEVICES}
[INFO] nproc_per_node=${NPROC_PER_NODE}
[INFO] master_port=${MASTER_PORT}
[INFO] max_length=${MAX_LENGTH}
[INFO] max_slices=${MAX_SLICES}
[INFO] max_slices_test=${MAX_SLICES_TEST}
[INFO] train_json=dataset/dataset_outputs/train/QAdata_slice_${MAX_SLICES}.json
[INFO] val_json=dataset/dataset_outputs/train/QAtest_slice_${MAX_SLICES_TEST}.json
[INFO] truncation_strategy=${TRUNCATION_STRATEGY}
[INFO] num_train_epochs=${NUM_TRAIN_EPOCHS}
[INFO] learning_rate=${LEARNING_RATE}
[INFO] lora_rank=${LORA_RANK}
[INFO] lora_alpha=${LORA_ALPHA}
[INFO] batch_size=${BATCH_SIZE}
[INFO] grad_accum=${GRAD_ACCUM}
[INFO] torch_dtype=${TORCH_DTYPE}
[INFO] deepspeed=${DEEPSPEED:-none}
[INFO] dataloader_num_workers=${DATALOADER_WORKERS}
[INFO] eval_steps=${EVAL_STEPS}
[INFO] save_steps=${SAVE_STEPS}
[INFO] early_stop_interval=${EARLY_STOP_INTERVAL}
[INFO] skip_preprocess=${SKIP_PREPROCESS:-0}
[INFO] output_dir=${OUTPUT_DIR}
[INFO] start_time=$(date '+%Y-%m-%d %H:%M:%S')
EOF

CMD=(
  python -m cli
  --dataset_root "${DATASET_ROOT}"
  --workspace_root "${WORKSPACE_ROOT}"
  --backbone "${BACKBONE}"
  --model_path "${MODEL_PATH}"
  --cuda_devices "${CUDA_DEVICES}"
  --nproc_per_node "${NPROC_PER_NODE}"
  --max_length "${MAX_LENGTH}"
  --max_slices "${MAX_SLICES}"
  --max_slices_test "${MAX_SLICES_TEST}"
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
  --output_dir "${OUTPUT_DIR}"
)
if [[ -n "${SKIP_PREPROCESS}" && "${SKIP_PREPROCESS}" != "0" ]]; then
  CMD+=(--skip_preprocess)
fi
if [[ -n "${EARLY_STOP_INTERVAL}" ]]; then
  CMD+=(--early_stop_interval "${EARLY_STOP_INTERVAL}")
fi
if [[ -n "${DEEPSPEED}" ]]; then
  CMD+=(--deepspeed "${DEEPSPEED}")
fi

nohup "${CMD[@]}" >> "${LOG_FILE}" 2>&1 &

PID=$!
echo "[INFO] started background job pid=${PID}, log=${LOG_FILE}" >> "${LOG_FILE}"
echo "[INFO] started background job pid=${PID}, log=${LOG_FILE}"
