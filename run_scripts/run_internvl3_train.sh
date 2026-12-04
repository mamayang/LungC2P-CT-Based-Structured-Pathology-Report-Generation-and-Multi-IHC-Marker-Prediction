#!/usr/bin/env bash
set -euo pipefail

# InternVL3-8B training launcher
# Edit the values below as needed.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${WORKSPACE_ROOT}"
export PYTHONPATH="${WORKSPACE_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
DATASET_ROOT="${WORKSPACE_ROOT}/dataset/Original"
BACKBONE="internvl3"
MODEL_PATH="${WORKSPACE_ROOT}/model/InternVL3-8B"
CUDA_DEVICES="0,1,2,3"
NPROC_PER_NODE="4"
MAX_LENGTH="8200"
# Fewer slices → fewer visual tokens; helps curb memorization on small data.
MAX_SLICES="${MAX_SLICES:-4}"
MAX_SLICES_TEST="${MAX_SLICES_TEST:-4}"
# Anti-overfit: shorter run, lower LR/LoRA capacity, denser eval + tighter early stop.
NUM_TRAIN_EPOCHS="4"
LEARNING_RATE="1e-4"
LORA_RANK="8"
LORA_ALPHA="16"
BATCH_SIZE="1"
GRAD_ACCUM="8"
EVAL_STEPS="10"
SAVE_STEPS="10"
# ms-swift official early stop (--early_stop_interval): stop after N consecutive
# saves without best_metric improvement. Keep EVAL_STEPS == SAVE_STEPS.
# With SAVE_STEPS=10 and EARLY_STOP_INTERVAL=4 => ~40 steps patience.
EARLY_STOP_INTERVAL="4"
# freeze_vit=True (core internvl3 profile) + DeepSpeed can hit:
#   ValueError: zip() argument 2 is longer than argument 1
# Keep ZeRO off for this anti-overfit setup; set zero2/zero3 only after verifying.
DEEPSPEED=""
OUTPUT_DIR="${WORKSPACE_ROOT}/Result/InternVL3/train_run"
SKIP_PREPROCESS="${SKIP_PREPROCESS:-0}"
LOG_DIR="${WORKSPACE_ROOT}/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/internvl3_train_$(date +%Y%m%d_%H%M%S).log"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_CUDNN_V8_API_DISABLED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# LLaVA uses 29500 on this machine; keep InternVL on a different port.
export MASTER_PORT="${MASTER_PORT:-29501}"
DATALOADER_WORKERS="0"
DATASET_NUM_PROC="1"

cat > "${LOG_FILE}" <<EOF
[INFO] workspace_root=${WORKSPACE_ROOT}
[INFO] dataset_root=${DATASET_ROOT}
[INFO] train_json=$(dirname "${DATASET_ROOT}")/dataset_outputs/train/QAdata_slice_${MAX_SLICES}.json
[INFO] val_json=$(dirname "${DATASET_ROOT}")/dataset_outputs/train/QAtest_slice_${MAX_SLICES_TEST}.json
[INFO] backbone=${BACKBONE}
[INFO] model_path=${MODEL_PATH}
[INFO] cuda_devices=${CUDA_DEVICES}
[INFO] nproc_per_node=${NPROC_PER_NODE}
[INFO] master_port=${MASTER_PORT}
[INFO] max_length=${MAX_LENGTH}
[INFO] max_slices=${MAX_SLICES}
[INFO] max_slices_test=${MAX_SLICES_TEST}
[INFO] num_train_epochs=${NUM_TRAIN_EPOCHS}
[INFO] learning_rate=${LEARNING_RATE}
[INFO] lora_rank=${LORA_RANK}
[INFO] lora_alpha=${LORA_ALPHA}
[INFO] batch_size=${BATCH_SIZE}
[INFO] grad_accum=${GRAD_ACCUM}
[INFO] deepspeed=${DEEPSPEED:-none}
[INFO] dataloader_num_workers=${DATALOADER_WORKERS}
[INFO] eval_steps=${EVAL_STEPS}
[INFO] save_steps=${SAVE_STEPS}
[INFO] early_stop_interval=${EARLY_STOP_INTERVAL}
[INFO] skip_preprocess=${SKIP_PREPROCESS}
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
  --num_train_epochs "${NUM_TRAIN_EPOCHS}"
  --learning_rate "${LEARNING_RATE}"
  --lora_rank "${LORA_RANK}"
  --lora_alpha "${LORA_ALPHA}"
  --per_device_train_batch_size "${BATCH_SIZE}"
  --per_device_eval_batch_size "${BATCH_SIZE}"
  --gradient_accumulation_steps "${GRAD_ACCUM}"
  --dataloader_num_workers "${DATALOADER_WORKERS}"
  --dataset_num_proc "${DATASET_NUM_PROC}"
  --eval_steps "${EVAL_STEPS}"
  --save_steps "${SAVE_STEPS}"
  --output_dir "${OUTPUT_DIR}"
)
if [[ -n "${EARLY_STOP_INTERVAL}" ]]; then
  CMD+=(--early_stop_interval "${EARLY_STOP_INTERVAL}")
fi
if [[ -n "${DEEPSPEED}" ]]; then
  CMD+=(--deepspeed "${DEEPSPEED}")
fi
if [[ "${SKIP_PREPROCESS}" == "1" ]]; then
  CMD+=(--skip_preprocess)
fi

nohup "${CMD[@]}" >> "${LOG_FILE}" 2>&1 &

PID=$!
echo "[INFO] started background job pid=${PID}, log=${LOG_FILE}" >> "${LOG_FILE}"
echo "[INFO] started background job pid=${PID}, log=${LOG_FILE}"
