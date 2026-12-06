#!/usr/bin/env bash
set -euo pipefail

# Qwen2-VL hospital-split training (same split as the LLaVA manuscript run):
#   train/val = Henan + HenanSCLC pooled 4:1 (in-domain, val for early stopping)
#   test      = ZJH only -> separate OOD file, never used for training
# IMPORTANT: use truncation_strategy=delete for Qwen2-VL.
# truncation=right desyncs image_grid_thw vs tokens and crashes in get_rope_index:
#   RuntimeError: shape mismatch ... [3, 144] ... [3, 5661]
# Last good run (v0-20260730) used truncation_strategy=delete, max_length=4096.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${WORKSPACE_ROOT}"
export PYTHONPATH="${WORKSPACE_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
DATASET_ROOT="${WORKSPACE_ROOT}/dataset/Original"
BACKBONE="qwen2vl"
MODEL_PATH="${WORKSPACE_ROOT}/model/Qwen2-VL-7B-Instruct"
CUDA_DEVICES="0,1,2,3"
NPROC_PER_NODE="4"
MAX_LENGTH="6048"
MAX_SLICES="${MAX_SLICES:-6}"
MAX_SLICES_TEST="${MAX_SLICES_TEST:-6}"
TRUNCATION_STRATEGY="delete"
NUM_TRAIN_EPOCHS="15"
LEARNING_RATE="1e-4"
LORA_RANK="8"
LORA_ALPHA="16"
BATCH_SIZE="1"
GRAD_ACCUM="8"
EVAL_STEPS="10"
SAVE_STEPS="10"
# ms-swift early stop: stop after N consecutive saves without best_metric improvement.
# Keep EVAL_STEPS == SAVE_STEPS. EARLY_STOP_INTERVAL=5 => ~50 steps patience.
EARLY_STOP_INTERVAL="5"
TORCH_DTYPE="float16"
DEEPSPEED="zero3"
TRAIN_HOSPITALS="${TRAIN_HOSPITALS:-Henan,HenanSCLC}"
TEST_HOSPITALS="${TEST_HOSPITALS:-ZJH}"
OUTPUT_DIR="${OUTPUT_DIR:-${WORKSPACE_ROOT}/Result/Qwen2-VL/train_run_hospital}"
SKIP_PREPROCESS="${SKIP_PREPROCESS:-0}"
LOG_DIR="${WORKSPACE_ROOT}/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/qwen2vl_train_hospital_$(date +%Y%m%d_%H%M%S).log"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_CUDNN_V8_API_DISABLED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MASTER_PORT="${MASTER_PORT:-29502}"
DATALOADER_WORKERS="0"
DATASET_NUM_PROC="1"

cat > "${LOG_FILE}" <<EOF
[INFO] workspace_root=${WORKSPACE_ROOT}
[INFO] dataset_root=${DATASET_ROOT}
[INFO] train_hospitals=${TRAIN_HOSPITALS}
[INFO] test_hospitals=${TEST_HOSPITALS} (OOD, not for training)
[INFO] train_json=$(dirname "${DATASET_ROOT}")/dataset_outputs/train/QAtrain_hospital_slice_${MAX_SLICES}.json
[INFO] val_json=$(dirname "${DATASET_ROOT}")/dataset_outputs/train/QAval_hospital_slice_${MAX_SLICES_TEST}.json
[INFO] ood_test_json=$(dirname "${DATASET_ROOT}")/dataset_outputs/train/QAtest_hospital_slice_${MAX_SLICES_TEST}.json
[INFO] backbone=${BACKBONE}
[INFO] model_path=${MODEL_PATH}
[INFO] cuda_devices=${CUDA_DEVICES}
[INFO] nproc_per_node=${NPROC_PER_NODE}
[INFO] master_port=${MASTER_PORT}
[INFO] max_length=${MAX_LENGTH}
[INFO] max_slices=${MAX_SLICES}
[INFO] max_slices_test=${MAX_SLICES_TEST}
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
  --truncation_strategy "${TRUNCATION_STRATEGY}"
  --train_hospitals "${TRAIN_HOSPITALS}"
  --test_hospitals "${TEST_HOSPITALS}"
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
