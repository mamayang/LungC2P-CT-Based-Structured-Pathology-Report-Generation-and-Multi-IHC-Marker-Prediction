#!/usr/bin/env bash
set -euo pipefail

# LLaVA-1.6 hospital-split training:
#   train/val = Henan + HenanSCLC pooled 4:1 (in-domain, val for early stopping)
#   test      = Nanfang only -> separate OOD file, never used for training
#
# Usage:
#   bash run_scripts/run_llava16_train_Manuscript.sh
#   TRAIN_HOSPITALS="Henan,HenanSCLC" TEST_HOSPITALS="Nanfang" bash run_scripts/run_llava16_train_Manuscript.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${WORKSPACE_ROOT}"
export PYTHONPATH="${WORKSPACE_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
DATASET_ROOT="${DATASET_ROOT:-${WORKSPACE_ROOT}/dataset/Original}"
BACKBONE="llava16"
MODEL_PATH="${MODEL_PATH:-${WORKSPACE_ROOT}/model/llava-v1.6-mistral-7b-hf}"
CUDA_DEVICES="${CUDA_DEVICES:-0,1,2,3}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
MAX_LENGTH="${MAX_LENGTH:-10240}"
MAX_SLICES_TRAIN="${MAX_SLICES_TRAIN:-7}"
MAX_SLICES_VAL="${MAX_SLICES_VAL:-7}"
MAX_SLICES="${MAX_SLICES:-${MAX_SLICES_TRAIN}}"
MAX_SLICES_TEST="${MAX_SLICES_TEST:-${MAX_SLICES_VAL}}"
TRUNCATION_STRATEGY="right"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-3}"
LEARNING_RATE="1e-4"
LORA_RANK="8"
LORA_ALPHA="16"
BATCH_SIZE="1"
GRAD_ACCUM="8"
EVAL_STEPS="10"
SAVE_STEPS="10"
EARLY_STOP_INTERVAL="10"
SKIP_PREPROCESS=""
TORCH_DTYPE="bfloat16"
DEEPSPEED="zero3"
TRAIN_HOSPITALS="${TRAIN_HOSPITALS:-Henan,HenanSCLC}"
TEST_HOSPITALS="${TEST_HOSPITALS:-Nanfang}"
OUTPUT_DIR="${OUTPUT_DIR:-${WORKSPACE_ROOT}/Result/llava16/train_run_hospital}"
LOG_DIR="${WORKSPACE_ROOT}/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/llava16_train_hospital_$(date +%Y%m%d_%H%M%S).log"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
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
[INFO] train_hospitals=${TRAIN_HOSPITALS}
[INFO] test_hospitals=${TEST_HOSPITALS} (OOD, not for training)
[INFO] train_json=dataset/dataset_outputs/train/QAtrain_hospital_slice_${MAX_SLICES_TRAIN}.json
[INFO] val_json=dataset/dataset_outputs/train/QAval_hospital_slice_${MAX_SLICES_VAL}.json
[INFO] ood_test_json=dataset/dataset_outputs/train/QAtest_hospital_slice_${MAX_SLICES_TEST}.json
[INFO] num_train_epochs=${NUM_TRAIN_EPOCHS}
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
