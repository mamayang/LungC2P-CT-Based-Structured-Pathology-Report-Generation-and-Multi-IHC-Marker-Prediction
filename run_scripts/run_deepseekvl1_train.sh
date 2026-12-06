#!/usr/bin/env bash
set -euo pipefail

# DeepSeek-VL-7B-Chat hospital-split training (same split as the LLaVA manuscript run):
#   train/val = Henan + HenanSCLC pooled 4:1 (in-domain, val for early stopping)
#   test      = ZJH only -> separate OOD file, never used for training
# Uses the same LungPathGPT cli pipeline as other VL backbones.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${WORKSPACE_ROOT}"
export PYTHONPATH="${WORKSPACE_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# Prefer the Conda runtime libraries over the system libstdc++ required by PyTorch.
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

DATASET_ROOT="${WORKSPACE_ROOT}/dataset/Original"
BACKBONE="deepseekvl"
MODEL_PATH="${WORKSPACE_ROOT}/model/deepseek-vl-7b-chat"
TARGET_SETTING="${TARGET_SETTING:-max_slice_4_zero2}"
CUDA_DEVICES="0,1"
NPROC_PER_NODE="2"
MAX_LENGTH="4096"
# DeepSeek-VL is image-token heavy; keep slice count moderate to avoid OOM/truncation.
MAX_SLICES="${MAX_SLICES:-4}"
MAX_SLICES_TEST="${MAX_SLICES_TEST:-4}"
TRUNCATION_STRATEGY="right"
NUM_TRAIN_EPOCHS="4"
LEARNING_RATE="1e-4"
LORA_RANK="8"
LORA_ALPHA="16"
BATCH_SIZE="1"
GRAD_ACCUM="8"
EVAL_STEPS="10"
SAVE_STEPS="10"
TORCH_DTYPE="float16"
# DeepSeek-VL does NOT support ZeRO-3 (ms-swift #1058): vision weights load as shape [0]
# and fail with MultiModalityCausalLM state_dict size mismatch. Use zero2 or no DS.
DEEPSPEED="zero2"
SKIP_PREPROCESS="${SKIP_PREPROCESS:-0}"
TRAIN_HOSPITALS="${TRAIN_HOSPITALS:-Henan,HenanSCLC}"
TEST_HOSPITALS="${TEST_HOSPITALS:-ZJH}"
OUTPUT_DIR="${OUTPUT_DIR:-${WORKSPACE_ROOT}/Result/deepseek-vl/train_run_hospital/deepseekvl_train_${TARGET_SETTING}}"
LOG_DIR="${WORKSPACE_ROOT}/logs"
mkdir -p "${LOG_DIR}" "${OUTPUT_DIR}"
LOG_FILE="${LOG_DIR}/deepseekvl_train_hospital_${TARGET_SETTING}.log"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export CUDA_LAUNCH_BLOCKING=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_CUDNN_V8_API_DISABLED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
DATALOADER_WORKERS="0"
DATASET_NUM_PROC="1"

PYTHON_BIN="$(command -v python)"
{
  echo "[INFO] workspace_root=${WORKSPACE_ROOT}"
  echo "[INFO] pwd=$(pwd)"
  echo "[INFO] python=${PYTHON_BIN}"
  echo "[INFO] which swift=$(command -v swift || true)"
  echo "[INFO] dataset_root=${DATASET_ROOT}"
  echo "[INFO] train_hospitals=${TRAIN_HOSPITALS}"
  echo "[INFO] test_hospitals=${TEST_HOSPITALS} (OOD, not for training)"
  echo "[INFO] train_json=$(dirname "${DATASET_ROOT}")/dataset_outputs/train/QAtrain_hospital_slice_${MAX_SLICES}.json"
  echo "[INFO] val_json=$(dirname "${DATASET_ROOT}")/dataset_outputs/train/QAval_hospital_slice_${MAX_SLICES_TEST}.json"
  echo "[INFO] ood_test_json=$(dirname "${DATASET_ROOT}")/dataset_outputs/train/QAtest_hospital_slice_${MAX_SLICES_TEST}.json"
  echo "[INFO] backbone=${BACKBONE}"
  echo "[INFO] target_setting=${TARGET_SETTING}"
  echo "[INFO] model_path=${MODEL_PATH}"
  echo "[INFO] cuda_devices=${CUDA_DEVICES}"
  echo "[INFO] nproc_per_node=${NPROC_PER_NODE}"
  echo "[INFO] max_length=${MAX_LENGTH}"
  echo "[INFO] max_slices=${MAX_SLICES}"
  echo "[INFO] max_slices_test=${MAX_SLICES_TEST}"
  echo "[INFO] truncation_strategy=${TRUNCATION_STRATEGY}"
  echo "[INFO] num_train_epochs=${NUM_TRAIN_EPOCHS}"
  echo "[INFO] learning_rate=${LEARNING_RATE}"
  echo "[INFO] lora_rank=${LORA_RANK}"
  echo "[INFO] lora_alpha=${LORA_ALPHA}"
  echo "[INFO] batch_size=${BATCH_SIZE}"
  echo "[INFO] grad_accum=${GRAD_ACCUM}"
  echo "[INFO] torch_dtype=${TORCH_DTYPE}"
  echo "[INFO] deepspeed=${DEEPSPEED:-none}"
  echo "[INFO] dataloader_num_workers=${DATALOADER_WORKERS}"
  echo "[INFO] eval_steps=${EVAL_STEPS}"
  echo "[INFO] save_steps=${SAVE_STEPS}"
  echo "[INFO] output_dir=${OUTPUT_DIR}"
  echo "[INFO] start_time=$(date '+%Y-%m-%d %H:%M:%S')"
} | tee "${LOG_FILE}"

# ---- preflight (fail fast with clear reason) ----
if [[ ! -f "${WORKSPACE_ROOT}/cli.py" ]]; then
  echo "[ERROR] cli.py not found in ${WORKSPACE_ROOT}" | tee -a "${LOG_FILE}"
  exit 1
fi
if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "[ERROR] model config missing: ${MODEL_PATH}/config.json" | tee -a "${LOG_FILE}"
  exit 1
fi
if [[ ! -d "${DATASET_ROOT}" ]]; then
  echo "[ERROR] dataset root missing: ${DATASET_ROOT}" | tee -a "${LOG_FILE}"
  exit 1
fi
if ! command -v swift >/dev/null 2>&1; then
  echo "[ERROR] swift not found. Activate env with ms-swift, e.g. conda activate For_CT2Path" | tee -a "${LOG_FILE}"
  exit 1
fi

# Ensure backbone profile exists in the synced core.py
python - <<'PY' 2>&1 | tee -a "${LOG_FILE}"
import sitecustomize  # noqa: F401
from core import BACKBONE_PROFILES
import torch
print("[INFO] torch_version=%s cuda=%s" % (torch.__version__, torch.cuda.is_available()))
assert "deepseekvl" in BACKBONE_PROFILES, (
    "backbone 'deepseekvl' missing in core.py; sync latest core.py to the server"
)
print("[INFO] backbone_ok=deepseekvl model_type=%s" % BACKBONE_PROFILES["deepseekvl"].model_type)
PY

CMD=(
  "${PYTHON_BIN}" -u "${WORKSPACE_ROOT}/cli.py"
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
if [[ -n "${DEEPSPEED}" ]]; then
  CMD+=(--deepspeed "${DEEPSPEED}")
fi
if [[ "${SKIP_PREPROCESS}" == "1" ]]; then
  CMD+=(--skip_preprocess)
fi

echo "[INFO] launch_cmd=${CMD[*]}" | tee -a "${LOG_FILE}"

nohup "${CMD[@]}" >> "${LOG_FILE}" 2>&1 &
PID=$!
echo "[INFO] started background job pid=${PID}, log=${LOG_FILE}" | tee -a "${LOG_FILE}"

# Detect instant crash (wrong env / missing backbone / import error)
sleep 5
if ! kill -0 "${PID}" 2>/dev/null; then
  echo "[ERROR] training process exited within 5s. Last log lines:" | tee -a "${LOG_FILE}"
  tail -n 80 "${LOG_FILE}" || true
  exit 1
fi

echo "[INFO] process still alive after 5s (pid=${PID})"
echo "[INFO] monitor: tail -f ${LOG_FILE}"
echo "[INFO] check gpu: nvidia-smi"
echo "[INFO] check proc: ps -fp ${PID}"
