  #!/usr/bin/env bash
  if [ -z "${BASH_VERSION:-}" ]; then
    exec /usr/bin/env bash "$0" "$@"
  fi
  set -euo pipefail

  # AW-DPO launcher (spec: AW_DPO_implementation_specification.pdf).
  # Mirrors run_llava16_dpo_train.sh, then runs the epoch loop:
  #   epoch t: export dataset-level normalized pair weights for P,
  #            train one epoch of pair-weighted sequence DPO,
  #            accumulate detached field losses,
  #            update field weights for epoch t+1 (clip raw [0.3,1.5], mean-one).
  #
  # Usage:
  #   bash run_aw_dpo_train.sh
  #   AW_MAX_SAMPLES=50 AW_NUM_EPOCHS=2 bash run_aw_dpo_train.sh   # smoke test

  WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  cd "${WORKSPACE_ROOT}"
  export PYTHONPATH="${WORKSPACE_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

  BACKBONE="llava16"
  MODEL_PATH="${MODEL_PATH:-${WORKSPACE_ROOT}/model/llava-v1.6-mistral-7b-hf}"
  MODEL_TYPE="${MODEL_TYPE:-llava1_6_mistral_hf}"
  MAX_SLICES="${MAX_SLICES:-7}"

  PREFERENCE_XLSX="${PREFERENCE_XLSX:-${WORKSPACE_ROOT}/Result/llava16/eval_run/llava16_eval_max_slice_${MAX_SLICES}_zero3.jsonl.xlsx}"
  XLSX_SHEET="${XLSX_SHEET:-Case Detail}"
  IMAGES_JSONL="${IMAGES_JSONL:-${WORKSPACE_ROOT}/Result/llava16/eval_run/llava16_eval_max_slice_${MAX_SLICES}_zero3.jsonl}"

  ADAPTER_SLICES="${ADAPTER_SLICES:-6}"
  ADAPTER_PATH="${ADAPTER_PATH:-${WORKSPACE_ROOT}/Result/llava16/train_run/llava16_train_max_slice_${ADAPTER_SLICES}_zero3/checkpoint-120}"
  REF_ADAPTERS_PATH="${REF_ADAPTERS_PATH:-${ADAPTER_PATH}}"

  AW_DATA_DIR="${AW_DATA_DIR:-${WORKSPACE_ROOT}/dataset/dataset_outputs/aw_dpo}"
  AW_TRAIN_JSONL="${AW_TRAIN_JSONL:-${AW_DATA_DIR}/aw_dpo_train_max_slice_${MAX_SLICES}.jsonl}"
  AW_VAL_JSONL="${AW_VAL_JSONL:-${AW_DATA_DIR}/aw_dpo_val_max_slice_${MAX_SLICES}.jsonl}"
  OUTPUT_DIR="${OUTPUT_DIR:-${WORKSPACE_ROOT}/Result/llava16/aw_dpo_run/aw_dpo_max_slice_${MAX_SLICES}}"

  AW_FIELD_ORDER="${AW_FIELD_ORDER:-Cancer type,Invasion,Differentiation,Growth patterns,Immunohistochemistry}"
  AW_PRIOR_JSON="${AW_PRIOR_JSON:-}"
  AW_ALPHA="${AW_ALPHA:-0.5}"
  AW_BETA="${AW_BETA:-0.1}"
  AW_CLIP_MIN="${AW_CLIP_MIN:-0.3}"
  AW_CLIP_MAX="${AW_CLIP_MAX:-1.5}"
  AW_NUM_EPOCHS="${AW_NUM_EPOCHS:-3}"
  AW_RESUME_WEIGHTS="${AW_RESUME_WEIGHTS:-}"
  AW_PROBE_MAX_SAMPLES="${AW_PROBE_MAX_SAMPLES:-0}"
  AW_PROBE_DEVICE="${AW_PROBE_DEVICE:-cuda:0}"
  AW_WEIGHTING="${AW_WEIGHTING:-direct}"

  CUDA_DEVICES="${CUDA_DEVICES:-0,1,2}"
  NPROC_PER_NODE="${NPROC_PER_NODE:-3}"
  MAX_LENGTH="${MAX_LENGTH:-6144}"
  LEARNING_RATE="${LEARNING_RATE:-1e-5}"
  LORA_RANK="${LORA_RANK:-8}"
  LORA_ALPHA="${LORA_ALPHA:-16}"
  BATCH_SIZE="${BATCH_SIZE:-1}"
  GRAD_ACCUM="${GRAD_ACCUM:-8}"
  TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
  DEEPSPEED="${DEEPSPEED:-zero3}"
  VAL_RATIO="${VAL_RATIO:-0.2}"
  AW_MAX_SAMPLES="${AW_MAX_SAMPLES:-0}"
  SEED="${SEED:-42}"
  SKIP_BUILD="${SKIP_BUILD:-0}"

  LOG_DIR="${WORKSPACE_ROOT}/logs"
  mkdir -p "${LOG_DIR}" "${AW_DATA_DIR}" "${OUTPUT_DIR}"
  LOG_FILE="${LOG_DIR}/aw_dpo_$(date +%Y%m%d_%H%M%S).log"

  export PYTHONUNBUFFERED=1
  export OMP_NUM_THREADS=1
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

  echo "[INFO] workspace_root=${WORKSPACE_ROOT}" | tee "${LOG_FILE}"
  echo "[INFO] adapters=${ADAPTER_PATH} ref=${REF_ADAPTERS_PATH}" | tee -a "${LOG_FILE}"
  echo "[INFO] preference_xlsx=${PREFERENCE_XLSX}" | tee -a "${LOG_FILE}"
  echo "[INFO] aw_field_order=${AW_FIELD_ORDER} alpha=${AW_ALPHA} beta=${AW_BETA} clip=[${AW_CLIP_MIN},${AW_CLIP_MAX}] epochs=${AW_NUM_EPOCHS}" | tee -a "${LOG_FILE}"

  if [[ ! -e "${ADAPTER_PATH}" ]]; then echo "[ERROR] ADAPTER_PATH missing: ${ADAPTER_PATH}" | tee -a "${LOG_FILE}"; exit 1; fi
  if [[ ! -d "${MODEL_PATH}" ]]; then echo "[ERROR] MODEL_PATH missing: ${MODEL_PATH}" | tee -a "${LOG_FILE}"; exit 1; fi

  if [[ "${SKIP_BUILD}" != "1" ]]; then
    BUILD_CMD=(python aw_dpo_dataset_builder.py --workspace_root "${WORKSPACE_ROOT}"
      --output_dir "${AW_DATA_DIR}" --max_slices "${MAX_SLICES}" --val_ratio "${VAL_RATIO}"
      --seed "${SEED}" --input_xlsx "${PREFERENCE_XLSX}" --xlsx_sheet "${XLSX_SHEET}"
      --images_jsonl "${IMAGES_JSONL}" --field_order "${AW_FIELD_ORDER}"
      --train_name "$(basename "${AW_TRAIN_JSONL}")" --val_name "$(basename "${AW_VAL_JSONL}")")
    if [[ "${AW_MAX_SAMPLES}" != "0" ]]; then BUILD_CMD+=(--max_samples "${AW_MAX_SAMPLES}"); fi
    echo "[INFO] building AW-DPO dataset..." | tee -a "${LOG_FILE}"
    "${BUILD_CMD[@]}" 2>&1 | tee -a "${LOG_FILE}"
  fi

  EPOCH_CMD=(python aw_dpo_train.py --workspace_root "${WORKSPACE_ROOT}"
    --model_path "${MODEL_PATH}" --adapters_path "${ADAPTER_PATH}"
    --ref_adapters_path "${REF_ADAPTERS_PATH}" --train_dataset "${AW_TRAIN_JSONL}"
    --val_dataset "${AW_VAL_JSONL}" --output_dir "${OUTPUT_DIR}"
    --model_type "${MODEL_TYPE}" --torch_dtype "${TORCH_DTYPE}"
    --num_train_epochs "${AW_NUM_EPOCHS}" --learning_rate "${LEARNING_RATE}"
    --lora_rank "${LORA_RANK}" --lora_alpha "${LORA_ALPHA}"
    --per_device_train_batch_size "${BATCH_SIZE}" --per_device_eval_batch_size "${BATCH_SIZE}"
    --gradient_accumulation_steps "${GRAD_ACCUM}" --max_length "${MAX_LENGTH}"
    --cuda_devices "${CUDA_DEVICES}" --nproc_per_node "${NPROC_PER_NODE}"
    --beta "${AW_BETA}" --rpo_alpha 0
    --aw_field_order "${AW_FIELD_ORDER}" --aw_alpha "${AW_ALPHA}"
    --aw_clip_min "${AW_CLIP_MIN}" --aw_clip_max "${AW_CLIP_MAX}"
    --aw_probe_max_samples "${AW_PROBE_MAX_SAMPLES}" --aw_probe_device "${AW_PROBE_DEVICE}"
    --aw_weighting "${AW_WEIGHTING}")
  if [[ -n "${AW_PRIOR_JSON}" ]]; then EPOCH_CMD+=(--aw_prior_json "${AW_PRIOR_JSON}"); fi
  if [[ -n "${AW_RESUME_WEIGHTS}" ]]; then EPOCH_CMD+=(--aw_resume_weights "${AW_RESUME_WEIGHTS}"); fi
  if [[ -n "${DEEPSPEED}" ]]; then EPOCH_CMD+=(--deepspeed "${DEEPSPEED}"); fi

  echo "[INFO] launching AW-DPO: ${EPOCH_CMD[*]}" | tee -a "${LOG_FILE}"
  echo "[INFO] NOTE: Eq. S14 pair-weighted loss + in-forward detached field-loss accumulation" | tee -a "${LOG_FILE}"
  echo "[INFO] weight update are implemented in aw_dpo/custom_trainer.py + aw_dpo/epoch_runner.py;" | tee -a "${LOG_FILE}"
  echo "[INFO] AWDPOTrainer is registered automatically via sitecustomize.py." | tee -a "${LOG_FILE}"
  nohup "${EPOCH_CMD[@]}" >> "${LOG_FILE}" 2>&1 &
  PID=$!
  echo "[INFO] started background job pid=${PID}, log=${LOG_FILE}" | tee -a "${LOG_FILE}"
