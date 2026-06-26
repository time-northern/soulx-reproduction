#!/bin/bash
#SBATCH -J soulx_stage3
#SBATCH -p gpu_ai
#SBATCH -n 1
#SBATCH -c 12
#SBATCH -G 1
#SBATCH -o stage3_duplex_train_%J.out
#SBATCH -e stage3_duplex_train_%J.out

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"

if [[ -z "${SLURM_JOB_ID:-}" && "${USE_INTERACTIVE_SRUN:-1}" == "1" ]] && command -v srun >/dev/null 2>&1; then
  PARTITION="${PARTITION:-gpu_ai}"
  NTASKS="${NTASKS:-1}"
  CPUS_PER_TASK="${CPUS_PER_TASK:-12}"
  GPUS="${GPUS:-1}"
  printf -v PROJECT_ROOT_Q "%q" "$PROJECT_ROOT"
  exec srun \
    -p "$PARTITION" \
    -n "$NTASKS" \
    -c "$CPUS_PER_TASK" \
    -G "$GPUS" \
    --pty \
    bash -lc "cd ${PROJECT_ROOT_Q} && bash ./run_train_stage3_duplex.sh"
fi

cd "$PROJECT_ROOT"

if command -v module >/dev/null 2>&1; then
  module load cuda/12.1.0 || true
fi

export http_proxy="${http_proxy:-}"
export https_proxy="${https_proxy:-}"
export HTTP_PROXY="${HTTP_PROXY:-$http_proxy}"
export HTTPS_PROXY="${HTTPS_PROXY:-$https_proxy}"
export no_proxy="${no_proxy:-localhost,127.0.0.1,::1,192.168.0.0/16,172.16.0.0/12,10.0.0.0/8}"
export NO_PROXY="${NO_PROXY:-$no_proxy}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-12}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-12}}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

CONDA_ENV_DIR="${CONDA_ENV_DIR:-${CONDA_PREFIX:-}}"
if [[ -z "$CONDA_ENV_DIR" ]]; then
  echo "Set CONDA_ENV_DIR or activate the soulx-duplug conda environment first."
  exit 2
fi
PYTHON="${PYTHON:-${CONDA_ENV_DIR}/bin/python}"
export PATH="${CONDA_ENV_DIR}/bin:${PATH}"
export LD_LIBRARY_PATH="${CONDA_ENV_DIR}/lib:${LD_LIBRARY_PATH:-}"

CONFIG="${CONFIG:-configs/train_stage3_duplex.yaml}"
RAW_MANIFEST="${RAW_MANIFEST:-data/stage3/training_data/p1_manifest.jsonl}"
MANIFEST="${MANIFEST:-data/stage3/training_data/p1_manifest_augmented_weak.jsonl}"
INIT_CKPT_LORA="${INIT_CKPT_LORA:-pretrained_models/SoulX-Duplug/SoulX-Duplug-0.6B-Bilingual.pth}"
OUTPUT_DIR="${OUTPUT_DIR:-exp_outputs/stage3_duplex_default}"
GPU_MONITOR_INTERVAL="${GPU_MONITOR_INTERVAL:-240}"
AUGMENT_STAGE3="${AUGMENT_STAGE3:-1}"
FORCE_AUGMENT="${FORCE_AUGMENT:-0}"
AUGMENT_SEED="${AUGMENT_SEED:-42}"
AUGMENT_VARIANTS_PER_RECORD="${AUGMENT_VARIANTS_PER_RECORD:-1}"
AUGMENT_CONTEXT_MIX_PROB="${AUGMENT_CONTEXT_MIX_PROB:-0.10}"
AUGMENT_IDLE_DROP_PROB="${AUGMENT_IDLE_DROP_PROB:-0.02}"
AUGMENT_IDLE_DUPLICATE_PROB="${AUGMENT_IDLE_DUPLICATE_PROB:-0.02}"
OPTIMIZER="${OPTIMIZER:-}"
WEIGHT_DECAY="${WEIGHT_DECAY:-}"
MIN_LR="${MIN_LR:-}"
WARMUP_STEPS="${WARMUP_STEPS:-}"
VAL_CHECK_INTERVAL="${VAL_CHECK_INTERVAL:-}"
LIMIT_VAL_BATCHES="${LIMIT_VAL_BATCHES:-}"
LOG_EVERY_N_STEPS="${LOG_EVERY_N_STEPS:-}"
LORA_DROPOUT="${LORA_DROPOUT:-}"
TEXT_LOSS_RATE="${TEXT_LOSS_RATE:-}"
EOS_LOSS_RATE="${EOS_LOSS_RATE:-}"
IDLE_LOSS_RATE="${IDLE_LOSS_RATE:-}"
NONIDLE_LOSS_RATE="${NONIDLE_LOSS_RATE:-}"
USER_COMPLETE_LOSS_RATE="${USER_COMPLETE_LOSS_RATE:-}"
USER_INCOMPLETE_LOSS_RATE="${USER_INCOMPLETE_LOSS_RATE:-}"
USER_BACKCHANNEL_LOSS_RATE="${USER_BACKCHANNEL_LOSS_RATE:-}"

mkdir -p "$OUTPUT_DIR"

if [[ ! -f "$CONFIG" ]]; then
  echo "missing_config path=${CONFIG}"
  exit 1
fi

if [[ "$AUGMENT_STAGE3" == "1" ]]; then
  if [[ ! -f "$RAW_MANIFEST" ]]; then
    echo "missing_raw_manifest path=${RAW_MANIFEST}"
    exit 1
  fi
  if [[ "$FORCE_AUGMENT" == "1" || ! -f "$MANIFEST" || "$RAW_MANIFEST" -nt "$MANIFEST" ]]; then
    echo "===== augment_stage3_manifest $(date '+%F %T') ====="
    "$PYTHON" -u scripts/augment_stage3_manifest.py \
      --input "$RAW_MANIFEST" \
      --output "$MANIFEST" \
      --seed "$AUGMENT_SEED" \
      --variants-per-record "$AUGMENT_VARIANTS_PER_RECORD" \
      --context-mix-prob "$AUGMENT_CONTEXT_MIX_PROB" \
      --idle-drop-prob "$AUGMENT_IDLE_DROP_PROB" \
      --idle-duplicate-prob "$AUGMENT_IDLE_DUPLICATE_PROB"
  else
    echo "reuse_augmented_manifest path=${MANIFEST}"
  fi
else
  if [[ ! -f "$MANIFEST" ]]; then
    echo "missing_manifest path=${MANIFEST}"
    exit 1
  fi
fi

if [[ ! -f "$INIT_CKPT_LORA" ]]; then
  echo "missing_init_ckpt_lora path=${INIT_CKPT_LORA}"
  exit 1
fi

monitor_gpu() {
  while true; do
    echo "===== gpu_status $(date '+%F %T') ====="
    nvidia-smi || true
    sleep "$GPU_MONITOR_INTERVAL"
  done
}

monitor_gpu &
GPU_MONITOR_PID=$!

cleanup() {
  kill "$GPU_MONITOR_PID" >/dev/null 2>&1 || true
}
trap cleanup EXIT

"$PYTHON" -V
"$PYTHON" -c "import sys, torch; print(sys.executable); print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"

echo "===== train_config $(date '+%F %T') ====="
echo "PROJECT_ROOT=${PROJECT_ROOT}"
echo "CONFIG=${CONFIG}"
echo "RAW_MANIFEST=${RAW_MANIFEST}"
echo "MANIFEST=${MANIFEST}"
echo "INIT_CKPT_LORA=${INIT_CKPT_LORA}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "AUGMENT_STAGE3=${AUGMENT_STAGE3}"
echo "AUGMENT_VARIANTS_PER_RECORD=${AUGMENT_VARIANTS_PER_RECORD}"
echo "AUGMENT_CONTEXT_MIX_PROB=${AUGMENT_CONTEXT_MIX_PROB}"
echo "AUGMENT_IDLE_DROP_PROB=${AUGMENT_IDLE_DROP_PROB}"
echo "AUGMENT_IDLE_DUPLICATE_PROB=${AUGMENT_IDLE_DUPLICATE_PROB}"
echo "OPTIMIZER=${OPTIMIZER:-config_default}"
echo "WEIGHT_DECAY=${WEIGHT_DECAY:-config_default}"
echo "MIN_LR=${MIN_LR:-config_default}"
echo "WARMUP_STEPS=${WARMUP_STEPS:-config_default}"
echo "VAL_CHECK_INTERVAL=${VAL_CHECK_INTERVAL:-config_default}"
echo "LIMIT_VAL_BATCHES=${LIMIT_VAL_BATCHES:-config_default}"
echo "LOG_EVERY_N_STEPS=${LOG_EVERY_N_STEPS:-config_default}"
echo "LORA_DROPOUT=${LORA_DROPOUT:-config_default}"
echo "TEXT_LOSS_RATE=${TEXT_LOSS_RATE:-config_default}"
echo "EOS_LOSS_RATE=${EOS_LOSS_RATE:-config_default}"
echo "IDLE_LOSS_RATE=${IDLE_LOSS_RATE:-config_default}"
echo "NONIDLE_LOSS_RATE=${NONIDLE_LOSS_RATE:-config_default}"
echo "USER_COMPLETE_LOSS_RATE=${USER_COMPLETE_LOSS_RATE:-config_default}"
echo "USER_INCOMPLETE_LOSS_RATE=${USER_INCOMPLETE_LOSS_RATE:-config_default}"
echo "USER_BACKCHANNEL_LOSS_RATE=${USER_BACKCHANNEL_LOSS_RATE:-config_default}"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"
echo "SLURM_JOB_NODELIST=${SLURM_JOB_NODELIST:-}"
echo "SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
echo "GPU_MONITOR_INTERVAL=${GPU_MONITOR_INTERVAL}"
echo "PYTHONPATH=${PYTHONPATH}"

NUM_RECORDS="$(wc -l < "$MANIFEST")"
NUM_RECORDS="${NUM_RECORDS//[[:space:]]/}"
echo "NUM_RECORDS=${NUM_RECORDS}"
echo "Lightning metrics/checkpoints will be written under ${OUTPUT_DIR}"

TRAIN_ARGS=(
  --config "$CONFIG"
  dataset_config.train_data_path="$MANIFEST"
  model_config.init_ckpt_path_lora="$INIT_CKPT_LORA"
  train_config.default_root_dir="$OUTPUT_DIR"
)

if [[ -n "${TOTAL_STEPS:-}" ]]; then
  TRAIN_ARGS+=(train_config.total_steps="$TOTAL_STEPS")
fi
if [[ -n "${BATCH_SIZE:-}" ]]; then
  TRAIN_ARGS+=(dataset_config.batch_size="$BATCH_SIZE")
fi
if [[ -n "${ACCUMULATE_GRAD_BATCHES:-}" ]]; then
  TRAIN_ARGS+=(train_config.accumulate_grad_batches="$ACCUMULATE_GRAD_BATCHES")
fi
if [[ -n "${LEARNING_RATE:-}" ]]; then
  TRAIN_ARGS+=(train_config.learning_rate="$LEARNING_RATE")
fi
if [[ -n "${MAX_TOKEN_LENGTH:-}" ]]; then
  TRAIN_ARGS+=(dataset_config.max_token_length="$MAX_TOKEN_LENGTH")
fi
if [[ -n "${OPTIMIZER:-}" ]]; then
  TRAIN_ARGS+=(train_config.optimizer="$OPTIMIZER")
fi
if [[ -n "${WEIGHT_DECAY:-}" ]]; then
  TRAIN_ARGS+=(train_config.weight_decay="$WEIGHT_DECAY")
fi
if [[ -n "${MIN_LR:-}" ]]; then
  TRAIN_ARGS+=(train_config.min_lr="$MIN_LR")
fi
if [[ -n "${WARMUP_STEPS:-}" ]]; then
  TRAIN_ARGS+=(train_config.warmup_steps="$WARMUP_STEPS")
fi
if [[ -n "${VAL_CHECK_INTERVAL:-}" ]]; then
  TRAIN_ARGS+=(train_config.val_check_interval="$VAL_CHECK_INTERVAL")
fi
if [[ -n "${LIMIT_VAL_BATCHES:-}" ]]; then
  TRAIN_ARGS+=(train_config.limit_val_batches="$LIMIT_VAL_BATCHES")
fi
if [[ -n "${LOG_EVERY_N_STEPS:-}" ]]; then
  TRAIN_ARGS+=(train_config.log_every_n_steps="$LOG_EVERY_N_STEPS")
fi
if [[ -n "${LORA_DROPOUT:-}" ]]; then
  TRAIN_ARGS+=(model_config.lora_dropout="$LORA_DROPOUT")
fi
if [[ -n "${TEXT_LOSS_RATE:-}" ]]; then
  TRAIN_ARGS+=(train_config.text_loss_rate="$TEXT_LOSS_RATE")
fi
if [[ -n "${EOS_LOSS_RATE:-}" ]]; then
  TRAIN_ARGS+=(train_config.eos_loss_rate="$EOS_LOSS_RATE")
fi
if [[ -n "${IDLE_LOSS_RATE:-}" ]]; then
  TRAIN_ARGS+=(train_config.idle_loss_rate="$IDLE_LOSS_RATE")
fi
if [[ -n "${NONIDLE_LOSS_RATE:-}" ]]; then
  TRAIN_ARGS+=(train_config.nonidle_loss_rate="$NONIDLE_LOSS_RATE")
fi
if [[ -n "${USER_COMPLETE_LOSS_RATE:-}" ]]; then
  TRAIN_ARGS+=(train_config.user_complete_loss_rate="$USER_COMPLETE_LOSS_RATE")
fi
if [[ -n "${USER_INCOMPLETE_LOSS_RATE:-}" ]]; then
  TRAIN_ARGS+=(train_config.user_incomplete_loss_rate="$USER_INCOMPLETE_LOSS_RATE")
fi
if [[ -n "${USER_BACKCHANNEL_LOSS_RATE:-}" ]]; then
  TRAIN_ARGS+=(train_config.user_backchannel_loss_rate="$USER_BACKCHANNEL_LOSS_RATE")
fi

echo "===== train_module_check $(date '+%F %T') ====="
"$PYTHON" -u - <<'PY'
import importlib
import sys

module = importlib.import_module("train.train")
print(f"python_executable={sys.executable}", flush=True)
print(f"train_module_file={getattr(module, '__file__', '')}", flush=True)
print(f"train_main_present={hasattr(module, 'main')}", flush=True)
PY

TRAIN_CMD=(
  "$PYTHON"
  -u
  -c
  "import train.train as train_module; print(f'calling_train_main file={train_module.__file__}', flush=True); train_module.main()"
  "${TRAIN_ARGS[@]}"
)

printf 'TRAIN_CMD='
printf ' %q' "${TRAIN_CMD[@]}"
printf '\n'

echo "===== train_start $(date '+%F %T') ====="
set +e
"${TRAIN_CMD[@]}"
TRAIN_RC=$?
set -e
echo "TRAIN_RC=${TRAIN_RC}"
if [[ "$TRAIN_RC" != "0" ]]; then
  echo "train_failed rc=${TRAIN_RC}"
  exit "$TRAIN_RC"
fi
echo "===== train_done $(date '+%F %T') ====="
