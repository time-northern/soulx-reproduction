#!/bin/bash
#SBATCH -J soulx_easy_turn_eval
#SBATCH -p gpu_ai
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -G 1
#SBATCH -o easy_turn_compare_%J.out
#SBATCH -e easy_turn_compare_%J.out

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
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
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

CONDA_ENV_DIR="${CONDA_ENV_DIR:-${CONDA_PREFIX:-}}"
if [[ -z "$CONDA_ENV_DIR" ]]; then
  echo "Set CONDA_ENV_DIR or activate the soulx-duplug conda environment first."
  exit 2
fi
PYTHON="${PYTHON:-${CONDA_ENV_DIR}/bin/python}"
export PATH="${CONDA_ENV_DIR}/bin:${PATH}"
export LD_LIBRARY_PATH="${CONDA_ENV_DIR}/lib:${LD_LIBRARY_PATH:-}"

DATASET="${DATASET:-data/SoulX-Duplug-Eval}"
CONFIG_PATH="${CONFIG_PATH:-config/config_fisher_en.yaml}"
BASELINE_CKPT="${BASELINE_CKPT:-pretrained_models/SoulX-Duplug/SoulX-Duplug-0.6B-Bilingual.pth}"
AUGMENTED_CKPT="${AUGMENTED_CKPT:-}"
EVAL_BASELINE="${EVAL_BASELINE:-0}"
EVAL_AUGMENTED="${EVAL_AUGMENTED:-1}"
RUN_ID="${RUN_ID:-${SLURM_JOB_ID:-$(date '+%Y%m%d_%H%M%S')}}"
RESULT_DIR="${RESULT_DIR:-eval_outputs/easy_turn_compare_${RUN_ID}}"
TAIL_SEC="${TAIL_SEC:-0.0}"
LIMIT="${LIMIT:-0}"
MAX_PER_LABEL="${MAX_PER_LABEL:-0}"
SHUFFLE="${SHUFFLE:-0}"
SEED="${SEED:-42}"
GPU_MONITOR_INTERVAL="${GPU_MONITOR_INTERVAL:-180}"

if [[ "$EVAL_AUGMENTED" == "1" && -z "$AUGMENTED_CKPT" ]]; then
  echo "AUGMENTED_CKPT is required."
  echo "Find candidates with:"
  echo "  find exp_outputs/stage3_duplex_aug_continue -path '*/checkpoints/*.ckpt' -print"
  exit 1
fi

if [[ "$EVAL_BASELINE" == "1" ]]; then
  if [[ ! -f "$BASELINE_CKPT" ]]; then
    echo "missing_baseline_ckpt path=${BASELINE_CKPT}"
    exit 1
  fi
fi

if [[ "$EVAL_AUGMENTED" == "1" && ! -f "$AUGMENTED_CKPT" ]]; then
  echo "missing_augmented_ckpt path=${AUGMENTED_CKPT}"
  exit 1
fi

if [[ ! -e "$DATASET" ]]; then
  echo "missing_dataset path=${DATASET}"
  exit 1
fi

mkdir -p "$RESULT_DIR"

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

echo "DATASET=${DATASET}"
echo "CONFIG_PATH=${CONFIG_PATH}"
echo "BASELINE_CKPT=${BASELINE_CKPT}"
echo "AUGMENTED_CKPT=${AUGMENTED_CKPT}"
echo "EVAL_BASELINE=${EVAL_BASELINE}"
echo "EVAL_AUGMENTED=${EVAL_AUGMENTED}"
echo "RUN_ID=${RUN_ID}"
echo "RESULT_DIR=${RESULT_DIR}"
echo "TAIL_SEC=${TAIL_SEC}"
echo "LIMIT=${LIMIT}"
echo "MAX_PER_LABEL=${MAX_PER_LABEL}"
echo "SHUFFLE=${SHUFFLE}"
echo "SEED=${SEED}"
echo "PYTHONPATH=${PYTHONPATH}"

run_one() {
  local label="$1"
  local ckpt="$2"
  local out_json="${RESULT_DIR}/${label}_metrics.json"
  local out_jsonl="${RESULT_DIR}/${label}_predictions.jsonl"

  echo "===== easy_turn_eval_start label=${label} $(date '+%F %T') ====="
  "$PYTHON" -u scripts/eval_easy_turn_state.py \
    --dataset "$DATASET" \
    --config-path "$CONFIG_PATH" \
    --ckpt "$ckpt" \
    --output "$out_json" \
    --predictions "$out_jsonl" \
    --tail-sec "$TAIL_SEC" \
    --limit "$LIMIT" \
    --max-per-label "$MAX_PER_LABEL" \
    --seed "$SEED" \
    $(if [[ "$SHUFFLE" == "1" ]]; then echo "--shuffle"; fi)
  echo "===== easy_turn_eval_done label=${label} output=${out_json} $(date '+%F %T') ====="
}

if [[ "$EVAL_BASELINE" == "1" ]]; then
  run_one baseline "$BASELINE_CKPT"
else
  echo "skip_baseline_eval EVAL_BASELINE=${EVAL_BASELINE}"
fi
if [[ "$EVAL_AUGMENTED" == "1" ]]; then
  run_one augmented "$AUGMENTED_CKPT"
else
  echo "skip_augmented_eval EVAL_AUGMENTED=${EVAL_AUGMENTED}"
fi

echo "easy_turn_compare_done result_dir=${RESULT_DIR}"
