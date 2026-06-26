#!/bin/bash
#SBATCH -J soulx_stage3_once
#SBATCH -p gpu_ai
#SBATCH -n 1
#SBATCH -c 12
#SBATCH -G 1
#SBATCH -o stage3_train_eval_%J.out
#SBATCH -e stage3_train_eval_%J.out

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
    bash -lc "cd ${PROJECT_ROOT_Q} && USE_INTERACTIVE_SRUN=0 bash ./run_stage3_train_eval_once.sh"
fi

cd "$PROJECT_ROOT"

CONDA_ENV_DIR="${CONDA_ENV_DIR:-${CONDA_PREFIX:-}}"
if [[ -z "$CONDA_ENV_DIR" ]]; then
  echo "Set CONDA_ENV_DIR or activate the soulx-duplug conda environment first."
  exit 2
fi
PYTHON="${PYTHON:-${CONDA_ENV_DIR}/bin/python}"
export PATH="${CONDA_ENV_DIR}/bin:${PATH}"
export LD_LIBRARY_PATH="${CONDA_ENV_DIR}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

RUN_NAME="${RUN_NAME:-manual_$(date '+%Y%m%d_%H%M%S')}"
RUN_ROOT="${RUN_ROOT:-exp_outputs/stage3_manual_runs/${RUN_NAME}}"
TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-${RUN_ROOT}/train}"
EVAL_RESULT_DIR="${EVAL_RESULT_DIR:-${RUN_ROOT}/eval}"
PARAM_LOG="${PARAM_LOG:-exp_outputs/stage3_manual_runs/manual_train_eval_runs.jsonl}"
PARAM_SNAPSHOT="${PARAM_SNAPSHOT:-${RUN_ROOT}/params.json}"

CONFIG="${CONFIG:-configs/train_stage3_duplex.yaml}"
SOURCE_MANIFEST="${SOURCE_MANIFEST:-${MANIFEST:-data/stage3/training_data/p1_manifest_augmented_weak.jsonl}}"
TRAIN_MAX_RECORDS="${TRAIN_MAX_RECORDS:-2000}"
TRAIN_SUBSET_SEED="${TRAIN_SUBSET_SEED:-42}"
TRAIN_SUBSET_SHUFFLE="${TRAIN_SUBSET_SHUFFLE:-1}"

INIT_CKPT_LORA="${INIT_CKPT_LORA:-pretrained_models/SoulX-Duplug/SoulX-Duplug-0.6B-Bilingual.pth}"
TOTAL_STEPS="${TOTAL_STEPS:-300}"
BATCH_SIZE="${BATCH_SIZE:-16}"
ACCUMULATE_GRAD_BATCHES="${ACCUMULATE_GRAD_BATCHES:-1}"
LEARNING_RATE="${LEARNING_RATE:-3e-6}"
MIN_LR="${MIN_LR:-3e-7}"
WARMUP_STEPS="${WARMUP_STEPS:-50}"
VAL_CHECK_INTERVAL="${VAL_CHECK_INTERVAL:-1}"
LIMIT_VAL_BATCHES="${LIMIT_VAL_BATCHES:-1.0}"
LOG_EVERY_N_STEPS="${LOG_EVERY_N_STEPS:-20}"
OPTIMIZER="${OPTIMIZER:-adamw}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"

TEXT_LOSS_RATE="${TEXT_LOSS_RATE:-0.3}"
EOS_LOSS_RATE="${EOS_LOSS_RATE:-0.5}"
IDLE_LOSS_RATE="${IDLE_LOSS_RATE:-0.2}"
NONIDLE_LOSS_RATE="${NONIDLE_LOSS_RATE:-0.2}"
USER_COMPLETE_LOSS_RATE="${USER_COMPLETE_LOSS_RATE:-3.0}"
USER_INCOMPLETE_LOSS_RATE="${USER_INCOMPLETE_LOSS_RATE:-1.0}"
USER_BACKCHANNEL_LOSS_RATE="${USER_BACKCHANNEL_LOSS_RATE:-1.0}"

EVAL_BASELINE="${EVAL_BASELINE:-0}"
EVAL_AUGMENTED="${EVAL_AUGMENTED:-1}"
RUN_EVAL="${RUN_EVAL:-0}"
TAIL_SEC="${TAIL_SEC:-0.0}"
EVAL_LIMIT="${EVAL_LIMIT:-0}"
EVAL_MAX_PER_LABEL="${EVAL_MAX_PER_LABEL:-50}"
EVAL_SHUFFLE="${EVAL_SHUFFLE:-1}"
EVAL_SEED="${EVAL_SEED:-42}"

mkdir -p "$RUN_ROOT" "$TRAIN_OUTPUT_DIR" "$EVAL_RESULT_DIR" "$(dirname "$PARAM_LOG")"

if [[ ! -f "$SOURCE_MANIFEST" ]]; then
  echo "missing_source_manifest path=${SOURCE_MANIFEST}"
  exit 1
fi

if [[ "$TRAIN_MAX_RECORDS" != "0" ]]; then
  MANIFEST="${RUN_ROOT}/train_subset_${TRAIN_MAX_RECORDS}.jsonl"
  export SOURCE_MANIFEST TRAIN_MAX_RECORDS TRAIN_SUBSET_SEED TRAIN_SUBSET_SHUFFLE MANIFEST
  "$PYTHON" - <<'PY'
import os
import random
from pathlib import Path

source = Path(os.environ["SOURCE_MANIFEST"])
target = Path(os.environ["MANIFEST"])
limit = int(os.environ["TRAIN_MAX_RECORDS"])
seed = int(os.environ["TRAIN_SUBSET_SEED"])
shuffle = os.environ.get("TRAIN_SUBSET_SHUFFLE", "1") == "1"

lines = [line for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
if shuffle:
    random.Random(seed).shuffle(lines)
selected = lines[:limit]
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text("\n".join(selected) + ("\n" if selected else ""), encoding="utf-8")
print(f"wrote_train_subset source={source} target={target} records={len(selected)}")
PY
else
  MANIFEST="$SOURCE_MANIFEST"
fi

export CONFIG MANIFEST INIT_CKPT_LORA
export OUTPUT_DIR="$TRAIN_OUTPUT_DIR"
export AUGMENT_STAGE3="${AUGMENT_STAGE3:-0}"
export TOTAL_STEPS BATCH_SIZE ACCUMULATE_GRAD_BATCHES LEARNING_RATE MIN_LR
export WARMUP_STEPS VAL_CHECK_INTERVAL LIMIT_VAL_BATCHES LOG_EVERY_N_STEPS
export OPTIMIZER WEIGHT_DECAY LORA_DROPOUT
export TEXT_LOSS_RATE EOS_LOSS_RATE IDLE_LOSS_RATE NONIDLE_LOSS_RATE
export USER_COMPLETE_LOSS_RATE USER_INCOMPLETE_LOSS_RATE USER_BACKCHANNEL_LOSS_RATE

write_run_record() {
  local status="$1"
  export RUN_STATUS="$status"
  export RUN_NAME RUN_ROOT TRAIN_OUTPUT_DIR EVAL_RESULT_DIR PARAM_LOG PARAM_SNAPSHOT
  export PROJECT_ROOT CONFIG SOURCE_MANIFEST MANIFEST TRAIN_MAX_RECORDS TRAIN_SUBSET_SEED TRAIN_SUBSET_SHUFFLE
  export INIT_CKPT_LORA TOTAL_STEPS BATCH_SIZE ACCUMULATE_GRAD_BATCHES LEARNING_RATE MIN_LR
  export WARMUP_STEPS VAL_CHECK_INTERVAL LIMIT_VAL_BATCHES LOG_EVERY_N_STEPS OPTIMIZER WEIGHT_DECAY LORA_DROPOUT
  export TEXT_LOSS_RATE EOS_LOSS_RATE IDLE_LOSS_RATE NONIDLE_LOSS_RATE
  export USER_COMPLETE_LOSS_RATE USER_INCOMPLETE_LOSS_RATE USER_BACKCHANNEL_LOSS_RATE
  export RUN_EVAL EVAL_BASELINE EVAL_AUGMENTED TAIL_SEC EVAL_LIMIT EVAL_MAX_PER_LABEL EVAL_SHUFFLE EVAL_SEED
  export CKPT_PATH="${CKPT_PATH:-}"
  "$PYTHON" - <<'PY'
import json
import os
from datetime import datetime, timezone
from pathlib import Path

keys = [
    "RUN_NAME", "RUN_ROOT", "TRAIN_OUTPUT_DIR", "EVAL_RESULT_DIR",
    "PROJECT_ROOT", "CONFIG", "SOURCE_MANIFEST", "MANIFEST",
    "TRAIN_MAX_RECORDS", "TRAIN_SUBSET_SEED", "TRAIN_SUBSET_SHUFFLE",
    "INIT_CKPT_LORA", "TOTAL_STEPS", "BATCH_SIZE", "ACCUMULATE_GRAD_BATCHES",
    "LEARNING_RATE", "MIN_LR", "WARMUP_STEPS", "VAL_CHECK_INTERVAL",
    "LIMIT_VAL_BATCHES", "LOG_EVERY_N_STEPS", "OPTIMIZER", "WEIGHT_DECAY", "LORA_DROPOUT",
    "TEXT_LOSS_RATE", "EOS_LOSS_RATE", "IDLE_LOSS_RATE", "NONIDLE_LOSS_RATE",
    "USER_COMPLETE_LOSS_RATE", "USER_INCOMPLETE_LOSS_RATE",
        "USER_BACKCHANNEL_LOSS_RATE", "EVAL_BASELINE", "EVAL_AUGMENTED",
        "RUN_EVAL", "TAIL_SEC", "EVAL_LIMIT", "EVAL_MAX_PER_LABEL", "EVAL_SHUFFLE",
    "EVAL_SEED", "CKPT_PATH",
]
record = {key.lower(): os.environ.get(key, "") for key in keys}
record["status"] = os.environ["RUN_STATUS"]
record["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
record["slurm_job_id"] = os.environ.get("SLURM_JOB_ID", "")

metrics_path = Path(os.environ["EVAL_RESULT_DIR"]) / "augmented_metrics.json"
if metrics_path.exists():
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics = data.get("metrics_by_decision_mode", {}).get("system_speak", data)
    for name in (
        "accuracy", "acc_complete", "acc_incomplete", "avg_acc",
        "precision_complete", "recall_complete", "f1_complete",
        "false_speak_rate_on_incomplete",
    ):
        if name in metrics:
            record[name] = metrics[name]

snapshot_path = Path(os.environ["PARAM_SNAPSHOT"])
snapshot_path.parent.mkdir(parents=True, exist_ok=True)
snapshot_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

log_path = Path(os.environ["PARAM_LOG"])
log_path.parent.mkdir(parents=True, exist_ok=True)
with log_path.open("a", encoding="utf-8") as f:
    f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

print(f"wrote_run_record status={record['status']} snapshot={snapshot_path} log={log_path}")
PY
}

write_run_record "start"

echo "===== train_eval_once_train_start $(date '+%F %T') run=${RUN_NAME} ====="
USE_INTERACTIVE_SRUN=0 bash run_train_stage3_duplex.sh
echo "===== train_eval_once_train_done $(date '+%F %T') run=${RUN_NAME} ====="

CKPT_PATH="$("$PYTHON" - <<'PY'
from pathlib import Path
import os

root = Path(os.environ["TRAIN_OUTPUT_DIR"])
last = list(root.rglob("last.ckpt"))
if last:
    print(max(last, key=lambda p: p.stat().st_mtime))
else:
    ckpts = list(root.rglob("*.ckpt"))
    if not ckpts:
        print(f"checkpoint_search_root={root}", flush=True)
        if root.exists():
            preview = sorted(root.rglob("*"), key=lambda p: str(p))[:80]
            for path in preview:
                kind = "dir" if path.is_dir() else "file"
                print(f"checkpoint_search_entry type={kind} path={path}", flush=True)
        raise SystemExit(f"no checkpoint found under {root}")
    print(max(ckpts, key=lambda p: p.stat().st_mtime))
PY
)"
export CKPT_PATH
write_run_record "train_done"

if [[ "$RUN_EVAL" == "1" ]]; then
  if [[ ! -f run_easy_turn_compare.sh ]]; then
    echo "RUN_EVAL=1 but run_easy_turn_compare.sh is not present in this minimal release."
    exit 2
  fi
  export AUGMENTED_CKPT="$CKPT_PATH"
  export RESULT_DIR="$EVAL_RESULT_DIR"
  export EVAL_BASELINE EVAL_AUGMENTED TAIL_SEC
  export LIMIT="$EVAL_LIMIT"
  export MAX_PER_LABEL="$EVAL_MAX_PER_LABEL"
  export SHUFFLE="$EVAL_SHUFFLE"
  export SEED="$EVAL_SEED"

  echo "===== train_eval_once_eval_start $(date '+%F %T') ckpt=${CKPT_PATH} ====="
  bash run_easy_turn_compare.sh
  echo "===== train_eval_once_eval_done $(date '+%F %T') result_dir=${EVAL_RESULT_DIR} ====="
  write_run_record "eval_done"
else
  echo "skip_eval RUN_EVAL=${RUN_EVAL}; set RUN_EVAL=1 and provide run_easy_turn_compare.sh to run evaluation."
  write_run_record "train_done_skip_eval"
fi

echo "train_eval_once_done run=${RUN_NAME} ckpt=${CKPT_PATH} result_dir=${EVAL_RESULT_DIR} params=${PARAM_SNAPSHOT} log=${PARAM_LOG}"
