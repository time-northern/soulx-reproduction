# SoulX-Duplug Stage-3 Training Scripts

Minimal script-only release for the third-stage duplex state-prediction training
used by **SoulX-Duplug: Plug-and-Play Streaming State Prediction Module for
Realtime Full-Duplex Speech Conversation**.

This repository intentionally contains only the selected training scripts and
configuration. It is not a standalone copy of the full SoulX-Duplug codebase.
To run it, place these files inside a complete SoulX-Duplug project that also
contains the original `model/`, `config/`, tokenizer/model checkpoints, and
Python dependencies.

## Files

- `train/train.py`: PyTorch Lightning training entrypoint.
- `train/data.py`: JSONL manifest dataset and collator for stage 1/2/3.
- `configs/train_stage3_duplex.yaml`: default stage-3 duplex SFT config.
- `run_train_stage3_duplex.sh`: SLURM/local wrapper for stage-3 training.
- `run_easy_turn_compare.sh`: Easy-Turn evaluation wrapper.
- `run_stage3_train_eval_once.sh`: one-run training plus Easy-Turn eval wrapper.
- `scripts/eval_easy_turn_state.py`: Easy-Turn evaluation implementation.

## Stage-3 Entry Point

The third stage is selected by:

```yaml
train_config:
  stage: duplex
```

The Python entrypoint is:

```bash
python -m train.train --config configs/train_stage3_duplex.yaml \
  dataset_config.train_data_path=/path/to/stage3_manifest.jsonl
```

The shell wrapper calls the same training module:

```bash
bash run_train_stage3_duplex.sh
```

## Manifest Format

Stage-3 records should contain interleaved 160 ms chunks. Offline audio tokens
are recommended for large training jobs.

```json
{"chunks":[
  {"audio_tokens":[12,34],"text":"hello","state":"nonidle"},
  {"audio_tokens":[56,78],"text":"","state":"incomplete"},
  {"audio_tokens":[90,91],"text":"","state":"complete"}
]}
```

Valid state labels are:

- `idle`
- `nonidle`
- `backchannel`
- `complete`
- `incomplete`

The dataset loader also accepts the corresponding special tokens, such as
`<|user_complete|>`.

## Common Environment Variables

```bash
export PROJECT_ROOT=/path/to/full/SoulX-Duplug
export CONDA_ENV_DIR=/path/to/conda/env
export CONFIG=configs/train_stage3_duplex.yaml
export MANIFEST=/path/to/stage3_manifest.jsonl
export INIT_CKPT_LORA=/path/to/SoulX-Duplug-0.6B-Bilingual.pth
export OUTPUT_DIR=exp_outputs/stage3_duplex

export TOTAL_STEPS=2000
export BATCH_SIZE=32
export LEARNING_RATE=2e-4
```

Then run:

```bash
bash run_train_stage3_duplex.sh
```

For a single train-and-eval experiment wrapper:

```bash
RUN_NAME=my_stage3_run TRAIN_MAX_RECORDS=0 bash run_stage3_train_eval_once.sh
```

`run_stage3_train_eval_once.sh` runs evaluation by default (`RUN_EVAL=1`) using
`run_easy_turn_compare.sh`. Set `RUN_EVAL=0` to train only.

## Notes

- Do not commit datasets, Fisher audio, checkpoints, experiment outputs, or
  SLURM logs to this repository.
- The default config paths assume the full SoulX-Duplug project layout.
- The shell scripts support SLURM when `srun`/`sbatch` are available, and can
  also be run from an allocated node.
