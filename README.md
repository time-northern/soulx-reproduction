# SoulX-Duplug 第三阶段训练脚本

这是 **SoulX-Duplug: Plug-and-Play Streaming State Prediction Module for Realtime Full-Duplex Speech Conversation** 的第三阶段训练复现脚本整理版，主要对应论文中的 duplex state-prediction SFT 阶段。

本仓库只保留第三阶段训练和评测相关的最小脚本与配置，不是完整的 SoulX-Duplug 工程。运行时需要把这些文件放回完整项目中，并确保完整项目里已经包含原始的 `model/`、`config/`、`service/`、预训练模型、tokenizer 和 Python 依赖环境。

## 文件说明

- `train/train.py`：PyTorch Lightning 训练入口。
- `train/data.py`：JSONL manifest 数据集读取、stage 1/2/3 样本拼接和 batch collator。
- `configs/train_stage3_duplex.yaml`：第三阶段 duplex SFT 默认配置。
- `run_train_stage3_duplex.sh`：第三阶段训练的 SLURM/local shell 封装。
- `run_easy_turn_compare.sh`：Easy-Turn 评测封装脚本。
- `run_stage3_train_eval_once.sh`：一次性训练并评测的实验脚本。
- `scripts/eval_easy_turn_state.py`：Easy-Turn 评测实现。

## 第三阶段入口

第三阶段由配置中的 `stage: duplex` 指定：

```yaml
train_config:
  stage: duplex
```

Python 训练入口为：

```bash
python -m train.train --config configs/train_stage3_duplex.yaml \
  dataset_config.train_data_path=/path/to/stage3_manifest.jsonl
```

也可以直接使用 shell 封装：

```bash
bash run_train_stage3_duplex.sh
```

## Stage-3 Manifest 格式

第三阶段训练数据是按 160 ms chunk 组织的流式样本。大规模训练建议提前离线抽取 `audio_tokens`，不要在训练时在线抽 token。

示例：

```json
{"chunks":[
  {"audio_tokens":[12,34],"text":"hello","state":"nonidle"},
  {"audio_tokens":[56,78],"text":"","state":"incomplete"},
  {"audio_tokens":[90,91],"text":"","state":"complete"}
]}
```

支持的状态标签包括：

- `idle`
- `nonidle`
- `backchannel`
- `complete`
- `incomplete`

数据加载器也接受对应的 special token 字符串，例如 `<|user_complete|>`。

## 常用环境变量

运行前通常需要指定完整项目路径、conda 环境、训练 manifest、初始 LoRA checkpoint 和输出目录：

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

启动训练：

```bash
bash run_train_stage3_duplex.sh
```

启动一次训练并自动评测：

```bash
RUN_NAME=my_stage3_run TRAIN_MAX_RECORDS=0 bash run_stage3_train_eval_once.sh
```

`run_stage3_train_eval_once.sh` 默认会进行评测，即 `RUN_EVAL=1`，并调用 `run_easy_turn_compare.sh`。如果只想训练不评测，可以设置：

```bash
RUN_EVAL=0 bash run_stage3_train_eval_once.sh
```

## 评测说明

`run_easy_turn_compare.sh` 默认使用 `data/SoulX-Duplug-Eval` 作为评测数据目录，使用 `AUGMENTED_CKPT` 指定待评测的训练 checkpoint。

单独运行评测示例：

```bash
export PROJECT_ROOT=/path/to/full/SoulX-Duplug
export CONDA_ENV_DIR=/path/to/conda/env
export DATASET=data/SoulX-Duplug-Eval
export CONFIG_PATH=config/config_fisher_en.yaml
export AUGMENTED_CKPT=/path/to/checkpoint.ckpt
export RESULT_DIR=eval_outputs/easy_turn_compare

bash run_easy_turn_compare.sh
```

如果需要同时评测 baseline，可以设置：

```bash
export EVAL_BASELINE=1
export BASELINE_CKPT=/path/to/SoulX-Duplug-0.6B-Bilingual.pth
```

## 注意事项

- 本仓库不要提交数据集、Fisher 原始音频、checkpoint、实验输出或 SLURM 日志。
- 默认路径假设这些脚本被放在完整 SoulX-Duplug 项目根目录下运行。
- shell 脚本支持在 SLURM 集群中运行；如果已经处于计算节点或交互式资源中，也可以直接执行。
- `scripts/eval_easy_turn_state.py` 依赖完整项目中的 `service.model.TurnModel`，因此单独 clone 本仓库不能直接完成评测。
