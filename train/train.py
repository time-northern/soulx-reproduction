import argparse
import random
from collections import defaultdict
from pathlib import Path
from typing import Optional

import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
    TQDMProgressBar,
)
from torch.utils.data import DataLoader
from transformers import WhisperFeatureExtractor

from config.config import RunConfig
from model.model import State_Prediction_Model
from train.data import DataCollator, SoulXDuplugDataset, load_jsonl


class FixedStepCheckpoint(pl.Callback):
    def __init__(self, dirpath: Optional[str], steps):
        self.dirpath = Path(dirpath) if dirpath else None
        self.steps = {int(step) for step in steps or [] if int(step) > 0}
        self.saved_steps = set()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = int(trainer.global_step)
        if self.dirpath is None or step not in self.steps or step in self.saved_steps:
            return

        self.dirpath.mkdir(parents=True, exist_ok=True)
        path = self.dirpath / f"step={step}.ckpt"
        trainer.save_checkpoint(str(path))
        self.saved_steps.add(step)
        if trainer.is_global_zero:
            print(f"fixed_step_checkpoint_saved path={path}", flush=True)


def load_config(config_path: str, overrides: Optional[list[str]] = None):
    default_config = OmegaConf.structured(RunConfig())
    OmegaConf.set_struct(default_config, False)
    for section in ("model_config", "dataset_config", "train_config", "infer_config"):
        if section in default_config:
            OmegaConf.set_struct(default_config[section], False)
    file_config = OmegaConf.load(config_path)
    cli_config = OmegaConf.from_dotlist(overrides or [])
    return OmegaConf.merge(default_config, file_config, cli_config)


def build_dataset(config, model, records=None, split="train"):
    feature_extractor = WhisperFeatureExtractor.from_pretrained(
        config.model_config.glm_tokenizer_path
    )
    return SoulXDuplugDataset(
        manifest_path=config.dataset_config.train_data_path,
        config=config,
        tokenizer=model.tokenizer,
        glm_tokenizer=model.glm_tokenizer,
        feature_extractor=feature_extractor,
        stage=config.train_config.stage,
        split=split,
        records=records,
    )


def record_group_id(record, group_key: str):
    if not group_key:
        return None
    value = record.get(group_key)
    if value:
        return str(value)
    if group_key == "conversation_id":
        stream_id = str(
            record.get("base_stream_id")
            or record.get("stream_id")
            or record.get("id")
            or ""
        )
        if "-" in stream_id:
            return stream_id.split("-", 1)[0]
    return None


def is_augmented_record(record) -> bool:
    return "augmentation" in record and record.get("augmentation") is not None


def split_records(config, records):
    split_size = float(config.dataset_config.split_size or 0.0)
    if split_size <= 0 or len(records) <= 1:
        return records, []

    group_key = str(config.dataset_config.split_group_key or "")
    val_original_only = bool(config.dataset_config.val_original_only)
    if group_key:
        grouped = defaultdict(list)
        ungrouped = []
        for record in records:
            group_id = record_group_id(record, group_key)
            if group_id is None:
                ungrouped.append(record)
            else:
                grouped[group_id].append(record)

        if len(grouped) > 1:
            group_ids = sorted(grouped)
            rng = random.Random(config.train_config.seed)
            rng.shuffle(group_ids)
            val_group_count = max(1, int(len(group_ids) * split_size))
            val_group_count = min(val_group_count, len(group_ids) - 1)
            val_groups = set(group_ids[:val_group_count])

            train_records = []
            val_records = []
            dropped_val_augmented = 0
            for group_id, group_records in grouped.items():
                if group_id in val_groups:
                    for record in group_records:
                        if val_original_only and is_augmented_record(record):
                            dropped_val_augmented += 1
                            continue
                        val_records.append(record)
                else:
                    train_records.extend(group_records)

            train_records.extend(ungrouped)
            train_groups = {
                record_group_id(record, group_key)
                for record in train_records
                if record_group_id(record, group_key) is not None
            }
            leaked_groups = train_groups & val_groups
            if leaked_groups:
                preview = ",".join(sorted(leaked_groups)[:5])
                raise RuntimeError(f"Train/val group leakage detected: {preview}")

            print(
                "dataset_group_split "
                f"group_key={group_key} groups={len(grouped)} "
                f"val_groups={len(val_groups)} total_records={len(records)} "
                f"train_records={len(train_records)} val_records={len(val_records)} "
                f"ungrouped_records={len(ungrouped)} "
                f"dropped_val_augmented={dropped_val_augmented}",
                flush=True,
            )
            return train_records, val_records

    g = torch.Generator().manual_seed(config.train_config.seed)
    indices = torch.randperm(len(records), generator=g).tolist()
    val_count = max(1, int(len(records) * split_size))
    val_records = [records[i] for i in indices[:val_count]]
    train_records = [records[i] for i in indices[val_count:]]
    print(
        "dataset_record_split "
        f"total_records={len(records)} train_records={len(train_records)} "
        f"val_records={len(val_records)}",
        flush=True,
    )
    return train_records, val_records


def make_loaders(config, model):
    records = load_jsonl(config.dataset_config.train_data_path)
    train_records, val_records = split_records(config, records)

    collator = DataCollator(config.model_config.pad_token_id)
    train_dataset = build_dataset(config, model, train_records, "train")
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.dataset_config.batch_size,
        shuffle=True,
        num_workers=config.dataset_config.num_workers,
        pin_memory=True,
        collate_fn=collator,
    )

    val_loader = None
    if val_records:
        val_dataset = build_dataset(config, model, val_records, "val")
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.dataset_config.batch_size,
            shuffle=False,
            num_workers=config.dataset_config.num_workers,
            pin_memory=True,
            collate_fn=collator,
        )
    return train_loader, val_loader


def main():
    parser = argparse.ArgumentParser(description="Train SoulX-Duplug stages.")
    parser.add_argument("--config", default="configs/train_stage3_duplex.yaml")
    parser.add_argument(
        "overrides",
        nargs="*",
        help="OmegaConf dotlist overrides, e.g. train_config.total_steps=1000",
    )
    args = parser.parse_args()
    print(
        f"train_main_start config={args.config} overrides={args.overrides}",
        flush=True,
    )

    config = load_config(args.config, args.overrides)
    print(
        "train_config_resolved "
        f"data={config.dataset_config.train_data_path} "
        f"output={config.train_config.default_root_dir} "
        f"steps={config.train_config.total_steps} "
        f"batch={config.dataset_config.batch_size} "
        f"accumulate={config.train_config.accumulate_grad_batches} "
        f"lr={config.train_config.learning_rate} "
        f"val_check_interval={config.train_config.val_check_interval} "
        f"limit_val_batches={config.train_config.limit_val_batches}",
        flush=True,
    )
    pl.seed_everything(config.train_config.seed, workers=True)

    print("train_model_init_start", flush=True)
    model = State_Prediction_Model(config)
    print("train_model_init_done", flush=True)
    print("train_loader_init_start", flush=True)
    train_loader, val_loader = make_loaders(config, model)
    print("train_loader_init_done", flush=True)

    callbacks = [
        TQDMProgressBar(refresh_rate=1),
        LearningRateMonitor(logging_interval="step"),
        FixedStepCheckpoint(
            dirpath=(
                str(Path(config.train_config.default_root_dir) / "checkpoints")
                if config.train_config.default_root_dir
                else None
            ),
            steps=getattr(config.train_config, "save_step_checkpoints", []),
        ),
        ModelCheckpoint(
            dirpath=(
                str(Path(config.train_config.default_root_dir) / "checkpoints")
                if config.train_config.default_root_dir
                else None
            ),
            save_top_k=3,
            monitor="val/loss" if val_loader is not None else "train/loss",
            mode="min",
            save_last=True,
            filename="{epoch}-{step}",
        ),
    ]

    trainer = pl.Trainer(
        accelerator=config.train_config.accelerator,
        devices=config.train_config.num_gpu_per_node,
        num_nodes=config.train_config.num_node,
        strategy=config.train_config.strategy,
        precision=config.train_config.precision,
        max_steps=config.train_config.total_steps,
        max_epochs=config.train_config.total_epochs or None,
        val_check_interval=config.train_config.val_check_interval,
        limit_val_batches=config.train_config.limit_val_batches,
        log_every_n_steps=config.train_config.log_every_n_steps,
        accumulate_grad_batches=config.train_config.accumulate_grad_batches,
        sync_batchnorm=config.train_config.sync_batchnorm,
        default_root_dir=config.train_config.default_root_dir or None,
        callbacks=callbacks,
        enable_progress_bar=True,
    )
    print("trainer_fit_start", flush=True)
    trainer.fit(model, train_loader, val_loader, ckpt_path=config.train_config.ckpt_path or None)
    print("trainer_fit_done", flush=True)
    if config.train_config.default_root_dir:
        ckpt_dir = Path(config.train_config.default_root_dir) / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(str(ckpt_dir / "last.ckpt"))
        print(f"train_saved_last_ckpt path={ckpt_dir / 'last.ckpt'}", flush=True)


if __name__ == "__main__":
    main()
