import argparse
import io
import json
import os
import random
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import soundfile as sf
import soxr
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from service.model import TurnModel


DECISION_STATES = {"complete", "incomplete"}
DECISION_MODES = {
    "first_decision",
    "last_decision",
    "any_complete",
    "system_speak",
}
PRIMARY_DECISION_MODE = "system_speak"


def infer_label(path_text: str, row: Optional[Dict[str, Any]] = None) -> Optional[str]:
    pieces = [path_text.lower()]
    if row:
        for key in ("label", "task", "state", "category"):
            value = row.get(key)
            if value is not None:
                pieces.append(str(value).lower())
    text = " ".join(pieces)
    if "incomplete" in text:
        return "incomplete"
    if "complete" in text:
        return "complete"
    return None


def read_audio_bytes(data: bytes) -> Tuple[np.ndarray, int]:
    audio, sr = sf.read(io.BytesIO(data), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio.astype(np.float32), int(sr)


def read_audio_file(path: Path) -> Tuple[np.ndarray, int]:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio.astype(np.float32), int(sr)


def iter_zip_samples(dataset_root: Path) -> Iterable[Dict[str, Any]]:
    suffixes = {".wav", ".flac", ".ogg", ".mp3"}
    for zip_path in sorted(dataset_root.rglob("*.zip")):
        if "easy" not in zip_path.name.lower() and "turn" not in zip_path.name.lower():
            continue
        with zipfile.ZipFile(zip_path) as zf:
            for name in sorted(zf.namelist()):
                if Path(name).suffix.lower() not in suffixes:
                    continue
                label = infer_label(f"{zip_path}/{name}")
                if label is None:
                    continue
                audio, sr = read_audio_bytes(zf.read(name))
                yield {
                    "id": f"{zip_path.name}:{name}",
                    "audio": audio,
                    "sampling_rate": sr,
                    "label": label,
                }


def iter_file_samples(dataset_root: Path) -> Iterable[Dict[str, Any]]:
    suffixes = {".wav", ".flac", ".ogg", ".mp3"}
    for path in sorted(dataset_root.rglob("*")):
        if path.suffix.lower() not in suffixes:
            continue
        label = infer_label(str(path))
        if label is None:
            continue
        audio, sr = read_audio_file(path)
        yield {
            "id": str(path.relative_to(dataset_root)),
            "audio": audio,
            "sampling_rate": sr,
            "label": label,
        }


def iter_hf_samples(dataset: str, config_name: str, split: str) -> Iterable[Dict[str, Any]]:
    from datasets import Audio, load_dataset

    ds = load_dataset(dataset, config_name, split=split, trust_remote_code=True)
    if "audio" in ds.features:
        ds = ds.cast_column("audio", Audio(sampling_rate=16000))
    for idx, row in enumerate(ds):
        audio_obj = row.get("audio")
        if not audio_obj:
            continue
        label = infer_label(str(row.get("audio", "")), row)
        if label is None:
            continue
        yield {
            "id": str(row.get("id") or idx),
            "audio": np.asarray(audio_obj["array"], dtype=np.float32),
            "sampling_rate": int(audio_obj["sampling_rate"]),
            "label": label,
        }


def iter_samples(args: argparse.Namespace) -> Iterable[Dict[str, Any]]:
    dataset_path = Path(args.dataset)
    if dataset_path.exists():
        yielded = False
        for sample in iter_file_samples(dataset_path):
            yielded = True
            yield sample
        for sample in iter_zip_samples(dataset_path):
            yielded = True
            yield sample
        if not yielded:
            raise RuntimeError(
                f"No labeled Easy-Turn audio found under {dataset_path}. "
                "Expected file or zip paths containing complete/incomplete."
            )
        return

    yield from iter_hf_samples(args.dataset, args.config_name, args.split)


def make_eval_config(base_config_path: str, ckpt_path: str, output_dir: Path) -> Path:
    cfg = OmegaConf.load(base_config_path)
    cfg.model_config.init_ckpt_path_lora = ckpt_path
    cfg.infer_config.asr.model_name = "sensevoice"
    cfg.infer_config.asr.language = "en"
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "config_used.yaml"
    OmegaConf.save(cfg, config_path)
    return config_path


def normalize_audio(audio: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    if sr != target_sr:
        audio = soxr.resample(audio, sr, target_sr)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1).astype(np.float32)
    return audio


def predict_one(
    model: TurnModel,
    audio: np.ndarray,
    sample_rate: int,
    chunk_size: int,
    tail_sec: float,
) -> Dict[str, Any]:
    model.reset()
    audio = normalize_audio(audio, sample_rate, model.sampling_rate)
    if tail_sec > 0:
        audio = np.concatenate(
            [audio, np.zeros(int(tail_sec * model.sampling_rate), dtype=np.float32)]
        )

    states: List[str] = []
    raw_states: List[str] = []

    for chunk_index, start in enumerate(range(0, len(audio), chunk_size)):
        chunk = audio[start : start + chunk_size]
        if len(chunk) < chunk_size:
            chunk = np.pad(chunk, (0, chunk_size - len(chunk)))
        result = model.process(chunk.astype(np.float32))
        state = str(result.get("state", ""))
        raw_state = str(result.get("raw_state", ""))
        states.append(state)
        raw_states.append(raw_state)

    mode_predictions: Dict[str, str] = {}
    mode_chunks: Dict[str, Optional[int]] = {}
    for mode in sorted(DECISION_MODES):
        pred, pred_chunk = choose_prediction(states, raw_states, mode)
        mode_predictions[mode] = pred
        mode_chunks[mode] = pred_chunk

    prediction = mode_predictions[PRIMARY_DECISION_MODE]
    return {
        "prediction": prediction,
        "prediction_chunk": mode_chunks[PRIMARY_DECISION_MODE],
        "decision_mode": PRIMARY_DECISION_MODE,
        "first_decision": mode_predictions["first_decision"],
        "first_decision_chunk": mode_chunks["first_decision"],
        "last_decision": mode_predictions["last_decision"],
        "last_decision_chunk": mode_chunks["last_decision"],
        "any_complete_prediction": mode_predictions["any_complete"],
        "any_complete_chunk": mode_chunks["any_complete"],
        "system_speak_prediction": mode_predictions["system_speak"],
        "system_speak_chunk": mode_chunks["system_speak"],
        "states": states,
        "raw_states": raw_states,
    }


def choose_prediction(
    states: List[str], raw_states: List[str], mode: str
) -> Tuple[str, Optional[int]]:
    decisions = [
        (idx, raw_state)
        for idx, raw_state in enumerate(raw_states)
        if raw_state in DECISION_STATES
    ]

    if mode == "first_decision":
        if decisions:
            return decisions[0][1], decisions[0][0]
        return "no_decision", None

    if mode == "last_decision":
        if decisions:
            return decisions[-1][1], decisions[-1][0]
        return "no_decision", None

    if mode == "any_complete":
        for idx, raw_state in decisions:
            if raw_state == "complete":
                return "complete", idx
        for idx, raw_state in decisions:
            if raw_state == "incomplete":
                return "incomplete", idx
        return "no_decision", None

    if mode == "system_speak":
        for idx, state in enumerate(states):
            if state == "speak":
                return "complete", idx
        return "incomplete", None

    raise ValueError(f"Unknown decision mode: {mode}")


def mode_prediction_key(mode: str) -> str:
    if mode in {"first_decision", "last_decision"}:
        return mode
    return f"{mode}_prediction"


def compute_metrics(
    rows: List[Dict[str, Any]], prediction_key: str = "prediction"
) -> Dict[str, Any]:
    labels = ["complete", "incomplete"]
    label_counts = Counter(row["label"] for row in rows)
    confusion = {
        gold: {pred: 0 for pred in labels + ["no_decision"]} for gold in labels
    }
    for row in rows:
        gold = row["label"]
        pred = row.get(prediction_key, "no_decision")
        if gold in confusion:
            confusion[gold][pred] = confusion[gold].get(pred, 0) + 1

    tp = confusion["complete"].get("complete", 0)
    fn = (
        confusion["complete"].get("incomplete", 0)
        + confusion["complete"].get("no_decision", 0)
    )
    fp = confusion["incomplete"].get("complete", 0)
    tn = (
        confusion["incomplete"].get("incomplete", 0)
        + confusion["incomplete"].get("no_decision", 0)
    )
    total = tp + fn + fp + tn
    strict_tn = confusion["incomplete"].get("incomplete", 0)
    complete_total = sum(confusion["complete"].values())
    incomplete_total = sum(confusion["incomplete"].values())

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    acc = (tp + tn) / max(1, total)
    strict_acc = (tp + strict_tn) / max(1, total)
    acc_complete = tp / max(1, complete_total)
    acc_incomplete = strict_tn / max(1, incomplete_total)

    return {
        "num_samples": total,
        "label_counts": dict(sorted(label_counts.items())),
        "accuracy": acc,
        "strict_accuracy": strict_acc,
        "acc_complete": acc_complete,
        "acc_incomplete": acc_incomplete,
        "avg_acc": (acc_complete + acc_incomplete) / 2,
        "precision_complete": precision,
        "recall_complete": recall,
        "f1_complete": f1,
        "false_speak_rate_on_incomplete": fp / max(1, fp + tn),
        "confusion": confusion,
    }


def summarize_transitions(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for label in ("complete", "incomplete"):
        label_rows = [row for row in rows if row["label"] == label]
        speak_raw_states = Counter()
        last_raw_states = Counter()
        speak_chunks: List[int] = []
        no_speak = 0

        for row in label_rows:
            states = [str(item) for item in row.get("states", [])]
            raw_states = [str(item) for item in row.get("raw_states", [])]
            last_raw_states.update([raw_states[-1] if raw_states else ""])
            speak_idx = next(
                (idx for idx, state in enumerate(states) if state == "speak"), None
            )
            if speak_idx is None:
                no_speak += 1
                continue
            speak_chunks.append(speak_idx)
            raw_at_speak = raw_states[speak_idx] if speak_idx < len(raw_states) else ""
            speak_raw_states.update([raw_at_speak])

        summary[label] = {
            "num_samples": len(label_rows),
            "speak_count": len(speak_chunks),
            "no_speak_count": no_speak,
            "speak_raw_state_counts": dict(sorted(speak_raw_states.items())),
            "last_raw_state_counts": dict(sorted(last_raw_states.items())),
            "first_speak_chunk_min": min(speak_chunks) if speak_chunks else None,
            "first_speak_chunk_max": max(speak_chunks) if speak_chunks else None,
            "first_speak_chunk_avg": (
                sum(speak_chunks) / len(speak_chunks) if speak_chunks else None
            ),
        }
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Easy-Turn state decisions.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config-name", default="bilingual_easy_turn_testset")
    parser.add_argument("--split", default="test")
    parser.add_argument("--config-path", default="config/config_fisher_en.yaml")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--tail-sec", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-per-label", type=int, default=0)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def select_samples(args: argparse.Namespace) -> List[Dict[str, Any]]:
    samples = list(iter_samples(args))
    rng = random.Random(args.seed)
    if args.shuffle:
        rng.shuffle(samples)

    if args.max_per_label > 0:
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for sample in samples:
            label = str(sample["label"])
            if len(grouped[label]) < args.max_per_label:
                grouped[label].append(sample)
        samples = []
        for label in sorted(grouped):
            samples.extend(grouped[label])
        if args.shuffle:
            rng.shuffle(samples)

    if args.limit > 0:
        samples = samples[: args.limit]
    return samples


def main() -> None:
    args = build_arg_parser().parse_args()
    output_path = Path(args.output)
    pred_path = Path(args.predictions)
    run_dir = output_path.parent
    run_dir.mkdir(parents=True, exist_ok=True)

    if not Path(args.ckpt).is_file():
        raise FileNotFoundError(f"missing checkpoint: {args.ckpt}")

    eval_config_path = make_eval_config(args.config_path, args.ckpt, run_dir)
    model = TurnModel(config_path=str(eval_config_path))
    chunk_size = int(model.config.infer_config.input.chunk_size)

    rows: List[Dict[str, Any]] = []
    pred_tmp = pred_path.with_name(pred_path.name + ".tmp")
    samples = select_samples(args)
    print(
        "selected_samples "
        f"total={len(samples)} "
        f"counts={dict(sorted(Counter(sample['label'] for sample in samples).items()))}",
        flush=True,
    )
    with pred_tmp.open("w", encoding="utf-8") as f:
        for idx, sample in enumerate(samples):
            result = predict_one(
                model=model,
                audio=sample["audio"],
                sample_rate=sample["sampling_rate"],
                chunk_size=chunk_size,
                tail_sec=args.tail_sec,
            )
            row = {
                "id": sample["id"],
                "label": sample["label"],
                **result,
            }
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(
                f"eval_progress idx={idx + 1} label={row['label']} "
                f"prediction={row['prediction']} id={row['id']}",
                flush=True,
            )
    os.replace(pred_tmp, pred_path)

    metrics = {
        "dataset": args.dataset,
        "config_name": args.config_name,
        "split": args.split,
        "ckpt": args.ckpt,
        "tail_sec": args.tail_sec,
        "decision_mode": PRIMARY_DECISION_MODE,
        "limit": args.limit,
        "max_per_label": args.max_per_label,
        "shuffle": args.shuffle,
        "seed": args.seed,
        "metrics_by_decision_mode": {
            mode: compute_metrics(rows, mode_prediction_key(mode))
            for mode in sorted(DECISION_MODES)
        },
        "transition_summary": summarize_transitions(rows),
        **compute_metrics(rows, mode_prediction_key(PRIMARY_DECISION_MODE)),
    }
    output_tmp = output_path.with_name(output_path.name + ".tmp")
    with output_tmp.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(output_tmp, output_path)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
