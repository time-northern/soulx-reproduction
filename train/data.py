import json
import math
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torchaudio
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import WhisperFeatureExtractor


IGNORE_INDEX = -100


STATE_TOKEN_NAMES = {
    "idle": "<|user_idle|>",
    "nonidle": "<|user_nonidle|>",
    "backchannel": "<|user_backchannel|>",
    "complete": "<|user_complete|>",
    "incomplete": "<|user_incomplete|>",
    "<|user_idle|>": "<|user_idle|>",
    "<|user_nonidle|>": "<|user_nonidle|>",
    "<|user_backchannel|>": "<|user_backchannel|>",
    "<|user_complete|>": "<|user_complete|>",
    "<|user_incomplete|>": "<|user_incomplete|>",
}


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{line_no}: {exc}") from exc
    return records


def normalize_stage(stage: str) -> str:
    aliases = {
        "stage1": "asr",
        "non_streaming_asr": "asr",
        "asr_pretrain": "asr",
        "stage2": "streaming_asr",
        "stream_asr": "streaming_asr",
        "stage3": "duplex",
        "state_prediction": "duplex",
        "sft": "duplex",
    }
    return aliases.get(stage, stage)


class SoulXDuplugDataset(Dataset):
    """JSONL manifest dataset for the three paper training stages.

    Supported records:
      Stage 1:
        {"audio": "utt.wav", "text": "..."}
        {"audio_tokens": [1, 2, ...], "text": "..."}

      Stage 2/3:
        {"chunks": [{"audio_tokens": [..], "text": "delta", "state": "nonidle"}]}
        {"audio": "utt.wav", "segments": [{"start": 0.0, "end": 0.32, "text": "..."}]}

    Stage 3 requires state labels. If a chunk has no explicit state, it defaults
    to nonidle when text is present and idle otherwise, which is useful for ASR
    adaptation but should be replaced by Qwen/EasyTurn-style labels for SFT.
    """

    def __init__(
        self,
        manifest_path: str,
        config,
        tokenizer,
        glm_tokenizer=None,
        feature_extractor: Optional[WhisperFeatureExtractor] = None,
        stage: str = "duplex",
        split: str = "train",
        records: Optional[List[Dict[str, Any]]] = None,
    ):
        self.manifest_path = Path(manifest_path)
        self.records = records if records is not None else load_jsonl(manifest_path)
        self.config = config
        self.model_config = config.model_config
        self.tokenizer = tokenizer
        self.glm_tokenizer = glm_tokenizer
        self.feature_extractor = feature_extractor
        self.stage = normalize_stage(stage)
        self.split = split
        self.chunk_samples = int(0.16 * self.model_config.sampling_rate)
        self.token_samples = int(0.08 * self.model_config.sampling_rate)
        self.prompt_ids = self._encode_special(
            "<|task_duplex_predict|><|punctuation_off|>"
        )
        self.asr_eos_id = self.model_config.asr_eos_token_id

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        if self.stage == "asr":
            return self._build_non_streaming_asr(record)
        if self.stage == "streaming_asr":
            return self._build_streaming(record, include_states=False)
        if self.stage == "duplex":
            return self._build_streaming(record, include_states=True)
        raise ValueError(f"Unsupported training stage: {self.stage}")

    def _build_non_streaming_asr(self, record: Dict[str, Any]):
        audio_tokens = self._record_audio_tokens(record)
        text_ids = self._encode_text(record.get("text", ""))
        seq = self.prompt_ids + self._audio_ids(audio_tokens) + [self.asr_eos_id]
        seq += text_ids + [self.asr_eos_id]

        labels = [IGNORE_INDEX] * len(seq)
        first_target = len(self.prompt_ids) + len(audio_tokens) + 1
        labels[first_target:] = seq[first_target:]
        return self._pack(seq, labels)

    def _build_streaming(self, record: Dict[str, Any], include_states: bool):
        seq = list(self.prompt_ids)
        labels = [IGNORE_INDEX] * len(seq)
        soft_state_targets: List[List[float]] = [[0.0, 0.0] for _ in seq]

        for chunk in self._iter_chunks(record):
            audio_tokens = chunk["audio_tokens"]
            text = chunk.get("text", "")
            state = chunk.get("state")
            loss_mask = self._chunk_loss_mask(chunk)

            audio_ids = self._audio_ids(audio_tokens)
            seq.extend(audio_ids)
            labels.extend([IGNORE_INDEX] * len(audio_ids))
            soft_state_targets.extend([[0.0, 0.0] for _ in audio_ids])

            text_ids = self._encode_text(text)
            asr_piece = text_ids + [self.asr_eos_id]
            seq.extend(asr_piece)
            if loss_mask:
                labels.extend(asr_piece)
            else:
                labels.extend([IGNORE_INDEX] * len(asr_piece))
            soft_state_targets.extend([[0.0, 0.0] for _ in asr_piece])

            if include_states:
                state_id = self._state_id(state, text)
                seq.append(state_id)
                labels.append(state_id if loss_mask else IGNORE_INDEX)
                soft_target = self._state_soft_target(chunk) if loss_mask else None
                soft_state_targets.append(soft_target or [0.0, 0.0])

        return self._pack(seq, labels, soft_state_targets)

    def _pack(
        self,
        seq: List[int],
        labels: List[int],
        soft_state_targets: Optional[List[List[float]]] = None,
    ):
        if soft_state_targets is None:
            soft_state_targets = [[0.0, 0.0] for _ in seq]
        max_len = self.config.dataset_config.max_token_length
        if max_len and len(seq) > max_len:
            seq = seq[:max_len]
            labels = labels[:max_len]
            soft_state_targets = soft_state_targets[:max_len]

        input_ids = torch.tensor(seq, dtype=torch.long)
        label_ids = torch.tensor(labels, dtype=torch.long)
        soft_target_ids = torch.tensor(soft_state_targets, dtype=torch.float)
        audio_masks = input_ids >= self.model_config.added_audio_token_start
        loss_weights = self._loss_weights(label_ids)
        return input_ids, audio_masks, label_ids, loss_weights, soft_target_ids

    def _iter_chunks(self, record: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
        if "chunks" in record:
            for chunk in record["chunks"]:
                out = dict(chunk)
                out["audio_tokens"] = self._chunk_audio_tokens(chunk)
                yield out
            return

        audio_tokens = self._record_audio_tokens(record)
        segments = record.get("segments") or []
        states = record.get("states") or []
        soft_states = record.get("soft_states") or []
        final_soft_state = record.get("final_soft_state")
        num_chunks = math.ceil(len(audio_tokens) / 2)
        for idx in range(num_chunks):
            start_sec = idx * 0.16
            end_sec = start_sec + 0.16
            text = self._chunk_text_from_segments(segments, start_sec, end_sec)
            state = states[idx] if idx < len(states) else None
            soft_state = soft_states[idx] if idx < len(soft_states) else None
            if soft_state in (None, "", False) and final_soft_state is not None and idx == num_chunks - 1:
                soft_state = final_soft_state
            yield {
                "audio_tokens": audio_tokens[idx * 2 : idx * 2 + 2],
                "text": text,
                "state": state,
                "soft_state": soft_state,
            }

    def _chunk_audio_tokens(self, chunk: Dict[str, Any]) -> List[int]:
        if "audio_tokens" in chunk:
            return [int(x) for x in chunk["audio_tokens"]]
        if "tokens" in chunk:
            return [int(x) for x in chunk["tokens"]]
        raise ValueError("Each chunk must contain audio_tokens/tokens.")

    def _chunk_loss_mask(self, chunk: Dict[str, Any]) -> bool:
        value = chunk.get("loss_mask", True)
        if isinstance(value, str):
            return value.strip().lower() not in {"0", "false", "no", "off"}
        return bool(value)

    def _record_audio_tokens(self, record: Dict[str, Any]) -> List[int]:
        if "audio_tokens" in record:
            return [int(x) for x in record["audio_tokens"]]
        if "tokens" in record:
            return [int(x) for x in record["tokens"]]
        if "audio" not in record:
            raise ValueError("Record must contain audio/audio_tokens/tokens.")
        return self._extract_audio_tokens(record["audio"])

    @torch.no_grad()
    def _extract_audio_tokens(self, audio_path: str) -> List[int]:
        if self.glm_tokenizer is None or self.feature_extractor is None:
            raise ValueError(
                "Online token extraction requires glm_tokenizer and feature_extractor."
            )

        path = Path(audio_path)
        if not path.is_absolute():
            path = self.manifest_path.parent / path
        waveform, sr = torchaudio.load(str(path))
        waveform = waveform.mean(dim=0)
        target_sr = self.model_config.sampling_rate
        if sr != target_sr:
            waveform = torchaudio.functional.resample(waveform, sr, target_sr)

        pooling = self.glm_tokenizer.config.pooling_kernel_size or 1
        stride = (
            self.glm_tokenizer.conv1.stride[0]
            * self.glm_tokenizer.conv2.stride[0]
            * pooling
            * self.feature_extractor.hop_length
        )
        features = self.feature_extractor(
            [waveform.numpy()],
            sampling_rate=target_sr,
            return_attention_mask=True,
            return_tensors="pt",
            padding="longest",
            pad_to_multiple_of=stride,
        )
        device = next(self.glm_tokenizer.parameters()).device
        features = features.to(device)
        outputs = self.glm_tokenizer(**features)
        speech_tokens = outputs.quantized_token_ids
        attention_mask = features.attention_mask[
            :,
            :: self.glm_tokenizer.conv1.stride[0]
            * self.glm_tokenizer.conv2.stride[0],
        ]
        attention_mask = attention_mask[:, ::pooling]
        return speech_tokens[0][attention_mask[0].bool()].cpu().tolist()

    def _chunk_text_from_segments(
        self, segments: Sequence[Dict[str, Any]], start_sec: float, end_sec: float
    ) -> str:
        pieces = []
        for seg in segments:
            seg_start = float(seg.get("start", 0.0))
            seg_end = float(seg.get("end", seg_start))
            if seg_start < end_sec and seg_end >= start_sec:
                pieces.append(str(seg.get("text", "")))
        return "".join(pieces)

    def _audio_ids(self, tokens: Sequence[int]) -> List[int]:
        return [self.model_config.added_audio_token_start + int(t) for t in tokens]

    def _encode_text(self, text: str) -> List[int]:
        if not text:
            return []
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _encode_special(self, text: str) -> List[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _state_id(self, state: Optional[str], text: str) -> int:
        if not state:
            state = "nonidle" if text else "idle"
        state_token = STATE_TOKEN_NAMES.get(str(state).strip())
        if state_token is None:
            raise ValueError(f"Unknown duplex state label: {state}")
        ids = self._encode_special(state_token)
        if len(ids) != 1:
            raise ValueError(f"State token {state_token} encoded to {ids}, expected 1 id")
        return ids[0]

    def _state_soft_target(self, chunk: Dict[str, Any]) -> Optional[List[float]]:
        raw = (
            chunk.get("soft_state")
            or chunk.get("soft_state_probs")
            or chunk.get("soft_label")
        )
        if raw in (None, "", False):
            return None
        if not isinstance(raw, dict):
            raise ValueError(f"soft_state must be a dict, got {type(raw).__name__}")

        complete = float(raw.get("complete", 0.0) or 0.0)
        incomplete = float(raw.get("incomplete", 0.0) or 0.0)
        if complete < 0 or incomplete < 0:
            raise ValueError(f"soft_state probabilities must be non-negative: {raw}")
        total = complete + incomplete
        if total <= 0:
            return None
        return [complete / total, incomplete / total]

    def _loss_weights(self, labels: torch.Tensor) -> torch.Tensor:
        cfg = self.config.train_config
        weights = torch.ones_like(labels, dtype=torch.float)
        weights[labels == IGNORE_INDEX] = 0.0
        weights[labels == self.model_config.asr_eos_token_id] = cfg.eos_loss_rate
        weights[labels == self.model_config.user_idle_token_id] = cfg.idle_loss_rate
        weights[labels == self.model_config.user_nonidle_token_id] = (
            cfg.nonidle_loss_rate
        )
        weights[labels == self.model_config.user_complete_token_id] = (
            cfg.user_complete_loss_rate
        )
        weights[labels == self.model_config.user_incomplete_token_id] = (
            cfg.user_incomplete_loss_rate
        )
        weights[labels == self.model_config.user_backchannel_token_id] = (
            cfg.user_backchannel_loss_rate
        )
        state_ids = {
            self.model_config.asr_eos_token_id,
            self.model_config.user_idle_token_id,
            self.model_config.user_nonidle_token_id,
            self.model_config.user_complete_token_id,
            self.model_config.user_incomplete_token_id,
            self.model_config.user_backchannel_token_id,
        }
        text_mask = (labels != IGNORE_INDEX).clone()
        for token_id in state_ids:
            text_mask &= labels != token_id
        weights[text_mask] = cfg.text_loss_rate
        return weights


class DataCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, examples):
        if len(examples[0]) == 5:
            input_ids, audio_masks, labels, loss_weights, soft_targets = zip(*examples)
        else:
            input_ids, audio_masks, labels, loss_weights = zip(*examples)
            soft_targets = [
                torch.zeros((len(input_id), 2), dtype=torch.float)
                for input_id in input_ids
            ]
        padded_ids = pad_sequence(input_ids, batch_first=True, padding_value=self.pad_token_id)
        padded_audio = pad_sequence(audio_masks, batch_first=True, padding_value=False)
        padded_labels = pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)
        padded_weights = pad_sequence(loss_weights, batch_first=True, padding_value=0.0)
        padded_soft_targets = pad_sequence(soft_targets, batch_first=True, padding_value=0.0)
        return padded_ids, padded_audio.bool(), padded_labels, padded_weights, padded_soft_targets


def split_records(path: str, split_size: float, seed: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    records = load_jsonl(path)
    rng = random.Random(seed)
    rng.shuffle(records)
    val_count = int(len(records) * split_size)
    return records[val_count:], records[:val_count]
