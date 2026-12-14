from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class SequenceStore:
    values: np.ndarray
    offsets: np.ndarray
    num_items: int

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def sequence(self, index: int) -> np.ndarray:
        return self.values[self.offsets[index] : self.offsets[index + 1]]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            values=self.values.astype(np.int32),
            offsets=self.offsets.astype(np.int64),
            num_items=np.asarray([self.num_items], dtype=np.int64),
        )

    @classmethod
    def load(cls, path: Path) -> "SequenceStore":
        data = np.load(path)
        return cls(
            values=data["values"],
            offsets=data["offsets"],
            num_items=int(data["num_items"][0]),
        )


def build_sequence_store(frame: pd.DataFrame, min_history: int = 5) -> SequenceStore:
    required = {"user_id", "video_id", "timestamp"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    clean = frame.loc[:, ["user_id", "video_id", "timestamp"]].dropna()
    clean = clean.sort_values(["user_id", "timestamp", "video_id"], kind="stable")
    # Reserve item 0 for padding. KuaiRec video IDs are zero-based.
    clean["item_id"] = clean["video_id"].astype(np.int64) + 1

    sequences: list[np.ndarray] = []
    for _, group in clean.groupby("user_id", sort=True):
        items = group["item_id"].to_numpy(dtype=np.int32)
        if len(items) >= min_history:
            sequences.append(items)

    if not sequences:
        raise ValueError("No user sequences remain after filtering")

    lengths = np.asarray([len(seq) for seq in sequences], dtype=np.int64)
    offsets = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(lengths)])
    values = np.concatenate(sequences).astype(np.int32)
    return SequenceStore(values=values, offsets=offsets, num_items=int(values.max()))


def describe_store(store: SequenceStore) -> dict[str, object]:
    lengths = np.diff(store.offsets)
    return {
        "users": int(len(store)),
        "items_with_padding_excluded": int(store.num_items),
        "interactions": int(len(store.values)),
        "sequence_length": {
            "min": int(lengths.min()),
            "p25": float(np.percentile(lengths, 25)),
            "median": float(np.median(lengths)),
            "p75": float(np.percentile(lengths, 75)),
            "p95": float(np.percentile(lengths, 95)),
            "max": int(lengths.max()),
            "mean": float(lengths.mean()),
        },
    }


def save_metadata(metadata: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")


def pad_history(items: np.ndarray, max_len: int) -> np.ndarray:
    result = np.zeros(max_len, dtype=np.int64)
    selected = items[-max_len:]
    result[-len(selected) :] = selected
    return result


class SASRecTrainDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(self, store: SequenceStore, max_len: int, seed: int = 42):
        self.store = store
        self.max_len = max_len
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Select a reproducible but different negative sample stream per epoch."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.store)

    def __getitem__(self, index: int):
        # Last two events are reserved for validation and test.
        sequence = self.store.sequence(index)[:-2]
        if len(sequence) < 2:
            raise ValueError("Training sequence is too short")

        inputs = np.zeros(self.max_len, dtype=np.int64)
        positives = np.zeros(self.max_len, dtype=np.int64)
        negatives = np.zeros(self.max_len, dtype=np.int64)
        nxt = int(sequence[-1])
        pos = self.max_len - 1
        # Training sampling may only use the training prefix. Validation and test
        # interactions are deliberately excluded to avoid temporal leakage.
        seen = set(int(x) for x in sequence)
        rng = np.random.default_rng(self.seed + index + self.epoch * len(self.store))

        for item in reversed(sequence[:-1]):
            inputs[pos] = int(item)
            positives[pos] = nxt
            negative = int(rng.integers(1, self.store.num_items + 1))
            while negative in seen:
                negative = int(rng.integers(1, self.store.num_items + 1))
            negatives[pos] = negative
            nxt = int(item)
            pos -= 1
            if pos < 0:
                break

        return (
            torch.from_numpy(inputs),
            torch.from_numpy(positives),
            torch.from_numpy(negatives),
        )


def evaluation_case(store: SequenceStore, user_index: int, split: str, max_len: int):
    full = store.sequence(user_index)
    if split == "validation":
        history, target = full[:-2], int(full[-2])
    elif split == "test":
        history, target = full[:-1], int(full[-1])
    else:
        raise ValueError("split must be 'validation' or 'test'")
    # Evaluation uses all observed positives only to prevent false negatives in
    # the candidate pool. They are never exposed to the model input.
    all_known_positives = set(int(x) for x in full)
    return pad_history(history, max_len), target, all_known_positives
