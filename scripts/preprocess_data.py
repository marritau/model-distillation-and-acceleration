from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.data.sequences import build_sequence_store, describe_store, save_metadata


def sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--min-history", type=int, default=5)
    args = parser.parse_args()

    frame = pd.read_csv(
        args.input,
        usecols=["user_id", "video_id", "timestamp", "watch_ratio"],
        dtype={"user_id": "int32", "video_id": "int32", "timestamp": "float64"},
    )
    raw_summary = {
        "rows": int(len(frame)),
        "users": int(frame["user_id"].nunique()),
        "items": int(frame["video_id"].nunique()),
        "timestamp_min": float(frame["timestamp"].min()),
        "timestamp_max": float(frame["timestamp"].max()),
        "watch_ratio_mean": float(frame["watch_ratio"].mean()),
        "watch_ratio_median": float(frame["watch_ratio"].median()),
        "watch_ratio_p95": float(frame["watch_ratio"].quantile(0.95)),
        "missing_values": {key: int(value) for key, value in frame.isna().sum().items()},
    }
    store = build_sequence_store(frame, min_history=args.min_history)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    store.save(args.output_dir / "sequences.npz")
    metadata = {
        "source": "KuaiRec 2.0 big_matrix.csv",
        "source_sha256": sha256(args.input),
        "preprocessing": {
            "positive_rule": "every recorded view is an ordered interaction",
            "item_mapping": "video_id + 1; item 0 reserved for padding",
            "ordering": "user_id, timestamp, video_id with stable sort",
            "minimum_history": args.min_history,
            "split": "leave-two-out per user: penultimate validation, final test",
            "training_negatives": "resampled each epoch; exclude training-prefix positives only",
            "evaluation_negatives": "fixed by seed; exclude every known user positive",
            "evaluation_seed": 12026,
        },
        "raw": raw_summary,
        "processed": describe_store(store),
    }
    save_metadata(metadata, args.output_dir / "metadata.json")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
