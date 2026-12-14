from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from src.data.sequences import SequenceStore, evaluation_case
from src.models.sasrec import SASRec, parameter_summary


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values), q))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sequences", type=Path, default=Path("data/processed/sequences.npz"))
    parser.add_argument("--output", type=Path, default=Path("results/benchmarks/hw1_cpu.json"))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--sequence-lengths", type=int, nargs="+", default=[20, 50, 100])
    parser.add_argument("--candidate-counts", type=int, nargs="+", default=[100, 500, 1000])
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    config = checkpoint["config"]
    store = SequenceStore.load(args.sequences)
    model = SASRec(
        num_items=checkpoint["num_items"],
        max_len=config["max_len"],
        hidden_dim=config["hidden_dim"],
        num_blocks=config["num_blocks"],
        num_heads=config["num_heads"],
        dropout=config["dropout"],
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    rng = np.random.default_rng(42)
    rows: list[dict[str, float | int]] = []

    with torch.inference_mode():
        for sequence_length in args.sequence_lengths:
            for batch_size in args.batch_sizes:
                for candidate_count in args.candidate_counts:
                    histories = []
                    for user_index in range(batch_size):
                        history, _, _ = evaluation_case(store, user_index, "test", sequence_length)
                        histories.append(history)
                    sequences = torch.as_tensor(np.stack(histories), dtype=torch.long)
                    candidates = torch.as_tensor(
                        rng.integers(
                            1,
                            store.num_items + 1,
                            size=(batch_size, candidate_count),
                            dtype=np.int64,
                        )
                    )
                    for _ in range(args.warmup):
                        model.score_candidates(sequences, candidates)
                    timings_ms: list[float] = []
                    for _ in range(args.iterations):
                        start = time.perf_counter_ns()
                        model.score_candidates(sequences, candidates)
                        timings_ms.append((time.perf_counter_ns() - start) / 1e6)
                    rows.append(
                        {
                            "sequence_length": sequence_length,
                            "batch_size": batch_size,
                            "candidates": candidate_count,
                            "iterations": args.iterations,
                            "mean_ms": statistics.fmean(timings_ms),
                            "median_ms": statistics.median(timings_ms),
                            "p90_ms": percentile(timings_ms, 90),
                            "p95_ms": percentile(timings_ms, 95),
                            "throughput_requests_s": batch_size / (statistics.fmean(timings_ms) / 1000),
                        }
                    )
                    print(json.dumps(rows[-1]))

    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()
    result = {
        "protocol": {
            "threads": args.threads,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "precision": "FP32",
            "timer": "time.perf_counter_ns",
        },
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "rss_mb_after_benchmark": memory_info.rss / 1024**2,
            "peak_working_set_mb": getattr(memory_info, "peak_wset", memory_info.rss) / 1024**2,
        },
        "model": parameter_summary(model),
        "checkpoint_size_mb": args.checkpoint.stat().st_size / 1024**2,
        "measurements": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
