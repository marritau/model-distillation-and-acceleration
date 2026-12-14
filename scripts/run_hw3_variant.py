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
from src.evaluation.ranking import evaluate_sampled
from src.models.sasrec import SASRec, parameter_summary
from src.optimization.compression import (
    prune_ffn_weights,
    quantize_for_cpu,
    serialized_state_size_mb,
    weight_sparsity,
)


def load_model(checkpoint_path: Path) -> tuple[SASRec, dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint["config"]
    model = SASRec(
        num_items=checkpoint["num_items"],
        max_len=config["max_len"],
        hidden_dim=config["hidden_dim"],
        num_blocks=config["num_blocks"],
        num_heads=config["num_heads"],
        dropout=config["dropout"],
    )
    model.load_state_dict(checkpoint["model_state"])
    return model.eval(), config


def benchmark(
    model: torch.nn.Module,
    store: SequenceStore,
    sequence_length: int,
    warmup: int,
    iterations: int,
) -> dict[str, float | int]:
    history, _, _ = evaluation_case(store, 0, "test", sequence_length)
    sequences = torch.as_tensor(history[None, :], dtype=torch.long)
    candidates = torch.arange(1, 1001, dtype=torch.long)[None, :]
    with torch.inference_mode():
        for _ in range(warmup):
            model.score_candidates(sequences, candidates)
        timings_ms: list[float] = []
        for _ in range(iterations):
            start = time.perf_counter_ns()
            model.score_candidates(sequences, candidates)
            timings_ms.append((time.perf_counter_ns() - start) / 1e6)
    mean_ms = statistics.fmean(timings_ms)
    return {
        "sequence_length": sequence_length,
        "batch_size": 1,
        "candidates": 1000,
        "warmup": warmup,
        "iterations": iterations,
        "mean_ms": mean_ms,
        "median_ms": statistics.median(timings_ms),
        "p95_ms": float(np.percentile(np.asarray(timings_ms), 95)),
        "throughput_requests_s": 1000 / mean_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sequences", type=Path, default=Path("data/processed/sequences.npz"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=["fp32", "int8", "pruned"], required=True)
    parser.add_argument("--sequence-length", type=int, required=True)
    parser.add_argument("--pruning-amount", type=float, default=0.3)
    parser.add_argument("--evaluation-seed", type=int, default=12026)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=500)
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model, config = load_model(args.checkpoint)
    source_model_summary = parameter_summary(model)
    if args.variant == "int8":
        model = quantize_for_cpu(model)
    elif args.variant == "pruned":
        model = prune_ffn_weights(model, args.pruning_amount)

    store = SequenceStore.load(args.sequences)
    # Measure runtime memory before the larger evaluation tensors affect the
    # process high-water mark. Every variant is launched in a fresh process.
    latency = benchmark(
        model, store, args.sequence_length, args.warmup, args.iterations
    )
    memory = psutil.Process(os.getpid()).memory_info()
    quality = evaluate_sampled(
        model,
        store,
        "test",
        args.sequence_length,
        negatives=config["eval_negatives"],
        seed=args.evaluation_seed,
        device="cpu",
        max_users=None,
        batch_size=config["batch_size"],
    )
    runtime_model_summary = parameter_summary(model)
    if args.variant == "int8":
        runtime_model_summary.update(
            {
                "source_fp32_parameters": source_model_summary["parameters"],
                "source_fp32_size_mb": source_model_summary["fp32_size_mb"],
                "parameter_count_scope": (
                    "registered parameters only; packed quantized weights are excluded"
                ),
            }
        )
    result = {
        "variant": args.variant,
        "sequence_length": args.sequence_length,
        "pruning_amount": args.pruning_amount if args.variant == "pruned" else None,
        "quality": quality.as_dict(),
        "benchmark": latency,
        "model": runtime_model_summary,
        "serialized_state_size_mb": serialized_state_size_mb(model),
        "weight_sparsity": weight_sparsity(model),
        "protocol": {
            "evaluation_seed": args.evaluation_seed,
            "evaluation_negatives": config["eval_negatives"],
            "threads": 1,
            "precision": "INT8 weights with dynamic linear activations"
            if args.variant == "int8"
            else "FP32",
            "timer": "time.perf_counter_ns",
        },
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "rss_mb_after_benchmark": memory.rss / 1024**2,
            "peak_working_set_mb": getattr(memory, "peak_wset", memory.rss) / 1024**2,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
