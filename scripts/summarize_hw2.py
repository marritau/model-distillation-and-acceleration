from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


METRICS = ("ndcg_at_10", "recall_at_10", "mrr_at_10")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def aggregate(paths: list[Path]) -> dict:
    runs = [load(path) for path in paths]
    result: dict[str, object] = {
        "seeds": [run["config"]["seed"] for run in runs],
        "runs": [
            {"seed": run["config"]["seed"], **run["test"]} for run in runs
        ],
    }
    for metric in METRICS:
        values = [float(run["test"][metric]) for run in runs]
        result[metric] = {
            "mean": statistics.fmean(values),
            "sample_std": statistics.stdev(values),
        }
    result["training_seconds"] = {
        "mean": statistics.fmean(float(run["total_training_seconds"]) for run in runs),
        "sample_std": statistics.stdev(
            float(run["total_training_seconds"]) for run in runs
        ),
    }
    result["model_summary"] = runs[0]["model_summary"]
    return result


def canonical_benchmark(path: Path) -> dict:
    benchmark = load(path)
    measurement = next(
        row
        for row in benchmark["measurements"]
        if row["sequence_length"] == 100
        and row["batch_size"] == 1
        and row["candidates"] == 1000
    )
    return {
        "protocol": benchmark["protocol"],
        "measurement": measurement,
        "peak_working_set_mb": benchmark["environment"]["peak_working_set_mb"],
        "checkpoint_size_mb": benchmark["checkpoint_size_mb"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-summary", type=Path, required=True)
    parser.add_argument("--plain", type=Path, nargs=3, required=True)
    parser.add_argument("--kd", type=Path, nargs=3, required=True)
    parser.add_argument("--teacher-benchmark", type=Path, required=True)
    parser.add_argument("--plain-benchmark", type=Path, required=True)
    parser.add_argument("--kd-benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    teacher = load(args.teacher_summary)
    plain = aggregate(args.plain)
    kd = aggregate(args.kd)
    teacher_benchmark = canonical_benchmark(args.teacher_benchmark)
    plain_benchmark = canonical_benchmark(args.plain_benchmark)
    kd_benchmark = canonical_benchmark(args.kd_benchmark)
    result = {
        "protocol": {
            "dataset": "KuaiRec 2.0 big_matrix",
            "split": "leave-two-out per user",
            "evaluation": "one positive plus 100 fixed negatives excluding all known positives",
            "epochs": 5,
            "student_seeds": [42, 43, 44],
            "distillation": "listwise KL over one positive and 32 negatives",
        },
        "teacher": {
            "seed": teacher["config"]["seed"],
            "test": teacher["test"],
            "model_summary": teacher["model_summary"],
            "benchmark": teacher_benchmark,
        },
        "plain_student": {**plain, "benchmark": plain_benchmark},
        "kd_student": {**kd, "benchmark": kd_benchmark},
    }
    plain_ndcg = plain["ndcg_at_10"]["mean"]
    kd_ndcg = kd["ndcg_at_10"]["mean"]
    teacher_ndcg = teacher["test"]["ndcg_at_10"]
    result["derived"] = {
        "kd_ndcg_mean_gain": kd_ndcg - plain_ndcg,
        "kd_fraction_of_plain_teacher_gap_recovered": (
            (kd_ndcg - plain_ndcg) / (teacher_ndcg - plain_ndcg)
        ),
        "parameter_reduction_fraction": 1
        - kd["model_summary"]["parameters"] / teacher["model_summary"]["parameters"],
        "median_speedup": teacher_benchmark["measurement"]["median_ms"]
        / kd_benchmark["measurement"]["median_ms"],
        "p95_speedup": teacher_benchmark["measurement"]["p95_ms"]
        / kd_benchmark["measurement"]["p95_ms"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
