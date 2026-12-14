from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from src.data.sequences import SequenceStore, evaluation_case
from src.models.sasrec import SASRec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sequences", type=Path, default=Path("data/processed/sequences.npz"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/profiles"))
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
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
    history, _, _ = evaluation_case(store, 0, "test", config["max_len"])
    sequences = torch.as_tensor(history).unsqueeze(0)
    candidates = torch.arange(1, 1001).unsqueeze(0)
    with torch.inference_mode():
        for _ in range(20):
            model.score_candidates(sequences, candidates)
        with profile(
            activities=[ProfilerActivity.CPU],
            record_shapes=True,
            profile_memory=True,
            with_flops=True,
        ) as prof:
            for _ in range(50):
                with record_function("sasrec_score_candidates"):
                    model.score_candidates(sequences, candidates)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prof.export_chrome_trace(str(args.output_dir / "hw1_cpu_trace.json"))
    table = prof.key_averages().table(
        sort_by="self_cpu_time_total", row_limit=25
    )
    (args.output_dir / "hw1_operator_table.txt").write_text(table, encoding="utf-8")
    summary = []
    for event in prof.key_averages()[:]:
        summary.append(
            {
                "operator": event.key,
                "self_cpu_time_us": event.self_cpu_time_total,
                "cpu_time_us": event.cpu_time_total,
                "calls": event.count,
                "self_cpu_memory_bytes": event.self_cpu_memory_usage,
                "flops": event.flops,
            }
        )
    summary.sort(key=lambda row: row["self_cpu_time_us"], reverse=True)
    (args.output_dir / "hw1_operator_summary.json").write_text(
        json.dumps(summary[:50], indent=2), encoding="utf-8"
    )
    print(table)


if __name__ == "__main__":
    main()
