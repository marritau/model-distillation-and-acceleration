from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.data.sequences import SequenceStore
from src.evaluation.ranking import evaluate_sampled
from src.models.sasrec import SASRec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequences", type=Path, default=Path("data/processed/sequences.npz"))
    parser.add_argument("--evaluation-seed", type=int, default=12026)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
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
    store = SequenceStore.load(args.sequences)
    result = evaluate_sampled(
        model,
        store,
        "test",
        config["max_len"],
        negatives=config["eval_negatives"],
        seed=args.evaluation_seed,
        device="cpu",
        max_users=None,
        batch_size=config["batch_size"],
    )
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    summary["test"] = result.as_dict()
    summary["evaluation_seed"] = args.evaluation_seed
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(result.as_dict()))


if __name__ == "__main__":
    main()
