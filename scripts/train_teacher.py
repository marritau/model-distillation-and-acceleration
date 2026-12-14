from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import torch
from torch.optim import Adam
from torch.utils.data import DataLoader

from src.data.sequences import SASRecTrainDataset, SequenceStore
from src.evaluation.ranking import evaluate_sampled
from src.models.sasrec import SASRec, parameter_summary
from src.training.baseline import sasrec_loss, set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/hw1_baseline.json"))
    parser.add_argument("--sequences", type=Path, default=Path("data/processed/sequences.npz"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/hw1_teacher"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, help="Override the config seed")
    parser.add_argument("--eval-users", type=int, default=None,
                        help="Override users evaluated each epoch; final test remains full")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.seed is not None:
        config["seed"] = args.seed
    set_seed(config["seed"])
    store = SequenceStore.load(args.sequences)
    dataset = SASRecTrainDataset(store, config["max_len"], config["seed"])
    loader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=0,
    )
    model = SASRec(
        num_items=store.num_items,
        max_len=config["max_len"],
        hidden_dim=config["hidden_dim"],
        num_blocks=config["num_blocks"],
        num_heads=config["num_heads"],
        dropout=config["dropout"],
    ).to(args.device)
    optimizer = Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float | int]] = []
    best_ndcg = -1.0
    stale_epochs = 0
    training_start = time.perf_counter()

    for epoch in range(1, config["epochs"] + 1):
        # Use a reproducible but different negative sample stream each epoch.
        dataset.set_epoch(epoch - 1)
        model.train()
        epoch_start = time.perf_counter()
        loss_sum = 0.0
        for sequences, positives, negatives in loader:
            sequences = sequences.to(args.device)
            positives = positives.to(args.device)
            negatives = negatives.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            positive_logits, negative_logits = model.training_logits(
                sequences, positives, negatives
            )
            loss = sasrec_loss(positive_logits, negative_logits, positives)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item())

        validation = evaluate_sampled(
            model,
            store,
            "validation",
            config["max_len"],
            negatives=config["eval_negatives"],
            seed=config.get("evaluation_seed", 2026),
            device=args.device,
            max_users=args.eval_users or config.get("validation_users_per_epoch"),
            batch_size=config["batch_size"],
        )
        row = {
            "epoch": epoch,
            "loss": loss_sum / len(loader),
            "seconds": time.perf_counter() - epoch_start,
            **validation.as_dict(),
        }
        history.append(row)
        print(json.dumps(row))
        if validation.ndcg_at_10 > best_ndcg:
            best_ndcg = validation.ndcg_at_10
            stale_epochs = 0
            torch.save(
                {"model_state": model.state_dict(), "config": config, "num_items": store.num_items},
                args.output_dir / "best.pt",
            )
        else:
            stale_epochs += 1
            if stale_epochs >= config["early_stopping_patience"]:
                break

    checkpoint = torch.load(args.output_dir / "best.pt", map_location=args.device)
    model.load_state_dict(checkpoint["model_state"])
    test_result = evaluate_sampled(
        model,
        store,
        "test",
        config["max_len"],
        negatives=config["eval_negatives"],
        seed=config.get("evaluation_seed", 2026) + 10_000,
        device=args.device,
        max_users=None,
        batch_size=config["batch_size"],
    )
    summary = {
        "model": "SASRec teacher FP32",
        "config": config,
        "model_summary": parameter_summary(model),
        "best_validation_ndcg_at_10": best_ndcg,
        "test": test_result.as_dict(),
        "epochs_completed": len(history),
        "total_training_seconds": time.perf_counter() - training_start,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": args.device,
            "platform": platform.platform(),
            "torch_threads": torch.get_num_threads(),
        },
        "history": history,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary["test"], indent=2))


if __name__ == "__main__":
    main()
