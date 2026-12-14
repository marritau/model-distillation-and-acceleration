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
from src.training.distillation import combined_distillation_loss


def model_from_config(num_items: int, config: dict) -> SASRec:
    return SASRec(
        num_items=num_items,
        max_len=config["max_len"],
        hidden_dim=config["hidden_dim"],
        num_blocks=config["num_blocks"],
        num_heads=config["num_heads"],
        dropout=config["dropout"],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sequences", type=Path, default=Path("data/processed/sequences.npz"))
    parser.add_argument("--teacher-checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--eval-users", type=int, default=None)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    use_distillation = bool(config.get("distillation", False))
    if use_distillation and args.teacher_checkpoint is None:
        parser.error("--teacher-checkpoint is required when distillation=true")

    set_seed(config["seed"])
    store = SequenceStore.load(args.sequences)
    dataset = SASRecTrainDataset(store, config["max_len"], config["seed"])
    loader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=0,
    )
    student = model_from_config(store.num_items, config).to(args.device)
    teacher = None
    if use_distillation:
        teacher_checkpoint = torch.load(args.teacher_checkpoint, map_location=args.device)
        teacher = model_from_config(
            teacher_checkpoint["num_items"], teacher_checkpoint["config"]
        ).to(args.device)
        teacher.load_state_dict(teacher_checkpoint["model_state"])
        teacher.eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)

    optimizer = Adam(
        student.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float | int]] = []
    best_ndcg = -1.0
    stale_epochs = 0
    training_start = time.perf_counter()

    for epoch in range(1, config["epochs"] + 1):
        student.train()
        epoch_start = time.perf_counter()
        total_sum = task_sum = kd_sum = 0.0
        for sequences, positives, negatives in loader:
            sequences = sequences.to(args.device)
            positives = positives.to(args.device)
            negatives = negatives.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            student_positive, student_negative = student.training_logits(
                sequences, positives, negatives
            )
            if teacher is None:
                total = task = sasrec_loss(student_positive, student_negative, positives)
                kd = torch.zeros((), device=args.device)
            else:
                with torch.inference_mode():
                    teacher_positive, teacher_negative = teacher.training_logits(
                        sequences, positives, negatives
                    )
                total, task, kd = combined_distillation_loss(
                    student_positive,
                    student_negative,
                    teacher_positive,
                    teacher_negative,
                    positives,
                    config["temperature"],
                    config["task_weight"],
                    config["kd_weight"],
                )
            total.backward()
            optimizer.step()
            total_sum += float(total.item())
            task_sum += float(task.item())
            kd_sum += float(kd.item())

        validation = evaluate_sampled(
            student,
            store,
            "validation",
            config["max_len"],
            negatives=config["eval_negatives"],
            seed=config["seed"],
            device=args.device,
            max_users=args.eval_users or config.get("validation_users_per_epoch"),
            batch_size=config["batch_size"],
        )
        row = {
            "epoch": epoch,
            "total_loss": total_sum / len(loader),
            "task_loss": task_sum / len(loader),
            "kd_loss": kd_sum / len(loader),
            "seconds": time.perf_counter() - epoch_start,
            **validation.as_dict(),
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if validation.ndcg_at_10 > best_ndcg:
            best_ndcg = validation.ndcg_at_10
            stale_epochs = 0
            torch.save(
                {
                    "model_state": student.state_dict(),
                    "config": config,
                    "num_items": store.num_items,
                },
                args.output_dir / "best.pt",
            )
        else:
            stale_epochs += 1
            if stale_epochs >= config["early_stopping_patience"]:
                break

    checkpoint = torch.load(args.output_dir / "best.pt", map_location=args.device)
    student.load_state_dict(checkpoint["model_state"])
    test_result = evaluate_sampled(
        student,
        store,
        "test",
        config["max_len"],
        negatives=config["eval_negatives"],
        seed=config["seed"] + 10_000,
        device=args.device,
        max_users=None,
        batch_size=config["batch_size"],
    )
    summary = {
        "model": "SASRec student KD" if use_distillation else "SASRec student plain",
        "config": config,
        "model_summary": parameter_summary(student),
        "best_validation_ndcg_at_10": best_ndcg,
        "test": test_result.as_dict(),
        "epochs_completed": len(history),
        "total_training_seconds": time.perf_counter() - training_start,
        "teacher_checkpoint_reused": str(args.teacher_checkpoint) if use_distillation else None,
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
    print(json.dumps(summary["test"], indent=2), flush=True)


if __name__ == "__main__":
    main()
