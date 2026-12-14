from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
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


def sample_listwise_candidates(
    sequences: torch.Tensor,
    targets: torch.Tensor,
    num_items: int,
    candidate_count: int,
    rng: np.random.Generator,
) -> torch.Tensor:
    """Create one-positive candidate sets without training-prefix false negatives."""
    rows: list[list[int]] = []
    for sequence, target in zip(sequences.cpu().numpy(), targets.cpu().numpy()):
        forbidden = set(int(item) for item in sequence if item != 0)
        forbidden.add(int(target))
        negatives: list[int] = []
        while len(negatives) < candidate_count - 1:
            item = int(rng.integers(1, num_items + 1))
            if item not in forbidden:
                negatives.append(item)
                forbidden.add(item)
        rows.append([int(target), *negatives])
    return torch.as_tensor(rows, dtype=torch.long, device=sequences.device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sequences", type=Path, default=Path("data/processed/sequences.npz"))
    parser.add_argument("--teacher-checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, help="Override the config seed")
    parser.add_argument("--eval-users", type=int, default=None)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.seed is not None:
        config["seed"] = args.seed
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
        dataset.set_epoch(epoch - 1)
        candidate_rng = np.random.default_rng(config["seed"] + epoch * 1_000_003)
        student.train()
        epoch_start = time.perf_counter()
        total_sum = task_sum = kd_sum = 0.0
        for sequences, positives, negatives in loader:
            sequences = sequences.to(args.device)
            positives = positives.to(args.device)
            negatives = negatives.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            # Encode once and reuse the representations for task and KD losses.
            student_features = student.encode(sequences)
            student_positive, student_negative = student.training_logits_from_features(
                student_features, positives, negatives
            )
            task = sasrec_loss(student_positive, student_negative, positives)
            if teacher is None:
                total = task
                kd = torch.zeros((), device=args.device)
            else:
                # The final positive is the next item for the complete training
                # prefix. Both models score the same listwise candidate set.
                candidates = sample_listwise_candidates(
                    sequences,
                    positives[:, -1],
                    store.num_items,
                    config["distillation_candidates"],
                    candidate_rng,
                )
                student_scores = student.score_candidates_from_features(
                    student_features[:, -1, :], candidates
                )
                # Teacher weights are frozen and no autograd graph is retained.
                with torch.inference_mode():
                    teacher_features = teacher.encode(sequences)
                    teacher_scores = teacher.score_candidates_from_features(
                        teacher_features[:, -1, :], candidates
                    )
                total, task, kd = combined_distillation_loss(
                    task,
                    student_scores,
                    teacher_scores,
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
            seed=config.get("evaluation_seed", 2026),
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
            # Model selection uses validation only. Test is evaluated once after
            # the best checkpoint has been fixed.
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
        seed=config.get("evaluation_seed", 2026) + 10_000,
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
