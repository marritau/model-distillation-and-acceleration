from __future__ import annotations

import torch
import torch.nn.functional as F

from src.training.baseline import sasrec_loss


def pairwise_logit_distillation_loss(
    student_positive: torch.Tensor,
    student_negative: torch.Tensor,
    teacher_positive: torch.Tensor,
    teacher_negative: torch.Tensor,
    positives: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Distil the teacher's relative preference for positive vs negative items."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    mask = positives.ne(0)
    student_pairs = torch.stack(
        [student_negative[mask], student_positive[mask]], dim=-1
    )
    teacher_pairs = torch.stack(
        [teacher_negative[mask], teacher_positive[mask]], dim=-1
    )
    student_log_probabilities = F.log_softmax(student_pairs / temperature, dim=-1)
    teacher_probabilities = F.softmax(teacher_pairs / temperature, dim=-1)
    per_position = F.kl_div(
        student_log_probabilities,
        teacher_probabilities,
        reduction="none",
    ).sum(dim=-1)
    return per_position.mean() * temperature**2


def combined_distillation_loss(
    student_positive: torch.Tensor,
    student_negative: torch.Tensor,
    teacher_positive: torch.Tensor,
    teacher_negative: torch.Tensor,
    positives: torch.Tensor,
    temperature: float,
    task_weight: float,
    kd_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if task_weight < 0 or kd_weight < 0 or task_weight + kd_weight <= 0:
        raise ValueError("loss weights must be non-negative and not both zero")
    task = sasrec_loss(student_positive, student_negative, positives)
    kd = pairwise_logit_distillation_loss(
        student_positive,
        student_negative,
        teacher_positive,
        teacher_negative,
        positives,
        temperature,
    )
    total = task_weight * task + kd_weight * kd
    return total, task, kd
