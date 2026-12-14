from __future__ import annotations

import torch
import torch.nn.functional as F


def listwise_logit_distillation_loss(
    student_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Match teacher and student distributions over the same candidate set."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if student_scores.shape != teacher_scores.shape:
        raise ValueError("student and teacher score tensors must have equal shapes")
    student_log_probabilities = F.log_softmax(student_scores / temperature, dim=-1)
    teacher_probabilities = F.softmax(teacher_scores / temperature, dim=-1)
    per_example = F.kl_div(
        student_log_probabilities,
        teacher_probabilities,
        reduction="none",
    ).sum(dim=-1)
    return per_example.mean() * temperature**2


def combined_distillation_loss(
    task_loss: torch.Tensor,
    student_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    temperature: float,
    task_weight: float,
    kd_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if task_weight < 0 or kd_weight < 0 or task_weight + kd_weight <= 0:
        raise ValueError("loss weights must be non-negative and not both zero")
    kd = listwise_logit_distillation_loss(student_scores, teacher_scores, temperature)
    total = task_weight * task_loss + kd_weight * kd
    return total, task_loss, kd
