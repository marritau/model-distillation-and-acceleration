import torch

from src.training.distillation import (
    combined_distillation_loss,
    listwise_logit_distillation_loss,
)


def test_kd_loss_is_zero_for_identical_logits():
    scores = torch.tensor([[0.0, 1.0, 2.0]])
    loss = listwise_logit_distillation_loss(scores, scores, temperature=2.0)
    assert torch.isclose(loss, torch.tensor(0.0), atol=2e-7)


def test_combined_kd_loss_backpropagates_only_to_student():
    task_input = torch.tensor(0.7, requires_grad=True)
    student_scores = torch.tensor([[0.2, 0.3, -0.1]], requires_grad=True)
    teacher_scores = torch.tensor([[1.0, 1.2, -1.0]])
    total, task, kd = combined_distillation_loss(
        task_input,
        student_scores,
        teacher_scores,
        temperature=2.0,
        task_weight=0.6,
        kd_weight=0.4,
    )
    total.backward()
    assert torch.isfinite(total)
    assert torch.isfinite(task)
    assert torch.isfinite(kd)
    assert student_scores.grad is not None
