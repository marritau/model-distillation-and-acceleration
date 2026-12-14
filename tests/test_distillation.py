import torch

from src.training.distillation import (
    combined_distillation_loss,
    pairwise_logit_distillation_loss,
)


def test_kd_loss_is_zero_for_identical_logits():
    positive = torch.tensor([[0.0, 1.0, 2.0]])
    negative = torch.tensor([[0.0, -1.0, -2.0]])
    mask = torch.tensor([[0, 1, 1]])
    loss = pairwise_logit_distillation_loss(
        positive, negative, positive, negative, mask, temperature=2.0
    )
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-7)


def test_combined_kd_loss_backpropagates_only_to_student():
    student_positive = torch.tensor([[0.2, 0.3]], requires_grad=True)
    student_negative = torch.tensor([[-0.2, -0.3]], requires_grad=True)
    teacher_positive = torch.tensor([[1.0, 1.2]])
    teacher_negative = torch.tensor([[-1.0, -1.2]])
    positives = torch.tensor([[1, 2]])
    total, task, kd = combined_distillation_loss(
        student_positive,
        student_negative,
        teacher_positive,
        teacher_negative,
        positives,
        temperature=2.0,
        task_weight=0.6,
        kd_weight=0.4,
    )
    total.backward()
    assert torch.isfinite(total)
    assert torch.isfinite(task)
    assert torch.isfinite(kd)
    assert student_positive.grad is not None
    assert student_negative.grad is not None
