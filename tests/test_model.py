import torch

from src.models.sasrec import SASRec
from src.training.baseline import sasrec_loss


def test_sasrec_shapes_and_finite_loss():
    model = SASRec(num_items=20, max_len=5, hidden_dim=8, num_blocks=1, num_heads=2)
    sequences = torch.tensor([[0, 0, 1, 2, 3], [0, 4, 5, 6, 7]])
    positives = torch.tensor([[0, 0, 2, 3, 4], [0, 5, 6, 7, 8]])
    negatives = torch.tensor([[0, 0, 9, 10, 11], [0, 12, 13, 14, 15]])
    positive_logits, negative_logits = model.training_logits(
        sequences, positives, negatives
    )
    assert positive_logits.shape == sequences.shape
    assert negative_logits.shape == sequences.shape
    assert torch.isfinite(sasrec_loss(positive_logits, negative_logits, positives))
    candidates = torch.tensor([[1, 2, 3], [4, 5, 6]])
    assert model.score_candidates(sequences, candidates).shape == (2, 3)


def test_training_step_keeps_parameters_finite():
    model = SASRec(num_items=20, max_len=5, hidden_dim=8, num_blocks=2, num_heads=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    sequences = torch.tensor([[0, 0, 1, 2, 3], [0, 4, 5, 6, 7]])
    positives = torch.tensor([[0, 0, 2, 3, 4], [0, 5, 6, 7, 8]])
    negatives = torch.tensor([[0, 0, 9, 10, 11], [0, 12, 13, 14, 15]])
    positive_logits, negative_logits = model.training_logits(
        sequences, positives, negatives
    )
    loss = sasrec_loss(positive_logits, negative_logits, positives)
    loss.backward()
    optimizer.step()
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
