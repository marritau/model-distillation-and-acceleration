import torch

from src.models.sasrec import SASRec
from src.optimization.compression import prune_ffn_weights, quantize_for_cpu, weight_sparsity


def test_quantized_model_preserves_scoring_interface():
    model = SASRec(num_items=20, max_len=5, hidden_dim=8, num_blocks=1, num_heads=2)
    quantized = quantize_for_cpu(model)
    scores = quantized.score_candidates(
        torch.tensor([[0, 1, 2, 3, 4]]), torch.tensor([[1, 5, 6]])
    )
    assert scores.shape == (1, 3)
    assert torch.isfinite(scores).all()


def test_pruning_creates_expected_sparsity():
    model = SASRec(num_items=20, max_len=5, hidden_dim=8, num_blocks=1, num_heads=2)
    before = weight_sparsity(model)
    prune_ffn_weights(model, amount=0.5)
    assert weight_sparsity(model) > before
