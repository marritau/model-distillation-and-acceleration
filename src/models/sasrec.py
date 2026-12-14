from __future__ import annotations

import torch
from torch import nn


class SASRecBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.attention_norm = nn.LayerNorm(hidden_dim)
        self.attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        length = x.size(1)
        causal_mask = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=x.device), diagonal=1
        )
        normalized = self.attention_norm(x)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            attn_mask=causal_mask,
            need_weights=False,
        )
        x = x + attended
        x = x + self.ffn(self.ffn_norm(x))
        return x.masked_fill(padding_mask.unsqueeze(-1), 0.0)


class SASRec(nn.Module):
    def __init__(
        self,
        num_items: int,
        max_len: int = 100,
        hidden_dim: int = 128,
        num_blocks: int = 4,
        num_heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.num_items = num_items
        self.max_len = max_len
        self.hidden_dim = hidden_dim
        self.item_embedding = nn.Embedding(num_items + 1, hidden_dim, padding_idx=0)
        self.position_embedding = nn.Embedding(max_len, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            SASRecBlock(hidden_dim, num_heads, dropout) for _ in range(num_blocks)
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)
        with torch.no_grad():
            self.item_embedding.weight[0].zero_()

    def encode(self, sequences: torch.Tensor) -> torch.Tensor:
        batch, length = sequences.shape
        # QuantizedEmbedding requires contiguous indices on the CPU backend.
        positions = (
            torch.arange(length, device=sequences.device)
            .expand(batch, length)
            .contiguous()
        )
        padding_mask = sequences.eq(0)
        x = self.item_embedding(sequences) * (self.hidden_dim**0.5)
        x = self.dropout(x + self.position_embedding(positions))
        x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        for block in self.blocks:
            x = block(x, padding_mask)
        return self.final_norm(x).masked_fill(padding_mask.unsqueeze(-1), 0.0)

    def training_logits(
        self, sequences: torch.Tensor, positives: torch.Tensor, negatives: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encode(sequences)
        return self.training_logits_from_features(features, positives, negatives)

    def training_logits_from_features(
        self,
        features: torch.Tensor,
        positives: torch.Tensor,
        negatives: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positive_logits = (features * self.item_embedding(positives)).sum(dim=-1)
        negative_logits = (features * self.item_embedding(negatives)).sum(dim=-1)
        return positive_logits, negative_logits

    def score_candidates(
        self, sequences: torch.Tensor, candidates: torch.Tensor
    ) -> torch.Tensor:
        features = self.encode(sequences)[:, -1, :]
        return self.score_candidates_from_features(features, candidates)

    def score_candidates_from_features(
        self, final_features: torch.Tensor, candidates: torch.Tensor
    ) -> torch.Tensor:
        candidate_vectors = self.item_embedding(candidates)
        return torch.einsum("bd,bcd->bc", final_features, candidate_vectors)


def parameter_summary(model: nn.Module) -> dict[str, int | float]:
    parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return {
        "parameters": parameters,
        "trainable_parameters": trainable,
        "fp32_size_mb": parameters * 4 / 1024**2,
    }
