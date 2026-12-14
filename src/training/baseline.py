from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sasrec_loss(
    positive_logits: torch.Tensor,
    negative_logits: torch.Tensor,
    positives: torch.Tensor,
) -> torch.Tensor:
    mask = positives.ne(0)
    criterion = nn.BCEWithLogitsLoss()
    positive_loss = criterion(positive_logits[mask], torch.ones_like(positive_logits[mask]))
    negative_loss = criterion(negative_logits[mask], torch.zeros_like(negative_logits[mask]))
    return positive_loss + negative_loss
