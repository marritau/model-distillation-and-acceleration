from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from src.data.sequences import SequenceStore, evaluation_case


@dataclass
class RankingResult:
    users: int
    ndcg_at_10: float
    recall_at_10: float
    mrr_at_10: float

    def as_dict(self) -> dict[str, int | float]:
        return {
            "users": self.users,
            "ndcg_at_10": self.ndcg_at_10,
            "recall_at_10": self.recall_at_10,
            "mrr_at_10": self.mrr_at_10,
        }


def metrics_from_rank(rank_zero_based: int, k: int = 10) -> tuple[float, float, float]:
    if rank_zero_based >= k:
        return 0.0, 0.0, 0.0
    return (
        1.0 / math.log2(rank_zero_based + 2),
        1.0,
        1.0 / (rank_zero_based + 1),
    )


@torch.inference_mode()
def evaluate_sampled(
    model: torch.nn.Module,
    store: SequenceStore,
    split: str,
    max_len: int,
    negatives: int = 100,
    seed: int = 42,
    device: str = "cpu",
    max_users: int | None = None,
    batch_size: int = 128,
) -> RankingResult:
    model.eval().to(device)
    ndcg = recall = mrr = 0.0
    user_count = min(len(store), max_users or len(store))
    for start in range(0, user_count, batch_size):
        histories: list[np.ndarray] = []
        candidate_rows: list[np.ndarray] = []
        for user_index in range(start, min(start + batch_size, user_count)):
            history, target, seen = evaluation_case(store, user_index, split, max_len)
            rng = np.random.default_rng(seed + user_index)
            sampled: list[int] = []
            forbidden = set(seen)
            forbidden.add(target)
            while len(sampled) < negatives:
                item = int(rng.integers(1, store.num_items + 1))
                if item not in forbidden:
                    sampled.append(item)
                    forbidden.add(item)
            histories.append(history)
            candidate_rows.append(np.asarray([target, *sampled], dtype=np.int64))
        scores = model.score_candidates(
            torch.as_tensor(np.stack(histories), dtype=torch.long, device=device),
            torch.as_tensor(np.stack(candidate_rows), dtype=torch.long, device=device),
        )
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Evaluation produced non-finite candidate scores")
        ranks = (scores[:, 1:] > scores[:, :1]).sum(dim=1).cpu().tolist()
        for rank in ranks:
            values = metrics_from_rank(int(rank))
            ndcg += values[0]
            recall += values[1]
            mrr += values[2]
    return RankingResult(
        users=user_count,
        ndcg_at_10=ndcg / user_count,
        recall_at_10=recall / user_count,
        mrr_at_10=mrr / user_count,
    )
