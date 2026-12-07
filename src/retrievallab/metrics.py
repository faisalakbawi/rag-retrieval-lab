"""Ranking metrics over per-question gold-passage ranks."""

import math


def recall_at_k(ranks: list[int | None], k: int) -> float:
    """Fraction of questions whose gold passage appears in the top k."""
    if not ranks:
        return 0.0
    hits = sum(1 for r in ranks if r is not None and r <= k)
    return hits / len(ranks)


def mrr_at_k(ranks: list[int | None], k: int) -> float:
    """Mean reciprocal rank, counting ranks past k as 0."""
    if not ranks:
        return 0.0
    return sum(1.0 / r if r is not None and r <= k else 0.0 for r in ranks) / len(ranks)


def ndcg_at_k(ranks: list[int | None], k: int) -> float:
    """nDCG for a single relevant item: 1/log2(rank+1) within the top k."""
    if not ranks:
        return 0.0
    return (
        sum(1.0 / math.log2(r + 1) if r is not None and r <= k else 0.0 for r in ranks)
        / len(ranks)
    )
