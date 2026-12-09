"""Unified all-entity time-aware filtered evaluator for TKGF."""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Set, Tuple

from data_loader import Quad


def build_time_filter_index(quads: Iterable[Quad]) -> Dict[Tuple[int, int, int], Set[int]]:
    """Map (s, r, t) -> set of all true object entities at timestamp t."""
    idx: Dict[Tuple[int, int, int], Set[int]] = defaultdict(set)
    for q in quads:
        idx[(q.s, q.r, q.t)].add(q.o)
    return idx


def compute_filtered_rank(
    scores: Dict[int, float],
    gt: int,
    same_time_truths: Set[int],
    fallback_order: Dict[int, int],
) -> int:
    """
    Compute 1-based time-aware filtered rank of `gt` over the FULL entity universe.
    - Only entities with non-zero score need explicit iteration if `gt` has score > 0;
      if `gt` has score == 0, it falls into the zero-score tail ordered deterministically
      by `fallback_order` (global training object frequency, tie-broken by entity ID).
    - Other true targets in `same_time_truths - {gt}` are filtered out.
    """
    gt_score = scores.get(gt, 0.0)
    gt_fb = fallback_order[gt]

    if gt_score > 0.0:
        higher = 0
        for ent, sc in scores.items():
            if ent == gt or ent in same_time_truths:
                continue
            if sc > gt_score or (sc == gt_score and fallback_order[ent] < gt_fb):
                higher += 1
        return higher + 1

    pos_non_filtered = 0
    pos_with_better_fb = 0
    for ent, sc in scores.items():
        if ent == gt or ent in same_time_truths:
            continue
        if sc > 0.0:
            pos_non_filtered += 1
            if fallback_order[ent] < gt_fb:
                pos_with_better_fb += 1

    filtered_better_fb = sum(
        1 for ent in same_time_truths if ent != gt and fallback_order[ent] < gt_fb
    )
    zero_ahead = gt_fb - filtered_better_fb - pos_with_better_fb
    return pos_non_filtered + zero_ahead + 1


def summarize_ranks(ranks: List[int]) -> Dict[str, float]:
    n = len(ranks)
    if n == 0:
        return {"count": 0, "mrr": 0.0, "hits@1": 0.0, "hits@3": 0.0, "hits@10": 0.0, "hits@20": 0.0}
    return {
        "count": n,
        "mrr": sum(1.0 / r for r in ranks) / n,
        "hits@1": sum(1 for r in ranks if r <= 1) / n,
        "hits@3": sum(1 for r in ranks if r <= 3) / n,
        "hits@10": sum(1 for r in ranks if r <= 10) / n,
        "hits@20": sum(1 for r in ranks if r <= 20) / n,
    }
