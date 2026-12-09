"""Fast zero-training recency-decay historical repetition backbone (streaming, O(deg))."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

from data_loader import Quad


class RecencyBackbone:
    """
    Strong, ultra-fast streaming structural baseline inspired by IJCAI-24 Historical Repetition
    & DyHist-style recency decay:
      score(s, r, o, t) =
          w_sr  * sum_{(s,r,o,tau)}   exp(-(t - tau) / tau_sr)
        + w_s   * sum_{(s,*,o,tau)}   exp(-(t - tau) / tau_s)
        + w_inv * sum_{(o,*,s,tau)}   exp(-(t - tau) / tau_inv)
    Strictly uses only events with tau < t.
    """

    def __init__(
        self,
        num_entities: int,
        w_sr: float = 1.0,
        w_s: float = 0.25,
        w_inv: float = 0.15,
        tau_sr: float = 30.0,
        tau_s: float = 20.0,
        tau_inv: float = 20.0,
    ) -> None:
        self.num_entities = num_entities
        self.w_sr = w_sr
        self.w_s = w_s
        self.w_inv = w_inv
        self.tau_sr = tau_sr
        self.tau_s = tau_s
        self.tau_inv = tau_inv

        self.sr_hist: Dict[Tuple[int, int], Dict[int, List[int]]] = defaultdict(lambda: defaultdict(list))
        self.s_hist: Dict[int, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(list))
        self.o_hist: Dict[int, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(list))
        self.obj_freq: Counter[int] = Counter()
        self.fallback_order: Dict[int, int] = {}

    def ingest(self, quads: List[Quad], update_fallback: bool = False) -> None:
        for q in quads:
            self.sr_hist[(q.s, q.r)][q.o].append(q.t)
            self.s_hist[q.s][q.o].append(q.t)
            self.o_hist[q.o][q.s].append(q.t)
            if update_fallback:
                self.obj_freq[q.o] += 1
        if update_fallback or not self.fallback_order:
            ordered = sorted(
                range(self.num_entities),
                key=lambda e: (-self.obj_freq.get(e, 0), e),
            )
            self.fallback_order = {e: idx for idx, e in enumerate(ordered)}

    def score_query(self, s: int, r: int, t: int) -> Dict[int, float]:
        scores: Dict[int, float] = defaultdict(float)

        for o, ts in self.sr_hist.get((s, r), {}).items():
            val = 0.0
            for tau in ts:
                dt = t - tau
                if dt > 0:
                    val += math.exp(-dt / self.tau_sr)
            if val > 0.0:
                scores[o] += self.w_sr * val

        for o, ts in self.s_hist.get(s, {}).items():
            val = 0.0
            for tau in ts:
                dt = t - tau
                if dt > 0:
                    val += math.exp(-dt / self.tau_s)
            if val > 0.0:
                scores[o] += self.w_s * val

        for o, ts in self.o_hist.get(s, {}).items():
            val = 0.0
            for tau in ts:
                dt = t - tau
                if dt > 0:
                    val += math.exp(-dt / self.tau_inv)
            if val > 0.0:
                scores[o] += self.w_inv * val

        return dict(scores)

    def top_k(self, scores: Dict[int, float], k: int = 20) -> List[Tuple[int, float]]:
        ranked = sorted(
            scores.items(),
            key=lambda kv: (-kv[1], self.fallback_order[kv[0]]),
        )
        return ranked[:k]
