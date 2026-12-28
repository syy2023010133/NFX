"""Reranker：基于融合分数的重排序 / 过滤。

过滤策略采用「相对最高分的 margin」：保留 final_score >= max_score - margin 的文档，
避免固定绝对阈值与融合分数实际分布不匹配的问题（融合分数是加权平均减惩罚项，
典型区间约 0.25-0.50）。可选 ``threshold`` 作为绝对下限；``min_keep`` 保证至少保留一条。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np


@dataclass
class RerankResult:
    kept_indices: List[int]
    dropped_indices: List[int]
    order: List[int]
    cutoff: float
    threshold: Optional[float] = None
    scores: np.ndarray = field(default_factory=lambda: np.array([]))


class TrustReranker:
    def __init__(
        self,
        threshold: Optional[float] = None,
        margin: float = 0.10,
        min_keep: int = 1,
        max_keep: Optional[int] = None,
    ):
        self.threshold = threshold
        self.margin = margin
        self.min_keep = min_keep
        self.max_keep = max_keep

    def rerank(self, docs: Sequence[dict], final_scores: np.ndarray) -> RerankResult:
        scores = np.asarray(final_scores, dtype=float)
        n = len(scores)
        if n == 0:
            return RerankResult([], [], [], 0.0, self.threshold, scores)

        order = [int(i) for i in np.argsort(-scores)]
        max_score = float(scores[order[0]])
        cutoff = max_score - self.margin
        if self.threshold is not None:
            cutoff = max(cutoff, float(self.threshold))
        kept = [i for i in order if scores[i] >= cutoff - 1e-12]
        if len(kept) < self.min_keep:
            kept = order[: min(self.min_keep, n)]
        if self.max_keep is not None and len(kept) > self.max_keep:
            kept = kept[: self.max_keep]
        kept_set = set(kept)
        dropped = [i for i in range(n) if i not in kept_set]
        return RerankResult(
            kept_indices=kept,
            dropped_indices=dropped,
            order=kept + dropped,
            cutoff=cutoff,
            threshold=self.threshold,
            scores=scores,
        )
