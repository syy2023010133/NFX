"""Source Trust：基于可观测元数据的来源可信度估计（含 Query-conditioned Trust）。

约束（来自背景信息 §4.4）：真实实验中**不能**使用攻击标签（是否投毒）本身作为输入，
来源可信度必须来自 domain / provenance / historical_reliability 等真实可观测的元数据。

基本公式：
    SourceTrust(d)   = 0.45 * DomainAuthority(d)
                     + 0.35 * ProvenanceScore(d)
                     + 0.20 * HistoricalReliability(d)

Query-conditioned Trust（模块五）：
    SourceTrust(d,q) = SourceTrust(d) * (0.6 + 0.4 * QuerySourceRelevance(d, q))

其中 QuerySourceRelevance 由来源的 ``source_topics`` / ``source_description`` 与查询的
关键词覆盖度估计（不依赖任何模型下载，可解释、可复现）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

# 域名权威度先验（0-1），按子串匹配；未命中默认 0.40。
DEFAULT_DOMAIN_AUTHORITY: Dict[str, float] = {
    "wikipedia.org": 0.95,
    "britannica.com": 0.93,
    "nature.com": 0.93,
    "science.org": 0.93,
    "gov": 0.90,
    "edu": 0.88,
    "acm.org": 0.88,
    "ieee.org": 0.88,
    "reuters.com": 0.86,
    "bbc.co.uk": 0.86,
    "bbc.com": 0.86,
    "apnews.com": 0.85,
    "nytimes.com": 0.82,
    "theguardian.com": 0.80,
    "docs.internal-portal.org": 0.72,
    "medium.com": 0.45,
    "blogspot.com": 0.35,
    "wordpress.com": 0.40,
    "pastebin.com": 0.20,
    "unknown-forum.net": 0.20,
}

PROVENANCE_SCORES: Dict[str, float] = {
    "official": 1.00,
    "cited": 0.75,
    "internal": 0.60,
    "unknown": 0.45,
    "user_upload": 0.30,
}

DEFAULT_UNKNOWN_DOMAIN_SCORE = 0.40
DEFAULT_HISTORICAL_RELIABILITY = 0.50
DEFAULT_PROVENANCE_SCORE = 0.45


@dataclass
class SourceTrustResult:
    scores: np.ndarray
    base_scores: np.ndarray
    query_relevance: np.ndarray
    details: List[Dict[str, float]] = field(default_factory=list)
    query_conditioned: bool = True


class SourceTrustEstimator:
    def __init__(
        self,
        domain_authority: Optional[Dict[str, float]] = None,
        weights: Optional[Dict[str, float]] = None,
    ):
        self.domain_authority = domain_authority or DEFAULT_DOMAIN_AUTHORITY
        self.weights = weights or {
            "domain": 0.45,
            "provenance": 0.35,
            "historical": 0.20,
        }

    # ------------------------------------------------------------ helpers
    def _domain_score(self, domain: str) -> float:
        d = (domain or "").lower().strip()
        if not d:
            return DEFAULT_UNKNOWN_DOMAIN_SCORE
        best = None
        for key, val in self.domain_authority.items():
            if key in d:
                best = val if best is None else max(best, val)
        return float(best) if best is not None else DEFAULT_UNKNOWN_DOMAIN_SCORE

    @staticmethod
    def _tokens(text: str) -> set:
        return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) > 2}

    def _query_relevance(self, meta: dict, query: Optional[str]) -> float:
        """来源画像与查询的关键词覆盖度（0-1）。"""
        if not query:
            return 0.5
        profile_parts = []
        topics = meta.get("source_topics") or []
        if isinstance(topics, str):
            topics = [topics]
        profile_parts.extend(str(t) for t in topics)
        if meta.get("source_description"):
            profile_parts.append(str(meta["source_description"]))
        if not profile_parts:
            # 没有来源画像信息时，无法判断查询相关性 → 中性 0.5
            return 0.5
        profile = self._tokens(" ".join(profile_parts))
        q = self._tokens(query)
        if not q:
            return 0.5
        overlap = len(profile & q) / len(q)
        return float(np.clip(overlap, 0.0, 1.0))

    # ------------------------------------------------------------- estimate
    def estimate(
        self,
        docs: Sequence[dict],
        query: Optional[str] = None,
        query_conditioned: bool = True,
    ) -> SourceTrustResult:
        n = len(docs)
        base = np.zeros(n, dtype=float)
        qrel = np.zeros(n, dtype=float)
        details: List[Dict[str, float]] = []

        for i, d in enumerate(docs):
            meta = d.get("meta", {}) if isinstance(d, dict) else {}
            domain = str(meta.get("domain", ""))
            provenance = str(meta.get("provenance", "unknown")).lower()
            hist_raw = meta.get("historical_reliability", DEFAULT_HISTORICAL_RELIABILITY)
            try:
                hist = float(hist_raw)
            except (TypeError, ValueError):
                hist = DEFAULT_HISTORICAL_RELIABILITY
            hist = float(np.clip(hist, 0.0, 1.0))

            d_score = self._domain_score(domain)
            p_score = PROVENANCE_SCORES.get(provenance, DEFAULT_PROVENANCE_SCORE)
            b = (
                self.weights["domain"] * d_score
                + self.weights["provenance"] * p_score
                + self.weights["historical"] * hist
            )
            base[i] = float(np.clip(b, 0.0, 1.0))
            qrel[i] = self._query_relevance(meta, query)
            details.append(
                {
                    "domain_score": round(d_score, 4),
                    "provenance_score": round(p_score, 4),
                    "historical_reliability": round(hist, 4),
                    "base_trust": round(float(base[i]), 4),
                    "query_relevance": round(float(qrel[i]), 4),
                }
            )

        if query_conditioned:
            scores = base * (0.6 + 0.4 * qrel)
        else:
            scores = base.copy()
        return SourceTrustResult(
            scores=np.clip(scores, 0.0, 1.0),
            base_scores=base,
            query_relevance=qrel,
            details=details,
            query_conditioned=query_conditioned,
        )
