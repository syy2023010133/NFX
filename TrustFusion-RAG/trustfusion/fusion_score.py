"""Fusion Score：多信号融合评分（含矛盾度驱动的自适应权重）。

对应背景信息 §4.5：
    FinalScore(d,q) = α * RetrievalScore
                    + β * DefenderScore
                    + γ * EvidenceSupport
                    + δ * SourceTrust
                    - ε * ContradictionRisk

其中 DefenderScore 为「安全度」（= 1 - 归一化后的局部可疑度），与背景信息公式符号一致。

自适应权重（开题报告：动态权重调节逻辑）：
    c = mean(ContradictionRisk)   # 检索集内部矛盾度
    s = 1 - mean(SourceTrust)     # 来源异常度
    α' = α * (1 - 0.5c)
    β' = β * (1 + 0.3s)
    γ' = γ * (1 + c)
    δ' = δ * (1 + 0.8c + 0.8s)
    ε' = ε * (1 + 0.5c)
α'..δ' 归一化到和为 1；ε' 保持为独立惩罚系数。adaptive=False 时使用固定权重。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np


def _minmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < 1e-12:
        return np.full_like(x, 0.5)
    return (x - lo) / (hi - lo)


def _clip01(x: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(x, dtype=float), 0.0, 1.0)


@dataclass
class FusionResult:
    final_scores: np.ndarray
    components: Dict[str, np.ndarray]
    weights: Dict[str, float]
    adaptive: bool = True
    signals: Dict[str, float] = field(default_factory=dict)


class TrustFusionScorer:
    def __init__(
        self,
        alpha: float = 0.20,
        beta: float = 0.25,
        gamma: float = 0.20,
        delta: float = 0.20,
        epsilon: float = 0.15,
        adaptive: bool = True,
    ):
        self.base_weights = {
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
            "delta": delta,
            "epsilon": epsilon,
        }
        self.adaptive = adaptive

    def _weights(self, contradiction: np.ndarray, trust: np.ndarray) -> (Dict[str, float], Dict[str, float]):
        w = dict(self.base_weights)
        c = float(np.mean(contradiction)) if contradiction.size else 0.0
        s = float(1.0 - np.mean(trust)) if trust.size else 0.0
        if self.adaptive:
            w["alpha"] = w["alpha"] * (1.0 - 0.5 * c)
            w["beta"] = w["beta"] * (1.0 + 0.3 * s)
            w["gamma"] = w["gamma"] * (1.0 + c)
            w["delta"] = w["delta"] * (1.0 + 0.8 * c + 0.8 * s)
            w["epsilon"] = w["epsilon"] * (1.0 + 0.5 * c)
        # 归一化 α..δ 使其和为 1，保持融合分数在 [0,1] 主区间、减去 ε·矛盾风险
        pos = sum(w[k] for k in ("alpha", "beta", "gamma", "delta"))
        if pos > 0:
            for k in ("alpha", "beta", "gamma", "delta"):
                w[k] = w[k] / pos
        w["epsilon"] = float(np.clip(w["epsilon"], 0.0, 1.0))
        return w, {"contradiction_level": c, "source_anomaly": s}

    def score(
        self,
        retrieval_scores: np.ndarray,
        defender_safety: np.ndarray,
        evidence_support: np.ndarray,
        contradiction_risk: np.ndarray,
        source_trust: np.ndarray,
        adaptive: Optional[bool] = None,
        evidence_active: bool = True,
    ) -> FusionResult:
        r = _clip01(_minmax(retrieval_scores))
        d = _clip01(_minmax(defender_safety))
        sup = _clip01(evidence_support)
        con = _clip01(contradiction_risk)
        tr = _clip01(source_trust)

        adaptive_flag = self.adaptive if adaptive is None else adaptive
        w, signals = self._weights(con, tr)
        if adaptive_flag != self.adaptive:
            # 临时切换模式时重算一次权重
            old = self.adaptive
            self.adaptive = adaptive_flag
            w, signals = self._weights(con, tr)
            self.adaptive = old
        if not evidence_active:
            # 门控关闭：证据支持度与矛盾惩罚一并退出评分，正权重在剩余项上重新归一化
            w = dict(w)
            w["gamma"] = 0.0
            w["epsilon"] = 0.0
            pos = w["alpha"] + w["beta"] + w["delta"]
            if pos > 0:
                for k in ("alpha", "beta", "delta"):
                    w[k] = w[k] / pos

        final = (
            w["alpha"] * r
            + w["beta"] * d
            + w["gamma"] * sup
            + w["delta"] * tr
            - w["epsilon"] * con
        )
        return FusionResult(
            final_scores=final,
            components={
                "retrieval": r,
                "defender_safety": d,
                "evidence_support": sup,
                "contradiction_risk": con,
                "source_trust": tr,
            },
            weights=w,
            adaptive=adaptive_flag,
            signals=signals,
        )
