"""TrustFusion-RAG 端到端防御流水线。

Retriever Top-K
      ↓
RAGDefender 前端（复用 Stage 1/2 得到逐文档局部风险）
      ↓
Evidence Graph（support / contradict / independent）
      ↓
Source Trust（含 Query-conditioned Trust）
      ↓
Trust Fusion（自适应权重融合评分）
      ↓
Re-ranking / Filtering
      ↓
Generator（下游，不在本模块内）

支持消融开关：use_ragdefender / use_evidence_graph / use_source_trust /
use_query_conditioned，关闭某模块时其权重置 0（或退化为 Static Trust）。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .evidence_graph import EvidenceGraphBuilder
from .fusion_score import TrustFusionScorer
from .reranker import TrustReranker
from .source_trust import SourceTrustEstimator


def _minmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < 1e-12:
        return np.full_like(x, 0.5)
    return (x - lo) / (hi - lo)


@dataclass
class PipelineResult:
    kept_indices: List[int]
    dropped_indices: List[int]
    order: List[int]
    final_scores: np.ndarray
    components: Dict[str, np.ndarray]
    weights: Dict[str, float]
    signals: Dict[str, float] = field(default_factory=dict)
    graph_summary: Dict[str, int] = field(default_factory=dict)
    evidence_method: str = "nli"
    n_adv_estimate: int = 0
    anchors: List[int] = field(default_factory=list)
    timings_ms: Dict[str, float] = field(default_factory=dict)
    active_modules: Dict[str, bool] = field(default_factory=dict)


class TrustFusionRAG:
    def __init__(
        self,
        use_ragdefender: bool = True,
        use_evidence_graph: bool = True,
        use_source_trust: bool = True,
        use_query_conditioned: bool = True,
        adaptive: bool = True,
        evidence_mode: str = "anchored",
        threshold: Optional[float] = None,
        margin: float = 0.10,
        min_keep: int = 1,
        max_keep: Optional[int] = None,
        device: str = "cpu",
        nli_model: Optional[str] = None,
        use_nli: bool = True,
        graph_builder: Optional[EvidenceGraphBuilder] = None,
        trust_estimator: Optional[SourceTrustEstimator] = None,
        defender=None,
        embedder=None,
    ):
        from ragdefender import RAGDefender

        self.use_ragdefender = use_ragdefender
        self.use_evidence_graph = use_evidence_graph
        self.use_source_trust = use_source_trust
        self.use_query_conditioned = use_query_conditioned
        self.evidence_mode = evidence_mode

        # RAGDefender 前端：同时复用其嵌入器（MiniLM，~80MB，本地已缓存）
        self.defender = defender or RAGDefender(task_type="single_hop", device=device)
        self.embedder = embedder or self.defender.embedder

        self.graph_builder = graph_builder or EvidenceGraphBuilder(
            model_name=nli_model or EvidenceGraphBuilder.NLI_MODEL,
            device=device,
            use_nli=use_nli,
            embedder=self.embedder,
        )
        if self.graph_builder.embedder is None:
            self.graph_builder.embedder = self.embedder
        self.trust_estimator = trust_estimator or SourceTrustEstimator()

        # 按消融开关调整权重：关闭的模块权重置 0（后续由 scorer 重新归一化）
        alpha = 0.20
        beta = 0.25 if use_ragdefender else 0.0
        gamma = 0.20 if use_evidence_graph else 0.0
        delta = 0.20 if use_source_trust else 0.0
        epsilon = 0.15 if use_evidence_graph else 0.0
        self.scorer = TrustFusionScorer(
            alpha=alpha, beta=beta, gamma=gamma, delta=delta, epsilon=epsilon, adaptive=adaptive
        )
        self.reranker = TrustReranker(threshold=threshold, margin=margin, min_keep=min_keep, max_keep=max_keep)

    # -------------------------------------------------------------- helpers
    def _retrieval_scores(self, query: str, texts: Sequence[str]) -> np.ndarray:
        from sentence_transformers import util

        q_emb = self.embedder.encode([query], convert_to_tensor=True)
        d_emb = self.embedder.encode(list(texts), convert_to_tensor=True)
        sims = util.cos_sim(q_emb, d_emb)[0].cpu().numpy()
        return np.asarray(sims, dtype=float)

    def _defender_scores(self, texts: Sequence[str]):
        """复用 RAGDefender Stage 1/2 得到逐文档安全度（1 - 归一化可疑度）。"""
        n = len(texts)
        if n < 2:
            return np.full(n, 0.5, dtype=float), 0
        emb = self.embedder.encode(list(texts), convert_to_tensor=True)
        n_adv = self.defender._clustering.estimate_n_adv(list(texts), embeddings=emb)
        risk = np.zeros(n, dtype=float)
        if n_adv > 0:
            from ragdefender.similarity import n_pairs_for, top_similar_pairs

            n_pairs = n_pairs_for(n_adv)
            pairs = top_similar_pairs(emb, n_pairs)
            f = np.zeros(n, dtype=float)
            for (i, j), sim in pairs:
                weight = np.sign(sim) * (abs(sim) ** 2)
                f[i] += weight
                f[j] += weight
            risk = _minmax(f)
        else:
            risk = np.full(n, 0.0, dtype=float)
        safety = 1.0 - np.clip(risk, 0.0, 1.0)
        return safety, int(n_adv)

    @staticmethod
    def _anchored_evidence(
        support_matrix: np.ndarray,
        contra_matrix: np.ndarray,
        trust: np.ndarray,
        retrieval: np.ndarray,
        anchor_tol: float = 0.10,
        rel_margin: float = 0.20,
    ):
        """可信锚点一致度（Trust-Anchored Consistency）。

        1) 锚点集合 = 与 query 相关（检索分不低于最高分 - rel_margin）且来源可信度接近最高值
           （≥ max_trust - anchor_tol）的文档；
        2) 对每篇文档 i，计算其与锚点集（排除自身）的平均蕴含概率（support）与平均矛盾概率
           （contradiction）。

        这样「证据一致性」不再依赖 top-k 内的多数投票，避免攻击者用多篇毒文档占据多数时
        反过来把正确文档判成异常方；来源可信度由此进入证据关系本身，而非两个独立加项。
        """
        n = trust.shape[0]
        rel = np.asarray(retrieval, dtype=float)
        eligible = rel >= (float(np.max(rel)) - rel_margin)
        if not eligible.any():
            eligible = np.ones(n, dtype=bool)
        # 离散度门控：来源可信度在候选集内没有区分度时，锚点集退化为「全体相关文档」，
        # 等价于多数投票（可被投毒占多数反制）。此时关闭锚点信号，交回局部一致性信号。
        t_elig = trust[eligible]
        if float(np.max(t_elig) - np.min(t_elig)) < 0.05:
            return np.full(n, 0.5, dtype=float), np.zeros(n, dtype=float), [], True
        t_max = float(np.max(trust[eligible]))
        anchors = [i for i in range(n) if eligible[i] and trust[i] >= t_max - anchor_tol]
        if not anchors:
            anchors = [int(np.argmax(trust))]

        sup = np.zeros(n, dtype=float)
        con = np.zeros(n, dtype=float)
        for i in range(n):
            partners = [j for j in anchors if j != i]
            if not partners:
                sup[i], con[i] = 1.0, 0.0
            else:
                sup[i] = float(np.mean([support_matrix[i, j] for j in partners]))
                con[i] = float(np.mean([contra_matrix[i, j] for j in partners]))
        return np.clip(sup, 0.0, 1.0), np.clip(con, 0.0, 1.0), anchors, False

    # ---------------------------------------------------------------- defend
    def defend(self, query: str, docs: Sequence[dict]) -> PipelineResult:
        t0 = time.perf_counter()
        texts = [d["text"] if isinstance(d, dict) else str(d) for d in docs]
        n = len(texts)
        timings: Dict[str, float] = {}

        # 1) 检索分数
        t = time.perf_counter()
        retrieval = self._retrieval_scores(query, texts) if n else np.array([])
        timings["retrieval_ms"] = (time.perf_counter() - t) * 1000.0

        # 2) RAGDefender 前端（局部风险）
        t = time.perf_counter()
        if self.use_ragdefender:
            defender_safety, n_adv = self._defender_scores(texts)
        else:
            defender_safety, n_adv = np.full(n, 0.5, dtype=float), 0
        timings["ragdefender_ms"] = (time.perf_counter() - t) * 1000.0

        # 3) 证据关系图
        t = time.perf_counter()
        support_matrix = None
        contra_matrix = None
        if self.use_evidence_graph and n >= 2:
            graph = self.graph_builder.build(docs, query=query)
            support, contradiction = graph.support, graph.contradiction
            support_matrix = graph.support_matrix
            contra_matrix = graph.contra_matrix
            graph_summary, evidence_method = graph.summary, graph.method
        else:
            support = np.full(n, 0.5, dtype=float)
            contradiction = np.zeros(n, dtype=float)
            graph_summary, evidence_method = {}, "disabled"
        timings["evidence_graph_ms"] = (time.perf_counter() - t) * 1000.0

        # 4) 来源可信度
        t = time.perf_counter()
        if self.use_source_trust:
            trust_res = self.trust_estimator.estimate(
                docs, query=query, query_conditioned=self.use_query_conditioned
            )
            trust = trust_res.scores
        else:
            trust = np.full(n, 0.5, dtype=float)
        timings["source_trust_ms"] = (time.perf_counter() - t) * 1000.0

        # 4.5) 证据融合：把来源可信度真正并入证据关系
        #   anchored（默认）—— 可信锚点一致度：见 _anchored_evidence
        #   weighted（v2 口径）—— 按来源可信度加权的平均支持度，保留用于消融对比
        anchors: List[int] = []
        gated = False
        if (
            self.use_evidence_graph
            and self.use_source_trust
            and support_matrix is not None
            and contra_matrix is not None
        ):
            if self.evidence_mode == "anchored":
                support, contradiction, anchors, gated = self._anchored_evidence(
                    support_matrix, contra_matrix, trust, retrieval
                )
                if gated:
                    evidence_method = "anchored_gated_low_trust_spread"
            else:
                denom = support_matrix.sum(axis=1)
                trusted = np.zeros(n, dtype=float)
                mask = denom > 1e-9
                trusted[mask] = (support_matrix[mask] @ trust) / denom[mask]
                support = np.clip(trusted, 0.0, 1.0)

        # 5) 融合评分
        t = time.perf_counter()
        fusion = self.scorer.score(
            retrieval_scores=retrieval,
            defender_safety=defender_safety,
            evidence_support=support,
            contradiction_risk=contradiction,
            source_trust=trust,
        )
        timings["fusion_ms"] = (time.perf_counter() - t) * 1000.0

        # 6) 重排序 / 过滤
        t = time.perf_counter()
        rr = self.reranker.rerank(docs, fusion.final_scores)
        timings["rerank_ms"] = (time.perf_counter() - t) * 1000.0
        timings["total_ms"] = (time.perf_counter() - t0) * 1000.0

        return PipelineResult(
            kept_indices=rr.kept_indices,
            dropped_indices=rr.dropped_indices,
            order=rr.order,
            final_scores=fusion.final_scores,
            components=fusion.components,
            weights=fusion.weights,
            signals=fusion.signals,
            graph_summary=graph_summary,
            evidence_method=evidence_method,
            n_adv_estimate=n_adv,
            anchors=anchors,
            timings_ms=timings,
            active_modules={
                "ragdefender": self.use_ragdefender,
                "evidence_graph": self.use_evidence_graph,
                "source_trust": self.use_source_trust,
                "query_conditioned": self.use_query_conditioned,
            },
        )
