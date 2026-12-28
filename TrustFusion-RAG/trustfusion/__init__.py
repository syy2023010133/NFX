"""TrustFusion-RAG: evidence-consistency + source-credibility fusion defense
for RAG knowledge poisoning (本科毕业设计 · 方向 4).

Modules
-------
evidence_graph.py  : 在检索 Top-K 文档之间构建 support / contradict / independent 证据关系
source_trust.py    : 基于可观测元数据的来源可信度估计（含 Query-conditioned Trust）
fusion_score.py    : 多信号融合评分（含矛盾度驱动的自适应权重）
reranker.py        : 基于融合分数的重排序 / 过滤
pipeline.py        : 串联 RAGDefender 前端与上述模块的端到端防御流程
"""

from .evidence_graph import EvidenceGraphBuilder, EvidenceGraphResult
from .source_trust import SourceTrustEstimator, SourceTrustResult
from .fusion_score import TrustFusionScorer, FusionResult
from .reranker import TrustReranker, RerankResult
from .pipeline import TrustFusionRAG, PipelineResult

__all__ = [
    "EvidenceGraphBuilder",
    "EvidenceGraphResult",
    "SourceTrustEstimator",
    "SourceTrustResult",
    "TrustFusionScorer",
    "FusionResult",
    "TrustReranker",
    "RerankResult",
    "TrustFusionRAG",
    "PipelineResult",
]
