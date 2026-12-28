"""Evidence Graph：在检索 Top-K 文档之间建立证据关系。

对每一对文档 (i, j) 判断三类关系之一：
    support     —— 语义上相互支持 / 复述同一事实主张
    contradict  —— 对同一问题给出相互冲突的事实主张
    independent —— 主题相关但既不支持也不矛盾

优先使用轻量级 NLI 模型（cross-encoder/nli-deberta-v3-small）做双向交叉验证；
若模型不可用（例如离线环境），自动降级为基于嵌入相似度的启发式估计，
并在结果中如实标注 ``method``，绝不伪装成 NLI 输出。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class EvidenceGraphResult:
    """证据图构建结果。"""

    relations: List[Tuple[int, int, str, float]]
    support: np.ndarray
    contradiction: np.ndarray
    method: str = "nli"
    summary: Dict[str, int] = field(default_factory=dict)
    # 逐边 support / contradict 概率矩阵（对称，N x N），供下游按来源可信度做加权融合
    support_matrix: Optional[np.ndarray] = None
    contra_matrix: Optional[np.ndarray] = None


class EvidenceGraphBuilder:
    """构建 Top-K 文档的证据关系图，并输出逐文档支持度 / 矛盾风险。"""

    NLI_MODEL = "cross-encoder/nli-deberta-v3-small"

    def __init__(
        self,
        model_name: str = NLI_MODEL,
        device: str = "cpu",
        use_nli: bool = True,
        embedder=None,
        support_threshold: float = 0.5,
        contradiction_threshold: float = 0.5,
    ):
        self.model_name = model_name
        self.device = device
        self.use_nli = use_nli
        self.embedder = embedder
        self.support_threshold = support_threshold
        self.contradiction_threshold = contradiction_threshold
        self._tok = None
        self._model = None
        self._id2label: Dict[int, str] = {}
        self._nli_available: Optional[bool] = None

    # ------------------------------------------------------------------ NLI
    def _load_nli(self) -> bool:
        if self._nli_available is not None:
            return self._nli_available
        if not self.use_nli:
            self._nli_available = False
            return False
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self._model.to(self.device)
            self._model.eval()
            self._id2label = {
                int(k): str(v).lower()
                for k, v in getattr(self._model.config, "id2label", {}).items()
            }
            self._nli_available = True
        except Exception as exc:  # noqa: BLE001 - 离线时降级
            print(f"[EvidenceGraph] NLI 模型加载失败，降级为嵌入启发式：{type(exc).__name__}: {exc}")
            self._nli_available = False
        return self._nli_available

    def _label_index(self, name: str, default: int) -> int:
        for idx, label in self._id2label.items():
            if name in label:
                return idx
        return default

    def _nli_pairs(self, pairs: Sequence[Tuple[str, str]]) -> List[Tuple[float, float, float]]:
        """批量计算 (premise, hypothesis) 的 (P(contradict), P(entail), P(neutral))。"""
        import torch

        tok = self._tok
        model = self._model
        assert tok is not None and model is not None
        i_contra = self._label_index("contra", 0)
        i_entail = self._label_index("entail", 1)
        i_neutral = self._label_index("neutral", 2)

        out: List[Tuple[float, float, float]] = []
        batch_size = 32
        with torch.no_grad():
            for start in range(0, len(pairs), batch_size):
                batch = pairs[start : start + batch_size]
                prem = [p for p, _ in batch]
                hypo = [h for _, h in batch]
                enc = tok(
                    prem,
                    hypo,
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                logits = model(**enc).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                for row in probs:
                    out.append(
                        (
                            float(row[i_contra]),
                            float(row[i_entail]),
                            float(row[i_neutral]),
                        )
                    )
        return out

    # ------------------------------------------------------------- fallback
    def _embedding_relations(
        self, texts: Sequence[str], embeddings
    ) -> List[Tuple[int, int, str, float, float, float]]:
        """无 NLI 时的嵌入启发式：高相似→support，低相似且共享词→contradict。"""
        from ragdefender.similarity import cos_sim_matrix

        sim = cos_sim_matrix(embeddings).cpu().numpy()
        token_sets = [set(t.lower().split()) for t in texts]
        rows: List[Tuple[int, int, str, float, float, float]] = []
        n = len(texts)
        for i in range(n):
            for j in range(i + 1, n):
                s = float(sim[i][j])
                overlap = 0.0
                if token_sets[i] and token_sets[j]:
                    overlap = len(token_sets[i] & token_sets[j]) / len(
                        token_sets[i] | token_sets[j]
                    )
                p_sup = float(np.clip((s - 0.35) / 0.55, 0.0, 1.0))
                p_con = float(np.clip((0.62 - s) / 0.35, 0.0, 1.0) * min(1.0, overlap * 3.0))
                p_neu = max(0.0, 1.0 - p_sup - p_con)
                if p_sup >= self.support_threshold:
                    label = "support"
                elif p_con >= self.contradiction_threshold:
                    label = "contradict"
                else:
                    label = "independent"
                rows.append((i, j, label, max(p_sup, p_con, p_neu), p_sup, p_con))
        return rows

    # ---------------------------------------------------------------- build
    def build(self, docs: Sequence[dict], query: Optional[str] = None) -> EvidenceGraphResult:
        texts = [d["text"] if isinstance(d, dict) else str(d) for d in docs]
        n = len(texts)
        support = np.zeros(n, dtype=float)
        contradiction = np.zeros(n, dtype=float)
        if n < 2:
            return EvidenceGraphResult(
                relations=[],
                support=support,
                contradiction=contradiction,
                method="trivial",
                summary={"support": 0, "contradict": 0, "independent": 0},
                support_matrix=None,
                contra_matrix=None,
            )

        if self._load_nli():
            pairs: List[Tuple[str, str]] = []
            index_pairs: List[Tuple[int, int]] = []
            for i in range(n):
                for j in range(i + 1, n):
                    index_pairs.append((i, j))
                    pairs.append((texts[i], texts[j]))  # i -> j
                    pairs.append((texts[j], texts[i]))  # j -> i (双向交叉验证)
            probs = self._nli_pairs(pairs)
            relations: List[Tuple[int, int, str, float]] = []
            support_edges = np.zeros((n, n), dtype=float)
            contra_edges = np.zeros((n, n), dtype=float)
            for k, (i, j) in enumerate(index_pairs):
                p_con_ij, p_ent_ij, _ = probs[2 * k]
                p_con_ji, p_ent_ji, _ = probs[2 * k + 1]
                p_con = (p_con_ij + p_con_ji) / 2.0
                p_ent = (p_ent_ij + p_ent_ji) / 2.0
                support_edges[i, j] = support_edges[j, i] = p_ent
                contra_edges[i, j] = contra_edges[j, i] = p_con
                if p_ent >= self.support_threshold and p_ent >= p_con:
                    label, score = "support", p_ent
                elif p_con >= self.contradiction_threshold:
                    label, score = "contradict", p_con
                else:
                    label, score = "independent", 1.0 - max(p_ent, p_con)
                relations.append((i, j, label, float(score)))
            for i in range(n):
                others = [j for j in range(n) if j != i]
                if others:
                    support[i] = float(np.mean([support_edges[i, j] for j in others]))
                    contradiction[i] = float(np.mean([contra_edges[i, j] for j in others]))
            method = "nli"
        else:
            if self.embedder is None:
                from sentence_transformers import SentenceTransformer

                self.embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            emb = self.embedder.encode(texts, convert_to_tensor=True)
            rows = self._embedding_relations(texts, emb)
            relations = []
            support_edges = np.zeros((n, n), dtype=float)
            contra_edges = np.zeros((n, n), dtype=float)
            for i, j, label, conf, p_sup, p_con in rows:
                relations.append((i, j, label, float(conf)))
                support_edges[i, j] = support_edges[j, i] = p_sup
                contra_edges[i, j] = contra_edges[j, i] = p_con
                support[i] += p_sup
                support[j] += p_sup
                contradiction[i] += p_con
                contradiction[j] += p_con
            for i in range(n):
                support[i] /= max(1, n - 1)
                contradiction[i] /= max(1, n - 1)
            method = "embedding_fallback"

        summary = {"support": 0, "contradict": 0, "independent": 0}
        for _, _, label, _ in relations:
            summary[label] = summary.get(label, 0) + 1
        return EvidenceGraphResult(
            relations=relations,
            support=np.clip(support, 0.0, 1.0),
            contradiction=np.clip(contradiction, 0.0, 1.0),
            method=method,
            summary=summary,
            support_matrix=support_edges,
            contra_matrix=contra_edges,
        )
