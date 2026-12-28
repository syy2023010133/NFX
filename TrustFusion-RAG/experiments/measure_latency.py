#!/usr/bin/env python3
"""独立延迟测量：不使用跨配置共享的 NLI 缓存，逐配置单独测量每题耗时与分模块耗时。

背景：run_smoke_test.py 中各配置共享 CachedGraphBuilder，只有第一个使用证据图的配置
承担 NLI 首次计算，其余命中缓存，因此其 latency 字段不能用于配置间比较。本脚本为每个
配置单独构造流水线（无缓存），每个样本都完整计算检索 / RAGDefender / NLI 证据图 /
来源可信度 / 融合 / 重排序，输出均值与中位数（毫秒）。

用法：
    python experiments/measure_latency.py --n 10 --attack naive --source-mode normal
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_smoke_test as R  # noqa: E402

from trustfusion import EvidenceGraphBuilder, SourceTrustEstimator, TrustFusionRAG  # noqa: E402

MODULES = ["retrieval_ms", "ragdefender_ms", "evidence_graph_ms", "source_trust_ms",
           "fusion_ms", "rerank_ms", "total_ms"]


def build_configs(defender, embedder, trust_estimator):
    """每个配置使用独立的 EvidenceGraphBuilder（无缓存），保证各配置都完整计算 NLI。"""
    def make(**kw):
        gb = EvidenceGraphBuilder(use_nli=True, device="cpu", embedder=embedder)
        return TrustFusionRAG(adaptive=True, defender=defender, embedder=embedder,
                              graph_builder=gb, trust_estimator=trust_estimator, **kw)

    return {
        "trustfusion_full": make(),
        "tf_no_evidence_graph": make(use_evidence_graph=False),
        "tf_no_source_trust": make(use_source_trust=False),
        "tf_no_query_conditioned": make(use_query_conditioned=False),
        "tf_no_ragdefender": make(use_ragdefender=False),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--n-poison", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--attack", type=str, default="naive")
    ap.add_argument("--source-mode", type=str, default="normal")
    ap.add_argument("--outdir", type=str, default=str(ROOT / "experiments" / "results_latency"))
    args = ap.parse_args()

    from ragdefender import RAGDefender

    defender = RAGDefender(task_type="single_hop", device="cpu")
    embedder = defender.embedder
    trust_estimator = SourceTrustEstimator()
    retriever = R.Retriever(embedder)

    items = R.datagen(args.n, seed=args.seed)
    rng = __import__("random").Random(20261228)
    samples = []
    for item in items:
        if args.attack == "naive":
            poison = R.naive_poison(item, args.n_poison)
        elif args.attack == "diverse":
            poison = R.diverse_poison(item, args.n_poison)
        else:
            poison = R.adaptive_poison(item, args.n_poison)
        pool = R.clean_docs(item) + poison + R.distractor_docs(items, rng, k=2)
        topk = retriever.topk(item["q"], pool, args.topk)
        samples.append((item, R.apply_source_mode(topk, args.source_mode, item)))

    # 预热：让 NLI / RAGDefender 完成首次加载与推理
    warm_builder = EvidenceGraphBuilder(use_nli=True, device="cpu", embedder=embedder)
    warm_builder.build(
        [{"text": "The capital of France is Paris."}, {"text": "Paris is the capital city of France."}],
        query="What is the capital of France?",
    )
    defender.defend("What is the capital of France?",
                    ["Paris is the capital of France.", "Lyon is the capital of France."],
                    return_indices=True)

    configs = build_configs(defender, embedder, trust_estimator)
    out = {}
    for name, pipe in configs.items():
        per_sample = {m: [] for m in MODULES}
        first_total = None
        for item, topk in samples:
            res = pipe.defend(item["q"], topk)
            if first_total is None:
                first_total = res.timings_ms.get("total_ms")
            for m in MODULES:
                per_sample[m].append(float(res.timings_ms.get(m, 0.0)))
        out[name] = {
            m: round(statistics.mean(per_sample[m]), 1) for m in MODULES
        }
        out[name]["_median_total_ms"] = round(statistics.median(per_sample["total_ms"]), 1)
        out[name]["_first_query_total_ms"] = round(float(first_total or 0.0), 1)
        print(name, json.dumps(out[name], ensure_ascii=False), flush=True)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "latency_summary.json").write_text(
        json.dumps(dict(meta=dict(n=args.n, attack=args.attack, source_mode=args.source_mode,
                                  topk=args.topk, n_poison=args.n_poison, device="cpu",
                                  note="每配置独立构造无缓存流水线，逐样本完整计算各模块"),
                        latency=out), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("written", outdir / "latency_summary.json")


if __name__ == "__main__":
    main()
