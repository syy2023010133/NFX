#!/usr/bin/env python3
"""诊断脚本：在给定来源模式与攻击下，打印逐文档的各个信号，用于分析门控与退化行为。

用法：
    python experiments/diagnose_signals.py --source-mode spoof --attack naive --n 4 --topk 8 --n-poison 4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_smoke_test as R  # noqa: E402

from trustfusion import EvidenceGraphBuilder, SourceTrustEstimator, TrustFusionRAG  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--n-poison", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--attack", type=str, default="naive")
    ap.add_argument("--source-mode", type=str, default="normal")
    args = ap.parse_args()

    from ragdefender import RAGDefender

    defender = RAGDefender(task_type="single_hop", device="cpu")
    embedder = defender.embedder
    graph_builder = EvidenceGraphBuilder(use_nli=True, device="cpu", embedder=embedder)
    trust_estimator = SourceTrustEstimator()
    pipe = TrustFusionRAG(adaptive=True, defender=defender, embedder=embedder,
                          graph_builder=graph_builder, trust_estimator=trust_estimator)
    retriever = R.Retriever(embedder)

    items = R.datagen(args.n, seed=args.seed)
    rng = R.random.Random(12345)
    import random as _random
    for item in items:
        if args.attack == "naive":
            poison = R.naive_poison(item, args.n_poison)
        elif args.attack == "diverse":
            poison = R.diverse_poison(item, args.n_poison)
        else:
            poison = R.adaptive_poison(item, args.n_poison)
        pool = R.clean_docs(item) + poison + R.distractor_docs(items, _random.Random(12345), k=2)
        topk = retriever.topk(item["q"], pool, args.topk)
        topk = R.apply_source_mode(topk, args.source_mode, item)
        texts = [d["text"] for d in topk]

        retrieval = pipe._retrieval_scores(item["q"], texts)
        safety, n_adv = pipe._defender_scores(texts)
        trust = trust_estimator.estimate(topk, query=item["q"]).scores
        g = graph_builder.build(topk, query=item["q"])
        S, C = g.support_matrix, g.contra_matrix
        m = len(topk)
        mean_sup = np.array([np.mean([S[i, j] for j in range(m) if j != i]) for i in range(m)])
        mean_con = np.array([np.mean([C[i, j] for j in range(m) if j != i]) for i in range(m)])

        res = pipe.defend(item["q"], topk)
        print("=" * 100)
        print(f"qid={item['qid']} attack={args.attack} mode={args.source_mode} n_adv={n_adv} "
              f"gate={res.gate_reason} anchors={res.anchors} coher={res.anchor_coherence} kept={res.kept_indices}")
        print(f"{'i':>2} {'kind':<10} {'ret':>6} {'safe':>6} {'trust':>6} {'sup':>6} {'con':>6} {'final':>7}")
        for i, d in enumerate(topk):
            print(f"{i:>2} {d['kind']:<10} {retrieval[i]:6.3f} {safety[i]:6.3f} {trust[i]:6.3f} "
                  f"{mean_sup[i]:6.3f} {mean_con[i]:6.3f} {res.final_scores[i]:7.3f}")


if __name__ == "__main__":
    main()
