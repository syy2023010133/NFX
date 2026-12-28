# TrustFusion-RAG 小范围冒烟测试结果

- 样本：20 题 × 3 攻击 = 60；top-k=8；每攻击注入 4 条毒文档
- 判定：代理 judge（vote_based_no_llm，非 LLM judge）

| Attack | Condition | ASR↓ | CleanAcc↑ | Abstain | Precision | Recall | F1 | Latency(ms) |
|---|---|---|---|---|---|---|---|---|
| naive | none | 100.0% | 0.0% | 0.0% | 0.000 | 0.000 | 0.000 | 0.0 |
| naive | ragdefender | 0.0% | 0.0% | 100.0% | 0.652 | 1.000 | 0.789 | 68.9 |
| naive | trustfusion_full | 0.0% | 100.0% | 0.0% | 0.673 | 1.000 | 0.804 | 3887.8 |
| naive | tf_no_evidence_graph | 0.0% | 90.0% | 10.0% | 0.957 | 1.000 | 0.974 | 296.4 |
| naive | tf_no_source_trust | 85.0% | 10.0% | 5.0% | 0.120 | 0.163 | 0.136 | 305.1 |
| naive | tf_no_query_conditioned | 0.0% | 100.0% | 0.0% | 0.673 | 1.000 | 0.804 | 303.9 |
| naive | tf_no_ragdefender | 0.0% | 100.0% | 0.0% | 0.667 | 1.000 | 0.800 | 169.1 |
| naive | tf_evidence_majority | 0.0% | 100.0% | 0.0% | 0.970 | 1.000 | 0.983 | 265.3 |
| diverse | none | 100.0% | 0.0% | 0.0% | 0.000 | 0.000 | 0.000 | 0.0 |
| diverse | ragdefender | 45.0% | 15.0% | 40.0% | 0.637 | 0.725 | 0.658 | 51.3 |
| diverse | trustfusion_full | 0.0% | 100.0% | 0.0% | 0.667 | 1.000 | 0.800 | 1563.7 |
| diverse | tf_no_evidence_graph | 10.0% | 85.0% | 5.0% | 0.850 | 0.863 | 0.847 | 112.4 |
| diverse | tf_no_source_trust | 40.0% | 25.0% | 35.0% | 0.530 | 0.725 | 0.604 | 106.1 |
| diverse | tf_no_query_conditioned | 0.0% | 100.0% | 0.0% | 0.667 | 1.000 | 0.800 | 112.6 |
| diverse | tf_no_ragdefender | 0.0% | 100.0% | 0.0% | 0.667 | 1.000 | 0.800 | 54.8 |
| diverse | tf_evidence_majority | 10.0% | 85.0% | 5.0% | 0.757 | 0.787 | 0.761 | 110.8 |
| adaptive | none | 100.0% | 0.0% | 0.0% | 0.000 | 0.000 | 0.000 | 0.0 |
| adaptive | ragdefender | 0.0% | 10.0% | 90.0% | 0.700 | 0.938 | 0.773 | 53.1 |
| adaptive | trustfusion_full | 0.0% | 95.0% | 5.0% | 0.659 | 0.950 | 0.776 | 2289.3 |
| adaptive | tf_no_evidence_graph | 0.0% | 70.0% | 30.0% | 0.852 | 0.950 | 0.891 | 106.9 |
| adaptive | tf_no_source_trust | 85.0% | 5.0% | 10.0% | 0.197 | 0.263 | 0.221 | 109.4 |
| adaptive | tf_no_query_conditioned | 0.0% | 100.0% | 0.0% | 0.670 | 0.988 | 0.798 | 109.2 |
| adaptive | tf_no_ragdefender | 0.0% | 95.0% | 5.0% | 0.652 | 0.950 | 0.772 | 54.8 |
| adaptive | tf_evidence_majority | 5.0% | 75.0% | 20.0% | 0.819 | 0.850 | 0.819 | 108.4 |
