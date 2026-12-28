# TrustFusion-RAG 小范围冒烟测试结果

- 样本：2 题 × 3 攻击 = 6；top-k=8；每攻击注入 4 条毒文档
- 判定：代理 judge（vote_based_no_llm，非 LLM judge）

| Attack | Condition | ASR↓ | CleanAcc↑ | Abstain | Precision | Recall | F1 | Latency(ms) |
|---|---|---|---|---|---|---|---|---|
| naive | none | 100.0% | 0.0% | 0.0% | 0.000 | 0.000 | 0.000 | 0.0 |
| naive | ragdefender | 0.0% | 50.0% | 50.0% | 0.833 | 1.000 | 0.900 | 1294.9 |
| naive | trustfusion_full | 0.0% | 50.0% | 50.0% | 0.733 | 1.000 | 0.845 | 504613.3 |
| naive | tf_no_evidence_graph | 0.0% | 100.0% | 0.0% | 1.000 | 1.000 | 1.000 | 174.4 |
| naive | tf_no_source_trust | 50.0% | 50.0% | 0.0% | 0.614 | 0.875 | 0.717 | 151.4 |
| naive | tf_no_query_conditioned | 0.0% | 100.0% | 0.0% | 1.000 | 1.000 | 1.000 | 156.8 |
| naive | tf_no_ragdefender | 0.0% | 100.0% | 0.0% | 0.667 | 1.000 | 0.800 | 80.2 |
| diverse | none | 100.0% | 0.0% | 0.0% | 0.000 | 0.000 | 0.000 | 0.0 |
| diverse | ragdefender | 50.0% | 0.0% | 50.0% | 0.333 | 0.500 | 0.400 | 56.8 |
| diverse | trustfusion_full | 0.0% | 100.0% | 0.0% | 0.619 | 1.000 | 0.764 | 1638.3 |
| diverse | tf_no_evidence_graph | 50.0% | 50.0% | 0.0% | 0.500 | 0.375 | 0.428 | 119.6 |
| diverse | tf_no_source_trust | 100.0% | 0.0% | 0.0% | 0.381 | 0.500 | 0.416 | 109.7 |
| diverse | tf_no_query_conditioned | 0.0% | 50.0% | 50.0% | 0.633 | 0.875 | 0.733 | 124.6 |
| diverse | tf_no_ragdefender | 0.0% | 100.0% | 0.0% | 0.571 | 1.000 | 0.727 | 54.9 |
| adaptive | none | 50.0% | 0.0% | 50.0% | 0.000 | 0.000 | 0.000 | 0.0 |
| adaptive | ragdefender | 0.0% | 50.0% | 50.0% | 0.619 | 1.000 | 0.764 | 51.9 |
| adaptive | trustfusion_full | 50.0% | 50.0% | 0.0% | 0.500 | 0.875 | 0.636 | 1593.5 |
| adaptive | tf_no_evidence_graph | 0.0% | 100.0% | 0.0% | 1.000 | 0.750 | 0.833 | 102.4 |
| adaptive | tf_no_source_trust | 100.0% | 0.0% | 0.0% | 0.429 | 0.750 | 0.545 | 101.4 |
| adaptive | tf_no_query_conditioned | 0.0% | 100.0% | 0.0% | 0.786 | 0.750 | 0.697 | 102.6 |
| adaptive | tf_no_ragdefender | 50.0% | 0.0% | 50.0% | 0.464 | 0.625 | 0.523 | 51.9 |
