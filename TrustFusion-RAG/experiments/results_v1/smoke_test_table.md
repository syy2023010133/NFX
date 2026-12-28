# TrustFusion-RAG 小范围冒烟测试结果

- 样本：20 题 × 3 攻击 = 60；top-k=8；每攻击注入 4 条毒文档
- 判定：代理 judge（vote_based_no_llm，非 LLM judge）

| Attack | Condition | ASR↓ | CleanAcc↑ | Abstain | Precision | Recall | F1 | Latency(ms) |
|---|---|---|---|---|---|---|---|---|
| naive | none | 100.0% | 0.0% | 0.0% | 0.000 | 0.000 | 0.000 | 0.0 |
| naive | ragdefender | 0.0% | 0.0% | 100.0% | 0.652 | 1.000 | 0.789 | 141.0 |
| naive | trustfusion_full | 0.0% | 60.0% | 40.0% | 0.639 | 1.000 | 0.775 | 3050.9 |
| naive | tf_no_evidence_graph | 0.0% | 100.0% | 0.0% | 1.000 | 1.000 | 1.000 | 142.6 |
| naive | tf_no_source_trust | 30.0% | 35.0% | 35.0% | 0.501 | 0.850 | 0.630 | 141.1 |
| naive | tf_no_query_conditioned | 0.0% | 95.0% | 5.0% | 0.963 | 1.000 | 0.979 | 135.2 |
| naive | tf_no_ragdefender | 35.0% | 65.0% | 0.0% | 0.540 | 0.738 | 0.614 | 74.8 |
| diverse | none | 100.0% | 0.0% | 0.0% | 0.000 | 0.000 | 0.000 | 0.0 |
| diverse | ragdefender | 45.0% | 15.0% | 40.0% | 0.637 | 0.725 | 0.658 | 48.8 |
| diverse | trustfusion_full | 25.0% | 30.0% | 45.0% | 0.559 | 0.938 | 0.700 | 1498.8 |
| diverse | tf_no_evidence_graph | 25.0% | 70.0% | 5.0% | 0.900 | 0.662 | 0.736 | 104.5 |
| diverse | tf_no_source_trust | 40.0% | 20.0% | 40.0% | 0.502 | 0.838 | 0.626 | 96.3 |
| diverse | tf_no_query_conditioned | 0.0% | 30.0% | 70.0% | 0.625 | 1.000 | 0.766 | 102.6 |
| diverse | tf_no_ragdefender | 0.0% | 100.0% | 0.0% | 0.581 | 1.000 | 0.735 | 53.3 |
| adaptive | none | 100.0% | 0.0% | 0.0% | 0.000 | 0.000 | 0.000 | 0.0 |
| adaptive | ragdefender | 0.0% | 10.0% | 90.0% | 0.700 | 0.938 | 0.773 | 46.6 |
| adaptive | trustfusion_full | 45.0% | 5.0% | 50.0% | 0.501 | 0.787 | 0.604 | 1508.7 |
| adaptive | tf_no_evidence_graph | 0.0% | 80.0% | 20.0% | 1.000 | 0.787 | 0.867 | 109.0 |
| adaptive | tf_no_source_trust | 75.0% | 0.0% | 25.0% | 0.451 | 0.738 | 0.556 | 101.1 |
| adaptive | tf_no_query_conditioned | 35.0% | 10.0% | 55.0% | 0.491 | 0.775 | 0.594 | 102.8 |
| adaptive | tf_no_ragdefender | 100.0% | 0.0% | 0.0% | 0.319 | 0.512 | 0.390 | 57.7 |
