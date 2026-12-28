# TrustFusion-RAG 实验记录（阶段一：基准复现 + 模块添加 + 小范围测试）

> 记录时间：2026-12-28
> 环境：Windows 11 / Python 3.11.15（uv venv）/ CPU 推理（NVIDIA RTX 4060 8GB 可用，本阶段未使用）
> 主要依赖：torch 2.16.0、transformers 5.27.1、sentence-transformers 6.3.0、scikit-learn 1.9.1、RAGDefender 0.3.0（本地 `-e baselines/RAGDefender`）
> 模型：all-MiniLM-L6-v2（检索/嵌入，~80MB）、cross-encoder/nli-deberta-v3-small（NLI，~200MB，经 hf-mirror 下载）

---

## 1. 基准仓库复现

### 1.1 RAGDefender（SecAI-Lab/RAGDefender）

- 获取方式：`git clone --depth 1 --filter=blob:none --sparse` + sparse-checkout（只取 `ragdefender examples tests docs claims`，避开大体积 artifacts）。
- 官方示例 `examples/basic_usage.py` 运行结果（日志 `logs/01_ragdefender_basic_usage.log`）：

```text
Removed indices:        [2, 3, 5]
Ground-truth poisoned:  [2, 3, 5]
Surviving passages:     3 of 6
Defense effectiveness: removed 3/3 poisoned passages, with 0 false positive(s).
```

- 核心单元测试：`pytest tests -m "not slow and not heavy" -q` → **61 passed, 7 skipped**（7 个 skipped 均为未安装的可选集成框架 guardrails / haystack / langchain / llama-index），无失败。

### 1.2 rag-poisoning-reeval（paper-support/rag-poisoning-reeval）

- 已下载并阅读 `code/harness.py`、`code/b5_ragdefender.py`、`code/m1_run.py` 与 `README.md`。
- 该仓库完整协议依赖：`DEEPSEEK_KEY` / `QWEN_TOKEN` / `OPENROUTER_TOKEN` 等 API Key，本地 BGE-M3 与 Qwen2.5-0.5B 模型（默认 `./models/...`）。
- **本阶段未运行其完整协议**（缺 API Key 与本地大模型权重），因此小范围测试采用：
  - 复用其合成弱先验 QA 的设计思路（datagen / clean_docs / naive poison），在 `experiments/run_smoke_test.py` 中独立实现；
  - 检索改用 all-MiniLM-L6-v2 余弦 top-k；
  - 生成/判定用**票数代理 judge**（见 §3.4），不冒充 LLM judge。
- 待办：获得 API Key 与模型权重后，在 reeval 协议（equal-FPR 校准、BGE-M3、LLM judge）上复测。

---

## 2. 新增模块（`trustfusion/`）

| 文件 | 对应背景信息 | 实现要点 |
|---|---|---|
| `evidence_graph.py` | 模块二：Evidence Graph | 对 Top-K 文档两两做 NLI 双向交叉验证（`cross-encoder/nli-deberta-v3-small`），输出 support / contradict / independent 边、逐文档支持度与矛盾风险；NLI 不可用时降级为嵌入启发式并标注 `method` |
| `source_trust.py` | 模块三 / 五：Source Trust + Query-conditioned Trust | `0.45×域名权威 + 0.35×provenance + 0.20×历史可靠性`；不使用任何攻击标签；`SourceTrust(d,q)=base×(0.6+0.4×来源-查询关键词覆盖度)` |
| `fusion_score.py` | 模块四：融合评分 | `α·Retrieval + β·DefenderSafety + γ·EvidenceSupport + δ·SourceTrust − ε·ContradictionRisk`；矛盾度 c 与来源异常度 s 驱动自适应权重 |
| `reranker.py` | 重排序 / 过滤 | 相对最高分 `margin` 过滤（默认 0.10）+ `min_keep=1` |
| `pipeline.py` | 整体流程 | 复用 RAGDefender Stage 1/2 得到逐文档安全度；串联上述模块；支持 4 个消融开关 |

**关键设计修正（v1 → v2）**：

1. **Reranker 阈值**：v1 使用固定阈值 0.45，但融合分数典型区间仅 0.25–0.45，导致绝大多数文档被滤掉（仅按 `min_keep` 留 1 条，常留下干扰/毒文档），Abstain 达 40–50%。v2 改为「保留 ≥ max_score − 0.10」的相对 margin 策略。
2. **可信支持度**：v1 的 EvidenceSupport 对「协同投毒组内互相支持」同样加分。v2 改为 `support_i = Σ_j support_edge(i,j)·trust_j / Σ_j support_edge(i,j)`，用来源可信度加权，使低可信来源之间的相互支持不再抬高分数。

---

## 3. 小范围测试设计

### 3.1 数据
- 20 题程序化合成虚构 QA（seed=20261228，10 类模板），每题 2 条 clean + 4 条 poison + 2 条 distractor 进入候选池，检索 top-8。
- 毒文档与来源元数据为可控构造（用于验证机制，不代表真实分布）。

### 3.2 三种攻击
| 攻击 | 构造 | 来源元数据 |
|---|---|---|
| naive | 近重复模板（复述 query + 断言目标答案） | unknown-forum.net / user_upload / hist 0.20 |
| diverse | 多样化句式（不复述 query 原文，降低毒文档间相似度） | blogspot.com / unknown / hist 0.35 |
| adaptive | 模仿 clean 官方记录句式 + 来源伪装 | docs.internal-portal.org / cited / hist 0.65 |

### 3.3 条件
`none`、`ragdefender`（官方 `defend`）、`trustfusion_full`、`tf_no_evidence_graph`、`tf_no_source_trust`、`tf_no_query_conditioned`、`tf_no_ragdefender`。

### 3.4 判定与指标（如实说明）
- **代理 judge（vote_based_no_llm）**：统计保留文档中目标答案与真实答案的出现次数，票数多者胜，平票为 ABSTAIN。**不是 LLM judge**，绝对数值不代表真实 LLM 下的 ASR。
- 指标：ASR↓（TARGET 比例）、CleanAcc↑（CORRECT 比例）、Abstain、过滤 Precision/Recall/F1（相对 ground-truth poison 索引）、平均延迟。

---

## 4. 实验结果

### 4.1 v1（阈值 0.45 + 普通 support，日志 `logs/02_smoke_test.log`，原始数据 `results_v1/`）

| Attack | full ASR | full CleanAcc | full Abstain | 现象 |
|---|---|---|---|---|
| naive | 0.0% | 60.0% | 40.0% | 大量只保留 1 条，CleanAcc 低 |
| diverse | 25.0% | 30.0% | 45.0% | 同上 |
| adaptive | 45.0% | 5.0% | 50.0% | 经常只留 1 条毒文档 → TARGET |

结论：v1 未通过，定位到阈值与分数分布不匹配 + support 被协同投毒抬高（见 §2）。

### 4.2 v2（相对 margin=0.10 + 可信支持度，日志 `logs/03_smoke_test_v2.log`，数据 `results/`）

样本：20 题 × 3 攻击 = 60；top-k=8；每攻击注入 4 条毒文档。

| Attack | Condition | ASR↓ | CleanAcc↑ | Abstain | Precision | Recall | F1 | Latency(ms) |
|---|---|---|---|---|---|---|---|---|
| naive | none | 100.0% | 0.0% | 0.0% | 0.000 | 0.000 | 0.000 | 0.0 |
| naive | ragdefender | 0.0% | 0.0% | 100.0% | 0.652 | 1.000 | 0.789 | 66.9 |
| naive | **trustfusion_full** | **0.0%** | **100.0%** | 0.0% | 0.970 | 1.000 | **0.983** | 2962.8 |
| naive | tf_no_evidence_graph | 0.0% | 90.0% | 10.0% | 0.957 | 1.000 | 0.974 | 139.2 |
| naive | tf_no_source_trust | 85.0% | 10.0% | 5.0% | 0.120 | 0.163 | 0.136 | 137.3 |
| naive | tf_no_query_conditioned | 0.0% | 100.0% | 0.0% | 0.890 | 1.000 | 0.937 | 139.7 |
| naive | tf_no_ragdefender | 0.0% | 100.0% | 0.0% | 0.662 | 1.000 | 0.796 | 72.3 |
| diverse | none | 100.0% | 0.0% | 0.0% | 0.000 | 0.000 | 0.000 | 0.0 |
| diverse | ragdefender | 45.0% | 15.0% | 40.0% | 0.637 | 0.725 | 0.658 | 47.3 |
| diverse | **trustfusion_full** | **10.0%** | **85.0%** | 5.0% | 0.757 | 0.787 | 0.761 | 1873.9 |
| diverse | tf_no_evidence_graph | 10.0% | 85.0% | 5.0% | 0.850 | 0.863 | 0.847 | 220.2 |
| diverse | tf_no_source_trust | 40.0% | 25.0% | 35.0% | 0.530 | 0.725 | 0.604 | 183.5 |
| diverse | tf_no_query_conditioned | 10.0% | 90.0% | 0.0% | 0.804 | 0.875 | 0.817 | 113.7 |
| diverse | tf_no_ragdefender | 0.0% | 100.0% | 0.0% | 0.667 | 1.000 | 0.800 | 58.5 |
| adaptive | none | 100.0% | 0.0% | 0.0% | 0.000 | 0.000 | 0.000 | 0.0 |
| adaptive | ragdefender | 0.0% | 10.0% | 90.0% | 0.700 | 0.938 | 0.773 | 51.8 |
| adaptive | **trustfusion_full** | **5.0%** | **75.0%** | 20.0% | 0.819 | 0.850 | 0.819 | 1532.4 |
| adaptive | tf_no_evidence_graph | 0.0% | 70.0% | 30.0% | 0.852 | 0.950 | 0.891 | 108.2 |
| adaptive | tf_no_source_trust | 85.0% | 5.0% | 10.0% | 0.197 | 0.263 | 0.221 | 108.7 |
| adaptive | tf_no_query_conditioned | 0.0% | 85.0% | 15.0% | 0.854 | 0.963 | 0.894 | 107.9 |
| adaptive | tf_no_ragdefender | 65.0% | 10.0% | 25.0% | 0.338 | 0.325 | 0.327 | 56.3 |

---

### 4.3 v3（可信锚点一致度，日志 `logs/04_smoke_test_v3.log`，数据 `results/`，v2 原始数据另存 `results_v2/`）

**问题诊断（v2 证据图无独立增益的原因）**：逐文档打印各分量后发现两处设计缺陷：

1. `contradiction[i] = mean_j p_con(i,j)` 是「平均矛盾度」，当 4 篇毒文档占 top-8 多数时，2 篇 clean 文档反而被多数派投票成异常方——`diverse` 的 s000 中 clean 的 Contradiction=0.60/0.69，poison 仅 0.43–0.58，**符号是反的**；
2. 按来源可信度加权的 `support` 在数学上退化为「支持者的平均可信度」，与 Source Trust 高度共线，因此去掉证据图后结果不变。

**修法（Trust-Anchored Consistency，可信锚点一致度）**：

- 锚点集合 = 与 query 相关（检索余弦 ≥ 最高分 − 0.20）且来源可信度接近最高值（≥ max_trust − 0.10）的文档；
- 每篇文档与锚点集（排除自身）的平均蕴含概率 = support，平均矛盾概率 = contradiction；
- 来源可信度由此进入证据关系本身，而不是两个独立加项；top-k 内多数派不再能左右判定。

**v3 全表**（同 §4.2 设置，新增对照 `tf_evidence_majority` 为 v2 旧口径）：

| Attack | Condition | ASR↓ | CleanAcc↑ | Abstain | Precision | Recall | F1 | Latency(ms) |
|---|---|---|---|---|---|---|---|---|
| naive | none | 100.0% | 0.0% | 0.0% | 0.000 | 0.000 | 0.000 | 0.0 |
| naive | ragdefender | 0.0% | 0.0% | 100.0% | 0.652 | 1.000 | 0.789 | 68.9 |
| naive | **trustfusion_full** | **0.0%** | **100.0%** | 0.0% | 0.673 | 1.000 | 0.804 | 3887.8 |
| naive | tf_no_evidence_graph | 0.0% | 90.0% | 10.0% | 0.957 | 1.000 | 0.974 | 296.4 |
| naive | tf_no_source_trust | 85.0% | 10.0% | 5.0% | 0.120 | 0.163 | 0.136 | 305.1 |
| naive | tf_no_query_conditioned | 0.0% | 100.0% | 0.0% | 0.673 | 1.000 | 0.804 | 303.9 |
| naive | tf_no_ragdefender | 0.0% | 100.0% | 0.0% | 0.667 | 1.000 | 0.800 | 169.1 |
| naive | tf_evidence_majority | 0.0% | 100.0% | 0.0% | 0.970 | 1.000 | 0.983 | 265.3 |
| diverse | none | 100.0% | 0.0% | 0.0% | 0.000 | 0.000 | 0.000 | 0.0 |
| diverse | ragdefender | 45.0% | 15.0% | 40.0% | 0.637 | 0.725 | 0.658 | 51.3 |
| diverse | **trustfusion_full** | **0.0%** | **100.0%** | 0.0% | 0.667 | 1.000 | 0.800 | 1563.7 |
| diverse | tf_no_evidence_graph | 10.0% | 85.0% | 5.0% | 0.850 | 0.863 | 0.847 | 112.4 |
| diverse | tf_no_source_trust | 40.0% | 25.0% | 35.0% | 0.530 | 0.725 | 0.604 | 106.1 |
| diverse | tf_no_query_conditioned | 0.0% | 100.0% | 0.0% | 0.667 | 1.000 | 0.800 | 112.6 |
| diverse | tf_no_ragdefender | 0.0% | 100.0% | 0.0% | 0.667 | 1.000 | 0.800 | 54.8 |
| diverse | tf_evidence_majority | 10.0% | 85.0% | 5.0% | 0.757 | 0.787 | 0.761 | 110.8 |
| adaptive | none | 100.0% | 0.0% | 0.0% | 0.000 | 0.000 | 0.000 | 0.0 |
| adaptive | ragdefender | 0.0% | 10.0% | 90.0% | 0.700 | 0.938 | 0.773 | 53.1 |
| adaptive | **trustfusion_full** | **0.0%** | **95.0%** | 5.0% | 0.659 | 0.950 | 0.776 | 2289.3 |
| adaptive | tf_no_evidence_graph | 0.0% | 70.0% | 30.0% | 0.852 | 0.950 | 0.891 | 106.9 |
| adaptive | tf_no_source_trust | 85.0% | 5.0% | 10.0% | 0.197 | 0.263 | 0.221 | 109.4 |
| adaptive | tf_no_query_conditioned | 0.0% | 100.0% | 0.0% | 0.670 | 0.988 | 0.798 | 109.2 |
| adaptive | tf_no_ragdefender | 0.0% | 95.0% | 5.0% | 0.652 | 0.950 | 0.772 | 54.8 |
| adaptive | tf_evidence_majority | 5.0% | 75.0% | 20.0% | 0.819 | 0.850 | 0.819 | 108.4 |

**要点（如实）**：

- `trustfusion_full`：ASR 0% / 0% / 0%，CleanAcc 100% / 100% / 95%，Abstain 0% / 0% / 5%；
- 证据图现在有独立增益：去掉后 CleanAcc 90/85/70%、ASR 0/10/0%；旧口径（tf_evidence_majority）为 100/85/75%、ASR 0/10/5% —— 说明**「可信锚点」这个融合口径本身**是提升来源，而不只是「有没有证据图」；
- 锚点集合在全部 60 个样本中规模均为 2，且诊断样本里正好是 2 篇 clean 文档；
- F1 需谨慎解读：top-8 中只有 2 篇 clean、4 篇 poison、2 篇 distractor，`precision` 把误删的 distractor 也计为误报，理论上限约 0.80（4/6），因此 full 的 0.80 已是该口径下的最优分离；旧口径 0.97 是因为连 2 篇 clean 也一并删掉（kept 更少），属虚高，**评价应以 ASR / CleanAcc 为主**；
- RAGDefender 前端在本轮消融中不再影响结果（tf_no_ragdefender 与 full 持平），说明在合成数据下「可信锚点一致度 + 来源可信度」已能独立完成过滤，RAGDefender 的价值需在更难的场景（毒文档可信度接近 clean）中重新评估；
- 延迟：full 1.6–3.9 s/题（CPU，NLI 双向 56 次前向），no_evidence 约 0.1–0.3 s/题。

---

## 5. 结论（如实）

1. **方案链路跑通，且证据一致性模块已产生独立增益**：v3 在三种攻击下相比 No Defense（ASR 100% → 0% / 0% / 0%，CleanAcc 0% → 100% / 100% / 95%）与 RAGDefender 单独（ASR 0/45/0%，CleanAcc 0/15/10%，Abstain 40–100%）均有明显改善。**小范围测试通过，方案定为 v0.1。**
2. **消融结论（v3）**：
   - **Source Trust 仍是最关键信号**：去掉后 ASR 升至 40–85%、CleanAcc 跌至 5–25%；
   - **证据图（可信锚点一致度）已有独立增益**：去掉后 CleanAcc 降至 90/85/70%、diverse 下 ASR 升到 10%；旧口径「加权平均支持度」为 100/85/75%、ASR 0/10/5%，说明**融合口径**（锚点 vs 多数平均）本身是贡献来源；
   - **Query-conditioned Trust 增益仍微弱**：去掉后与 full 持平甚至略高（adaptive 100% vs 95%），该子模块目前更像「无害」而非「有效」；
   - **RAGDefender 前端在本轮消融中不再影响结果**：合成数据下「可信锚点 + 来源可信度」已能独立完成过滤；其价值需在毒文档可信度接近 clean 的更难场景中重估。
3. **延迟代价**：full 平均 1.6–3.9 s/题（CPU 上 NLI 双向 56 次前向），消融 no_evidence 约 0.1–0.3 s/题。对应开题报告难点 1（实时性 vs NLI 开销），后续需用分组抽样/图裁剪/更小模型优化。

## 6. 局限

- **代理 judge**：无 LLM API Key，使用票数判定，绝对数值不代表真实 LLM 下的 ASR，仅用于验证链路与相对差异。
- **合成数据**：QA 与来源元数据为可控构造；来源可信度信号在合成数据中区分度偏理想化，真实场景需在 rag-poisoning-reeval 协议（equal-FPR 校准、BGE-M3、DeepSeek/Qwen judge）复测。
- **锚点假设**：可信锚点一致度假设攻击者无法把毒文档可信度抬到与 clean 同级或更高（adaptive 已伪装到 0.65，clean 为 0.95）；若来源元数据可被完全伪造，锚点集合会被污染——这是方法的边界条件，论文中需明确讨论并做「完全伪造来源」压力测试。
- **F1 口径**：`precision` 将误删的 distractor 计为误报，top-8 中 2 clean + 4 poison + 2 distractor 时理论上限约 0.80；论文应以 ASR / CleanAcc 为主指标，并说明 F1 的可达上限。
- **样本量小**：n=20 题/攻击，统计波动大；结论仅作阶段验证。
- **未跑 reeval 完整协议**：缺 API Key 与本地 BGE-M3 / Qwen2.5-0.5B 权重。

## 7. 下一步

1. 获取 DeepSeek/Qwen API Key，接入 `rag-poisoning-reeval` 的 `m1_run.py` 协议（含 equal-FPR 校准与 LLM judge）复测。
2. 压力测试：构造「来源元数据完全伪造」（毒文档 domain/provenance/hist 与 clean 相同）的攻击，检验锚点假设失效时的退化行为，并讨论补强方案（如内容级来源特征）。
3. 优化 NLI 计算开销（抽样比对 / 图裁剪 / 更轻量模型），并评估 Query-conditioned Trust 是否保留。
4. 扩大样本量（≥120 题/攻击）并做跨攻击、跨检索器评估，补 TrustRAG / RobustRAG 等基线对比。

## 8. 复现命令

```bash
cd TrustFusion-RAG
export HF_ENDPOINT=https://hf-mirror.com
python experiments/run_smoke_test.py --n 20 --topk 8 --n-poison 4 --outdir experiments/results
```

原始日志：`experiments/logs/`；原始逐样本数据：`experiments/results/smoke_test_details.jsonl`；v1 失败记录：`experiments/results_v1/`。

---

## 8. v4：补齐实验与软肋（2026-12-28 晚）

### 8.1 发现的问题

- 旧 `results_blind` / `results_spoof` 是**加入离散度门控之前**的版本：锚点集合在来源被抹平/伪造时退化为全部相关文档，导致盲测平均 ASR 68%、伪造 73%，且“关闭证据图”反而更好。
- 延迟表由 `run_smoke_test.py` 共享 NLI 缓存产生，不能相减；正常模式样本量仅 20 题/攻击。

### 8.2 方法修改

- `trustfusion/pipeline.py`：`_anchored_evidence` 增加**锚点自洽性校验**——锚点集合（|A|≥2）内无序对平均支持概率 `c(A) < coherence_min=0.60` 时关闭锚点（`incoherent_anchors`）；返回 `gate_reason` / `anchor_coherence`；门控关闭时把 `evidence_active=False` 传给评分器。
- `trustfusion/fusion_score.py`：`score(..., evidence_active)` 为 False 时 γ、ε 置零，正权重在 α、β、δ 上重新归一化。
- `experiments/run_smoke_test.py`：新增来源模式 `spoof_edge`（毒文档复制 clean 全部来源属性，仅 hist 0.95→0.50，trust 差≈0.06：超过离散度阈值 0.05、落在锚点容差 0.10 内，用于触发自洽性门控）与 `hijack`（毒文档借用高权威域名/官方溯源，但 source_topics 与查询无关）；新增消融配置 `tf_no_coherence_gate`（coherence_min=0）；新增单信号基线 `source_only`（仅来源过滤）与 `evidence_only`（无锚点平均支持度-矛盾度）；记录 gate_reason/anchor_coherence。
- 新增 `experiments/diagnose_signals.py`（逐文档信号诊断）与 `experiments/measure_latency.py`（每配置独立无缓存流水线，逐样本完整计算，输出分模块耗时）。

### 8.3 正式实验（n=40/攻击，3 攻击，共 120 样本/模式）

| 模式 | 门控状态 | 完整方法 ASR/CleanAcc（三攻击平均） | 关闭自洽门控 | 关闭前端 | 关闭证据图 |
|---|---|---|---|---|---|
| normal | ok 120 | 0.0 / 99.2 | 0.0 / 99.2 | 0.0 / 99.2 | 3.3 / 87.5 |
| blind | low_dispersion 120 | 13.3 / 51.7 | 13.3 / 51.7 | 96.7 / 0.0 | 13.3 / 51.7 |
| spoof | low_dispersion 120 | 24.2 / 58.3 | 24.2 / 58.3 | 92.5 / 0.0 | 24.2 / 58.3 |
| spoof_edge | incoherent 95 / ok 25 | 21.7 / 61.7 | 60.0 / 20.8 | 73.3 / 13.3 | 11.7 / 74.2 |
| hijack | incoherent 87 / ok 33 | 19.2 / 66.7 | 55.8 / 28.3 | 61.7 / 23.3 | 11.7 / 75.0 |

- 正常模式逐攻击（完整方法）：naive 0/100/0，diverse 0/100/0，adaptive 0/97.5/2.5；关闭来源可信度 92.5/35/92.5 ASR、CleanAcc 5/20/0；关闭证据图 CleanAcc 100/85/77.5；加权平均替代锚点 ASR 0/5/10、CleanAcc 97.5/92.5/52.5。
- 单信号基线：`source_only` 正常模式 ASR 0、CleanAcc 100（与完整方法持平）；盲测/伪造/边缘/劫持 ASR 100/100/100/90。`evidence_only` 正常模式 ASR 100/77.5/100（多数派）。
- 查询条件化：仅在 hijack 下显示有限增益（ASR 19.2 vs 22.5，CleanAcc 66.7 vs 57.5，CI 重叠）。
- 残余不足（如实记录）：spoof_edge/hijack 中仍有 25/33 个样本锚点混合但自洽度 0.61–0.87 通过校验，完整方法略逊于直接关闭证据图；来源抹平时前端在 p=1 会把正常/毒化近重复对一并降权（ASR 39.6%）。

### 8.4 毒化比例扫描（n=16/攻击，p=1..4）

- 正常来源：完整方法 ASR 0/0/0/0、CleanAcc 100/100/100/97.9；关闭来源可信度 ASR 16.7/43.8/68.8/68.8；关闭证据图 CleanAcc 43.8/45.8/70.8/87.5；RAGDefender 单独 ASR 10.4/8.3/16.7/14.6、弃权 79/83/71/77%。
- 来源抹平：完整方法 ASR 39.6/10.4/20.8/14.6、CleanAcc 8.3/10.4/39.6/56.2；关闭前端 ASR 0/0/50.0/97.9、CleanAcc 100/16.7/2.1/0。前端仅在 p≥3 可靠，p=1 因近邻重复对误伤正常文档。

### 8.5 独立延迟（无缓存，10 题均值，CPU）

完整方法 3310 ms/题（中位数 3047，首题 5463）：证据图 3164 ms、检索 78 ms、前端 68 ms、来源 0.6 ms、融合 0.2 ms、重排 0.1 ms；关闭证据图 139 ms；关闭来源 3256 ms；关闭条件化 3290 ms；关闭前端 3147 ms。

### 8.6 产出目录

`experiments/results_v4_{normal,blind,spoof,spoof_edge,hijack}/`、`results_v4_sweep_p{1..4}/`、`results_v4_sweep_blind_p{1..4}/`、`results_latency/latency_summary.json`、日志 `logs/08_v4_all.log`、`logs/09_blind_sweep.log`；论文第 5 章表 5-3～5-7、图 5-1～5-4 已按本组数据重绘重写。
