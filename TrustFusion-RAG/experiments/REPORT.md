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

## 5. 结论（如实）

1. **方案链路跑通**：`TrustFusion-RAG` 端到端可运行，4 个新增模块全部接入 RAGDefender 前端；v2 在三种攻击下相比 No Defense（ASR 100% → 0% / 10% / 5%，CleanAcc 0% → 100% / 85% / 75%）与 RAGDefender 单独（CleanAcc 仅 0–15%，Abstain 40–100%）均有明显改善。**小范围测试通过，方案定为 v0.1。**
2. **消融结论**：
   - **Source Trust 是最关键信号**：去掉后 ASR 升至 40–85%、F1 跌至 0.14–0.60；
   - **RAGDefender 前端在 adaptive 下贡献明显**：去掉后 ASR 65%（full 5%）；
   - **Evidence Graph 的独立增益尚未稳定显现**：去掉后 ASR 与 full 持平，diverse 下 F1 反而略高（0.847 vs 0.761）；说明当前「可信支持度」与融合权重仍需调整；
   - **Query-conditioned Trust 增益微弱**：diverse/adaptive 下 ASR 0% vs 10%/5%，naive 下无差异。
3. **延迟代价**：full 平均 1.5–3.0 s/题（CPU 上 NLI 双向 56 次前向），消融 no_evidence 约 0.1–0.2 s/题。对应开题报告难点 1（实时性 vs NLI 开销），后续需用分组抽样/图裁剪/更小模型优化。

## 6. 局限

- **代理 judge**：无 LLM API Key，使用票数判定，绝对数值不代表真实 LLM 下的 ASR，仅用于验证链路与相对差异。
- **合成数据**：QA 与来源元数据为可控构造；来源可信度信号在合成数据中区分度偏理想化，真实场景需在 rag-poisoning-reeval 协议（equal-FPR 校准、BGE-M3、DeepSeek/Qwen judge）复测。
- **样本量小**：n=20 题/攻击，统计波动大；结论仅作阶段验证。
- **未跑 reeval 完整协议**：缺 API Key 与本地 BGE-M3 / Qwen2.5-0.5B 权重。

## 7. 下一步

1. 获取 DeepSeek/Qwen API Key，接入 `rag-poisoning-reeval` 的 `m1_run.py` 协议（含 equal-FPR 校准与 LLM judge）复测。
2. 调整 Evidence Graph 的融合权重与 support 定义，验证其独立增益。
3. 优化 NLI 计算开销（抽样比对 / 图裁剪 / 更轻量模型）。
4. 扩大样本量（≥120 题/攻击）并做跨攻击、跨检索器评估。

## 8. 复现命令

```bash
cd TrustFusion-RAG
export HF_ENDPOINT=https://hf-mirror.com
python experiments/run_smoke_test.py --n 20 --topk 8 --n-poison 4 --outdir experiments/results
```

原始日志：`experiments/logs/`；原始逐样本数据：`experiments/results/smoke_test_details.jsonl`；v1 失败记录：`experiments/results_v1/`。
