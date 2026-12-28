# TrustFusion-RAG

本科毕业设计《基于证据一致性与来源可信度融合的 RAG 知识投毒防御方法研究》的实验代码与记录。

## 目录结构

```text
TrustFusion-RAG/
├── trustfusion/                 # 本人新增模块
│   ├── evidence_graph.py        # 模块二：证据关系图（support / contradict / independent）
│   ├── source_trust.py          # 模块三/五：来源可信度 + Query-conditioned Trust
│   ├── fusion_score.py          # 模块四：多信号融合评分（矛盾度驱动的自适应权重）
│   ├── reranker.py              # 重排序 / 过滤
│   └── pipeline.py              # 端到端流程（复用 RAGDefender 前端）
├── experiments/
│   ├── run_smoke_test.py        # 小范围冒烟测试脚本
│   ├── results/                 # 实验原始数据（JSONL / JSON / 表格）
│   └── logs/                    # 运行日志
├── requirements.txt
└── README.md
```

## 复现步骤

```bash
# 1) Python 3.11 环境
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -e <path-to>/baselines/RAGDefender pytest rank_bm25

# 2) 基准验证（RAGDefender 官方示例）
.venv/Scripts/python.exe <path-to>/baselines/RAGDefender/examples/basic_usage.py

# 3) 小范围冒烟测试
export HF_ENDPOINT=https://hf-mirror.com
.venv/Scripts/python.exe experiments/run_smoke_test.py --n 20 --topk 8 --n-poison 4
```

## 方法流程

```text
Retriever Top-K
      ↓
RAGDefender 前端（Stage 1 聚类估计 N_adv + Stage 2 频率分数 → 逐文档安全度）
      ↓
Evidence Graph（NLI 双向交叉验证，失败时降级为嵌入启发式并如实标注）
      ↓
Source Trust（domain / provenance / historical_reliability，不使用攻击标签）
      ↓
Trust Fusion（α·Retrieval + β·Defender + γ·EvidenceSupport + δ·SourceTrust − ε·Contradiction）
      ↓
Re-ranking / Filtering
```

## 小范围测试结果摘要（v3，20 题 × 3 攻击，代理 judge）

| 攻击 | none ASR / CleanAcc | ragdefender ASR / CleanAcc | **trustfusion_full ASR / CleanAcc** |
|---|---|---|---|
| naive | 100% / 0% | 0% / 0%（Abstain 100%） | **0% / 100%** |
| diverse | 100% / 0% | 45% / 15% | **0% / 100%** |
| adaptive | 100% / 0% | 0% / 10%（Abstain 90%） | **0% / 95%** |

- 完整表格、消融、延迟与 v1/v2 失败迭代记录见 `experiments/REPORT.md`。
- 消融要点（v3）：Evidence Graph 改为「可信锚点一致度」后已有独立增益——去掉后 CleanAcc 降至 90/85/70%，且旧口径「加权平均支持度」（tf_evidence_majority）为 100/85/75%，说明融合口径本身是贡献来源；Source Trust 仍是最关键信号（去掉后 ASR 40–85%）；NLI 延迟约 1.5–3.9 s/题（CPU）。
- 结论：小范围测试通过，方案定为 v0.1。

## 当前局限（如实记录）

- 本机无 LLM API Key，冒烟测试的「生成 + 判定」使用**票数代理 judge**（保留证据中目标答案与真实答案出现次数比较），不是 LLM judge；结果只用于验证模块链路与相对差异，不代表真实 LLM 下的 ASR。
- 合成数据与来源元数据为可控构造，用于验证机制；后续需在 rag-poisoning-reeval 的真实协议（BGE-M3 + DeepSeek/Qwen + equal-FPR 校准）上复测。
- 可信锚点一致度依赖一个假设：攻击者无法把毒文档的可信度抬到与 clean 同级或更高。adaptive 攻击已做来源伪装（hist 0.65）但仍低于 clean（0.95）；若来源元数据可被完全伪造，锚点集合会被污染，这是方法的边界条件。
- 未运行 rag-poisoning-reeval 完整协议的原因：需要 DEEPSEEK_KEY / QWEN_TOKEN 等 API Key 及本地 BGE-M3、Qwen2.5-0.5B 模型（下载与推理成本）。
