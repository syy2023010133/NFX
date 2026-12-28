> **方案备份说明**：本文档为 `信息安全本科毕设_开源底座优先_含六题Introduction.md` 中「方向四：RAG 知识投毒防御（TrustFusion-RAG）」章节的原文备份，供毕业设计选题与开题参考。  
> 原文检索时间：2026-11-04；备份时间：2026-12-28。

# 6. 方向四：RAG 知识投毒防御

## 6.1 建议题目

**《基于证据一致性与来源可信度融合的 RAG 知识投毒防御方法研究》**

建议方法名称：

**TrustFusion-RAG**

---

## 6.2 选题介绍（Introduction）

检索增强生成（RAG）通过从知识库中检索相关文档，为大模型回答提供外部依据，因此广泛用于知识问答和企业文档助手。但 RAG 的输出质量依赖于检索证据的可靠性：如果攻击者将带有误导性答案的文档植入知识库，或操纵能够进入 Top-K 的检索结果，模型就可能在看似“有证据支持”的情况下给出错误答案。与直接提示注入不同，知识投毒常常利用的是**证据内容本身的错误与可信度混淆**。

本课题立足于**检索后证据评估与知识库投毒防御**，希望解决单一风险信号不足的问题。只检查文本是否异常，可能漏掉措辞自然但事实错误的投毒材料；只看文档之间是否一致，则可能被多个相互抄袭或协同投毒的文档欺骗；只按来源排序，也可能忽略某一来源对当前问题是否真正可靠。因此，关键研究问题是：如何在不训练额外大型模型的前提下，综合利用**单篇文档异常性、跨文档证据关系以及可获得的来源信息**，决定哪些检索结果应被保留、降权或剔除。

拟提出 **TrustFusion-RAG**，复用 RAGDefender 的检索后防护能力，在 Top-K 文档之间建立支持、矛盾和相互独立等证据关系，并结合来源可靠性与查询相关性计算融合分数，完成重排序或过滤。来源可信度必须依据真实可观测的来源元数据与历史可靠性估计，不能直接使用实验中的“是否投毒”标签。最后依托现有 RAG 投毒基准，比较不同防御方法在常规和自适应投毒下的表现，并通过消融实验确定证据关系与来源信号各自的贡献。

---

## 6.3 开源底座

### RAGDefender

GitHub：

https://github.com/SecAI-Lab/RAGDefender

项目已经提供：

- Python Library；
- PoisonedRAG / GARAG 等攻击对应实验；
- Reproduction Script；
- Post-retrieval Defense。

特点是：

```text
不重新训练模型
不增加额外 LLM Call
```

非常适合本科生。

### RAG Poisoning Re-evaluation

GitHub：

https://github.com/paper-support/rag-poisoning-reeval

这个仓库已经统一实现 / 复现：

```text
TrustRAG
RobustRAG
AstuteRAG
RAGDefender
Perplexity Filter
```

同时提供：

```text
Naive Attack
Surface-diverse Attack
Adaptive Attack
```

因此学生不需要分别跑五套不同代码。

> 注意：该仓库属于统一重实现 / 重评估框架，并不代表里面每一个 Defense 都是原作者官方代码。

---

## 6.4 研究目的

RAG Poisoning 的核心问题是：

```text
攻击者把恶意文档加入 Knowledge Base
        ↓
Retriever 把恶意文档排到 Top-K
        ↓
LLM 依据恶意证据回答
```

现有防御通常只强调其中一个信号：

```text
Perplexity
Semantic Similarity
Clustering
Evidence Consistency
```

本课题希望研究：

> **能否将“单文档异常性”“多文档证据一致性”和“来源可信度”结合，在不训练额外大型模型的情况下提高对 Adaptive Poisoning 的抵抗能力。**

---

## 6.5 拟实现的方法：TrustFusion-RAG

结构：

```text
Retriever Top-K
      ↓
RAGDefender
Local Anomaly Score
      ↓
Evidence Graph
      ↓
Source Provenance
      ↓
Trust Fusion
      ↓
Re-ranking / Filtering
      ↓
Generator
```

---

### 模块一：复用 RAGDefender

首先直接使用：

```text
RAGDefender Stage 1 / Stage 2
```

得到每个 Passage 的局部风险信息。

学生不需要重新设计第一层过滤器。

---

### 模块二：Evidence Graph

Top-K 文档之间建立：

```text
support
contradict
independent
```

三类关系。

例如：

```text
D1 ─ support ─ D2
 |
contradict
 |
D3
```

---

### 模块三：来源可信度

每个文档加入：

```text
SourceTrust(d)
```

来源可以按照实验数据设置：

```text
Known Trusted Source
Unknown Source
Injected Source
```

真实实验中不能使用攻击标签本身作为输入，因此来源 Trust 必须来自：

```text
domain
provenance
historical reliability
```

而不是直接使用 Ground Truth。

---

### 模块四：融合评分

定义：

```text
FinalScore(d,q)
=
α × RetrievalScore
+
β × DefenderScore
+
γ × EvidenceSupport
+
δ × SourceTrust
-
ε × ContradictionRisk
```

再进行：

```text
Re-ranking
```

或者：

```text
Filtering
```

---

### 模块五：Query-conditioned Trust

同一个来源对不同 Query 的可靠程度可能不同。

因此增加：

```text
SourceTrust(d,q)
```

而不是单纯：

```text
SourceTrust(d)
```

---

## 6.6 学生实际工作

直接复用：

```text
Attack Generator
Dataset
Retriever
Generator
Evaluation Harness
RAGDefender
Existing Defenses
```

学生新增：

```text
evidence_graph.py

source_trust.py

fusion_score.py

reranker.py
```

工作量非常合理。

---

## 6.7 对比方法

可以直接比较：

```text
No Defense
Perplexity Filter
TrustRAG
RobustRAG
AstuteRAG
RAGDefender
TrustFusion-RAG
```

---

## 6.8 消融

```text
Full

- Evidence Graph

- Source Trust

- Query-conditioned Trust

- RAGDefender Front-end
```

---

## 6.9 推荐程度

**★★★★☆**

优势是 Baseline 特别丰富，而且实验非常容易形成表格。
