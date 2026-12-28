# 总览图生成记录（CCFA ccf-visual-composer 三段流程）

- 第 1 段：提示词 P 见下（中文标注，8 个节点两排蛇形，实线主流程 + 一条虚线从「证据关系图」到「自适应融合评分」）。
- 第 2 段：`framework_overview.png`（G0，16:9）。
- 第 3 段：`framework_overview_g1.png`（G1，同一提示词 + 针对留白/对齐的精修请求）。
- 交付：`../fig-framework.png`（G1 裁去白边后的成品，2455×997）。

## 提示词 P

PURPOSE: A clean scientific paper figure (method overview / pipeline diagram) for a Chinese undergraduate thesis on RAG knowledge-poisoning defense. The reader must understand the five processing stages of the TrustFusion-RAG post-retrieval defense pipeline and the data flow direction.

CONTENT: Exactly 8 rounded-rectangle nodes in a snake layout of two rows of four, reading clockwise. TOP ROW, left to right: (1) input data box "查询 q 与 Top-K 文档"; (2) 局部风险前端 / RAGDefender; (3) 证据关系图 / 双向 NLI 校验; (4) 来源可信度 / 三维特征与查询条件化; arrow down to (5). BOTTOM ROW, right to left: (5) 可信锚点一致度 / 支持度与矛盾度; (6) 自适应融合评分 / 五信号自适应加权; (7) 重排序与过滤 / 相对边界阈值; (8) output data box "保留文档，送入生成模型". Solid arrows (1)→(2)→(3)→(4)→(5)→(6)→(7)→(8); one dashed arrow from (3) down to (6).

APPEARANCE: White background, thin rounded rectangles, light fills with darker same-hue borders. Data boxes #F2F2F2 fill / #666666 border; module boxes #DCEBF5 fill / #2C7FB8 border; arrows #333333. Titles bold, subtitles smaller, ink #1A1A1A. Times New Roman for Latin, Chinese serif for Chinese labels. Flat, compact, no shadows, gradients, icons or extra text.

DELIVERY: Crisp high-resolution PNG, readable at 14 cm width.

## 精修请求（第 3 段）

保留全部节点、中文标注与箭头不变，仅修正：裁掉上下过多白边、去掉底部淡蓝色带、六个模块框统一宽高使两排对齐成网格、标题与副标题字号一致。
