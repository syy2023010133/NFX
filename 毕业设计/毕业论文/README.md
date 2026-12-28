# 毕业论文 LaTeX 模板

1. 修改 `config.tex` 中的论文题目、姓名、学号、学院、专业、导师、职称和日期。
2. 在 `chapters/abstract.tex` 填中英文摘要与关键词，在 `chapters/ch01-introduction.tex` 至 `ch07-conclusion.tex` 写对应各章。
3. 将实际文献写入 `references.bib`，用 `\cite{引用键}` 生成上标引用。占位条目 `placeholder` 只是演示，提交前删掉并换成已查阅的真实文献。
4. 把图片放进 `figures/`。例如放入 `architecture.png`，第四章的架构图占位框就会在重新编译时自动替换。需要更换图片格式时，同时改正文中的文件名。
5. 用 `latexmk -xelatex main.tex` 编译。工具会处理 BibTeX、目录和引用；无需自己写页码。

`main.tex` 负责版式、章节顺序、页眉页脚和图表编号。封面题目过长时，可在 `config.tex` 的 `\ThesisCoverTitle` 里用 `\\` 分成两行。声明签名和日期按学校要求填写。
