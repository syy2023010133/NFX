# 选题与开题报告 LaTeX 模板

1. 先填 `config.tex`。姓名、学号、题目及导师信息填一次即可；封面和两张资料表会同步取值。没有企业导师时保留空值。封面题目第二行可留空；题目太长时，可分别填写 `\ReportTitleFirst` 和 `\ReportTitleSecond`。
2. 在 `content/selection.tex` 填选题原因和条件分析，在 `content/proposal.tex` 填研究现状、重点难点、方法、计划、参考文献等。
3. 参考文献示例使用 `\item\label{ref:example}`，正文使用 `\ReportCite{ref:example}`，可点击序号跳转。添加真实文献时给每条不同的键，编号会自动顺延。
4. 用 `latexmk -xelatex main.tex` 编译。目录自动更新，开题正文章节可随文字分页；指导教师和专业负责人意见栏留给签署。

`main.tex` 管封面尺寸、表格与目录。一般只改 `config.tex` 和 `content/`；预览 PDF 不用编辑。
