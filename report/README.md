# 课程报告与分工说明

阅读主报告请打开 [course-report.pdf](course-report.pdf)，单独的[小组分工说明](小组分工说明.pdf)供提交使用。课程报告附录也列出了分工比例。

使用包含中文支持、CJK、zhmetrics、newtxmath、TikZ、pgfplots、BibTeX 和 latexmk 的 TeX Live 或 MiKTeX。主报告采用课程组提供的 acmart 文档类、course-report 样式、字体及 ACM-Reference-Format 文献样式。主文件为 UTF-8。

精简提交包已包含 `report/fonts/`、样式文件和全部插图，重新编译无需课程数据。若使用 GitHub 源码，请按[根目录的数据准备说明](../README.md)下载 `course-report-template.zip`，将模板的 `fonts/` 复制到本目录。阅读已生成的两份 PDF 无需安装 LaTeX 或另行下载字体。

在 report 目录执行以下命令。latexmkrc 已设置 styles、bib 和字体搜索路径，latexmk 依次调用 pdfLaTeX、BibTeX 并更新交叉引用。

    latexmk -pdf -outdir=build-course-report course-report.tex

编译结果位于 build-course-report/course-report.pdf。分工说明采用独立的单页版式，使用 XeLaTeX 加载同一套字体。

    xelatex -no-shell-escape division.tex
    xelatex -no-shell-escape division.tex

生成的 division.pdf 对应小组分工说明.pdf。若更改成员资料，请同步更新 authors.tex、主报告附录与 division.tex。
