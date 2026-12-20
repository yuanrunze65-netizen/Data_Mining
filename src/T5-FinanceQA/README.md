# 选做二：企业财务问答 Agent

接收课程包给定的 CIK 和问题。模型根据现有证据选择查财务表、找年报、展开上下文或计算，最后输出英文答案。无按题号编写的答案或 SQL。基础方案是 BM25 与标签匹配；增强方案增加财务词扩展、重排和年度来源优先规则。

## 核对报告中的实验

[合并报告第 6 节](../../report/course-report.pdf)给出实验分析。精简提交包和 GitHub 仓库都附有以下记录，可直接查阅。需要运行核验脚本、重建索引或重新作答时，请先按下文准备课程数据。

本次报告对应的[原始实验证据](results/)已随源码提交，目录如下：

| 目录或文件 | 实验材料 |
| --- | --- |
| [train-basic-v2/](results/train-basic-v2/) | 基础方案的 37 道开发题预测、真实日志、配置、用量及评测。原评测有一次接口超时，另附同一预测的补判结果 `evaluation-recovered.json`（30/37 获支持）。 |
| [train-hybrid-v2/](results/train-hybrid-v2/) | 增强方案的 37 道开发题预测、真实日志、配置、用量及完整评测（33/37 获支持）。 |
| [test-v2/](results/test-v2/) | 冻结增强方案的首次正式测试，包含全部 19 题的预测、真实日志、配置、用量、格式检查与独立评分（17/19 获支持）。 |
| [selection-v2.json](results/selection-v2.json)、[frozen-v2.json](results/frozen-v2.json) | 开发集方案选择记录和测试前冻结配置。 |
| [index.json](results/index.json) | 本次实验的年报索引清单，与预处理时生成的清单一致。 |

每组实验的 predictions.json、trace.jsonl 和 evaluation.json 均可按 question_id 对照。基础方案原评测的一道题因超时未完成，统计采用补判后的文件。测试题的格式检查见 [check.json](results/test-v2/check.json)。

**复现版本说明**　原实验使用 Python 3.11.17 和 SQLite 3.53.4。作答程序、提示词和输入数据的 SHA-256 记录保存在 [frozen-v2.json](results/frozen-v2.json)。本包的 run.py、filings.py、tools.py 和 system.txt 均已按原始字节核对。请保留原始换行符，避免编辑器自动转换后改变文件哈希。核对已有结果和重绘图表无需调用模型。重新实验时，请在同一环境下建立索引、生成新的冻结配置并作答，另存新结果。

### 数据准备

精简提交包和 GitHub 仓库均未附原始数据库、年报及题目。请从[课程组北航云盘](https://bhpan.buaa.edu.cn/link/AA29E06E1DF21C419D9A1F56FFB409B665)下载 `FinanceQA.zip`，或复用已有的原始数据。按[项目根目录说明](../../README.md)解压后，`DM_2026_Dataset/FinanceQA/FinanceQA/` 中应有以下内容。

- `agent_workspace/data/finance.db` 和 `agent_workspace/data/filings/` 下的九份年报
- `agent_workspace/train/questions.json` 和 `agent_workspace/test/questions.json`
- 课程任务书 `TASK.md` 和独立评测目录 `evaluation_only/`，其中包含 `evaluate.py` 和 `评测说明.md`

保留其余原始文件及目录结构。若提示找不到 `finance.db`，请先检查 `DM_2026_Dataset/` 是否与 `src/` 同级，以及中间是否恰好有两层 `FinanceQA/`。

### 离线核对

**本步骤需要上面的原始数据，无需 API 密钥。** 在项目根目录使用 Python 3.11 或更高版本执行下列命令。脚本只读本地文件，核对冻结源码、输入数据与原索引清单，逐题检查预测、工具日志和评测记录是否齐全，再统计支持题数和工具调用次数。它不重新判断答案是否正确。

    python src/T5-FinanceQA/analysis/verify_results.py

原索引由 SQLite 3.53.4 生成。在 SQLite 3.45.3 下重新建库，九份年报的哈希、分块数和索引长度均一致。两份索引仅在写入程序的版本字段（从 0 计的字节 96 至 99）有差异。核对时，在内存副本中把该字段换成原版本号，整文件哈希即与冻结值一致。重跑时请保留当前环境生成的真实索引和新配置，不要改写原有记录。

## 重新运行

完成数据准备后，使用 Python 3.11 或更高版本及启用 FTS5 的 SQLite。作答程序只依赖标准库。下列 PowerShell 命令在项目根目录执行。

在本机设置 `FINANCEQA_API_KEY`（作答）和 `LLM_API_KEY`（课程评测），使用同一服务时可从前者拷贝到后者。密钥不出现在代码、配置快照或模型日志中。

```powershell
$agent = 'src/T5-FinanceQA/run.py'
$eval = 'DM_2026_Dataset/FinanceQA/FinanceQA/evaluation_only/evaluate.py'
$judge = 'https://api.deepseek.com/v1/chat/completions'
$out = 'results/financeqa/reproduce'
$env:LLM_API_KEY = $env:FINANCEQA_API_KEY

python $agent prepare

foreach ($variant in @('basic', 'hybrid')) {
    $run = "$out/train-$variant"
    python $agent run --split train --model deepseek-flash --variant $variant --workers 8 --output $run
    python $eval --split train --predictions "$run/predictions.json" --judge-url $judge --model deepseek-v4-pro --output "$run/evaluation.json"
}
```

先看开发集结果，选择方法，再冻结并运行测试。`--variant` 填开发集选定的配置；报告记录本次实际入选方案。输出路径每次须新建。

```powershell
$variant = 'hybrid'  # 报告采用的冻结方案
$cfg = @('--model', 'deepseek-flash', '--variant', $variant, '--workers', '8')
python $agent freeze @cfg --output "$out/frozen.json"
python $agent run @cfg --split test --frozen "$out/frozen.json" --output "$out/test"
python $eval --split test --predictions "$out/test/predictions.json" --check-only --output "$out/test/check.json"
python $eval --split test --predictions "$out/test/predictions.json" --judge-url $judge --model deepseek-v4-pro --output "$out/test/evaluation.json"
```

作答脚本只从指定划分读取问题，并只向模型提供当前题和工具结果。它不会打开参考答案或评分文件。官方检查器是单独进程；整批测试作答完成后才运行。即使不同处理方式可能提高分数，也不要据测试答案或反馈修改正式方法。

## 输出和证据

| 文件 | 内容 |
| --- | --- |
| `_work/financeqa/index.json` | 报告清单、哈希、分块数量和索引构建耗时 |
| `predictions.json` | 全量课程协议输出：`question_id`、`answer` |
| `trace.jsonl` | 每题一条，记录真实工具名、参数、结果、错误、证据编号与每轮 API 用量 |
| `config.json`、`summary.json` | 模型、配置、数据和源码哈希、题目数、token 数、耗时 |
| `frozen.json` | 测试前冻结的方法配置，运行时须精确匹配 |
| `check.json`、`evaluation.json` | 官方格式检查和独立实评分，含分公司统计 |

如果评分发生网络超时，可以用 [retry_failed.py](evaluation/retry_failed.py) 在同一份预测上补判失败请求，沿用课程原检查器、提示和模型，另存新文件。原始评分和已成功的逐题评分照常保留。参数见该脚本的 --help。

## 离线重绘报告图表

仅重绘已有结果时，无需原始数据库、年报或 API 密钥。请确认 `report/fonts/` 中有 `times.ttf`、`timesbd.ttf` 和 `SimHei.ttf`。精简提交包已附字体，GitHub 用户请按[报告编译说明](../../report/README.md)补齐字体。在项目根目录使用任务 3、4 的绘图环境运行下列命令。默认读取本目录下的 results/，按原评测与补判记录制图，并从增强方案的工具日志读取 Snowflake 年度收入。输出放入独立目录，保留报告原图。

    python src/T5-FinanceQA/analysis/plot_results.py --output results/financeqa/figures

如需绘制上面重新运行的实验，请在命令末尾加上 --results results/financeqa/reproduce。仅重绘系统流程图时使用 --workflow-only。
