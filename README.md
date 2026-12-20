# 数据挖掘导论 2026 课程大作业

[课程报告](report/course-report.pdf) · [小组分工说明](report/小组分工说明.pdf) · [实验结果表](report/results/)

**代码仓库**　https://github.com/yuanrunze65-netizen/Data_Mining

| 成员 | 学号 | 学院 | 工作内容 | 贡献比例 |
| --- | --- | --- | --- | ---: |
| 袁润泽（队长） | 24371292 | 计算机学院 | 任务 1、2，报告整合 | 40% |
| 张哲元 | 24371019 | 计算机学院 | 拓展二，企业财务问答 | 30% |
| 杨乐 | 24371027 | 计算机学院 | 任务 3、4，实验分析 | 30% |

## 使用说明

**直接查阅**　精简提交包和 GitHub 仓库均提供实验源码、报告 PDF、分工说明、结果表和 [FinanceQA 原始实验记录](src/T5-FinanceQA/results/)。查阅这些文件无需下载数据或调用模型。提交包未附作业题目 PDF 和课程原始数据。

**重跑实验**　先将压缩包解压到单独的目录，或克隆代码仓库。下文的项目根目录指同时包含 `README.md`、`src/` 和 `report/` 的目录，名称不限。请在该目录下新建 `DM_2026_Dataset/`，与 `src/` 同级。

## 数据准备

从[课程组北航云盘](https://bhpan.buaa.edu.cn/link/AA29E06E1DF21C419D9A1F56FFB409B665)下载需要的材料。已有课程数据时可直接复用。以下路径均相对于 `DM_2026_Dataset/`，表中列出的是解压后的检查位置。

| 任务 | 课程文件 | 需要核对的路径 |
| --- | --- | --- |
| 1　图像聚类 | `Cluster.zip` | `Cluster/Cluster/dataset/` 和 `Cluster/Cluster/cluster_labels.json` |
| 2　图像异常检测 | `Image_Anomaly_Detection.zip` | `Image_Anomaly_Detection/Image_Anomaly_Detection/` 下有 `hazelnut/`、`zipper/` 和 `image_anomaly_labels.json` |
| 3　时间序列预测 | `weather.csv` | `weather.csv` 直接放在数据根目录 |
| 4　无监督疾病判断 | `thyroid.zip` | `thyroid/thyroid/` 下有 `train-set.csv` 和 `test-set.csv` |
| 拓展二　企业财务问答 | `FinanceQA.zip` | `FinanceQA/FinanceQA/` 下有 `agent_workspace/` 和 `evaluation_only/` |

四个 ZIP 各自解压到同名文件夹，保留包内原有目录。若解压软件自动创建同名文件夹，请按上表检查层级，避免多套或少套一层。只复现任务 3 时，项目中的数据文件应为 `DM_2026_Dataset/weather.csv`。各任务的完整运行命令见下文。

**字体与模板**　精简提交包已附 `report/fonts/` 和编译所需的样式文件。仅从 GitHub 获取源码时，如需重新编译报告或绘图，请从上述云盘下载 `course-report-template.zip`，将解压后的 `fonts/` 文件夹复制到 `report/` 下，确认 `report/fonts/times.ttf` 存在。阅读现有 PDF 无需此步骤。

以下命令均从项目根目录执行。图像和表格实验使用不同版本的 Python 依赖，请分别创建虚拟环境。示例使用 Python 3.12 和 Windows PowerShell。Linux 和 macOS 下可用 `python3.12` 创建虚拟环境，将 `Scripts/python.exe` 换为 `bin/python`，再用对应解释器运行脚本。

任务 1 至 4 的[结果表](report/results/)包含四项主指标、聚类计时、异常检测逐折结果、时序分段检验、特征消融、配对误差分析和甲状腺重复记录分析。按下文重跑后，在根目录 results/ 中对照同名 CSV 即可。计时随硬件与负载变化。特征和索引缓存在 _work/。制图命令会更新 report/figures/ 中的对应图表。

## 任务 1 和 2

两项图像实验共用的特征提取、数据核验、绘图脚本与依赖清单统一放在 [T1-cluster/shared](src/T1-cluster/shared/)。下列完整流程需要两套图像数据。若只复现一项，安装依赖后跳过共用的 `audit.py` 和 `figures.py`，在 `vision.py` 后加 `--task cluster` 或 `--task anomaly`，再运行相应的 `cluster.py` 或 `anomaly.py`。

~~~powershell
python -m venv .venv-image
$py = ".venv-image/Scripts/python.exe"
& $py -m pip install -r src/T1-cluster/shared/requirements.txt
& $py src/T1-cluster/shared/audit.py
& $py src/T1-cluster/shared/vision.py
& $py src/T1-cluster/cluster.py
& $py src/T2-Image_Anomaly_Detection/anomaly.py
& $py src/T1-cluster/shared/figures.py
~~~

首次运行 `vision.py` 时，若本地未缓存权重，程序会下载 [ResNet-50 ImageNet-1K V2 权重](https://download.pytorch.org/models/resnet50-11ad3fa6.pth) 并核验 SHA-256。离线环境请提前准备该文件，在命令末尾添加 `--weights "D:/models/resnet50-11ad3fa6.pth"`，路径按实际位置填写。

audit.py 核查图像数量与重复情况，image_common.py 提供共用路径和特征处理函数。聚类仅在评价时使用类别标签。异常检测的参数与阈值由训练集五折验证确定。不同运行环境下，簇编号可能置换，浮点运算也会使分数和阈值的末位略有不同。核对时请比较匹配后的类别、测试判定及各项指标。

## 任务 3 和 4

两个任务的模型可分别运行，共用的绘图脚本和依赖清单放在 [T3-weather/shared](src/T3-weather/shared/)。绘图前请先完成两项实验。

~~~powershell
python -m venv .venv-tabular
$py = ".venv-tabular/Scripts/python.exe"
& $py -m pip install -r src/T3-weather/shared/requirements.txt
$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "4"
& $py src/T3-weather/weather.py
& $py src/T4-thyroid/thyroid.py
& $py src/T3-weather/shared/figures_t3t4.py
~~~

任务 3 使用连续 12 个时刻的 21 项观测。预测目标与输入均须为实测值，按目标时间先后划分训练、验证及测试段。复现报告版本时，weather_summary.json 应显示 129 个特征，三段分别有 18,273、2,608、5,166 个有效窗口。梯度提升的早停段按时间留出，前后隔开 12 步。主模型按验证段 RMSE 最低确定。上面的 weather.py 命令会同时运行消融和配对分析，无需额外参数。

| 任务 3 的输出 | 核对方法 |
| --- | --- |
| [weather_metrics.csv](report/results/weather_metrics.csv) | 按 RMSE_valid 选模。种子 2026 的极端随机树验证 RMSE 为 2.580，测试 RMSE 为 3.231 ppm。 |
| [weather_temporal.csv](report/results/weather_temporal.csv) | 前四行为训练段内的滚动验证，后五行为固定模型的分段测试。 |
| [weather_ablation.csv](report/results/weather_ablation.csv) | A 至 E 依次使用浓度历史并加入差分、滚动统计、周期、其余气象特征。F 是 E 去掉周期项。按 group 汇总三个种子的 valid_rmse 和 test_rmse，测试标准差按样本标准差计算。 |
| [weather_paired.csv](report/results/weather_paired.csv) | 固定主实验模型，按 144 步配对重采样 5,000 次。rmse_reduction 为参照方法减去对照方法，正值代表后者误差更小。 |

主实验和配对分析用种子 2026。消融表汇总种子 2026、2027、2028 的三个结果，因此完整组 E 的平均测试 RMSE（3.226 ppm）和主实验单次结果略有不同。复现实验请保留 GRU，勿使用 --no-sequence。

任务 4 仅用健康训练记录建模及校准阈值，测试标签用于评价。thyroid_duplicates.csv 分别记录保留原始划分、剔除测试重合项、训练去重和同时处理的结果。两项均完成后再执行制图命令。

## 拓展二　企业财务问答

解压课程组提供的 `FinanceQA.zip` 后，可在 `DM_2026_Dataset/FinanceQA/FinanceQA/` 下查阅任务书 `TASK.md` 和评测说明 `evaluation_only/评测说明.md`。

| 实验 | 支持题数 | 支持率 | 评测结果 |
| --- | ---: | ---: | --- |
| 开发集基础方案 | 30/37 | 81.1% | [补判后](src/T5-FinanceQA/results/train-basic-v2/evaluation-recovered.json) |
| 开发集增强方案 | 33/37 | 89.2% | [完整评测](src/T5-FinanceQA/results/train-hybrid-v2/evaluation.json) |
| 测试集增强方案 | 17/19 | 89.5% | [独立评测](src/T5-FinanceQA/results/test-v2/evaluation.json) |

三组实验的预测、工具日志、配置、用量和评测可直接在 `src/T5-FinanceQA/results/` 查看。**运行离线核验脚本也需要先准备 FinanceQA 原始数据**。数据就位后，在项目根目录运行 `python src/T5-FinanceQA/analysis/verify_results.py`，无需 API 密钥。重新作答的输出另存到根目录下的 `results/`。

参见[数据准备、环境变量与运行命令](src/T5-FinanceQA/README.md)。建索引可离线执行。调用作答和评测服务需独立配置 API 密钥，可能产生费用。开发阶段比较两种检索方案，冻结配置后作答 19 道测试题，再运行课程检查器。主报告第 6 节列出开发集与测试集结果，并分析了两处矛盾。

## 报告

[主文件](report/course-report.tex)引用五个实验章节，文献统一存放在 report/bib/。报告 PDF 可直接阅读。[编译说明](report/README.md)列出了重建报告与分工说明的步骤。
