# 数据挖掘导论 2026 课程大作业

[课程报告](report/course-report.pdf) · [小组分工说明](report/小组分工说明.pdf) · [作业说明](作业说明_2026.pdf)

**代码仓库**　https://github.com/yuanrunze65-netizen/Data_Mining

| 成员 | 学号 | 学院 | 工作内容 | 贡献比例 |
| --- | --- | --- | --- | ---: |
| 袁润泽（队长） | 24371292 | 计算机学院 | 任务 1、2，报告整合 | 40% |
| 张哲元 | 24371019 | 计算机学院 | 拓展二，企业财务问答 | 30% |
| 杨乐 | 24371027 | 计算机学院 | 任务 3、4，实验分析 | 30% |

完整提交包与仓库共用同一份代码、报告和实验记录。GitHub 不重复分发课程数据与模板字体。仅克隆代码时，请按下文准备数据，并将课程模板的 fonts/ 复制到 report/fonts/。

## 目录与数据准备

本地完整包已包含六项课程材料。下文的命令按压缩包内的目录编写。单独下载课程材料时，请从[课程组北航云盘](https://bhpan.buaa.edu.cn/link/AA29E06E1DF21C419D9A1F56FFB409B665)下载原始数据和模板，按下图解压。

~~~text
DM_2026/
├── README.md
├── 作业说明_2026.pdf
├── DM_2026_Dataset/                           # 课程数据和模板
│   ├── Cluster/Cluster/                      # dataset/、cluster_labels.json
│   ├── Image_Anomaly_Detection/Image_Anomaly_Detection/
│   │                                         # hazelnut/、zipper/、异常标签
│   ├── weather.csv
│   ├── thyroid/thyroid/                      # train-set.csv、test-set.csv
│   ├── FinanceQA/FinanceQA/                  # 数据、题目和评测材料
│   └── course-report-template/               # 课程模板，含 fonts/
├── src/
│   ├── T1-cluster/                           # 图像无监督聚类
│   ├── T2-Image_Anomaly_Detection/           # 图像异常检测
│   ├── T3-weather/                           # 时间序列预测
│   ├── T4-thyroid/                           # 无监督疾病判断
│   └── T5-FinanceQA/                         # 拓展二，企业财务问答
└── report/                                   # LaTeX 源码、图表和实验报告 PDF
~~~

以下命令均从 DM_2026 根目录执行。两组 Python 依赖的版本不同，请使用独立环境。以下以 Python 3.12 和 Windows PowerShell 为例。Linux 和 macOS 下可使用 python3.12 建立虚拟环境，将 Scripts/python.exe 换为 bin/python，再用相应解释器运行脚本。

任务 1 至 4 的[结果表](report/results/)包含四项主指标、聚类计时、异常检测逐折结果、时序分段检验、特征消融、配对误差分析和甲状腺重复记录分析。按下文重跑后，在根目录 results/ 中对照同名 CSV 即可。计时随硬件与负载变化。特征和索引缓存在 _work/。制图命令会更新 report/figures/ 中的对应图表。

## 任务 1 和 2

两项图像实验共用的特征提取、数据核验、绘图脚本与依赖清单统一放在 [T1-cluster/shared](src/T1-cluster/shared/)。任务 2 可单独运行特征提取和检测，无需先做聚类。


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

首次运行 vision.py 会从 PyTorch 官方地址下载 ResNet-50 的 ImageNet-1K V2 权重并核验 SHA-256。离线时使用 --weights 指定权重路径。audit.py 核查图像数量与重复情况，image_common.py 提供共用路径和特征处理函数。聚类仅在评价时使用类别标签。异常检测的参数与阈值由训练集五折验证确定。不同运行环境下，簇编号可能置换，浮点运算也会使分数和阈值的末位略有不同。核对时请比较匹配后的类别、测试判定及各项指标。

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

[原始实验材料](src/T5-FinanceQA/results/)随仓库提供。课程任务书和评测说明位于完整包的 DM_2026_Dataset/FinanceQA/FinanceQA/ 下，分别为 TASK.md 和 evaluation_only/评测说明.md。

| 实验 | 支持题数 | 支持率 | 评测结果 |
| --- | ---: | ---: | --- |
| 开发集基础方案 | 30/37 | 81.1% | [补判后](src/T5-FinanceQA/results/train-basic-v2/evaluation-recovered.json) |
| 开发集增强方案 | 33/37 | 89.2% | [完整评测](src/T5-FinanceQA/results/train-hybrid-v2/evaluation.json) |
| 测试集增强方案 | 17/19 | 89.5% | [独立评测](src/T5-FinanceQA/results/test-v2/evaluation.json) |

三组实验的预测、工具日志、配置、用量和评测均随包提供。在完整包根目录执行 python src/T5-FinanceQA/analysis/verify_results.py 可离线核对源码、输入、题号及评测统计。原始材料保存在 src/T5-FinanceQA/results/，重新运行产生的输出另存到项目根目录下的 results/。

参见[数据准备、环境变量与运行命令](src/T5-FinanceQA/README.md)。建索引可离线执行。调用作答和评测服务需独立配置 API 密钥，可能产生费用。开发阶段比较两种检索方案，冻结配置后作答 19 道测试题，再运行课程检查器。主报告第 6 节列出开发集与测试集结果，并分析了两处矛盾。

## 报告

[主文件](report/course-report.tex)引用五个实验章节，文献统一存放在 report/bib/。报告 PDF 可直接阅读。[编译说明](report/README.md)列出了重建报告与分工说明的步骤。
