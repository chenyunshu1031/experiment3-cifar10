# 实验三 · CIFAR-10 图像分类

比较自建 CNN、从零训练的残差网络及 ImageNet 迁移模型，并分析增强、训练优化、概率质量、鲁棒性、区域归因和选择性推理。官方结果来自各阶段冻结的权重与协议。

[环境](#1-环境与依赖) · [数据](#2-数据与目录) · [运行](#3-运行顺序) · [配置](#4-实验配置) · [结果](#5-结果与提交) · [复现](#6-复现与限制) · [实验索引](docs/EXPERIMENTS.md)

| 模型 | 官方 Top-1 | 证据 |
| --- | ---: | --- |
| 原三段 CNN | 88.88% | E23 单视图 |
| 自建四段 CNN | 90.32% | E26 单视图 |
| 四段 CNN＋随机擦除 | 90.50% | E29 单视图 |
| 预训练 ResNet-18 | 94.55% | E23 单视图 |
| EfficientNet-B0 CE | 95.52% | E31 单视图 |
| EfficientNet-B0 LS | 95.69% | E42 单视图 |
| EfficientNet-B0 LS＋固定门控 | 95.96% | E44，触发 1,054 张 |

## 快速验收

| 路径 | 命令与输入 | 能核验的内容 |
| --- | --- | --- |
| A. CPU 离线结果 | `python -B verify_archive.py --check-artifacts`，仅需 NumPy | 归档指标与文件指纹 |
| B. CPU 功能 | `python -B -m unittest discover -s tests -v`，需 PyTorch | 16 项功能测试，无需 CIFAR-10 原包 |
| C. 固定权重真实推理 | 下载 CIFAR-10，按第 3 节运行 `reproduce.py` | 两个主模型的加载、前向和 E44 门控差异 |
| D. 完整训练及扩展 | 第 3 节训练命令与 E50–E52 | 复用公开权重实跑扩展，完整训练入口仅验参数及输出保护 |

## 主题实验

| 主题 | 主题 | 主题 |
| --- | --- | --- |
| [CNN 架构](experiments/cnn_design/README.md) | [迁移学习](experiments/transfer_learning/README.md) | [训练优化](experiments/training_optimization/README.md) |
| [数据增强](experiments/data_augmentation/README.md) | [损失与蒸馏](experiments/loss_functions/README.md) | [注意力](experiments/attention/README.md) |
| [扰动鲁棒性](experiments/robustness/README.md) | [概率校准](experiments/calibration/README.md) | [选择性推理](experiments/efficient_inference/README.md) |
| [区域归因](experiments/explainability/README.md) | [官方评价与错分](experiments/evaluation/README.md) | [实验索引 E01–E52](docs/EXPERIMENTS.md) |

## 1. 环境与依赖

以下命令使用 Windows PowerShell。获取仓库后在仓库根目录执行。CPU、CUDA 和绘图环境按需要分别安装，运行时使用安装依赖的同一个解释器。 [验收环境](docs/VERIFICATION.md)

```powershell
git clone https://github.com/chenyunshu1031/experiment3-cifar10.git
cd experiment3-cifar10
py -0p
$env:PYTHONUTF8 = '1'
```

如果没有 Windows Python Launcher，用 `python --version` 确认版本后，以对应版本的 `python -m venv` 替换下面的 `py -3.9 -m venv` 或 `py -3.13 -m venv`。若只核验公开归档，在选定的 Python 环境执行 `python -m pip install numpy==2.0.2` 即可。

### CPU 功能测试与固定权重前向

```powershell
py -3.9 -m venv .venv-cpu
$cpu = '.\.venv-cpu\Scripts\python.exe'
& $cpu -m pip install --upgrade pip
& $cpu -m pip install -r requirements.txt
& $cpu -m pip install torch==2.7.1+cpu torchvision==0.22.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu
& $cpu -B -m unittest discover -s tests -v
```

### CUDA 全量推理、训练与计时

```powershell
py -3.9 -m venv .venv-cuda
$cuda = '.\.venv-cuda\Scripts\python.exe'
& $cuda -m pip install --upgrade pip
& $cuda -m pip install -r requirements.txt
& $cuda -m pip install torch==2.7.1+cu118 torchvision==0.22.1+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
& $cuda -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### 绘图环境

绘图使用归档数值。生成的图另存至复现目录或独立工作树。 [主要绘图命令](#d-完整训练扩展及绘图)

```powershell
py -3.13 -m venv .venv-figures
$plot = (Resolve-Path '.\.venv-figures\Scripts\python.exe').Path
& $plot -m pip install -r requirements-figures.txt
& $plot -c "import matplotlib; print(matplotlib.__version__)"
```

## 2. 数据与目录

CIFAR-10 Python 原包保存为 `data/cifar-10-python.tar.gz`，直接读取压缩包内的训练五批和 `test_batch`。主划分按种子 20261124 分层，训练、选模、校准和官方测试依次为 45,000、4,000、1,000、10,000 张。 [下载和摘要](data/README.md)

| 阶段 | 数据格式 |
| --- | --- |
| 原批次 | 每张图为 32×32 彩色图。每个 `data` 行有 3,072 个 `uint8` 像素，依次存储红、绿、蓝三个平面。整数标签范围为 0–9 |
| 模型输入 | 将像素除以 255 缩放至 `[0,1]`，再按通道计算 `(x - mean) / std`。批输入是 `[N,3,H,W]`。四段 CNN 用 32×32，最终 B0 双线性缩放至 96×96 |
| 归一化 | 自建 CNN 使用训练子集 RGB 统计量。最终 B0 使用 ImageNet 均值 `[0.485, 0.456, 0.406]` 和标准差 `[0.229, 0.224, 0.225]` |
| 模型输出 | `[N,10]` logits。单视图按行取 `argmax` 得 Top-1 类别。校准和门控在概率空间进行 |

十类依次为飞机、汽车、鸟、猫、鹿、狗、蛙、马、船、卡车。训练、选模和校准索引对应官方训练五批拼接后的零基行号，官方测试单独编号。 [划分](data/cifar10_split_v1.json) · [统计量](data/cifar10_audit_v1.json)

| 目录 | 内容 |
| --- | --- |
| [src](src) | [模型](src/models)、[数据](src/data)、[训练](src/training)、[评价](src/evaluation)、[推理](src/inference)、[归因](src/explainability) |
| [experiments](experiments) | 按研究问题组织的独立入口 |
| [data](data) · [checkpoints](checkpoints) · [results](results) | 固定划分与审计、公开权重、E 系列历史证据 |
| [visualization](visualization) · [report_figures](report_figures) | 绘图入口和七张正式报告原图 |
| [tests](tests) · [docs](docs) · [docs/audit](docs/audit) | CPU 功能测试、技术文档、审查材料 |

[完整目录树](docs/REPOSITORY_TREE.md)

## 3. 运行顺序

### A. CPU 离线结果

```powershell
python -B verify_archive.py --check-artifacts
```

复算归档的单视图分类指标、E44 的 9,596/10,000 及 1,054 次触发，并核验 E50 配对、E51 八行指标和 E52 计时汇总。该命令读取已有预测，不执行模型前向。

### B. CPU 功能测试

```powershell
$cpu = '.\.venv-cpu\Scripts\python.exe'
& $cpu -B -m unittest discover -s tests -v
```

### C. 固定权重真实推理

先下载原包并校验划分。只安装了 CPU 环境时，到下面的 CPU 小样本检查为止。

```powershell
if (-not (Test-Path 'data/cifar-10-python.tar.gz')) {
    Invoke-WebRequest 'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz' -OutFile 'data/cifar-10-python.tar.gz'
}
$cpu = '.\.venv-cpu\Scripts\python.exe'
& $cpu -B -m src.data.prepare_data
& $cpu -B reproduce.py --model cnn --device cpu --limit 16 --name smoke_cnn
& $cpu -B reproduce.py --model b0-ls --device cpu --limit 16 --name smoke_b0
```

已安装 CUDA 环境时，用下列命令运行官方 10,000 张测试图。若只安装 CUDA 环境，可用 `$cuda` 对应的解释器执行上面的数据划分核验。

```powershell
$cuda = '.\.venv-cuda\Scripts\python.exe'
& $cuda -B reproduce.py --model cnn --device cuda --name archived_cnn
& $cuda -B reproduce.py --model b0-ls --device cuda --name archived_b0
& $cuda -B reproduce.py --model b0-ls --device cuda --selective-gating --name archived_gate
& $cuda -B reproduce.py --model b0-ls --device cuda --gating --name archived_replay
```

每次取新的 `--name`，输出写入 `reproduction_runs/<name>/`。镜像、校验方法和门控计数口径如下。 [数据说明](data/README.md) · [门控说明](experiments/efficient_inference/README.md)

### D. 完整训练、扩展及绘图

新训练用全新的输出目录。中断时可对由该命令创建的同一目录加 `--resume`。E25 自建 CNN 使用随机初始化。E38 最终 B0 先将官方 ImageNet 初始化文件下载至 `checkpoints/imagenet/` 并核对摘要。 [权重下载与摘要](docs/CHECKPOINTS.md)

```powershell
$cuda = '.\.venv-cuda\Scripts\python.exe'
& $cuda -B -m src.training.train --model cnn32 --cnn-widths 32 64 128 128 --epochs 60 --seed 42 --batch-size 128 --lr 0.05 --scheduler warmup_cosine --weight-decay 0.0005 --augment basic --run-dir reproduction_runs/cnn42
& $cuda -B reproduce.py --model cnn --checkpoint cnn42 --name cnn42_test
& $cuda -B -m src.training.train --model transfer96 --transfer-family efficientnet_b0 --pretrained --transfer-input-size 96 --epochs 12 --freeze-epochs 2 --seed 42 --batch-size 64 --family-optimizer AdamW --lr 0.001 --backbone-lr 0.0003 --transfer-schedule transfer_cosine --weight-decay 0.01 --augment basic --label-smoothing 0.05 --run-dir reproduction_runs/b0ls42
& $cuda -B reproduce.py --model b0-ls --checkpoint b0ls42 --selective-gating --name b0ls42_gate
```

扩展实验复用公开权重。E50 用 CPU，E51 和 E52 用 CUDA，可按需选择。

```powershell
$cpu = '.\.venv-cpu\Scripts\python.exe'
& $cpu -B -m experiments.explainability.run_e50 --name rerun_e50
$cuda = '.\.venv-cuda\Scripts\python.exe'
& $cuda -B -m experiments.calibration.run_e51 --name rerun_e51
& $cuda -B -m experiments.efficient_inference.run_e52 --name rerun_e52
```

E50–E52 的输入与输出见主题文档。旧绘图入口使用固定结果路径，应在独立工作树运行。错分图还需已验收的原包。

```powershell
$plot = (Resolve-Path '.\.venv-figures\Scripts\python.exe').Path
& $plot -B -m visualization.plot_followup --name followup_figures
$plotRun = 'reproduction_runs/legacy_plots'
git worktree add --detach $plotRun HEAD
if ($LASTEXITCODE -ne 0) { throw '无法创建独立绘图工作树，请换用新目录。' }
if (Test-Path 'data/cifar-10-python.tar.gz') {
    Copy-Item -LiteralPath 'data/cifar-10-python.tar.gz' -Destination "$plotRun/data/"
}
Push-Location $plotRun
try {
    & $plot -B -m visualization.compare_training_curves
    if (Test-Path 'data/cifar-10-python.tar.gz') {
        & $plot -B -m visualization.review_official_errors
    }
    & $plot -B -m visualization.plot_validation_studies E20
} finally {
    Pop-Location
}
```

### 预期输出与核验结果

下表为仓库重组后实际验收的结果，用于检查各入口是否按预期运行。 [验收记录](docs/VERIFICATION.md)

| 核验项目 | 预期结果 |
| --- | --- |
| 离线归档核验 | 六组单视图分类结果、门控预测、校准指标、配对区间、计时统计及 688 份历史文件指纹核验通过 |
| CPU 功能测试 | `Ran 16 tests`，最终显示 `OK` |
| 数据划分 | 训练 45,000 张、选模 4,000 张、校准 1,000 张、官方测试 10,000 张。前三组互斥且逐类均分 |
| 四段 CNN 固定权重 | 官方测试正确 9,032 张，准确率 90.32% |
| EfficientNet-B0 LS 固定权重 | 官方测试正确 9,569 张，准确率 95.69% |
| 门控预测回放 | 正确 9,596 张，准确率 95.96%，官方测试前向 20,000 个视图 |
| 选择性门控推理 | 正确 9,596 张，准确率 95.96%，触发 1,054 张，官方测试实际前向 11,054 个视图 |
| E50 区域干预 | 输出逐样本归因、热区重合、配对统计及遮挡曲线数据 |
| E51 概率校准 | CE 与 LS 温度约为 1.7864 和 0.7930，生成八行概率质量指标 |
| E52 推理计时 | 三种批量各三轮，生成 2,376 条墙钟记录与 2,376 条分段计时记录 |

CPU 小样本前向用于检查模型加载和计算流程。重新训练及重新计时可能随环境变化，判定标准见第 6 节。

## 4. 实验配置

下表均为种子42。基础增强 `basic` 为四边零填充4像素后随机裁剪及概率0.5的水平翻转。`erase` 再以0.25概率替换一个8×8区域为归一化均值。训练及常规日志为 FP16 AMP。官方测试中的单视图均为 FP32，报告中的验证对照另标 FP32 时以相应逐图复算为准。

| 运行 | 输入与初始化 | 结构／通道 | 总轮／冻结轮 | 批量 | 优化、学习率与衰减 | 增强、损失 |
| --- | --- | --- | --- | ---: | --- | --- |
| E01 | 32×32，随机 | 32/64/128 | 60／0 | 128 | SGD，0.05，权重衰减0.0005 | basic，CE |
| E25 四段 | 32×32，随机 | 32/64/128/128 | 60／0 | 128 | SGD，0.05，权重衰减0.0005 | basic，CE |
| E28 擦除 | 32×32，随机 | 32/64/128/128 | 60／0 | 128 | SGD，0.05，权重衰减0.0005 | erase，CE |
| E02 | 32×32，随机 | CIFAR版ResNet-18，3×3无首池化 | 60／0 | 128 | SGD，0.05，权重衰减0.0005 | basic，CE |
| E13 | 96×96，ImageNet | 标准入口ResNet-18 | 43／8 | 64 | SGD，头0.02／骨干0.001，权重衰减0.0005 | basic，CE |
| E31 | 96×96，ImageNet | EfficientNet-B0，4,020,358参数 | 12／2 | 64 | AdamW，头0.001／骨干0.0003，权重衰减0.01 | basic，CE |
| E38／E42 | 96×96，ImageNet | EfficientNet-B0，4,020,358参数 | 12／2 | 64 | AdamW，头0.001／骨干0.0003，权重衰减0.01 | basic，CE＋LS 0.05 |

SGD动量0.9。32×32主线前5轮从0.01预热到0.05，再余弦降至0.005。迁移组冻结骨干和BN等统计量，解冻后按各组初始学习率余弦降至十分之一。按验证准确率最高、交叉熵最低、轮次最早保存 `best.pt`。最终 E44 采用 E42 权重，`cal_max` 的温度 `0.7930370173007353`、阈值 `0.05285263064314588`，满足大于等于阈值时触发。E51分别拟合CE/LS温度，E52保持E44规则。参见[真实训练配置](docs/audit/CORE_EXPERIMENT_CONFIGS.csv)与[权重指纹](docs/CHECKPOINTS.md)。

## 5. 结果与提交

### 报告图表索引

| 报告图 | 用来观察什么 | 对应记录 | 报告表与记录 |
| --- | --- | --- | --- |
| [图1](report_figures/figure1.png) CNN 结构 | 通道增长、空间下采样与计算成本的关系 | [模型定义](src/models/architectures.py) | [表1 深宽对照](results/E25_cnn_design/evidence.json) |
| [图2](report_figures/figure2.png) 训练曲线 | 模型收敛及后期训练与验证损失的分离 | [E25 逐轮日志](results/E25_four_stages_seed42/metrics.csv) | [表2 五骨干](results/E46_E49_followup_training/E47) |
| [图3](report_figures/figure3.png) 混淆矩阵 | 四段 CNN 与迁移 B0 的类别混淆和薄弱类别 | [E26](results/E26_selected_cnn_test/evidence.json)、[E42](results/E42_transfer_loss_official_test/official_confusion.csv) | [表3 注意力](results/E43_attention_repeats) |
| [图4](report_figures/figure4.png) 典型错例 | 低置信度近邻混淆与高置信度误判 | [E42 `cases`](results/E42_transfer_loss_official_test/official_test.json) | [表4 主要模型](docs/audit/FINAL_RESULTS_SUMMARY.csv) |
| [图5](report_figures/figure5.png) 可靠性图 | 预测置信度与实际正确率的偏差 | [E51 分箱](results/E50_E52_final_model_followup/E51/RELIABILITY.csv) | 表5 逐类 [E26](results/E26_selected_cnn_test/evidence.json)、[E42](results/E42_transfer_loss_official_test/official_class_accuracy.csv) |
| [图6](report_figures/figure6.png) 扰动曲线 | 随机擦除在噪声、模糊和遮挡下的不同收益 | [E20](results/E20_robustness/evidence.json) | [表6 概率质量](results/E50_E52_final_model_followup/E51/PROBABILITY_COMPARISON.csv) |
| [图7](report_figures/figure7.png) Grad-CAM | 模型关注区域，以及遮挡干预测得的判别价值 | [E50 案例](results/E50_E52_final_model_followup/E50/CASES.csv)、[配对干预](results/E50_E52_final_model_followup/E50/PAIRED_INTERVENTIONS.csv) | 表7 门控与吞吐 [E44](results/E44_final_model_gating/official_summary.csv)、[E52](results/E50_E52_final_model_followup/E52/STRATEGY_LATENCY.csv) |

### 保存与读取实验结果

固定权重推理用 `--name` 将新结果写入 `reproduction_runs/<name>/`。新训练按 `--run-dir` 保存，示例均将其放在 `reproduction_runs/`。历史记录见[实验索引](docs/EXPERIMENTS.md)。

| 输出文件 | 内容 |
| --- | --- |
| 推理 `summary.json` | 模型、权重 SHA-256、官方样本数、评价精度、正确数、准确率及原图、翻转、总前向视图数 |
| `predictions.csv` | `index`、`true_label`、`predicted_label`，依次为官方零基行号、真实类、最终预测类 |
| `predictions.npz` | `labels`、原图 `logits`、最终 `predicted`。门控另有 `gate_mask` 和 `flip_logits`。选择性门控的翻转 logits 只包含 `flip_indices` 指向的触发行 |
| `class_accuracy.csv` | `class`、`n`、`correct`、`accuracy`，准确率为 0–1 比例 |
| `confusion.csv` | 10×10 混淆矩阵，行为真实类别、列为预测类别 |
| `config.json` | 新训练的模型、划分摘要、归一化、随机种子、优化器和超参数 |
| `metrics.csv` | 逐轮训练、验证、学习率和耗时 |
| `best.pt` | 按选模验证结果选出的最佳权重 |
| `last.pt` | 最近一次训练检查点，用于中断恢复 |
| `val_predictions.npz` | 最佳权重在选模集的 `indices`、`labels` 和 `logits` |

用 `numpy.load(path, allow_pickle=False)` 读取 NPZ。比较两组预测时，先确认行号、标签及类别顺序一致。下面以归档的 E26 为例。

```python
import numpy as np

with np.load("results/E26_selected_cnn_test/predictions.npz", allow_pickle=False) as data:
    predicted = data["logits"].argmax(axis=1)
    print(int((predicted == data["labels"]).sum()))  # 9032
```

**归档预测。** [E26](results/E26_selected_cnn_test/predictions.npz)、[E31](results/E31_transfer_families/official_predictions.npz)和[E42最终单视图](results/E42_transfer_loss_official_test/official_predictions.npz)为压缩NPZ，`labels` 为 `(10000,)`，`logits` 为 `(10000,10)`。索引为隐含的官方行号。`logits.argmax(1)` 得预测类，`softmax(logits)` 得概率，逐行最大概率为置信度。概率与置信度可计算，未在这三份NPZ中另存。混淆矩阵行为真类、列为预测类，逐类准确率以真类样本数作分母。

**最终门控预测。** [E44 `predictions.npz`](results/E44_final_model_gating/predictions.npz) 的 `official_labels` 是10,000个真类；`efficientnet_b0_smooth_official_original` 和 `efficientnet_b0_smooth_official_flip` 是两视图的原始logits；`efficientnet_b0_smooth_cal_max_fixed_predicted` 为最终预测，`efficientnet_b0_smooth_cal_max_fixed_mask` 为额外视图布尔掩码。`calibration_indices`、`validation_indices` 对应训练集索引，掩码和预测均可用 `verify_archive.py` 从冻结规则派生。`rank10pct` 只作固定预算探索对照。

### 课程交付

本次作业通过课程群内的坚果云链接提交，截止时间为 **2026 年 12 月 3 日 23:59**。作业说明要求实验报告体现自行划分训练与验证、官方测试准确率、训练损失和准确率曲线、混淆矩阵、每类及总体准确率，以及错分分析。评分说明要求提供 README 运行指引，并在报告中说明模型原理、实验设置、结果和改进思考。

此仓库提供代码、运行说明与可追溯的实验证据。带身份信息的正式报告通过课程渠道提交，完整数据原包按本页说明单独下载。 [公开材料范围](docs/PUBLIC_EXPORT.md)

## 6. 复现与限制

### 核验指标与复现口径

- **先核对数据和权重，再比较模型性能。** 对齐固定划分、模型配置与检查点摘要。
- **区分归档复算与真实前向。** `verify_archive.py` 从已有预测和计时记录复算指标，`reproduce.py` 加载权重执行前向计算。
- **区分训练与评价精度。** 历史训练采用 FP16 AMP，官方测试采用 FP32 张量前向。校准温度在独立校准集拟合，门控规则在选模集冻结。
- **区分预测回放与实际门控。** `--gating` 将全量翻转后按掩码融合，`--selective-gating` 只追加触发样本的翻转视图。延迟与吞吐由 E52 独立计时。
- **比较逐样本预测和总体指标。** 用预测文件、混淆矩阵及逐类精度定位差异。校准另看 NLL、ECE、Brier 与风险–覆盖。
- **区分计算规模与实际耗时。** 参数量是权重规模，MAC 是指定输入上的乘加次数，视图数是实际送入模型的原图和翻转图数量。吞吐与尾延迟还受设备、批量、动态调度和系统负载影响。

### 复现结果的判定标准

| 检查 | 如何判定 |
| --- | --- |
| 归档与功能 | 原包、划分、检查点和归档指纹通过，离线指标复算通过，CPU 测试显示 `Ran 16 tests` 和 `OK` |
| 固定权重与门控 | 先核对官方行号、标签和触发掩码，再比较正确数、视图数和逐样本类别。验收的选择性路径与 E44 掩码一致，索引 2282 和 6419 的类别不同，总正确数相同 |
| 重新训练 | 核对配置、划分、种子、训练曲线和选模规则，分别记录本次验证及官方结果。报告配对区间来自冻结权重的逐图差异 |
| 重新计时 | 核对批量、预热、计时同步范围、三轮重复、各策略实际视图数，再比较吞吐和 P90/P95 |

完整运行环境、实测结果与复现范围见[验收记录](docs/VERIFICATION.md)。历史路径见[迁移说明](docs/MIGRATION.md)。

### 常见情况与处理

| 现象 | 如何核对 |
| --- | --- |
| Python 命令不存在或无法导入依赖 | 使用 `python --version` 和 `python -m pip --version` 确認解释器及安装位置。虚拟环境使用对应的解释器路径执行同样的检查 |
| 提示 `No module named 'src'` 或 `No module named 'experiments'` | 回到仓库根目录，按 README 用 `python -m` 执行模块 |
| CUDA 不可用 | 用 `nvidia-smi` 检查显卡及驱动，通过 `torch.cuda.is_available()` 检查当前 PyTorch。无 NVIDIA GPU 时可做离线核验、CPU 功能测试与固定权重 CPU 推理 |
| CIFAR-10 下载失败或过慢 | 使用[数据说明](data/README.md)中的官方地址或镜像，将 Python 原包保存至 `data/cifar-10-python.tar.gz`，无需解压 |
| 摘要或固定划分校验失败 | 核对原包 MD5、固定划分 JSON 及 Git 换行设置。重新获取正确文件，保留历史摘要 |
| 权重不存在或 SHA-256 不匹配 | 确认已完整获取 `checkpoints/`，按[权重说明](docs/CHECKPOINTS.md)核对大小和摘要。固定权重推理无需 ImageNet 初始化文件 |
| 迁移训练缺少 ImageNet 权重 | 按[权重说明](docs/CHECKPOINTS.md)下载对应文件到 `checkpoints/imagenet/` 并核对摘要 |
| 显存不足或 CUDA out of memory | 关闭其他显存占用程序。固定权重核验可用 `--device cpu`，重新训练可降低 `--batch-size` 并记录配置变化 |
| 输出目录已存在 | 推理与扩展用新的 `--name`，训练使用新的 `--run-dir`。对配置一致的中断训练才用 `--resume` |
| 固定权重准确率与记录不同 | 先核对权重摘要、输入尺寸、归一化、测试顺序和推理精度，再比较逐样本预测与混淆矩阵 |
| 回放与选择性预测有小幅差异 | 核对温度、阈值、触发掩码和实际翻转数。动态子批的浮点差异可能改变接近决策边界的预测 |
| 重训准确率与报告不同 | 检查划分、模型、种子、增强、优化器、轮次和最佳权重选择。不同设备和训练环境可能带来波动 |
| GPU 吞吐或延迟与报告不同 | 对齐视图数、批量、精度、预热和计时边界。报告计时对应指定硬件及配置 |
| 图表未生成或中文字体异常 | 核对绘图解释器、依赖与系统字体，并用 `results/` 下的对应 CSV、JSON 或 NPZ 对照图表数值 |
| 旧实验缺少中间检查点 | 按[实验索引](docs/EXPERIMENTS.md)核对依赖。部分旧队列需要未公开的中间权重、续跑点或阶段文件 |
