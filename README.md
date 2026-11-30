# 实验三 · CIFAR-10 图像分类

本实验比较自建 CNN、从零训练的残差网络和 ImageNet 迁移模型，并通过受控对照分析增强、正则化、注意力、概率校准、区域归因及翻转推理。提交结果来自冻结权重与推理协议。README 的六类信息对应实验一讲评第2页，运行说明沿用实验一、二的快速核验和预期输出写法。

[环境](#1-环境与依赖) · [数据](#2-数据与目录) · [运行顺序](#3-运行顺序) · [实验配置](#4-实验配置) · [结果与提交](#5-结果与提交) · [复现与限制](#6-复现与限制) · [E01–E52](EXPERIMENTS.md)

| 模型 | 官方 Top-1 | 口径 |
| --- | ---: | --- |
| 原三段 CNN | 88.88% | E23，单视图 |
| 自建四段 CNN | 90.32% | E26，单视图 |
| 四段 CNN＋随机擦除 | 90.50% | E29，单视图 |
| 预训练 ResNet-18 | 94.55% | E23，单视图 |
| EfficientNet-B0 CE | 95.52% | E31，单视图 |
| EfficientNet-B0 LS | 95.69% | E42，单视图 |
| EfficientNet-B0 LS＋固定门控 | 95.96% | E44，额外翻转1,054张 |

单视图只预测原图。固定门控对达到不确定度阈值的图像追加一次水平翻转，平均两份校准概率。准确率来自同一官方测试集的分阶段评估。详细证据见[最终结果](FINAL_RESULTS_SUMMARY.csv)与[实验索引](EXPERIMENTS.md)。

### 快速验收

| 路径 | 命令和输入 | 核验范围 |
| --- | --- | --- |
| A. CPU 离线结果核验 | 安装 NumPy 后运行 `python -B verify_archive.py` | 从已有预测、配对数据和计时 CSV 复算指标，无需图像、模型前向或 GPU |
| B. CPU 功能测试 | 安装 CPU 或 CUDA 版 PyTorch 后运行 `python -B -m unittest discover -s tests -v` | 无需下载 CIFAR-10，实测通过 16 项 |
| C. 固定权重真实推理 | 下载 CIFAR-10 后按第 3 节运行 `reproduce.py`，实际门控使用 `--selective-gating` | CPU 可小样本检查，CUDA 可运行官方 10,000 张 |
| D. 完整训练及扩展实验 | 第 3 节给出 E25、E38 训练命令和 E50–E52 独立重跑入口 | 完整训练仅核验参数与输出目录保护，各项实际执行情况见[验收记录](VERIFICATION.md) |

## 1. 环境与依赖

| 用途 | 实际环境 |
| --- | --- |
| 训练、固定权重推理 | Windows 11 x64，Python 3.9.25、PyTorch 2.7.1+cu118、torchvision 0.22.1+cu118、NumPy 2.0.2、Pillow 11.3.0，RTX 4060 Laptop GPU，CUDA wheel 11.8 |
| 离线统计、绘图 | Windows 11，Python 3.13.7、NumPy 2.2.3、Matplotlib 3.10.1、Pillow 11.1.0。本机 Pandas 3.0.3，复现入口使用标准库 `csv` 和 NumPy，无需 Pandas |

建议用两套独立环境对齐历史版本。使用 PowerShell，在已安装对应版本 Python 或 Conda 的 Windows 11 上运行。历史训练和 E52 GPU 计时需要 CUDA。离线核验无需 PyTorch，固定权重入口也可选 CPU，报告正式精度和计时以原 GPU 记录为准。其他平台的完整流程未验收。 [PyTorch 官方历史版本](https://pytorch.org/get-started/previous-versions/)

```powershell
git clone https://github.com/chenyunshu1031/experiment3-cifar10.git
cd experiment3-cifar10
$env:PYTHONUTF8 = '1'
# 确认此终端的 python --version 为 3.13.x，再创建环境
python -m venv .venv-figures
$plot = '.\.venv-figures\Scripts\python.exe'
& $plot -m pip install -r requirements-figures.txt
```

只做 A 时，在独立环境运行 `python -m pip install numpy==2.0.2` 即可。B、C 可使用 CPU 或 CUDA 环境，D 的主线训练需要 CUDA。CPU 和 CUDA wheel 使用两个独立环境。

```powershell
# Windows Python Launcher 已能找到 Python 3.9 时
py -3.9 -m venv .venv-train
$lab = '.\.venv-train\Scripts\python.exe'
# 或从已能运行 conda 的终端执行 conda create -n cifar10 python=3.9.25 pip
# 然后 conda activate cifar10，并设置 $lab = (Get-Command python).Source
& $lab -m pip install --upgrade pip
& $lab -m pip install -r requirements.txt
# CPU 环境执行这一行
& $lab -m pip install torch==2.7.1+cpu torchvision==0.22.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu
# CUDA 环境执行这一行
& $lab -m pip install torch==2.7.1+cu118 torchvision==0.22.1+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
& $lab -c "import sys,torch,torchvision,numpy; print(sys.version,torch.__version__,torchvision.__version__,numpy.__version__); print(torch.version.cuda,torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## 2. 数据与目录

从[CIFAR-10官方页面](https://www.cs.toronto.edu/~kriz/cifar.html)下载 **Python version** 的 `cifar-10-python.tar.gz`，原包放在 `02 环境与数据/data/`。也可用下节 PowerShell 命令下载。代码直接读 `.tar.gz` 内的 `data_batch_1` 到 `data_batch_5` 和 `test_batch`，无需解压。每批 `data` 为 `(10000,3072)` 的 `uint8` RGB 平面数据，`labels` 为0–9整数，`batches.meta` 提供类别顺序。模型输入为 `[N,3,H,W]`，像素变为 `[0,1]` 后按通道归一化，输出为 `[N,10]` logits，Top-1取 `argmax`。

类别0–9依次为 `airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck`。主划分使用 NumPy PCG64 种子 `20261124`，逐类打乱后取4,500/400/100张，集合互斥。`cifar10_split_v1.json` 中 `indices` 使用零基数组下标，对应原训练五批拼接顺序。官方测试的下标独立，从 `test_batch` 第0行起算。E27另外使用划分种子20261125、20261126，各维持同样类别比例，固定训练种子42。训练随机性复验使用42、2026、3407。

| 划分 | 总数 | 每类 | 用途 |
| --- | ---: | ---: | --- |
| `train` | 45,000 | 4,500 | 拟合权重，估计从零训练模型的通道统计量 |
| `val_select` | 4,000 | 400 | 选配置、检查点、门控阈值 |
| `val_cal` | 1,000 | 100 | 冻结模型后按NLL拟合温度 |
| 官方 `test_batch` | 10,000 | 1,000 | 按当阶段冻结规则评估 |

从零训练的32×32模型使用[划分审计文件](02%20环境与数据/data/cifar10_audit_v1.json)的训练子集均值和标准差。96×96迁移模型以双线性插值调整输入网格，使用 ImageNet 均值 `(0.485,0.456,0.406)` 和标准差 `(0.229,0.224,0.225)`。E46随机初始化与预训练四组均使用 ImageNet 统计量，输入尺寸按组取32或96。

```text
README.md、EXPERIMENTS.md、VERIFICATION.md
requirements.txt、requirements-figures.txt
verify_archive.py                  仅凭保存的预测及计时离线复算
reproduce.py                       固定权重或新权重的 FP32 评估及预测导出
02 环境与数据/
  benchmark.py                     自建 CNN、ResNet 入口、预处理
  prepare_data.py                  归档检查、分层索引和通道统计
  data/cifar10_split_v1.json        主划分索引
  data/cifar10_audit_v1.json        归档、划分指纹及类别计数
04 正式实验/
  train.py、transfer_families.py   训练和迁移骨干
  attention_modules.py             注意力结构
  compare_*.py、repeat_*.py        对照实验
  final_evaluation.py、evaluate_selected_cnn.py、test_transfer_loss_candidate.py
                                    历史冻结评估入口
  plot_*.py、review_official_errors.py
                                    图表和错分复核
  results/                         配置、训练曲线、预测、指标和冻结协议
    E50_E52_final_model_followup/   最终解释、校准和计时证据及脚本
report_figures/                     报告所用7张图
```

ImageNet 初始化权重下载后放在 `03 初期对比/weights/`，正式训练入口从相对目录加载。完整数据、课程材料和带身份信息的正式报告由课程渠道提交，仓库范围见[公开材料说明](PUBLIC_EXPORT.md)。

核心实现可以按任务定位。

| 实现 | 入口 |
| --- | --- |
| 自建 CNN 和基础增强 | [benchmark.py](02%20环境与数据/benchmark.py) 的 `cnn`、`batch_images) |
| 训练循环、交叉熵、标签平滑与蒸馏 | [train.py](04%20正式实验/train.py) 的 `train`、`process`、`classification_loss`、`distillation_loss` |
| 混合增强与注意力 | [augmentation_recipes.py](04%20正式实验/augmentation_recipes.py)、[attention_modules.py](04%20正式实验/attention_modules.py) |
| 温度校准、冻结规则与动态子批门控 | [calibration.py](04%20正式实验/calibration.py)、[compare_final_gating.py](04%20正式实验/compare_final_gating.py)、[selective_inference.py](04%20正式实验/selective_inference.py) |
| Grad-CAM 与区域干预 | [explain_selected_models.py](04%20正式实验/explain_selected_models.py)、[run_e50.py](04%20正式实验/results/E50_E52_final_model_followup/run_e50.py) |

## 3. 运行顺序

### A. CPU 离线结果核验

克隆和安装依赖后，直接运行离线核验。它只读公共归档，不要求下载 CIFAR-10，不调用模型和 GPU。

```powershell
python -B verify_archive.py
```

应核对到原三段CNN 8,888/10,000，四段CNN 9,032，擦除版9,050，预训练ResNet-18 9,455，B0 CE 9,552、LS 9,569，固定门控9,596及1,054个额外视图，并复算 E50 配对区间、E51八行概率指标、E52 27行计时汇总。每个单视图模型的逐类准确率和混淆矩阵也随预测检查。结果均为历史产物的复算。

### B. CPU 功能测试

```powershell
& $lab -B -m unittest discover -s tests -v
```

### C. 固定权重真实推理

用官方 URL 下载数据并核对 MD5 `c58f30108f718f92721af3b95e74349a`。官网连接较慢时，可将 URL 换为 `https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz`，本轮实际使用该公开镜像并通过同一摘要核验。现有划分与审计 JSON 须与 `prepare_data.py` 复算逐字节匹配。

```powershell
$data = '02 环境与数据/data'
if (-not (Test-Path "$data/cifar-10-python.tar.gz")) {
    Invoke-WebRequest 'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz' -OutFile "$data/cifar-10-python.tar.gz"
}
& $lab -B '02 环境与数据/prepare_data.py'
& $lab -B reproduce.py --model cnn --device cpu --limit 16 --name smoke_cnn
& $lab -B reproduce.py --model b0-ls --device cpu --limit 16 --name smoke_b0
& $lab -B reproduce.py --model cnn --device cuda --name archived_cnn
& $lab -B reproduce.py --model b0-ls --device cuda --name archived_b0
& $lab -B reproduce.py --model b0-ls --device cuda --selective-gating --name archived_gate
& $lab -B reproduce.py --model b0-ls --device cuda --gating --name archived_replay
```

`reproduce.py` 检查权重 SHA-256，默认覆盖官方 10,000 张。`--limit 16` 用于加载和前向检查。CPU 环境只运行 `--device cpu` 的命令。每次取新的 `--name`，输出到 `reproduction_runs/<name>/`。

- `--selective-gating` 用冻结温度和阈值，按需收集并前向翻转子批。输出的 `predictions.npz` 含 `gate_mask`、`predicted`、触发索引 `flip_indices` 及对应 `flip_logits`。本轮实测 10,000 原图加 1,054 翻转，共 11,054 视图。
- `--gating` 是兼容 E44 的预测回放，前向两份全量视图，再按掩码融合，并复算校准温度与阈值。实际前向 20,000 视图，回放不能用于验证真实推理加速。
- 两个入口的 `summary.json` 均记录实际原图、翻转、总前向数和准确率。归档权重另记录与 E44 的掩码和预测差异数及官方零基行号。详细数值见[验收记录](VERIFICATION.md)，实测吞吐应使用 E52 计时入口。

### D. 完整训练及扩展实验

使用已验证的固定划分、CUDA 环境和相同训练参数。新训练统一写入 `reproduction_runs/`。E25四段 CNN 的历史最佳为第56轮，训练/验证AMP 91.150%，最终测试FP32 90.32%。E38/E42 最终 B0 的历史最佳为第12轮，验证 AMP 96.375%、FP32 96.300%，官方单视图95.69%。新运行使用该次训练的最佳权重，结果可随平台和训练随机性变化。

```powershell
New-Item -ItemType Directory -Force '03 初期对比/weights','reproduction_runs' | Out-Null
$b0 = '03 初期对比/weights/efficientnet_b0_rwightman-7f5810bc.pth'
if (-not (Test-Path $b0)) {
    Invoke-WebRequest 'https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth' -OutFile $b0
}
Get-FileHash -Algorithm SHA256 -LiteralPath $b0
# 期望 7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934
& $lab -B '04 正式实验/train.py' --model cnn32 --cnn-widths 32 64 128 128 --epochs 60 --seed 42 --batch-size 128 --lr 0.05 --scheduler warmup_cosine --weight-decay 0.0005 --augment basic --run-dir reproduction_runs/cnn42
& $lab -B reproduce.py --model cnn --checkpoint cnn42 --name cnn42_test
& $lab -B '04 正式实验/train.py' --model transfer96 --transfer-family efficientnet_b0 --pretrained --transfer-input-size 96 --epochs 12 --freeze-epochs 2 --seed 42 --batch-size 64 --family-optimizer AdamW --lr 0.001 --backbone-lr 0.0003 --transfer-schedule transfer_cosine --weight-decay 0.01 --augment basic --label-smoothing 0.05 --run-dir reproduction_runs/b0ls42
& $lab -B reproduce.py --model b0-ls --checkpoint b0ls42 --name b0ls42_test
& $lab -B reproduce.py --model b0-ls --checkpoint b0ls42 --selective-gating --name b0ls42_gate
```

训练输出 `config.json`、逐轮 `metrics.csv`、`summary.json`、`best.pt`、`last.pt` 和 `val_predictions.npz`。新训练拒绝已有内容的输出目录。仅对本次训练的同一配置与目录使用 `--resume`，由 `last.pt` 恢复，损坏时尝试 `last.previous.pt`。复现新 B0 的门控先最小化 `val_cal` 上的 NLL，再取 `val_select` 上第 400 和 401 大的 `1−max(p)` 分数中点。校准及阈值均不读取官方标签。训练、评估和计时均不要求先运行所有 95 次训练。

E50–E52 复用 CIFAR-10 与冻结归档。每个命令写入指定的新目录，历史输入与输出见[实验索引](EXPERIMENTS.md#e50e52-重跑依赖与产物)。

```powershell
$follow = '04 正式实验/results/E50_E52_final_model_followup'
& $lab -B "$follow/run_e50.py" --name rerun_e50
& $lab -B "$follow/run_e51.py" --name rerun_e51
& $lab -B "$follow/run_e52.py" --name rerun_e52
& $plot -B "$follow/plot_followup.py" --name rerun_followup_figures
```

旧版绘图入口写入固定相对路径，因此放在独立工作树执行。训练曲线使用已存逐轮 CSV。错分图还需要图像原包。以下命令要求 `$plot` 为已配置的绝对解释器路径或可通过当前 PATH 找到的命令。

```powershell
$plot = (Resolve-Path $plot).Path
git worktree add --detach reproduction_runs/legacy_plots HEAD
Copy-Item -LiteralPath '02 环境与数据/data/cifar-10-python.tar.gz' -Destination 'reproduction_runs/legacy_plots/02 环境与数据/data/'
Push-Location reproduction_runs/legacy_plots
try {
    & $plot -B '04 正式实验/compare_training_curves.py'
    & $plot -B '04 正式实验/review_official_errors.py'
    & $plot -B '04 正式实验/plot_validation_studies.py' E20
} finally {
    Pop-Location
}
```

输出为 `results/cnn_learning_curves/` 的四张曲线、`results/E32_official_error_review/` 的混淆矩阵和错图、E20的 `robustness_curves.png`。仓库中 `report_figures/` 保存报告里实际嵌入的版式。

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

SGD动量0.9。32×32主线前5轮从0.01预热到0.05，再余弦降至0.005。迁移组冻结骨干和BN等统计量，解冻后按各组初始学习率余弦降至十分之一。按验证准确率最高、交叉熵最低、轮次最早保存 `best.pt`。最终 E44 采用 E42 权重，`cal_max` 的温度 `0.7930370173007353`、阈值 `0.05285263064314588`，满足大于等于阈值时触发。E51分别拟合CE/LS温度，E52保持E44规则。参见[真实训练配置](CORE_EXPERIMENT_CONFIGS.csv)与[权重指纹](CHECKPOINTS.md)。

## 5. 结果与提交

| 报告图 | 对应记录 | 报告表 | 对应记录 |
| --- | --- | --- | --- |
| [图1](report_figures/figure1.png) 四段结构 | E25实际通道与[模型定义](02%20环境与数据/benchmark.py) | 表1 深宽对照 | [E25](04%20正式实验/results/E25_cnn_design/evidence.json) |
| [图2](report_figures/figure2.png) Loss/Accuracy | [四段逐轮日志](04%20正式实验/results/E25_four_stages_seed42/metrics.csv) | 表2 五骨干 | [E47记录](04%20正式实验/results/E46_E49_followup_training/E47) |
| [图3](report_figures/figure3.png) 混淆矩阵 | [E26](04%20正式实验/results/E26_selected_cnn_test/evidence.json)、[E42](04%20正式实验/results/E42_transfer_loss_official_test/official_confusion.csv) | 表3 注意力 | [E43](04%20正式实验/results/E43_attention_repeats) |
| [图4](report_figures/figure4.png) 错图 | [E42 `cases`](04%20正式实验/results/E42_transfer_loss_official_test/official_test.json) | 表4 主要模型 | [最终汇总](FINAL_RESULTS_SUMMARY.csv) |
| [图5](report_figures/figure5.png) 校准 | [E51分箱](04%20正式实验/results/E50_E52_final_model_followup/E51/RELIABILITY.csv) | 表5 逐类 | [E26](04%20正式实验/results/E26_selected_cnn_test/evidence.json)、[E42逐类](04%20正式实验/results/E42_transfer_loss_official_test/official_class_accuracy.csv) |
| [图6](report_figures/figure6.png) 扰动 | [E20](04%20正式实验/results/E20_robustness/evidence.json) | 表6 概率质量 | [E51](04%20正式实验/results/E50_E52_final_model_followup/E51/PROBABILITY_COMPARISON.csv) |
| [图7](report_figures/figure7.png) 归因 | [E50案例](04%20正式实验/results/E50_E52_final_model_followup/E50/CASES.csv) | 表7 门控与吞吐 | [E44](04%20正式实验/results/E44_final_model_gating/official_summary.csv)、[E52](04%20正式实验/results/E50_E52_final_model_followup/E52/STRATEGY_LATENCY.csv) |

**归档预测。** [E26](04%20正式实验/results/E26_selected_cnn_test/predictions.npz)、[E31](04%20正式实验/results/E31_transfer_families/official_predictions.npz)和[E42最终单视图](04%20正式实验/results/E42_transfer_loss_official_test/official_predictions.npz)为压缩NPZ，`labels` 为 `(10000,)`，`logits` 为 `(10000,10)`。索引为隐含的官方行号。`logits.argmax(1)` 得预测类，`softmax(logits)` 得概率，逐行最大概率为置信度。概率与置信度可计算，未在这三份NPZ中另存。混淆矩阵行为真类、列为预测类，逐类准确率以真类样本数作分母。

**最终门控预测。** [E44 `predictions.npz`](04%20正式实验/results/E44_final_model_gating/predictions.npz) 的 `official_labels` 是10,000个真类；`efficientnet_b0_smooth_official_original` 和 `efficientnet_b0_smooth_official_flip` 是两视图的原始logits；`efficientnet_b0_smooth_cal_max_fixed_predicted` 为最终预测，`efficientnet_b0_smooth_cal_max_fixed_mask` 为额外视图布尔掩码。`calibration_indices`、`validation_indices` 对应训练集索引，掩码和预测均可用 `verify_archive.py` 从冻结规则派生。`rank10pct` 只作固定预算探索对照。

## 6. 复现与限制

- 归档指标的复算、固定权重推理和重新训练属于三种不同检查。通过项目验收的命令及实测结果见[验收记录](VERIFICATION.md)。固定权重的逐图Bootstrap区间描述图像抽样波动，重新训练波动以多种子结果为准。
- 主验证集用于多次选型，官方测试集按阶段评估。冻结文件说明当次权重、精度及规则。E44的官方准确率与E52的验证计时分别记录，其他GPU的吞吐和尾延迟需重新测量。
- `torch.cuda.is_available()` 为 `False` 时，核对 `nvidia-smi`、解释器及 cu118 wheel。CPU 离线验证独立可运行。显存不足可选 `--device cpu` 复核已有权重，或用独立目录降低训练批量。后者改变实验协议，结果另记。
- 数据包或预训练下载失败时，先核对文件大小和摘要，再从官方源或已列镜像重新下载。`prepare_data.py` 会拒绝摘要错误的归档。历史记录中曾由镜像取得同MD5的CIFAR包，VGG与DeiT曾以分段下载补齐后按哈希校验。
- PowerShell路径包含中文和空格时应加引号。`$env:PYTHONUTF8='1'` 对齐UTF-8日志；绘图可安装系统中文字体，现归档绘图脚本会尝试Windows的SimHei。依赖冲突时优先新建环境，按用途安装对应的依赖文件。
- [公开材料说明](PUBLIC_EXPORT.md)列出脱敏范围。部分历史队列需要完整对照组及续跑权重。快速路径只依赖公开的代表权重和归档。公开脱敏JSON保留数值与冻结逻辑，路径字段的调整会改变其文件哈希。
