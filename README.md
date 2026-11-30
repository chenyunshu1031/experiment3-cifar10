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

### 快速验收

| 路径 | 命令与输入 | 能核验的内容 |
| --- | --- | --- |
| A. CPU 离线结果 | `python -B verify_archive.py --check-artifacts`，仅需 NumPy | 归档指标与文件指纹 |
| B. CPU 功能 | `python -B -m unittest discover -s tests -v`，需 PyTorch | 16 项功能测试，无需 CIFAR-10 原包 |
| C. 固定权重真实推理 | 下载 CIFAR-10，按第 3 节运行 `reproduce.py` | 两个主模型的加载、前向和 E44 门控差异 |
| D. 完整训练及扩展 | 第 3 节训练命令与 E50–E52 | 复用公开权重实跑扩展，完整训练入口仅验参数及输出保护 |

### 主题实验

| 主题 | 主题 | 主题 |
| --- | --- | --- |
| [CNN 架构](experiments/cnn_design/README.md) | [迁移学习](experiments/transfer_learning/README.md) | [训练优化](experiments/training_optimization/README.md) |
| [数据增强](experiments/data_augmentation/README.md) | [损失与蒸馏](experiments/loss_functions/README.md) | [注意力](experiments/attention/README.md) |
| [扰动鲁棒性](experiments/robustness/README.md) | [概率校准](experiments/calibration/README.md) | [选择性推理](experiments/efficient_inference/README.md) |
| [区域归因](experiments/explainability/README.md) | [实验索引 E01–E52](docs/EXPERIMENTS.md) | [完整目录树](docs/REPOSITORY_TREE.md) |

## 1. 环境与依赖

从仓库根目录执行下列命令。固定权重使用 Python 3.9.25、PyTorch 2.7.1、torchvision 0.22.1，CUDA 运行使用 cu118。离线核验环境只需 `python -m pip install numpy==2.0.2`。绘图库使用 Python 3.13，运行 `python -m pip install -r requirements-figures.txt`。安装和实测版本见[验收记录](docs/VERIFICATION.md)。

CPU 环境。

```powershell
py -3.9 -m venv .venv-cpu
$cpu = '.\.venv-cpu\Scripts\python.exe'
& $cpu -m pip install --upgrade pip
& $cpu -m pip install -r requirements.txt
& $cpu -m pip install torch==2.7.1+cpu torchvision==0.22.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu
```

CUDA 环境。

```powershell
py -3.9 -m venv .venv-cuda
$cuda = '.\.venv-cuda\Scripts\python.exe'
& $cuda -m pip install --upgrade pip
& $cuda -m pip install -r requirements.txt
& $cuda -m pip install torch==2.7.1+cu118 torchvision==0.22.1+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
& $cuda -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 2. 数据与目录

CIFAR-10 原包放在 `data/cifar-10-python.tar.gz`，直接读取归档。主划分按种子 20261124 分层，训练、选模、校准和官方测试依次为 45,000、4,000、1,000、10,000 张。完整数据集由助教独立下载。 [下载和摘要](data/README.md)

| 目录 | 内容 |
| --- | --- |
| [src](src) | [模型](src/models)、[数据](src/data)、[训练](src/training)、[评价](src/evaluation)、[推理](src/inference)、[归因](src/explainability) |
| [experiments](experiments) | 按研究问题组织的独立入口 |
| [data](data) · [checkpoints](checkpoints) · [results](results) | 固定划分与审计、公开权重、E 系列历史证据 |
| [visualization](visualization) · [report_figures](report_figures) | 绘图入口和七张正式报告原图 |
| [tests](tests) · [docs](docs) · [docs/audit](docs/audit) | CPU 功能测试、技术文档、审查材料 |

## 3. 运行顺序

### A. CPU 离线结果

```powershell
python -B verify_archive.py --check-artifacts
```

复算归档的单视图分类指标、E44 的 9,596/10,000 及 1,054 次触发，并核验 E50 配对、E51 八行指标和 E52 计时汇总。该命令读取已有预测，不执行模型前向。

### B. CPU 功能测试

```powershell
& $cpu -B -m unittest discover -s tests -v
```

### C. 固定权重真实推理

```powershell
$env:PYTHONUTF8 = '1'
Invoke-WebRequest 'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz' -OutFile 'data/cifar-10-python.tar.gz'
& $cpu -B -m src.data.prepare_data
& $cpu -B reproduce.py --model cnn --device cpu --limit 16 --name smoke_cnn
& $cpu -B reproduce.py --model b0-ls --device cpu --limit 16 --name smoke_b0
& $cuda -B reproduce.py --model cnn --device cuda --name archived_cnn
& $cuda -B reproduce.py --model b0-ls --device cuda --name archived_b0
& $cuda -B reproduce.py --model b0-ls --device cuda --selective-gating --name archived_gate
& $cuda -B reproduce.py --model b0-ls --device cuda --gating --name archived_replay
```

镜像与校验方法见[数据说明](data/README.md)。每次取新的 `--name`，输出写入 `reproduction_runs/<name>/`。选择性门控只对触发图翻转，实测 11,054 个官方视图。预测回放对原图和翻转图均执行全量前向，实测 20,000 个官方视图，不能用于验证真实加速。两条路径都记录原图、翻转、总视图数，以及与 E44 的掩码及预测差异。 [门控说明](experiments/efficient_inference/README.md)

### D. 完整训练、扩展及绘图

新训练用全新的输出目录。中断时可对由该命令创建的同一目录加 `--resume`。E25 自建 CNN 使用随机初始化。E38 最终 B0 先将官方 ImageNet 初始化文件下载至 `checkpoints/imagenet/` 并核对摘要。 [权重下载与摘要](docs/CHECKPOINTS.md)

```powershell
& $cuda -B -m src.training.train --model cnn32 --cnn-widths 32 64 128 128 --epochs 60 --seed 42 --batch-size 128 --lr 0.05 --scheduler warmup_cosine --weight-decay 0.0005 --augment basic --run-dir reproduction_runs/cnn42
& $cuda -B reproduce.py --model cnn --checkpoint cnn42 --name cnn42_test
& $cuda -B -m src.training.train --model transfer96 --transfer-family efficientnet_b0 --pretrained --transfer-input-size 96 --epochs 12 --freeze-epochs 2 --seed 42 --batch-size 64 --family-optimizer AdamW --lr 0.001 --backbone-lr 0.0003 --transfer-schedule transfer_cosine --weight-decay 0.01 --augment basic --label-smoothing 0.05 --run-dir reproduction_runs/b0ls42
& $cuda -B reproduce.py --model b0-ls --checkpoint b0ls42 --selective-gating --name b0ls42_gate
& $cpu -B -m experiments.explainability.run_e50 --name rerun_e50
& $cuda -B -m experiments.calibration.run_e51 --name rerun_e51
& $cuda -B -m experiments.efficient_inference.run_e52 --name rerun_e52
python -B -m visualization.plot_followup --name followup_figures
```

E50–E52 的输入、设备、输出随主题文档和实验索引说明。旧入口含固定写入路径时，用 `git worktree add --detach reproduction_runs/legacy_plots HEAD` 创建独立工作树，从其中的根目录运行下列命令。错分图需要先把已校验的原包复制到该工作树的 `data/`。绘图使用上节配置的绘图解释器。

```powershell
python -B -m visualization.compare_training_curves
python -B -m visualization.review_official_errors
python -B -m visualization.plot_validation_studies E20
```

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

| 报告图 | 对应记录 | 报告表 | 对应记录 |
| --- | --- | --- | --- |
| [图1](report_figures/figure1.png) 四段结构 | E25实际通道与[模型定义](src/models/architectures.py) | 表1 深宽对照 | [E25](results/E25_cnn_design/evidence.json) |
| [图2](report_figures/figure2.png) Loss/Accuracy | [四段逐轮日志](results/E25_four_stages_seed42/metrics.csv) | 表2 五骨干 | [E47记录](results/E46_E49_followup_training/E47) |
| [图3](report_figures/figure3.png) 混淆矩阵 | [E26](results/E26_selected_cnn_test/evidence.json)、[E42](results/E42_transfer_loss_official_test/official_confusion.csv) | 表3 注意力 | [E43](results/E43_attention_repeats) |
| [图4](report_figures/figure4.png) 错图 | [E42 `cases`](results/E42_transfer_loss_official_test/official_test.json) | 表4 主要模型 | [最终汇总](docs/audit/FINAL_RESULTS_SUMMARY.csv) |
| [图5](report_figures/figure5.png) 校准 | [E51分箱](results/E50_E52_final_model_followup/E51/RELIABILITY.csv) | 表5 逐类 | [E26](results/E26_selected_cnn_test/evidence.json)、[E42逐类](results/E42_transfer_loss_official_test/official_class_accuracy.csv) |
| [图6](report_figures/figure6.png) 扰动 | [E20](results/E20_robustness/evidence.json) | 表6 概率质量 | [E51](results/E50_E52_final_model_followup/E51/PROBABILITY_COMPARISON.csv) |
| [图7](report_figures/figure7.png) 归因 | [E50案例](results/E50_E52_final_model_followup/E50/CASES.csv) | 表7 门控与吞吐 | [E44](results/E44_final_model_gating/official_summary.csv)、[E52](results/E50_E52_final_model_followup/E52/STRATEGY_LATENCY.csv) |

**归档预测。** [E26](results/E26_selected_cnn_test/predictions.npz)、[E31](results/E31_transfer_families/official_predictions.npz)和[E42最终单视图](results/E42_transfer_loss_official_test/official_predictions.npz)为压缩NPZ，`labels` 为 `(10000,)`，`logits` 为 `(10000,10)`。索引为隐含的官方行号。`logits.argmax(1)` 得预测类，`softmax(logits)` 得概率，逐行最大概率为置信度。概率与置信度可计算，未在这三份NPZ中另存。混淆矩阵行为真类、列为预测类，逐类准确率以真类样本数作分母。

**最终门控预测。** [E44 `predictions.npz`](results/E44_final_model_gating/predictions.npz) 的 `official_labels` 是10,000个真类；`efficientnet_b0_smooth_official_original` 和 `efficientnet_b0_smooth_official_flip` 是两视图的原始logits；`efficientnet_b0_smooth_cal_max_fixed_predicted` 为最终预测，`efficientnet_b0_smooth_cal_max_fixed_mask` 为额外视图布尔掩码。`calibration_indices`、`validation_indices` 对应训练集索引，掩码和预测均可用 `verify_archive.py` 从冻结规则派生。`rank10pct` 只作固定预算探索对照。

## 6. 复现与限制

- 归档复算、固定权重前向、全量训练和 GPU 计时是四种不同检查。复现运行的 SHA、实际结果及未执行范围见[验收记录](docs/VERIFICATION.md)。
- 校准温度在独立校准集拟合，门控规则在选模集冻结。官方测试集在各阶段复用，报告中的配对区间来自固定权重的逐样本差异。
- 七张报告图及历史实验文件保留原字节。旧冻结路径通过代码映射读取，迁移记录说明哪些历史比对需要回到基线提交。 [迁移说明](docs/MIGRATION.md) · [公开范围](docs/PUBLIC_EXPORT.md)
- 旧训练队列仍依赖未公开的续跑检查点、权重和历史运行状态。主线与本轮完成验收的入口见[实验索引](docs/EXPERIMENTS.md)。
