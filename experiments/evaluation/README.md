# 冻结官方评价与错分复核

## 研究问题与方法

总体准确率回答判对了多少张。逐类准确率和混淆矩阵用来回答哪些类仍常被混淆，逐样本概率用于区分接近决策边界的错分与高置信度错分。Top-1 是判对数除以样本数。混淆矩阵的行表示真实类，列表示预测类，逐类准确率以该真实类的样本数为分母。

## 实验设置与主要结果

E23、E26、E29、E31 与 E42 分别按各自协议冻结权重，然后对同一官方测试集的 10,000 张图以 FP32 张量执行单视图前向。各模型比较保持图像顺序和真实标签一致，使用各自冻结的输入尺寸和归一化。比较四段 CNN 与最终 B0 时，多项设置同时变化。分析标签平滑时，对照同为 EfficientNet-B0 的 CE 版。 [E26 冻结协议](../../results/E26_selected_cnn_test/frozen_protocol.json) · [E42 冻结协议](../../results/E42_transfer_loss_official_test/frozen_protocol.json)

| 真实类别 | E26 四段 CNN | E42 B0 LS |
| --- | ---: | ---: |
| 飞机 | 92.70% | 96.90% |
| 汽车 | 95.10% | 97.20% |
| 鸟 | 88.60% | 95.80% |
| 猫 | 73.60% | 89.60% |
| 鹿 | 91.80% | 96.00% |
| 狗 | 86.70% | 91.80% |
| 蛙 | 93.60% | 97.50% |
| 马 | 93.00% | 97.60% |
| 船 | 94.80% | 98.30% |
| 卡车 | 93.30% | 96.20% |
| 总体 | 90.32% | 95.69% |

每类有 1,000 张。猫、鸟分别提高 16.0 和 7.2 pp。猫被判成狗由 107 张降至 56 张，狗被判成猫由 53 张增至 54 张，猫狗双向混淆仍占最终 B0 的 431 张错误中的 110 张。相似轮廓、姿态与背景在小图上可能干扰分类。 [E26 逐类与混淆](../../results/E26_selected_cnn_test/evidence.json) · [E42 逐类准确率](../../results/E42_transfer_loss_official_test/official_class_accuracy.csv) · [E42 混淆矩阵](../../results/E42_transfer_loss_official_test/official_confusion.csv)

![四段 CNN 和最终 B0 的官方混淆矩阵](../../report_figures/figure3.png)

同骨干的 CE 版有 193 个置信度 ≥0.90 的错分，LS 版有 76 个。达到该阈值的预测覆盖率也从 93.55% 降至 86.76%。比较固定覆盖率风险或概率校准时，应直接读取对应指标。 [E42 错分汇总](../../results/E42_transfer_loss_official_test/official_test.json) · [概率校准](../calibration/README.md)

| 官方零基行号 | 真实类 | B0 LS 预测 | 可观察现象 |
| --- | --- | --- | --- |
| 910 | 狗 | 猫，41.1% | 狗的概率为 33.9%，两类接近。低置信度样本可尝试追加视图复核 |
| 3202 | 狗 | 猫，97.7% | 两份 B0 均错。仅筛低置信度容易漏过，可进一步改善小主体和相似类别的判别特征 |

![CIFAR-10 官方测试集第 910 和 3202 行的错分样本](../../report_figures/figure4.png)

## 核心代码

[official.py](../../src/data/official.py) 的 `official_data()` 校验原包并按官方顺序取图。[metrics.py](../../src/evaluation/metrics.py) 的 `classification_metrics()` 统计混淆、正确数和准确率。[reproduce.py](../../reproduce.py) 加载冻结权重并导出预测。[review_official_errors.py](../../visualization/review_official_errors.py) 从已有预测定位错分和绘图。

## 复现命令与预期输出

从仓库根目录使用已安装对应依赖的解释器。离线命令只需 NumPy 和公开归档，核对六组单视图正确数。后两条使用 CUDA、已校验的 CIFAR-10 原包、E25 与最终 B0 LS 公开权重。 [环境与依赖](../../README.md#1-环境与依赖)

```powershell
python -B verify_archive.py
python -B reproduce.py --model cnn --device cuda --name eval_cnn
python -B reproduce.py --model b0-ls --device cuda --name eval_b0
```

四段 CNN 与 B0 LS 分别应判对 9,032 和 9,569 张。两个独立的 `reproduction_runs/` 子目录写出预测、混淆、逐类指标和汇总。错分图可在独立工作树执行 `python -B -m visualization.review_official_errors`，输入是官方原图和归档预测，图写入该工作树的 `results/E32_official_error_review/`。历史完整冻结队列还依赖其他模型权重及阶段记录。 [绘图步骤](../../README.md#d-完整训练扩展及绘图) · [实验索引](../../docs/EXPERIMENTS.md)
