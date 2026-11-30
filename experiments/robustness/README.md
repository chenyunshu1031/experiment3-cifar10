# 噪声、模糊、遮挡与频带

## 研究问题与方法

E20 在同一验证图上对比高斯噪声、高斯模糊及局部遮挡，共十个条件。随机场和遮挡中心在各组共享。E45 在等 RMS 扰动下比较高低频、缩放及各类响应。精度变化以 $100(A_{pert}-A_{clean})$ pp 表示。

## 实验设置与主要结果

图6的 R00/R01/R10/R11 对应基线、擦除、SE16、合用，固定 CIFAR ResNet-18。12×12 遮挡时仅加擦除把准确率从 77.70% 提到 89.20%，但最强噪声和模糊下分别下降 2.25 和 4.20 pp。E30 四段三种子遮挡平均增 9.725 pp，干净官方仅 +0.073 pp。E45 强模糊时擦除组猫 −41.25 pp、狗 +2.25 pp。

擦除仍给模型留下清晰区域，噪声或模糊则改变整图特征。改进时应针对预期扰动单独测量并分析各类代价。对应报告 §5.1。[图6](../../report_figures/figure6.png) · [E20](../../results/E20_robustness/evidence.json) · [E45](../../results/E45_frequency_robustness)

| E20 条件 | 仅加随机擦除后，相对基线的变化 |
| --- | ---: |
| 12×12 遮挡 | 77.70% → 89.20% |
| 最强噪声 | −2.25 pp |
| 最强模糊 | −4.20 pp |

![E20 的噪声、模糊和遮挡曲线](../../report_figures/figure6.png)

## 核心代码

[inference_studies.py](inference_studies.py) 的 `transform()` 构造共用扰动，[compare_frequency_robustness.py](compare_frequency_robustness.py) 负责 E45。模型前向见[共享推理](../../src/inference/prediction.py)。

## 复现命令与预期输出

从仓库根目录运行，使用已安装对应依赖的解释器。 [环境与依赖](../../README.md#1-环境与依赖)

```powershell
python -B -m visualization.plot_validation_studies E20
```

在独立工作树使用绘图环境。读取 E20 的归档指标，绘制三种扰动曲线。实际逐条件前向需对应四份历史权重，完整四组未随仓库发布。

旧绘图入口使用固定结果目录。可从根目录 README 创建独立工作树后执行命令，图写入该工作树的 E20 结果目录。
