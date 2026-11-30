# 温度校准与选择性风险

## 研究问题与方法

E19 探索温度拟合，E51 固定 CE 与 LS 两份 B0，在同一 1,000 张独立校准图最小化真实类 NLL。温度缩放为 $p(T)=\operatorname{softmax}(z/T)$，其中 $T>0$，逐图类别排序保持。固定分箱的校准误差为 $\mathrm{ECE}=\sum_b \frac{n_b}{N}\lvert\operatorname{acc}_b-\operatorname{conf}_b\rvert$。Brier 对每图的预测概率与独热目标计算平方差之和，再取平均。

## 实验设置与主要结果

E51 的 CE 温度 1.7864、LS 0.7930。CE ECE 从 2.405% 降至 0.628%，LS 从 3.535% 降至 1.129%。图5中 CE 高置信分箱总体偏过置信，LS 的整体平均置信偏低。校准后 CE NLL 0.14008，LS 0.14867。90% 覆盖下 LS 错率 1.133%，CE 1.400%，但 AURC CE 0.004455、LS 0.007467。

部署比较需要指定覆盖率与错误成本，并将概率质量、准确率和拒识分别核验。对应报告 §5.1、表6。[图5](../../report_figures/figure5.png) · [E51 分箱](../../results/E50_E52_final_model_followup/E51/RELIABILITY.csv) · [E51 四组](../../results/E50_E52_final_model_followup/E51/PROBABILITY_COMPARISON.csv)

| E51 官方复用 | 温度 | ECE | NLL | Brier |
| --- | ---: | ---: | ---: | ---: |
| CE 原始 | 1.0000 | 2.405% | 0.17429 | 0.07241 |
| CE 校准 | 1.7864 | 0.628% | 0.14008 | 0.06888 |
| LS 原始 | 1.0000 | 3.535% | 0.16866 | 0.06609 |
| LS 校准 | 0.7930 | 1.129% | 0.14867 | 0.06602 |

![独立校准前后各分箱的准确率和置信度](../../report_figures/figure5.png)

## 核心代码

[核心 calibration.py](../../src/evaluation/calibration.py) 的 `fit_temperature()` 在固定范围内搜索，`scores()` 统计 NLL、ECE、Brier。[run_e51.py](run_e51.py) 补跑 CE 校准 logits，复用 E44、E38、E31/E42 预测。

## 复现命令与预期输出

从仓库根目录运行，使用已安装对应依赖的解释器。 [环境与依赖](../../README.md#1-环境与依赖)

```powershell
python -B -m experiments.calibration.run_e51 --name e51_calibration
```

使用 CUDA、已校验 CIFAR-10 及两份公开 B0 权重。向 `reproduction_runs/e51_calibration/` 写校准协议、NPZ 和概率、分箱、风险、配对 CSV。预期两份温度对齐归档，验证与官方共八行概率结果。

E19 的旧四组入口含其他历史候选权重。公开的 E51 入口只需指定的两份 B0 权重及归档预测。
