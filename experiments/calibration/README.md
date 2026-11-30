# 温度校准与选择性风险

## 问题和方法

E19 探索温度拟合，E51 固定 CE 与 LS 两份 B0，在同一 1,000 张独立校准图最小化真实类 NLL。温度缩放为 $p(T)=mathrm{softmax}(z/T)$ 且 $T>0$，逐图类别顺序保留。固定分箱 $mathrm{ECE}=sum_b n_b/N|mathrm{acc}_b-mathrm{conf}_b|$，Brier 用每图概率与独热目标之差的平方和取平均。

## 对照与结果

E51 的 CE 温度 1.7864、LS 0.7930。CE ECE 从 2.405% 降至 0.628%，LS 从 3.535% 降至 1.129%。图5中 CE 高置信分箱总体偏过置信，LS 的整体平均置信偏低。校准后 CE NLL 0.14008，LS 0.14867。90% 覆盖下 LS 错率 1.133%，CE 1.400%，但 AURC CE 0.004455、LS 0.007467。

部署比较需要指定覆盖率与错误成本，并将概率质量、准确率和拒识分别核验。对应报告 §5.1、表6。[图5](../../report_figures/figure5.png) · [E51 分箱](../../results/E50_E52_final_model_followup/E51/RELIABILITY.csv) · [E51 四组](../../results/E50_E52_final_model_followup/E51/PROBABILITY_COMPARISON.csv)

## 实现与复现

[核心 calibration.py](../../src/evaluation/calibration.py) 的 `fit_temperature()` 在固定范围内搜索，`scores()` 统计 NLL、ECE、Brier。[run_e51.py](run_e51.py) 补跑 CE 校准 logits，复用 E44、E38、E31/E42 预测。

```powershell
python -B -m experiments.calibration.run_e51 --name e51_calibration
```

使用 CUDA、已校验 CIFAR-10 及两份公开 B0 权重。向 `reproduction_runs/e51_calibration/` 写校准协议、NPZ 和概率、分箱、风险、配对 CSV。预期两份温度对齐归档，验证与官方共八行概率结果。
