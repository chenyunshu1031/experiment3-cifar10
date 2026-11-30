# 选择性翻转与实际吞吐

## 研究问题与方法

E21/E22 在残差网络上探索预算选择，E44 在冻结的最终 B0 上固定校准温度和阈值，E52 分别以批量 1、16、64 各做三轮交错计时。门控量 $u=1-\max_k p_k(T)$。满足 $u\ge\tau$ 才追加翻转，再用 $(p_{\mathrm{orig}}+p_{\mathrm{flip}})/2$ 融合概率。阈值取选模集第 400 和第 401 大的不确定度的中点。

## 实验设置与主要结果

E44 固定策略官测 95.96%，单视图 95.69%，触发 1,054 张。归档回放计算 20,000 个官方视图。动态子批实际 11,054 个视图。掩码与 E44 一致，两个接近决策边界的类别交换见验收记录。E52 历史批量 1 的门控吞吐比全翻转高 81.46%–89.62%，批量 16 高 2.57%–6.68%，批量 64 为 −6.43% 至 +1.77%。

实际速度由模型执行、筛选、收集与动态子批成本决定。大批量可进一步尝试跨批集中调度，仍需实测延迟。对应报告 §5.2、表7。[E44](../../results/E44_final_model_gating/official_summary.csv) · [E52](../../results/E50_E52_final_model_followup/E52/STRATEGY_LATENCY.csv) · [验收差异](../../docs/VERIFICATION.md)

| 已验收官方测试 | 正确数 | 实际原图 | 实际翻转 | 总视图 |
| --- | ---: | ---: | ---: | ---: |
| 单视图 | 9,569 | 10,000 | 0 | 10,000 |
| 预测回放 | 9,596 | 10,000 | 10,000 | 20,000 |
| 选择性门控 | 9,596 | 10,000 | 1,054 | 11,054 |

![E52 三种批量下的吞吐、中位延迟与 P90](../../results/E50_E52_final_model_followup/E52/THROUGHPUT_AND_LATENCY.png)

## 核心代码

[selective_inference.py](../../src/inference/selective_inference.py) 的 `infer_batch()` 只为触发样本构造翻转子批。[run_e52.py](run_e52.py) 用同一实现分别记录墙钟和 CUDA 打点时间。

## 复现命令与预期输出

从仓库根目录运行，使用已安装对应依赖的解释器。 [环境与依赖](../../README.md#1-环境与依赖)

```powershell
python -B reproduce.py --model b0-ls --device cuda --selective-gating --name gated
python -B -m experiments.efficient_inference.run_e52 --name e52_timing
```

需 CUDA、CIFAR-10、LS B0 权重和 E44 冻结协议。第一个目录写预测、掩码、视图数及准确率。第二个写逐批 wall/trace、吞吐和尾延迟，预期每类计时各 2,376 条。

预测回放的视图数只统计官方测试，另有校准与选模前向。E21–E22 的旧全组计时需要其他未公开历史权重，E52 是当前可重跑的计时入口。
