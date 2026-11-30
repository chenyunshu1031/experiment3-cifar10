# 选择性翻转与实际吞吐

## 问题和方法

E21/E22 在残差网络上探索预算选择，E44 在冻结的最终 B0 上固定校准温度及阈值，E52 按批量 1、16、64 分三轮交错计时。门控量 $u=1-max_k p_k(T)$。满足 $uge	au$ 时追加翻转，用 $(p_{orig}+p_{flip})/2$ 融合概率。阈值取选模集第 400 与 401 大不确定度的中点。

## 对照与结果

E44 固定策略官测 95.96%，单视图 95.69%，触发 1,054 张。归档回放计算 20,000 个官方视图。动态子批实际 11,054 个视图。掩码与 E44 一致，两个接近决策边界的类别交换见验收记录。E52 历史批量 1 的门控吞吐比全翻转高 81.46%–89.62%，批量 16 高 2.57%–6.68%，批量 64 为 −6.43% 至 +1.77%。

实际速度由模型执行、筛选、收集与动态子批成本决定。大批量可进一步尝试跨批集中调度，仍需实测延迟。对应报告 §5.2、表7。[E44](../../results/E44_final_model_gating/official_summary.csv) · [E52](../../results/E50_E52_final_model_followup/E52/STRATEGY_LATENCY.csv) · [验收差异](../../docs/VERIFICATION.md)

## 实现与复现

[selective_inference.py](../../src/inference/selective_inference.py) 的 `infer_batch()` 只为触发样本构造翻转子批。[run_e52.py](run_e52.py) 用同一实现分别记录墙钟和 CUDA 打点时间。

```powershell
python -B reproduce.py --model b0-ls --device cuda --selective-gating --name gated
python -B -m experiments.efficient_inference.run_e52 --name e52_timing
```

需 CUDA、CIFAR-10、LS B0 权重和 E44 冻结协议。第一个目录写预测、掩码、视图数及准确率。第二个写逐批 wall/trace、吞吐和尾延迟，预期每类计时各 2,376 条。
