# 正则化、调度与优化器

## 问题和方法

初期筛选看 BN、Dropout、权重衰减和学习率。E05 控制预热并比较余弦退火与固定学习率。退火阶段将学习率写为 $eta_{min}+(eta_{max}-eta_{min})(1+cos(pi t/T))/2$。E06 用同一历史轨迹回放耐心值。E36 比较 EMA、学习率调度和已筛学习率的 AdamW/SGD。EMA 给旧权重 $	heta$ 与当前权重做指数加权平均。

## 对照与结果

E03 中 BN 将从零训练首轮验证从 17.225% 提至 57.450%。前 20 轮内 Dropout 0.2/0.4 未超过无 Dropout 的 83.100%。E05 的 60 轮余弦和固定学习率分别得 94.65%/89.50%。E06 耐心值 5 在第 17 轮停止，8/15/25 都保留第 57 轮。比较同一条逐轮曲线时应让学习率降下去后再判断停滞。

E36 的 EMA 把相邻轮次波动从 0.628 降至 0.442 pp，最好为 96.00%，普通组 96.05%。最终短程优化器比较的 12 轮最佳为 AdamW 95.675%、SGD 94.250%。这些结果对应各自入围配方，后续可对齐更多学习率和训练预算。对应报告 §3.2。[训练队列记录](../../results/training_queue_status.json) · [E36](../../results/E36_transfer_optimization) · [图2](../../report_figures/figure2.png)

## 实现与复现

[train.py](../../src/training/train.py) 的 `epoch_lr()`、`set_transfer_schedule()`、`process()` 分别管理调度、冻结及逐批更新。[run_training.py](run_training.py) 的 `replay_early_stop()` 读取已有日志。

```powershell
python -B -m src.training.train --help
python -B -m visualization.compare_training_curves
```

第一条只检查 CLI。第二条在独立工作树运行，需历史 CSV 和绘图依赖，向该工作树的 `results/cnn_learning_curves/` 写四张曲线。完整训练需 CUDA 和新运行目录。
