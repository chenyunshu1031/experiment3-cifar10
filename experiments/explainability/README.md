# Grad-CAM 与区域干预

## 研究问题与方法

E17 探索阶段特征，E39 对三种骨干做 Grad-CAM 与同面积随机遮挡，E40 加入其他归因及渐进遮挡，E50 在相同结构和验证图上比较 CE 与 LS。Grad-CAM 取目标 logit 对通道特征图梯度的空间平均 $\alpha_k^c$，生成 $\operatorname{ReLU}(\sum_k \alpha_k^c A_k)$。干预使用真实类与最高竞争类的 logit 分差 $m=z_y-\max_{k\ne y} z_k$。

## 实验设置与主要结果

E50 的 100 张分层验证图中，两版热图 Pearson 均值 0.601，前 20% 高响应区域 IoU 0.468，47 张最高响应窗位置相同。图7展示两个冻结案例，191 号由 LS 纠正，734 号由 LS 新增错分。空间响应可以相似，类别排序依然不同。

E39 的四段、ResNet-18、CE B0 热窗遮挡相对随机窗的额外分差降幅为 4.38/2.82/1.95 logits。E50 率先以原始分差比较，按干净 logit 尺度归一化后，静态和渐进遮挡的 LS−CE 区间均含零。跨模型比较应同时看空间位置和归一化干预。对应报告 §5.3。[图7](../../report_figures/figure7.png) · [E39](../../results/E39_selected_model_explanations/evidence.json) · [E50](../../results/E50_E52_final_model_followup/E50/PAIRED_INTERVENTIONS.csv)

| E50 归档指标 | 结果 |
| --- | ---: |
| 热图 Pearson 均值 | 0.601 |
| 前 20% 区域 IoU | 0.468 |
| 最高响应窗一致 | 47/100 |
| LS−CE 原始分差额外降幅，静态／渐进 | −1.320／−1.368 logits |
| LS−CE 归一化额外降幅，静态／渐进 | +0.076／+0.007 |

![191 与 734 号样本的原图及两版 B0 Grad-CAM](../../report_figures/figure7.png)

## 核心代码

[grad_cam.py](../../src/explainability/grad_cam.py) 的 `grad_cam()` 管理目标层和梯度，[occlusion.py](../../src/explainability/occlusion.py) 做随机窗对照，[alternatives.py](../../src/explainability/alternatives.py) 包含 Score-CAM 与 Integrated Gradients。[run_e50.py](run_e50.py) 复用 E39/E40 的样本和遮挡顺序。

## 复现命令与预期输出

从仓库根目录运行，使用已安装对应依赖的解释器。 [环境与依赖](../../README.md#1-环境与依赖)

```powershell
python -B -m experiments.explainability.run_e50 --name e50_explain
```

需 CPU PyTorch、CIFAR-10、CE/LS B0 权重和 E38/E39/E40 档案。输出 100 张逐图数据、配对统计、遮挡曲线与案例 NPZ/CSV。加 `--summarize-saved` 从原始已存 logits 和热图重算，仍需原包核对样本。

E50 对两份公开 B0 重新前向，非 B0 的 E39/E40 参照来自历史数组。比较区间针对固定模型的逐图差异。
