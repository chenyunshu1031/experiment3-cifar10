# 注意力及其与随机擦除的交互

## 研究问题与方法

E09–E11 检查 SE 压缩比及擦除交互，E33–E35 比较骨干和通道/空间注意力，E43 以三种子重复 ECA、SE8 和 PSAFM。SE 先用全局池化得到通道统计，再生成 $g_c$ 调节 $x'_{c,h,w}=g_c x_{c,h,w}$。ECA 用一维卷积作用于相邻通道。PSAFM 根据通道内空间均值和方差生成权重。交互量为 $(Y_{11}-Y_{10})-(Y_{01}-Y_{00})$。

## 实验设置与主要结果

在 CIFAR ResNet-18 同种子 AMP 验证上，CBAM 94.350%，基线 94.650%。E43 三种子 FP32 中 ECA 干净平均 +0.108 pp，逐种子净增 4、5、4 张。SE8 在 12×12 遮挡平均 +0.425 pp，标准差 1.560 pp。PSAFM 在两种遮挡下均为负。

SE16 和擦除的交互在验证 AMP 为 +0.750/+0.250/+0.125 pp，官方测试 FP32 为 +0.530/−0.210/−0.060 pp。干净高基线下小量错分会影响方向。后续若研究注意力，宜按目标遮挡条件配对并报告波动。对应报告 §3.4、表3。[E33/E34](../../results/E33_E34_attention_backbones) · [E43](../../results/E43_attention_repeats) · [E10 交互图](../../results/E10_paired_interaction.png)

| E43 模块 | 干净 | 8×8 遮挡 | 12×12 遮挡 |
| --- | ---: | ---: | ---: |
| ECA | +0.108 | +0.300 | +0.233 |
| SE8 | −0.067 | +0.350 | +0.425 |
| PSAFM | +0.083 | −0.308 | −0.292 |

数值为相对无注意力的三种子配对均差，单位为 pp。

![SE16 与随机擦除历史交互对照](../../results/E10_paired_interaction.png)

## 核心代码

[attention_modules.py](../../src/models/attention_modules.py) 的 `add_stage_attention()` 接到残差阶段末端。[compare_attention_variants.py](compare_attention_variants.py) 和 [repeat_attention_variants.py](repeat_attention_variants.py) 执行配对对照。

## 复现命令与预期输出

从仓库根目录运行，使用已安装对应依赖的解释器。 [环境与依赖](../../README.md#1-环境与依赖)

```powershell
python -B verify_archive.py --check-artifacts
```

需 NumPy 与已保存预测、配置和汇总，无须模型前向。命令打印离线核验并检查 E43 历史证据的文件指纹。审查版配对统计已存档。旧训练入口需独立工作树、CUDA 与完整历史依赖。 [统计汇总](../../docs/audit/STATISTICAL_SUMMARY.csv)

公开快照缺少该主题的部分候选权重及旧队列中间状态，完整训练需重新生成这些依赖。
