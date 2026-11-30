# 预训练、输入尺度与迁移骨干

## 研究问题与方法

迁移实验证明的是特定输入和预算下的收益。E13/E14 保持 96×96、同一 ResNet-18 与 8 冻 35 解日程，比较随机和 ImageNet 初始化。E46 以统一 12 轮配方同时控制输入尺度和初始化。若准确率记为 $A_{s,w}$，交互为 $(A_{96,pre}-A_{96,rand})-(A_{32,pre}-A_{32,rand})$。E47 固定 96×96、2 冻 10 解及三种子，比较五种骨干。

## 实验设置与主要结果

E13/E14 冻结期预训练/随机得 79.25%/26.80%，解冻后为 95.40%/83.775%。E46 随机组随输入放大从 53.892% 到 78.700%，预训练组从 81.325% 到 95.900%，平均交互 −10.233 pp。插值增加网格采样，可能减小标准架构过早下采样的影响。

E47 的 VGG11-BN 均值 95.967%，B0 为 95.900%，参数约 923 万/402 万，耗时 15.32/11.41 分钟。B0 是固定预算下的折中。3×3 首层去首池化的 E18/CIFAR 对照也显示空间保留有益，但 MAC 从 140.19 M 增至 555.42 M。要区分架构潜力与共同预算结果，后续可逐架构调优。对应报告 §2.3、§3.1。[E46](../../results/E46_E49_followup_training/E46/evidence.json) · [E47](../../results/E46_E49_followup_training/E47/evidence.json) · [E42](../../results/E42_transfer_loss_official_test/official_test.json)

| E46 输入 | 随机初始化 | ImageNet 初始化 |
| --- | ---: | ---: |
| 32×32 | 53.892% | 81.325% |
| 96×96 | 78.700% | 95.900% |

![尺度、初始化和五骨干的归档复验对照](../../results/E46_E49_followup_training/E46_E47_%E5%B0%BA%E5%BA%A6%E5%88%9D%E5%A7%8B%E5%8C%96%E4%B8%8E%E9%AA%A8%E5%B9%B2%E5%A4%8D%E9%AA%8C.png)

## 核心代码

[transfer_families.py](../../src/models/transfer_families.py) 的 `build_family()` 包装分类头，`verified_weight()` 检查本地 ImageNet 权重。[run_followup_training.py](run_followup_training.py) 管理 E46–E49，共享训练队列只保留一份。

## 复现命令与预期输出

从仓库根目录运行，使用已安装对应依赖的解释器。 [环境与依赖](../../README.md#1-环境与依赖)

```powershell
python -B reproduce.py --model b0-ls --device cuda --name b0_transfer_fixed
```

需 CIFAR-10 与公开最终 B0 权重，输出至 `reproduction_runs/b0_transfer_fixed/`，实测 9,569/10,000。重新训练需要对应 ImageNet 初始化文件，参见[权重说明](../../docs/CHECKPOINTS.md)。

表为相同日程下三种子的平均选模验证结果。E46–E47 全组重训需要各骨干的初始化文件和 CUDA，公开权重只支持有对应检查点的冻结推理。
