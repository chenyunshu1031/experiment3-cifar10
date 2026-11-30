# 自建 CNN 深度、宽度与小图入口

## 问题和方法

CIFAR-10 的输入只有 32×32。每段先以两层 3×3 卷积、BN 和 ReLU 提取局部特征，再用 2×2 池化缩小网格。模型以全局平均池化连接分类头。无偏卷积的参数量为 $a^2C_{in}C_{out}$，单图卷积 MAC 为 $H_{out}W_{out}a^2C_{in}C_{out}$。因此参数量与计算量还受卷积所在网格影响。

## 对照与结果

E01 为原三段，E25 用同一划分、种子 42、60 轮及 AMP 对照深宽。两段虽仅 196,330 参数，却在 16×16 网格扩至 128 通道，耗用 57.509 M MAC。四段用 584,170 参数和 43.353 M MAC 达到 91.150% 验证准确率。宽三段多判对 7 张，MAC 为 86.264 M。E27 在另外两份有重叠的分层划分检验排序，不当作独立训练种子。E26 冻结四段在官方集得 90.32%。

图1显示通道随下采样增加。图2中第 56 轮后训练损失继续下降，验证损失从 0.3265 升到 0.3488。小预算可选窄三段。E02/E18 的首池化对照见迁移主题，E28–E30 的擦除见增强主题。对应报告 §2、§4。[图1](../../report_figures/figure1.png) · [图2](../../report_figures/figure2.png) · [E25](../../results/E25_cnn_design/evidence.json) · [E27](../../results/E27_cnn_split_repeats/evidence.json)

## 实现与复现

[architectures.py](../../src/models/architectures.py) 的 `cnn()` 接受各段宽度。[compare_cnn_designs.py](compare_cnn_designs.py) 核对共同配置与 MAC。[evaluate_selected_cnn.py](evaluate_selected_cnn.py) 记录 E26/E29 冻结结果。

```powershell
python -B reproduce.py --model cnn --device cuda --name cnn_fixed
```

需已校验 CIFAR-10 与公开 E25 权重。向 `reproduction_runs/cnn_fixed/` 写入逐图预测、混淆、逐类精度和汇总，实测 9,032/10,000。重训参数见[根目录 D 节](../../README.md#d-完整训练扩展及绘图)。
