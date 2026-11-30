# 冻结官方评价与错分复核

E23 冻结原三段 CNN 与迁移 ResNet-18 的官方评价。E26/E29/E42 后续独立冻结，保持相同官方 10,000 行号。Top-1 为正确数除以样本量，混淆矩阵的行表示真类、列表示预测类。图3对照四段 CNN 和最终 B0，最终 B0 仍有猫狗双向混淆。图4中的 910 和 3202 是两个固定错分样例，对应报告 §4。[图3](../../report_figures/figure3.png) · [图4](../../report_figures/figure4.png) · [E23](../../results/E23_official_test/verification.json)

[final_evaluation.py](final_evaluation.py) 保留历史冻结入口。[verify_final_evaluation.py](verify_final_evaluation.py) 复算官方指标和图表。当前公开快照可直接运行 `python -B verify_archive.py` 从已存预测核验六组判对数。错分图使用独立工作树，执行 `python -B -m visualization.review_official_errors`，需要 CIFAR-10 原包与归档预测。更完整的历史入口所需权重和状态见[实验索引](../../docs/EXPERIMENTS.md)。
