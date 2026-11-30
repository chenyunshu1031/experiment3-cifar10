# 标签平滑、视图一致性与蒸馏

## 问题和方法

交叉熵为 $-sum_k q_klog p_k$。标签平滑使用 $q_k=(1-arepsilon)mathbf{1}_{k=y}+arepsilon/K$，本实验 $arepsilon=0.05$，真类目标 0.955。Focal 以 $(1-p_y)^2$ 降低易例权重。蒸馏使用 $(1-alpha)L_{CE}+alpha T^2D_{KL}(p_t(T)parallel p_s(T))$，E49 用 $T=4,alpha=0.5$。E48 分别比较单视图、双视图和双视图加对称 KL。

## 对照与结果

E38 的 Focal 验证 95.60%，普通 CE 为 96.05%。E41 的平滑平均验证提高 0.325 pp，ECE 上升 1.47 pp。E42 官方 LS 95.69%，CE 95.52%，LS 纠正 134 张、新增 117 张错分。E48 加 KL 的验证不高于双视图的 96.450%，翻转分歧从 1.750% 降为 1.550%，同预算净纠错由 9 降至 6。

E49 四段 FP32 验证由 91.150% 提到 91.950%，窄三段由 89.300% 降至 88.825%。两份配对区间均含零。蒸馏增加训练成本而不增加学生前向结构。进一步比较需要相同输入、不同教师温度及重复训练。对应报告 §2.3、§3.3、§4。[E38](../../results/E38_transfer_losses) · [E42](../../results/E42_transfer_loss_official_test/official_test.json) · [E48](../../results/E46_E49_followup_training/E48/evidence.json) · [E49](../../results/E46_E49_followup_training/E49/evidence.json)

## 实现与复现

[train.py](../../src/training/train.py) 的 `classification_loss()`、`distillation_loss()` 和 `process()` 实现各目标。[compare_transfer_losses.py](compare_transfer_losses.py) 和 [训练队列](../transfer_learning/run_followup_training.py) 组织对照。

```powershell
python -B -m unittest discover -s tests -v
python -B verify_archive.py
```

功能测试用合成 logits 核对 CE、平滑和蒸馏数学关系。离线核验读取公开 E31/E42 预测，复算 9,552 与 9,569 张判对并输出终端。
