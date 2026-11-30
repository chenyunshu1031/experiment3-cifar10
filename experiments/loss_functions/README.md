# 标签平滑、视图一致性与蒸馏

## 研究问题与方法

交叉熵为 $-\sum_k q_k \log p_k$。标签平滑使用 $q_k=(1-\varepsilon)\mathbf{1}_{\{k=y\}}+\varepsilon/K$，本实验 $\varepsilon=0.05$，真类目标为 0.955。Focal 以 $(1-p_y)^2$ 降低易例权重。蒸馏使用 $(1-\alpha)L_{\mathrm{CE}}+\alpha T^2D_{\mathrm{KL}}(p_t(T)\parallel p_s(T))$，E49 用 $T=4$、$\alpha=0.5$。E48 比较单视图、双视图及双视图加对称 KL。

## 实验设置与主要结果

E38 的 Focal 验证 95.60%，普通 CE 为 96.05%。E41 的平滑平均验证提高 0.325 pp，ECE 上升 1.47 pp。E42 官方 LS 95.69%，CE 95.52%，LS 纠正 134 张、新增 117 张错分。E48 加 KL 的验证不高于双视图的 96.450%，翻转分歧从 1.750% 降为 1.550%，同预算净纠错由 9 降至 6。

E49 四段 FP32 验证由 91.150% 提到 91.950%，窄三段由 89.300% 降至 88.825%。两份配对区间均含零。蒸馏增加训练成本而不增加学生前向结构。进一步比较需要相同输入、不同教师温度及重复训练。对应报告 §2.3、§3.3、§4。[E38](../../results/E38_transfer_losses) · [E42](../../results/E42_transfer_loss_official_test/official_test.json) · [E48](../../results/E46_E49_followup_training/E48/evidence.json) · [E49](../../results/E46_E49_followup_training/E49/evidence.json)

| 归档对照 | 对照组 | 比较组 |
| --- | ---: | ---: |
| E42 官方 Top-1 | B0 CE 95.52% | B0 LS 95.69% |
| E49 四段 FP32 选模 | 无蒸馏 91.150% | 蒸馏 91.950% |
| E49 窄三段 FP32 选模 | 无蒸馏 89.300% | 蒸馏 88.825% |

![E48 视图一致性和 E49 知识蒸馏的归档对照](../../results/E46_E49_followup_training/E48_E49_%E7%BF%BB%E8%BD%AC%E4%B8%80%E8%87%B4%E6%80%A7%E4%B8%8E%E7%9F%A5%E8%AF%86%E8%92%B8%E9%A6%8F.png)

## 核心代码

[train.py](../../src/training/train.py) 的 `classification_loss()`、`distillation_loss()` 和 `process()` 实现各目标。[compare_transfer_losses.py](compare_transfer_losses.py) 和 [训练队列](../transfer_learning/run_followup_training.py) 组织对照。

## 复现命令与预期输出

从仓库根目录运行，使用已安装对应依赖的解释器。 [环境与依赖](../../README.md#1-环境与依赖)

```powershell
python -B -m unittest discover -s tests -v
python -B verify_archive.py
```

功能测试用合成 logits 核对 CE、平滑和蒸馏数学关系。离线核验读取公开 E31/E42 预测，复算 9,552 与 9,569 张判对并输出终端。

测试和归档复算无需训练数据或 CUDA。完整损失对照与蒸馏重训还需对应的历史候选配置、CUDA 和教师权重。
