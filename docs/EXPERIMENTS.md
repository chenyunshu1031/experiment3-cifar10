# 实验索引 E01–E52

表中命令均从仓库根目录执行，使用 README 对应的 CPU 或 CUDA 解释器。E01、E50–E52 和固定权重入口使用 `reproduction_runs/` 下的独立目录。旧实验入口可能写入固定结果路径，运行前请按根目录说明创建独立 Git 工作树。旧队列需要完整历史状态及未公开权重，`Q` 代表 `python -m experiments.training_optimization.run_training --interaction-repeats`。离线检查无需运行训练队列。

下列 `results/` 是相对于仓库根目录的归档路径。训练配置、逐轮轨迹与预测在对应运行目录，公开的七份最佳权重在 [checkpoints](CHECKPOINTS.md)。正式报告章节号见表末列。[运行顺序](../README.md#3-运行顺序) · [科学审查](audit/SCIENTIFIC_REVIEW.md) · [统计复算](audit/STATISTICAL_SUMMARY.csv) · [证据矩阵](audit/CLAIM_EVIDENCE_MATRIX.csv)

## 自建CNN、从零骨干与迁移

| 编号 | 问题与关键对照 | 类型与入口 | 证据 | 报告 |
| --- | --- | --- | --- | --- |
| E01 | 原三段CNN，32/64/128，60轮、42 | 完整训练 `python -m src.training.train --run-dir reproduction_runs/e01_seed42`。省略目录时，默认写入 `reproduction_runs/E01_cnn32_seed42` | `results/E01_cnn32_seed42/` | §2、§4 |
| E02 | CNN对CIFAR ResNet-18，同60轮和32×32 | 完整训练 Q | `results/E02_resnet32_seed42/` | §2.3 |
| E12–E14 | 96×96标准入口ResNet-18，预训练与同冻结日程随机初始化，另43轮全量随机参照 | 完整训练 Q，E12为冻结阶段 | `results/E13_transfer_pretrained_seed42/`、`results/E14_transfer_random_seed42/`、`results/E14_transfer_random_all_seed42/` | §3.1 |
| E15 | 固定候选和原CNN在42、2026、3407复验 | 完整训练 Q | `results/training_queue_status.json` 的 E15、对应复验目录 | §4、§6 |
| E18 | ResNet入口：标准、3×3加池化、3×3无首池化 | 完整训练 Q | `results/E18_imagenet32_seed42/`、`results/E18_pool32_seed42/`、E02 | §2.3 |
| E25–E27 | 五种深宽、冻结四段、重复分层划分；E27换划分种子并固定训练42 | `python -m experiments.cnn_design.compare_cnn_designs`、`python -m experiments.cnn_design.evaluate_selected_cnn`、`python -m experiments.cnn_design.repeat_cnn_splits`，训练＋冻结推理 | `results/E25_cnn_design/`、`results/E26_selected_cnn_test/`、`results/E27_cnn_split_repeats/` | §2、§4 |
| E31 | 单种子五骨干统一96×96、ImageNet权重、12轮，基础CE | 完整训练与冻结推理 `python -m experiments.transfer_learning.compare_transfer_families` | `results/E31_transfer_families/` | §3.1、§4 |
| E34 | 同32×32、60轮从零的B0保留／关闭原生SE，与E02对照 | 完整训练 `python -m experiments.attention.compare_attention_backbones` | `results/E33_E34_attention_backbones/scratch_backbones.json` | §2.3 |
| E46 | 32／96输入×随机／ImageNet初始化，四组统一归一化、冻结2轮 | 三种子完整训练 `python -m experiments.transfer_learning.run_followup_training` | `results/E46_E49_followup_training/E46/` | §3.1 |
| E47 | 五骨干三种子，VGG11-BN均值略高，B0成本较低 | 三种子完整训练 `python -m experiments.transfer_learning.run_followup_training` | `results/E46_E49_followup_training/E47/` | §3.1 |

## 训练策略、注意力与鲁棒性

| 编号 | 问题与关键对照 | 类型与入口 | 证据 | 报告 |
| --- | --- | --- | --- | --- |
| E03–E04 | BN、Dropout、衰减；学习率0.01／0.05／0.10 | 验证短程筛选，E03前20轮、E04前25轮，Q | `results/training_queue_status.json` 的 E03、E04及同前缀运行 | §3.2 |
| E05–E06 | 固定对余弦；同轨迹回放耐心值，记录停点及精度 | E05完整训练，E06历史回放，Q | `results/E05_fixed_seed42/`、`results/training_queue_status.json` 的 E05、E06 | §3.2 |
| E07–E08 | 裁剪、翻转、擦除两档；普通CE与两档平滑 | 前25轮筛选，Q | `results/training_queue_status.json` 的 E07、E08及同前缀运行 | §3.3 |
| E09–E11 | 压缩比SE16／8；SE16×擦除；完整组合对去平滑／去余弦 | 短程、续跑及三种子配对，Q | `results/training_queue_status.json` 的 E09、E10、E10_repeat、E11；`results/E10_paired_interaction.png` | §3.4 |
| E20 | 噪声、模糊、遮挡共10条件，四组共用坐标 | 固定权重推理 `python -m experiments.robustness.inference_studies E20`；绘图 `python -m visualization.plot_validation_studies E20` | `results/E20_robustness/` | §5.1 |
| E28–E30 | 四段衰减×擦除；冻结擦除组测试；三种子复验 | `python -m experiments.cnn_design.compare_cnn_regularization`、`python -m experiments.cnn_design.evaluate_selected_cnn --erasing`、`python -m experiments.cnn_design.repeat_cnn_erasing`，训练＋推理 | `results/E28_cnn_regularization/`、`results/E29_erasing_cnn_test/`、`results/E30_cnn_erasing_repeats/` | §2.2、§4、§5.1 |
| E33 | 无SE、SE16、SE8共享60轮与种子 | 完整训练 `python -m experiments.attention.compare_attention_backbones` | `results/E33_E34_attention_backbones/resnet_se_ratios.json` | §3.4 |
| E35 | ECA、CBAM及原注意力对照，随后FP32共享遮挡 | `python -m experiments.attention.compare_attention_variants` 与 `python -m experiments.attention.audit_attention_validation` | `results/E35_attention_variants/` | §3.4 |
| E36 | EMA、余弦／停滞降率、AdamW／SGD；EMA平滑波动 | 前6轮筛选及12轮微调 `python -m experiments.training_optimization.compare_transfer_optimization` | `results/E36_transfer_optimization/` | §3.2 |
| E37 | 随机擦除、CutMix、Mixup、RandAugment对干净及遮挡 | 12轮训练 `python -m experiments.data_augmentation.compare_transfer_augmentation` | `results/E37_transfer_augmentation/` | §3.3 |
| E38、E41、E42 | CE、平滑0.05、Focal γ=2；三种子损失复验；冻结LS官方测试 | `python -m experiments.loss_functions.compare_transfer_losses`、`python -m experiments.loss_functions.repeat_transfer_losses`、`python -m experiments.loss_functions.test_transfer_loss_candidate` | `results/E38_transfer_losses/`、`results/E41_transfer_loss_repeats/`、`results/E42_transfer_loss_official_test/` | §3.3、§4 |
| E43 | ECA、SE8、PSAFM三种子干净和遮挡FP32，收益随条件变化 | 完整训练和FP32复算 `python -m experiments.attention.repeat_attention_variants` | `results/E43_attention_repeats/` | §3.4 |
| E45 | 等RMS去高频／低频、缩放、类别鲁棒性 | 固定权重推理 `python -m experiments.robustness.compare_frequency_robustness` | `results/E45_frequency_robustness/` | §5.1 |
| E48 | 单视图、双视图及对称KL，比较分歧和门控净纠错 | 完整训练 `python -m experiments.transfer_learning.run_followup_training` | `results/E46_E49_followup_training/E48/` | §3.3 |
| E49 | T=4、软目标权重0.5，教师B0、四段／窄三段学生，收益方向不同 | 完整训练 `python -m experiments.transfer_learning.run_followup_training` | `results/E46_E49_followup_training/E49/` | §2.3 |

## 官方测试、校准、推理与归因

| 编号 | 问题与关键对照 | 类型与入口 | 证据 | 报告 |
| --- | --- | --- | --- | --- |
| E16–E17 | 错分方向与固定案例的阶段特征／Grad-CAM | 离线分析 `python -m docs.audit.validation_review`；归因 `python -m experiments.explainability.explain_validation` | `results/E16_validation_errors/`、`results/E17_validation_explanations/` | §4、§5.3 的先导研究 |
| E19 | 独立校准集拟温度，验证集测概率质量 | 固定权重 `python -m experiments.calibration.calibration` | `results/E19_calibration/` | §5.1 的先导研究 |
| E21–E22 | ResNet先导门控与相同预算随机对照，FP32吞吐与尾延迟 | `python -m experiments.robustness.inference_studies E21`、`python -m experiments.efficient_inference.benchmark_inference` | `results/E21_gating/`、`results/E22_inference_cost/` | §5.2 |
| E23 | 冻结后评估官方10,000图、逐类、压力测试和交互 | 历史 `python -m experiments.evaluation.final_evaluation freeze`、`python -m experiments.evaluation.final_evaluation evaluate`，归档可 `python -m experiments.evaluation.verify_final_evaluation` | `results/E23_official_test/` | §4、§5 |
| E24 | 报告组织及复现验收 | 文档复核，仓库根目录 `python verify_archive.py` | [验收记录](VERIFICATION.md) | 全文 |
| E32 | 逐类误分、漏判与新增错分、代表样本 | 离线 `python -m visualization.review_official_errors`，需要官方原图 | `results/E32_official_error_review/` | §4 |
| E39–E40 | 三模型Grad-CAM、同面积随机窗、渐进遮挡；Score-CAM与IG对照 | 固定权重 `python -m experiments.explainability.explain_selected_models`、`python -m experiments.explainability.explain_robustness` | `results/E39_selected_model_explanations/`、`results/E40_explanation_robustness/` | §5.3 |
| E44 | 最终B0固定门控、同预算指标与阶段计时 | 历史入口 `compare_final_gating.py`、`profile_gating_stages.py`；仓库根目录使用 `python reproduce.py --model b0-ls --selective-gating --name archived_gate` | `results/E44_final_model_gating/` | §5.2 |
| E50 | CE与LS共享100图，热区/随机窗，原始与归一化分差 | CPU 推理 `python -m experiments.explainability.run_e50 --name rerun_e50` | [原始记录](../results/E50_E52_final_model_followup/E50) | §5.3 |
| E51 | CE与LS各自校准前后四组，选择性风险与概率质量 | CUDA 校准前向 `python -m experiments.calibration.run_e51 --name rerun_e51` | [原始记录](../results/E50_E52_final_model_followup/E51) | §5.1 |
| E52 | 批量1／16／64，三轮交错，记录视图、吞吐、P90/P95 | CUDA 计时 `python -m experiments.efficient_inference.run_e52 --name rerun_e52` | [原始记录](../results/E50_E52_final_model_followup/E52) | §5.2 |

## E50–E52 重跑依赖与产物

三项共用经摘要校验的 CIFAR-10 原包、仓库内的划分与冻结协议。初始化权重无需另行下载。输出目录 `reproduction_runs/<name>/` 必须是新目录。

| 入口 | 权重、设备与历史输入 | 新目录产物 |
| --- | --- | --- |
| E50 | CPU FP32，CE 与 LS 两份 B0 `best.pt`，复用 E39/E40 原始样本、遮挡顺序与非 B0 参考，以及 E38 验证逐图预测。可加 `--summarize-saved` 直接读取 E50 原始 NPZ，仍需数据用于核对样本 | 冻结协议，CE/LS 原始 NPZ（执行前向时），逐图、热区重合、配对区间、遮挡曲线、案例 CSV，`cohort_and_curves.npz` 与验收 JSON |
| E51 | CUDA FP32 仅补跑 CE 校准集前向，校验两份 B0 权重摘要。复用 E44 的 LS 校准预测，E38 的双方验证预测，E31/E42 的双方官方预测 | 校准协议与两份校准 logits，概率指标、分箱、风险覆盖、配对与排序变化 CSV，验收 JSON |
| E52 | CUDA，最终 LS B0 `best.pt`、E44 冻结温度、阈值及历史计时作为参考。对 `val_select` 执行真实选择性前向 | 冻结协议、各批量各轮的 wall／trace CSV、吞吐与延迟统计、触发数分组、验收 JSON |

`python -m experiments.efficient_inference.summarize_e52 --name <新目录>` 从历史计时表生成两张汇总 CSV。`python -m visualization.plot_followup --name <新目录>` 读取 E50–E52 归档并另存图像。两者都与训练目录无关。

[E50–E52 历史实验总结](../results/E50_E52_final_model_followup/FOLLOWUP_EXPERIMENT_SUMMARY.md)保留原始记录。旧路径见[迁移清单](MIGRATION.md)。现有数据、预测及协议可用 `python -B verify_archive.py --check-artifacts` 验收。带身份信息的报告和课件通过课程渠道查阅。
