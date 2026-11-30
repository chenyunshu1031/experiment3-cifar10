# 实验索引 E01–E52

表中 Python 命令从 [`04 正式实验/`](04%20正式实验) 执行，`python` 指 README 中相应的解释器。`Q` 表示 `python run_training.py --interaction-repeats`，负责前期训练与复验。该队列会比较各组训练状态并写出结果。历史冻结入口和补充队列适合在独立工作副本按原依赖链运行。公开快照只有七份代表性最佳权重，重跑整个队列或恢复某些历史推理前，需重新生成缺少的权重与检查点。直接核验归档使用仓库根目录的 `python -B verify_archive.py`，完整主线命令见 [README](README.md#3-运行顺序)。

下列 `results/` 路径均相对于 `04 正式实验/`。训练目录里的 `config.json`、`metrics.csv`、`summary.json`、`val_predictions.npz` 保存配置、逐轮轨迹、最佳权重和逐图结果。汇总项使用原始实验证据，不按后来报告的叙事重新编号。结果与推断边界见[科学审查](SCIENTIFIC_REVIEW.md)、[统计复算](STATISTICAL_SUMMARY.csv)与[证据矩阵](CLAIM_EVIDENCE_MATRIX.csv)。

## 自建CNN、从零骨干与迁移

| 编号 | 问题与关键对照 | 类型与入口 | 证据 | 报告 |
| --- | --- | --- | --- | --- |
| E01 | 原三段CNN，32/64/128，60轮、42 | 完整训练 `python train.py` | `results/E01_cnn32_seed42/` | §2、§4 |
| E02 | CNN对CIFAR ResNet-18，同60轮和32×32 | 完整训练 Q | `results/E02_resnet32_seed42/` | §2.3 |
| E12–E14 | 96×96标准入口ResNet-18，预训练与同冻结日程随机初始化，另43轮全量随机参照 | 完整训练 Q，E12为冻结阶段 | `results/E13_transfer_pretrained_seed42/`、`results/E14_transfer_random_seed42/`、`results/E14_transfer_random_all_seed42/` | §3.1 |
| E15 | 固定候选和原CNN在42、2026、3407复验 | 完整训练 Q | `results/training_queue_status.json` 的 E15、对应复验目录 | §4、§6 |
| E18 | ResNet入口：标准、3×3加池化、3×3无首池化 | 完整训练 Q | `results/E18_imagenet32_seed42/`、`results/E18_pool32_seed42/`、E02 | §2.3 |
| E25–E27 | 五种深宽、冻结四段、重复分层划分；E27换划分种子并固定训练42 | `python compare_cnn_designs.py`、`python evaluate_selected_cnn.py`、`python repeat_cnn_splits.py`，训练＋冻结推理 | `results/E25_cnn_design/`、`results/E26_selected_cnn_test/`、`results/E27_cnn_split_repeats/` | §2、§4 |
| E31 | 单种子五骨干统一96×96、ImageNet权重、12轮，基础CE | 完整训练与冻结推理 `python compare_transfer_families.py` | `results/E31_transfer_families/` | §3.1、§4 |
| E34 | 同32×32、60轮从零的B0保留／关闭原生SE，与E02对照 | 完整训练 `python compare_attention_backbones.py` | `results/E33_E34_attention_backbones/scratch_backbones.json` | §2.3 |
| E46 | 32／96输入×随机／ImageNet初始化，四组统一归一化、冻结2轮 | 三种子完整训练 `python run_followup_training.py` | `results/E46_E49_followup_training/E46/` | §3.1 |
| E47 | 五骨干三种子，VGG11-BN均值略高，B0成本较低 | 三种子完整训练 `python run_followup_training.py` | `results/E46_E49_followup_training/E47/` | §3.1 |

## 训练策略、注意力与鲁棒性

| 编号 | 问题与关键对照 | 类型与入口 | 证据 | 报告 |
| --- | --- | --- | --- | --- |
| E03–E04 | BN、Dropout、衰减；学习率0.01／0.05／0.10 | 验证短程筛选，E03前20轮、E04前25轮，Q | `results/training_queue_status.json` 的 E03、E04及同前缀运行 | §3.2 |
| E05–E06 | 固定对余弦；同轨迹回放耐心值，记录停点及精度 | E05完整训练，E06历史回放，Q | `results/E05_fixed_seed42/`、`results/training_queue_status.json` 的 E05、E06 | §3.2 |
| E07–E08 | 裁剪、翻转、擦除两档；普通CE与两档平滑 | 前25轮筛选，Q | `results/training_queue_status.json` 的 E07、E08及同前缀运行 | §3.3 |
| E09–E11 | 压缩比SE16／8；SE16×擦除；完整组合对去平滑／去余弦 | 短程、续跑及三种子配对，Q | `results/training_queue_status.json` 的 E09、E10、E10_repeat、E11；`results/E10_paired_interaction.png` | §3.4 |
| E20 | 噪声、模糊、遮挡共10条件，四组共用坐标 | 固定权重推理 `python inference_studies.py E20`；绘图 `python plot_validation_studies.py E20` | `results/E20_robustness/` | §5.1 |
| E28–E30 | 四段衰减×擦除；冻结擦除组测试；三种子复验 | `python compare_cnn_regularization.py`、`python evaluate_selected_cnn.py --erasing`、`python repeat_cnn_erasing.py`，训练＋推理 | `results/E28_cnn_regularization/`、`results/E29_erasing_cnn_test/`、`results/E30_cnn_erasing_repeats/` | §2.2、§4、§5.1 |
| E33 | 无SE、SE16、SE8共享60轮与种子 | 完整训练 `python compare_attention_backbones.py` | `results/E33_E34_attention_backbones/resnet_se_ratios.json` | §3.4 |
| E35 | ECA、CBAM及原注意力对照，随后FP32共享遮挡 | `python compare_attention_variants.py` 与 `python audit_attention_validation.py` | `results/E35_attention_variants/` | §3.4 |
| E36 | EMA、余弦／停滞降率、AdamW／SGD；EMA平滑波动 | 前6轮筛选及12轮微调 `python compare_transfer_optimization.py` | `results/E36_transfer_optimization/` | §3.2 |
| E37 | 随机擦除、CutMix、Mixup、RandAugment对干净及遮挡 | 12轮训练 `python compare_transfer_augmentation.py` | `results/E37_transfer_augmentation/` | §3.3 |
| E38、E41、E42 | CE、平滑0.05、Focal γ=2；三种子损失复验；冻结LS官方测试 | `python compare_transfer_losses.py`、`python repeat_transfer_losses.py`、`python test_transfer_loss_candidate.py` | `results/E38_transfer_losses/`、`results/E41_transfer_loss_repeats/`、`results/E42_transfer_loss_official_test/` | §3.3、§4 |
| E43 | ECA、SE8、PSAFM三种子干净和遮挡FP32，收益随条件变化 | 完整训练和FP32复算 `python repeat_attention_variants.py` | `results/E43_attention_repeats/` | §3.4 |
| E45 | 等RMS去高频／低频、缩放、类别鲁棒性 | 固定权重推理 `python compare_frequency_robustness.py` | `results/E45_frequency_robustness/` | §5.1 |
| E48 | 单视图、双视图及对称KL，比较分歧和门控净纠错 | 完整训练 `python run_followup_training.py` | `results/E46_E49_followup_training/E48/` | §3.3 |
| E49 | T=4、软目标权重0.5，教师B0、四段／窄三段学生，收益方向不同 | 完整训练 `python run_followup_training.py` | `results/E46_E49_followup_training/E49/` | §2.3 |

## 官方测试、校准、推理与归因

| 编号 | 问题与关键对照 | 类型与入口 | 证据 | 报告 |
| --- | --- | --- | --- | --- |
| E16–E17 | 错分方向与固定案例的阶段特征／Grad-CAM | 离线分析 `python validation_review.py`；归因 `python explain_validation.py` | `results/E16_validation_errors/`、`results/E17_validation_explanations/` | §4、§5.3 的先导研究 |
| E19 | 独立校准集拟温度，验证集测概率质量 | 固定权重 `python calibration.py` | `results/E19_calibration/` | §5.1 的先导研究 |
| E21–E22 | ResNet先导门控与相同预算随机对照，FP32吞吐与尾延迟 | `python inference_studies.py E21`、`python benchmark_inference.py` | `results/E21_gating/`、`results/E22_inference_cost/` | §5.2 |
| E23 | 冻结后评估官方10,000图、逐类、压力测试和交互 | 历史 `python final_evaluation.py freeze`、`python final_evaluation.py evaluate`，归档可 `python verify_final_evaluation.py` | `results/E23_official_test/` | §4、§5 |
| E24 | 报告组织及复现验收 | 文档复核，仓库根目录 `python verify_archive.py` | [验收记录](VERIFICATION.md) | 全文 |
| E32 | 逐类误分、漏判与新增错分、代表样本 | 离线 `python review_official_errors.py`，需要官方原图 | `results/E32_official_error_review/` | §4 |
| E39–E40 | 三模型Grad-CAM、同面积随机窗、渐进遮挡；Score-CAM与IG对照 | 固定权重 `python explain_selected_models.py`、`python explain_robustness.py` | `results/E39_selected_model_explanations/`、`results/E40_explanation_robustness/` | §5.3 |
| E44 | 最终B0固定门控、同预算指标与阶段计时 | `python compare_final_gating.py`、`python profile_gating_stages.py`；仓库根目录的只读入口为 `python reproduce.py --model b0-ls --gating --name archived_gate` | `results/E44_final_model_gating/` | §5.2 |
| E50 | CE与LS共享100图，热区/随机窗，原始与归一化分差 | 历史推理 `python results/E50_E52_final_model_followup/run_e50.py`；CPU核验归档 | [原始记录](04%20正式实验/results/E50_E52_final_model_followup/E50) | §5.3 |
| E51 | CE与LS各自校准前后四组，选择性风险与概率质量 | 历史推理 `python results/E50_E52_final_model_followup/run_e51.py`；CPU核验归档 | [原始记录](04%20正式实验/results/E50_E52_final_model_followup/E51) | §5.1 |
| E52 | 批量1／16／64，三轮交错，记录视图、吞吐、P90/P95 | 历史计时 `python results/E50_E52_final_model_followup/run_e52.py`；CPU从原始墙钟记录复算 | [原始记录](04%20正式实验/results/E50_E52_final_model_followup/E52) | §5.2 |

[E50–E52分析及历史命令](04%20正式实验/results/E50_E52_final_model_followup/FOLLOWUP_EXPERIMENT_SUMMARY.md)中的独占写入入口需要空的相应输出文件集。历史 `verify_followup.py` 对早期报告版本和原冻结文件进行哈希审计，公开材料请通过根目录的 `verify_archive.py` 验收。公开归档保留原始数据和结论的对应关系，历史论文或实验课件原文件随课程渠道查阅。
