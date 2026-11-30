# 完整目录树

以下列出重组后的 Git 跟踪文件。本地下载和复现输出不进入仓库。 [迁移清单](MIGRATION.md)

```text
experiment3-cifar10/
├── .gitattributes
├── .gitignore
├── README.md
├── reproduce.py
├── requirements-figures.txt
├── requirements.txt
├── verify_archive.py
├── checkpoints/
│   ├── README.md
│   ├── E01_cnn32_seed42/
│   │   └── best.pt
│   ├── E02_resnet32_seed42/
│   │   └── best.pt
│   ├── E13_transfer_pretrained_seed42/
│   │   └── best.pt
│   ├── E25_four_stages_seed42/
│   │   └── best.pt
│   ├── E28_erase_seed42/
│   │   └── best.pt
│   ├── E31_efficientnet_b0_seed42/
│   │   └── best.pt
│   └── E38_smoothing005_seed42/
│       └── best.pt
├── data/
│   ├── README.md
│   ├── cifar10_audit_v1.json
│   └── cifar10_split_v1.json
├── docs/
│   ├── CHECKPOINTS.md
│   ├── EXPERIMENTS.md
│   ├── FORMULA_REFERENCE.md
│   ├── MIGRATION.md
│   ├── PUBLIC_EXPORT.md
│   ├── REPOSITORY_TREE.md
│   ├── VERIFICATION.md
│   └── audit/
│       ├── AUDIT_REPORT.md
│       ├── BASELINE.md
│       ├── CLAIM_EVIDENCE_MATRIX.csv
│       ├── CORE_EXPERIMENT_CONFIGS.csv
│       ├── FINAL_RESULTS_SUMMARY.csv
│       ├── SCIENTIFIC_REVIEW.md
│       ├── STATISTICAL_SUMMARY.csv
│       ├── __init__.py
│       ├── artifact_sha256.csv
│       ├── path_mapping.csv
│       ├── recompute_scientific_review.py
│       ├── validation_review.py
│       ├── verify_followup.py
│       └── recomputed/
│           ├── E44_BUDGET_CURVE.csv
│           ├── E44_FIXED_THRESHOLDS.csv
│           ├── E44_LATENCY.csv
│           ├── E44_STAGE_TIMING.csv
│           ├── E45_CLASS_ROBUSTNESS.csv
│           ├── PAIRED_BOOTSTRAP.csv
│           ├── PROBABILITY_QUALITY.csv
│           ├── RELIABILITY_BINS.csv
│           └── RISK_COVERAGE.csv
├── experiments/
│   ├── __init__.py
│   ├── followup_shared.py
│   ├── attention/
│   │   ├── README.md
│   │   ├── audit_attention_validation.py
│   │   ├── compare_attention_backbones.py
│   │   ├── compare_attention_variants.py
│   │   └── repeat_attention_variants.py
│   ├── calibration/
│   │   ├── README.md
│   │   ├── calibration.py
│   │   └── run_e51.py
│   ├── cnn_design/
│   │   ├── README.md
│   │   ├── compare_cnn_designs.py
│   │   ├── compare_cnn_regularization.py
│   │   ├── evaluate_selected_cnn.py
│   │   ├── repeat_cnn_erasing.py
│   │   ├── repeat_cnn_splits.py
│   │   └── review_cnn_split.py
│   ├── data_augmentation/
│   │   ├── README.md
│   │   └── compare_transfer_augmentation.py
│   ├── efficient_inference/
│   │   ├── README.md
│   │   ├── benchmark_inference.py
│   │   ├── compare_final_gating.py
│   │   ├── profile_gating_stages.py
│   │   ├── run_e52.py
│   │   └── summarize_e52.py
│   ├── evaluation/
│   │   ├── README.md
│   │   ├── complete_evaluation.py
│   │   ├── final_evaluation.py
│   │   └── verify_final_evaluation.py
│   ├── explainability/
│   │   ├── README.md
│   │   ├── explain_robustness.py
│   │   ├── explain_selected_models.py
│   │   ├── explain_validation.py
│   │   └── run_e50.py
│   ├── loss_functions/
│   │   ├── README.md
│   │   ├── compare_transfer_losses.py
│   │   ├── repeat_transfer_losses.py
│   │   └── test_transfer_loss_candidate.py
│   ├── robustness/
│   │   ├── README.md
│   │   ├── compare_frequency_robustness.py
│   │   └── inference_studies.py
│   ├── training_optimization/
│   │   ├── README.md
│   │   ├── benchmark.py
│   │   ├── check_training.py
│   │   ├── collect_second_batch.py
│   │   ├── collect_training_milestone.py
│   │   ├── compare_transfer_optimization.py
│   │   ├── estimate_budget.py
│   │   ├── launch_training.py
│   │   └── run_training.py
│   └── transfer_learning/
│       ├── README.md
│       ├── compare_transfer_families.py
│       └── run_followup_training.py
├── report_figures/
│   ├── figure1.png
│   ├── figure2.png
│   ├── figure3.png
│   ├── figure4.png
│   ├── figure5.png
│   ├── figure6.png
│   └── figure7.png
├── results/
│   ├── E10_paired_interaction.png
│   ├── training_queue_status.json
│   ├── training_verification.json
│   ├── E01_cnn32_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── run_status.json
│   │   ├── summary.json
│   │   ├── training_curves.png
│   │   ├── training_curves.svg
│   │   ├── val_confusion.png
│   │   ├── val_predictions.npz
│   │   └── validation_audit.json
│   ├── E02_resnet32_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E03_decay0_seed42/
│   │   ├── config.json
│   │   └── metrics.csv
│   ├── E03_decay1e4_seed42/
│   │   ├── config.json
│   │   └── metrics.csv
│   ├── E03_drop02_seed42/
│   │   ├── config.json
│   │   └── metrics.csv
│   ├── E03_drop04_seed42/
│   │   ├── config.json
│   │   └── metrics.csv
│   ├── E03_no_bn_seed42/
│   │   ├── config.json
│   │   └── metrics.csv
│   ├── E04_lr0.01_seed42/
│   │   ├── config.json
│   │   └── metrics.csv
│   ├── E04_lr0.1_seed42/
│   │   ├── config.json
│   │   └── metrics.csv
│   ├── E05_fixed_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E07_crop_seed42/
│   │   ├── config.json
│   │   └── metrics.csv
│   ├── E07_erase50_seed42/
│   │   ├── config.json
│   │   └── metrics.csv
│   ├── E07_erase_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E07_flip_seed42/
│   │   ├── config.json
│   │   └── metrics.csv
│   ├── E07_none_seed42/
│   │   ├── config.json
│   │   └── metrics.csv
│   ├── E08_smooth0.05_seed42/
│   │   ├── config.json
│   │   └── metrics.csv
│   ├── E08_smooth0.1_seed42/
│   │   ├── config.json
│   │   └── metrics.csv
│   ├── E09_R10_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E09_SE8_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E10_R00_seed2026/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E10_R00_seed3407/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E10_R01_seed2026/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E10_R01_seed3407/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   ├── val_predictions.npz
│   │   └── interrupted_20261125_1235/
│   │       └── metrics.csv
│   ├── E10_R10_seed2026/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E10_R10_seed3407/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E10_R11_seed2026/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E10_R11_seed3407/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E10_R11_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E11_combo_CE_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E11_combo_fixed_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E11_combo_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E13_transfer_pretrained_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E14_transfer_random_all_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E14_transfer_random_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E15_E01_cnn32_seed42_seed2026/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E15_E01_cnn32_seed42_seed3407/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E15_E13_transfer_pretrained_seed42_seed2026/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E15_E13_transfer_pretrained_seed42_seed3407/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E16_validation_errors/
│   │   ├── evidence.json
│   │   ├── paired_confusion.png
│   │   └── paired_error_examples.png
│   ├── E17_validation_explanations/
│   │   ├── evidence.json
│   │   ├── feature_maps.png
│   │   ├── grad_cam.png
│   │   ├── grad_cam_report.png
│   │   └── maps.npz
│   ├── E18_imagenet32_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E18_pool32_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E19_calibration/
│   │   ├── evidence.json
│   │   ├── reliability.png
│   │   └── reliability_report.png
│   ├── E20_robustness/
│   │   ├── evidence.json
│   │   ├── perturbation_preview.npz
│   │   ├── perturbation_preview.png
│   │   ├── progress.json
│   │   └── robustness_curves.png
│   ├── E21_gating/
│   │   ├── evidence.json
│   │   └── gating_accuracy.png
│   ├── E22_inference_cost/
│   │   ├── accuracy_cost.png
│   │   └── evidence.json
│   ├── E23_official_test/
│   │   ├── evidence.json
│   │   ├── frozen_protocol.json
│   │   ├── progress.json
│   │   ├── test_confusion.png
│   │   ├── verification.json
│   │   └── predictions/
│   │       ├── E01_cnn32_seed42.npz
│   │       ├── E02_resnet32_seed42.npz
│   │       ├── E07_erase_seed42.npz
│   │       ├── E09_R10_seed42.npz
│   │       ├── E10_R00_seed2026.npz
│   │       ├── E10_R00_seed3407.npz
│   │       ├── E10_R01_seed2026.npz
│   │       ├── E10_R01_seed3407.npz
│   │       ├── E10_R10_seed2026.npz
│   │       ├── E10_R10_seed3407.npz
│   │       ├── E10_R11_seed2026.npz
│   │       ├── E10_R11_seed3407.npz
│   │       ├── E10_R11_seed42.npz
│   │       ├── E11_combo_CE_seed42.npz
│   │       ├── E11_combo_seed42.npz
│   │       ├── E13_transfer_pretrained_seed42.npz
│   │       ├── E15_E01_cnn32_seed42_seed2026.npz
│   │       ├── E15_E01_cnn32_seed42_seed3407.npz
│   │       ├── E15_E13_transfer_pretrained_seed42_seed2026.npz
│   │       └── E15_E13_transfer_pretrained_seed42_seed3407.npz
│   ├── E25_cnn_design/
│   │   ├── cnn_training_comparison.png
│   │   ├── evidence.json
│   │   └── split_and_pair_review.json
│   ├── E25_four_stages_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E25_narrow_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E25_two_stages_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E25_wide_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E26_selected_cnn_test/
│   │   ├── evidence.json
│   │   ├── frozen_protocol.json
│   │   ├── predictions.npz
│   │   └── test_confusion.png
│   ├── E27_cnn_split_repeats/
│   │   ├── evidence.json
│   │   ├── 20261125/
│   │   │   ├── cifar10_audit_v1.json
│   │   │   └── cifar10_split_v1.json
│   │   └── 20261126/
│   │       ├── cifar10_audit_v1.json
│   │       └── cifar10_split_v1.json
│   ├── E27_split20261125_baseline_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E27_split20261125_four_stages_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E27_split20261125_wide_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E27_split20261126_baseline_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E27_split20261126_four_stages_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E27_split20261126_wide_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E28_cnn_regularization/
│   │   └── evidence.json
│   ├── E28_erase_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E28_low_decay_erase_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E28_low_decay_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E29_erasing_cnn_test/
│   │   ├── evidence.json
│   │   ├── frozen_protocol.json
│   │   └── predictions.npz
│   ├── E30_basic_seed2026/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E30_basic_seed3407/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E30_cnn_erasing_repeats/
│   │   ├── evidence.json
│   │   ├── 2026/
│   │   │   ├── frozen_protocol.json
│   │   │   └── paired_predictions.npz
│   │   ├── 3407/
│   │   │   ├── frozen_protocol.json
│   │   │   └── paired_predictions.npz
│   │   └── 42/
│   │       ├── frozen_protocol.json
│   │       └── paired_predictions.npz
│   ├── E30_erase_seed2026/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E30_erase_seed3407/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E31_deit_tiny_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E31_efficientnet_b0_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E31_mobilenet_v3_large_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E31_resnet18_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E31_transfer_families/
│   │   ├── evidence.json
│   │   ├── frozen_protocol.json
│   │   ├── official_class_accuracy.csv
│   │   ├── official_confusion.csv
│   │   ├── official_predictions.npz
│   │   ├── official_test.json
│   │   └── validation_comparison.csv
│   ├── E31_vgg11_bn_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E32_official_error_review/
│   │   ├── accuracy_by_class.csv
│   │   ├── confusion_counts_cnn3.csv
│   │   ├── confusion_counts_cnn4.csv
│   │   ├── confusion_counts_e31_winner.csv
│   │   ├── confusion_counts_resnet18.csv
│   │   ├── confusion_row_percent_cnn3.csv
│   │   ├── confusion_row_percent_cnn4.csv
│   │   ├── confusion_row_percent_e31_winner.csv
│   │   ├── confusion_row_percent_resnet18.csv
│   │   ├── directional_confusions.csv
│   │   ├── evidence.json
│   │   ├── official_confusion.png
│   │   ├── official_error_cases.png
│   │   ├── paired_errors_by_class.csv
│   │   ├── report_confusion.png
│   │   ├── report_confusion_smoothing.png
│   │   ├── sample_ids.csv
│   │   ├── winner_confusion.png
│   │   ├── winner_error_cases.png
│   │   └── winner_sample_ids.csv
│   ├── E33_E34_attention_backbones/
│   │   ├── resnet_se_ratios.json
│   │   ├── scratch_backbones.json
│   │   └── training_status.json
│   ├── E33_SE8_seed2026/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E33_SE8_seed3407/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E34_efficient32_no_se_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E34_efficient32_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E35_attention_variants/
│   │   ├── evidence.json
│   │   ├── shared_occlusion_audit.json
│   │   ├── shared_occlusion_predictions.npz
│   │   ├── shared_occlusion_summary.csv
│   │   ├── training_status.json
│   │   └── validation_comparison.csv
│   ├── E35_cbam_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E35_eca_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E36_adamw_lr0005_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E36_ema_seed42/
│   │   ├── config.json
│   │   ├── ema_val_predictions.npz
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E36_plateau_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E36_sgd_lr01_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E36_sgd_lr02_seed42/
│   │   ├── config.json
│   │   └── metrics.csv
│   ├── E36_transfer_optimization/
│   │   ├── ema.json
│   │   ├── optimizers.json
│   │   ├── schedules.json
│   │   ├── training_status.json
│   │   └── validation_comparison.csv
│   ├── E37_cutmix_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E37_erase_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E37_mixup_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E37_randaugment_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E37_transfer_augmentation/
│   │   ├── basic_val_predictions.npz
│   │   ├── completed_arms.json
│   │   ├── cutmix_val_predictions.npz
│   │   ├── erase_val_predictions.npz
│   │   ├── evidence.json
│   │   ├── mixup_val_predictions.npz
│   │   ├── randaugment_val_predictions.npz
│   │   ├── training_status.json
│   │   └── validation_comparison.csv
│   ├── E38_focal2_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E38_smoothing005_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E38_transfer_losses/
│   │   ├── completed_arms.json
│   │   ├── cross_entropy_val_predictions.npz
│   │   ├── evidence.json
│   │   ├── focal_val_predictions.npz
│   │   ├── label_smoothing_val_predictions.npz
│   │   ├── training_status.json
│   │   └── validation_comparison.csv
│   ├── E39_selected_model_explanations/
│   │   ├── evidence.json
│   │   ├── grad_cam_report.png
│   │   ├── grad_cam_selected_models.png
│   │   └── maps_and_occlusion.npz
│   ├── E40_explanation_robustness/
│   │   ├── attributions_and_deletion.npz
│   │   ├── case_39645_attributions.png
│   │   ├── case_7590_attributions.png
│   │   ├── deletion_curves.png
│   │   └── evidence.json
│   ├── E41_ce_seed2026/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E41_ce_seed3407/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E41_smoothing005_seed2026/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E41_smoothing005_seed3407/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E41_transfer_loss_repeats/
│   │   ├── cross_entropy_seed2026_val_predictions.npz
│   │   ├── cross_entropy_seed3407_val_predictions.npz
│   │   ├── evidence.json
│   │   ├── label_smoothing_seed2026_val_predictions.npz
│   │   ├── label_smoothing_seed3407_val_predictions.npz
│   │   ├── training_status.json
│   │   └── validation_comparison.csv
│   ├── E42_transfer_loss_official_test/
│   │   ├── frozen_protocol.json
│   │   ├── official_class_accuracy.csv
│   │   ├── official_confusion.csv
│   │   ├── official_predictions.npz
│   │   └── official_test.json
│   ├── E43_attention_repeats/
│   │   ├── evidence.json
│   │   ├── pilot_seed42.json
│   │   ├── seed2026_predictions.npz
│   │   ├── seed3407_predictions.npz
│   │   ├── seed42_predictions.npz
│   │   ├── training_status.json
│   │   └── validation_comparison.csv
│   ├── E43_eca_seed2026/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E43_eca_seed3407/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E43_psafm_seed2026/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E43_psafm_seed3407/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E43_psafm_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E44_final_model_gating/
│   │   ├── evidence.json
│   │   ├── frozen_protocol.json
│   │   ├── latency.json
│   │   ├── official_by_class.csv
│   │   ├── official_summary.csv
│   │   └── predictions.npz
│   ├── E45_frequency_robustness/
│   │   ├── class_comparison.csv
│   │   ├── evidence.json
│   │   └── predictions.npz
│   ├── E46_E49_followup_training/
│   │   ├── E46_E47_尺度初始化与骨干复验.png
│   │   ├── E48_E49_翻转一致性与知识蒸馏.png
│   │   ├── protocol.json
│   │   ├── training_status.json
│   │   ├── 第3章_输入尺度与注意力复验.png
│   │   ├── E46/
│   │   │   ├── evidence.json
│   │   │   └── val_predictions.npz
│   │   ├── E47/
│   │   │   ├── evidence.json
│   │   │   └── val_predictions.npz
│   │   ├── E48/
│   │   │   ├── evidence.json
│   │   │   └── val_predictions.npz
│   │   └── E49/
│   │       ├── evidence.json
│   │       └── val_predictions.npz
│   ├── E46_b0_32_imagenet_seed2026/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E46_b0_32_imagenet_seed3407/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E46_b0_32_imagenet_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E46_b0_32_random_seed2026/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E46_b0_32_random_seed3407/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E46_b0_32_random_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E46_b0_96_random_seed2026/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E46_b0_96_random_seed3407/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E46_b0_96_random_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E47_deit_tiny_seed2026/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E47_deit_tiny_seed3407/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E47_mobilenet_v3_large_seed2026/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E47_mobilenet_v3_large_seed3407/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E47_resnet18_seed2026/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E47_resnet18_seed3407/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E47_vgg11_bn_seed2026/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E47_vgg11_bn_seed3407/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E48_two_view_consistency_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E48_two_view_supervised_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E49_four_stage_distilled_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E49_narrow_three_stage_distilled_seed42/
│   │   ├── config.json
│   │   ├── metrics.csv
│   │   ├── summary.json
│   │   └── val_predictions.npz
│   ├── E50_E52_final_model_followup/
│   │   ├── FOLLOWUP_EXPERIMENT_SUMMARY.md
│   │   ├── E50/
│   │   │   ├── CASES.csv
│   │   │   ├── CE_raw.npz
│   │   │   ├── DELETION_CURVES.csv
│   │   │   ├── DELETION_CURVES.png
│   │   │   ├── E50_ANALYSIS.md
│   │   │   ├── E50_FROZEN_PROTOCOL.json
│   │   │   ├── GRAD_CAM_CASES.png
│   │   │   ├── HEAT_OVERLAP.csv
│   │   │   ├── LS_raw.npz
│   │   │   ├── PAIRED_INTERVENTIONS.csv
│   │   │   ├── PATCH_COMPARISON.csv
│   │   │   ├── PER_IMAGE.csv
│   │   │   ├── cohort_and_curves.npz
│   │   │   └── verification.json
│   │   ├── E51/
│   │   │   ├── CONFIDENCE_RANK_CHANGES.csv
│   │   │   ├── E51_ANALYSIS.md
│   │   │   ├── E51_FROZEN_PROTOCOL.json
│   │   │   ├── FACTORIAL_PAIRED.csv
│   │   │   ├── PROBABILITY_COMPARISON.csv
│   │   │   ├── RELIABILITY.csv
│   │   │   ├── RELIABILITY.png
│   │   │   ├── RISK_COVERAGE.csv
│   │   │   ├── RISK_COVERAGE.png
│   │   │   ├── calibration_plan.json
│   │   │   ├── calibration_predictions.npz
│   │   │   └── verification.json
│   │   └── E52/
│   │       ├── BY_TRIGGER_COUNT.csv
│   │       ├── E52_ANALYSIS.md
│   │       ├── E52_FROZEN_PROTOCOL.json
│   │       ├── GPU_STATE_AND_VERIFICATION.json
│   │       ├── PAIRED_ROUND_COMPARISONS.csv
│   │       ├── PER_ROUND_LATENCY.csv
│   │       ├── SLOW_BATCHES.csv
│   │       ├── STAGE_TIMING.csv
│   │       ├── STRATEGY_LATENCY.csv
│   │       ├── THROUGHPUT_AND_LATENCY.png
│   │       ├── TRIGGER_CORRELATIONS.csv
│   │       ├── TRIGGER_COUNT_VS_LATENCY.png
│   │       ├── round1_batch16_trace.csv
│   │       ├── round1_batch16_wall.csv
│   │       ├── round1_batch1_trace.csv
│   │       ├── round1_batch1_wall.csv
│   │       ├── round1_batch64_trace.csv
│   │       ├── round1_batch64_wall.csv
│   │       ├── round2_batch16_trace.csv
│   │       ├── round2_batch16_wall.csv
│   │       ├── round2_batch1_trace.csv
│   │       ├── round2_batch1_wall.csv
│   │       ├── round2_batch64_trace.csv
│   │       ├── round2_batch64_wall.csv
│   │       ├── round3_batch16_trace.csv
│   │       ├── round3_batch16_wall.csv
│   │       ├── round3_batch1_trace.csv
│   │       ├── round3_batch1_wall.csv
│   │       ├── round3_batch64_trace.csv
│   │       └── round3_batch64_wall.csv
│   ├── cnn_learning_curves/
│   │   ├── architecture_curves.png
│   │   ├── erasing_curves.png
│   │   ├── evidence.json
│   │   ├── report_curves.png
│   │   └── split_curves.png
│   └── environment/
│       ├── benchmark_cpu.json
│       ├── benchmark_cuda.json
│       ├── benchmark_cuda_full_epoch.json
│       └── training_budget_v1.json
├── src/
│   ├── __init__.py
│   ├── paths.py
│   ├── data/
│   │   ├── augmentation_recipes.py
│   │   ├── dataset.py
│   │   ├── official.py
│   │   ├── prepare_data.py
│   │   └── transforms.py
│   ├── evaluation/
│   │   ├── calibration.py
│   │   └── metrics.py
│   ├── explainability/
│   │   ├── alternatives.py
│   │   ├── grad_cam.py
│   │   └── occlusion.py
│   ├── inference/
│   │   ├── prediction.py
│   │   └── selective_inference.py
│   ├── models/
│   │   ├── architectures.py
│   │   ├── attention_modules.py
│   │   ├── factory.py
│   │   └── transfer_families.py
│   └── training/
│       └── train.py
├── tests/
│   └── test_core.py
└── visualization/
    ├── __init__.py
    ├── analyze_baseline.py
    ├── compare_training_curves.py
    ├── plot_explanation_robustness.py
    ├── plot_final_supplements.py
    ├── plot_followup.py
    ├── plot_followup_training.py
    ├── plot_selected_explanations.py
    ├── plot_validation_studies.py
    └── review_official_errors.py
```
