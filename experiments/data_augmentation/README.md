# 数据增强与遮挡

## 问题和方法

裁剪与水平翻转改位置和方向。随机擦除以均值替换小块区域。Mixup 同时计算 $x'=lambda x_i+(1-lambda)x_j$ 与相同权重的软标签。CutMix 把像素区域替换后按窗口面积组合目标。RandAugment 改变图像外观。E07 对照基础变换，E28–E30 比较四段 CNN 的擦除，E37 比较 B0 配方。

## 对照与结果

E07 前 25 轮从无增强 82.325% 到裁剪加翻转 88.750%。E28 末十轮平均损失的训练/干净验证由 0.0685/0.3341 变为 0.1019/0.2905。E29 擦除版官方准确率 90.50%。E37 基础 B0 干净/遮挡是 96.050%/86.20%，擦除是 95.525%/92.85%，CutMix 是 96.150%/92.10%。Mixup 和 RandAugment 干净同为 96.175%，遮挡为 89.625%/87.90%。

训练损失上升能与干净验证改善同时出现。遮挡精度更偏向直接训练局部缺失的配方。噪声和模糊需要独立检查，相关实测见[扰动鲁棒性](../robustness/README.md)。对应报告 §2.2、§3.3、§5.1。[E28](../../results/E28_cnn_regularization/evidence.json) · [E37](../../results/E37_transfer_augmentation/evidence.json)

## 实现与复现

[transforms.py](../../src/data/transforms.py) 的 `batch_images()` 执行批量裁剪、翻转与擦除。[augmentation_recipes.py](../../src/data/augmentation_recipes.py) 的 `mix_batch()` 混合像素与标签。[compare_transfer_augmentation.py](compare_transfer_augmentation.py) 管理 E37。

```powershell
python -B verify_archive.py
```

只需 NumPy 与归档数据，核验 E29 的 9,050/10,000，并打印汇总。E37 复查直接读原始 `evidence.json`。旧全组训练入口需要 CUDA、ImageNet 权重及独立工作树。
