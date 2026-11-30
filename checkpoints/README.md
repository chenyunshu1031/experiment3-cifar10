# 模型权重

此目录按运行编号存放七份冻结的 `best.pt`。训练参数、日志和逐图预测在 [results](../results)。完整摘要及 ImageNet 初始化下载命令见[权重说明](../docs/CHECKPOINTS.md)。

新训练把权重写入独立的 `reproduction_runs/<run>/`。用户下载的 ImageNet 初始化文件放在被 Git 忽略的 `checkpoints/imagenet/`。
