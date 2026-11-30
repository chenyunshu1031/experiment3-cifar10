# 迁移前验收基线

基线提交为 `3bff68b263a1d81833e465b171f1c442b16f1ca9`。已在该提交执行 `python -B -m unittest discover -s tests -v`，16 项通过。执行 `python -B verify_archive.py`，六份单视图预测、E44 掩码、E50 四组配对区间、E51 八行指标和 E52 27 行归档计时指标均通过。 [基线验收记录](https://github.com/chenyunshu1031/experiment3-cifar10/blob/3bff68b263a1d81833e465b171f1c442b16f1ca9/VERIFICATION.md)

| 基线运行 | 实际输出 |
| --- | --- |
| `python -B '02 环境与数据/prepare_data.py'` | 45,000／4,000／1,000／10,000，固定划分 SHA-256 为 `ae8be7ba2678d276c527513843addf1199241ff984f3ea32156fbd2122fe270f` |
| `reproduce.py --model cnn --device cpu --limit 16` | 16/16 |
| `reproduce.py --model b0-ls --device cpu --limit 16` | 16/16 |
| `reproduce.py --model cnn --device cuda` | 9,032/10,000 |
| `reproduce.py --model b0-ls --device cuda` | 9,569/10,000 |
| B0 的 `--gating` | 9,596/10,000，20,000 视图，E44 掩码与预测均无差异 |
| B0 的 `--selective-gating` | 9,596/10,000，11,054 视图，E44 掩码无差异，预测差异索引 2282、6419 |
| E50、E51、E52 | 分别生成归因、校准与计时产物，E52 的墙钟和打点记录各 2,376 条 |

推理命令还需 `--name` 指向独立输出。表中路径和用法用于记录基线执行情况，新版命令见[根目录](../../README.md)。

移动前采集的文件级摘要见[指纹清单](artifact_sha256.csv)，七份权重见[权重说明](../CHECKPOINTS.md)。
