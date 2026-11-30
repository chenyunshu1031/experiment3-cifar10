# 仓库重组记录

重组基线是 GitHub `main` 的 `3bff68b263a1d81833e465b171f1c442b16f1ca9`。迁移在独立分支 `reorganize-layout` 执行。实验编号和结果目录内部命名沿用基线。

| 基线位置 | 当前归属 |
| --- | --- |
| `02 环境与数据/data/` | [data](../data) |
| `02 环境与数据/` 的基准统计 | [results/environment](../results/environment) |
| `04 正式实验/` 的核心实现 | [src](../src) |
| `04 正式实验/` 的研究入口 | [experiments](../experiments) |
| `04 正式实验/` 的绘图入口 | [visualization](../visualization) |
| `04 正式实验/results/` 的 `best.pt` | [checkpoints](../checkpoints)，保留运行名 |
| `04 正式实验/results/` 的历史证据 | [results](../results) |
| `03 初期对比/weights/` 的本地初始化文件 | `checkpoints/imagenet/`，由用户下载 |
| 根目录实验索引、公式和验收 | [docs](.) |
| 根目录审查、原始统计表和科学复算 | [docs/audit](audit) |
| `report_figures/` | [report_figures](../report_figures)，目录与文件名保持 |

[逐文件路径映射](audit/path_mapping.csv)列出基线每个迁移对象。拆分函数按职责归属，原模块的映射表记录迁移后的主要入口。具体核心函数入口见[根目录说明](../README.md)和主题文档。

[基线文件指纹](audit/artifact_sha256.csv)记录 688 个历史文件的旧路径、新路径、字节数及 SHA-256，其中包括七个公开权重、七张报告图片和主数据划分。运行 `python -B verify_archive.py --check-artifacts` 可核验。 [迁移前验收](audit/BASELINE.md) · [迁移后验收](VERIFICATION.md)

历史 JSON 中的路径和代码指纹按当时执行情况保留。[src/paths.py](../src/paths.py) 在读取时映射数据、结果和权重。E50–E52 的原始实验总结也保持原字节，其中两条指向原审查文档的链接按基线目录解析。当前目标是[一致性审计](audit/AUDIT_REPORT.md)和[科学审查](audit/SCIENTIFIC_REVIEW.md)。要逐字节对照旧版代码，可通过基线提交或 `git show 3bff68b:<旧路径>` 读取。 [基线仓库树](https://github.com/chenyunshu1031/experiment3-cifar10/tree/3bff68b263a1d81833e465b171f1c442b16f1ca9)
