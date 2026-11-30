# 重组后的复现验收

基线为 `3bff68b263a1d81833e465b171f1c442b16f1ca9`。在独立分支迁移，再用 `git -c core.autocrlf=true clone --no-hardlinks --local --branch reorganize-layout <源仓库> <验收目录>` 创建干净检出。完整推理和 E50–E52 实测代码为 `b919198f68c29328ebfdf294e96155ded4446f1d`。最终代码检出 `14252da6641444d0ddff4d20a096db6d78b4906a` 另复验绘图模块的摘要函数兼容与全部模块导入。两提交之间只有该绘图函数有改动。

验收在 Windows x64 26H2、build 26300 上进行。离线环境为 Python 3.9.25、NumPy 2.0.2。CPU 环境使用 PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、Pillow 11.3.0。GPU 环境使用 PyTorch 2.7.1+cu118、torchvision 0.22.1+cu118、cuDNN 9.1.0、RTX 4060 Laptop GPU、驱动 621.40。绘图使用 Python 3.13.7、NumPy 2.2.3、Matplotlib 3.10.1，Python 3.9 的全模块导入检查使用 Matplotlib 3.9.4。 [迁移前验收](audit/BASELINE.md)

## 实际运行

| 检查 | 结果 |
| --- | --- |
| 导入与功能 | 77 个模块实际导入，测试模块由 unittest 加载。16 项 CPU 功能测试全部通过 |
| 归档指标 | 六份单视图结果、E44 掩码及逐图预测、E50 四组配对区间、E51 八行概率指标、E52 27 行计时汇总通过 |
| 固定数据划分 | 原包 MD5 `c58f30108f718f92721af3b95e74349a`。训练／选模／校准／测试 45,000／4,000／1,000／10,000。划分和审计的复算与既有 JSON 逐字节相同 |
| CPU 固定权重 | 四段 CNN、B0 LS 分别载入公开权重并执行前 16 张，分别判对 16 张 |
| E50 | CPU 归因和区域干预完整运行，另执行 `--summarize-saved` 和 E50–E52 旧冻结证据核验 |
| E51 | CUDA 运行 CE 校准前向，CE/LS 温度为 1.7863714966399906 和 0.7930370173007353，生成八行概率指标 |
| E52 | 三个批量、各三轮交错，墙钟和阶段记录各 2,376 条，逐批触发计数一致 |
| 主要绘图入口 | 训练曲线、错分复核和 E20 扰动图在独立工作树执行。E50–E52 从归档生成六张分析图至独立目录 |
| 训练入口 | E01 默认路径正确落到 `reproduction_runs/`，指定归档目录被拒绝。E25 与最终 B0 的完整训练参数由 CLI 解析，进入训练前的占用检查均有效 |

从根目录运行下列命令。需要新的 `--name`。 `python` 指对应的 CPU、CUDA 或绘图解释器。

```powershell
python -B -m unittest discover -s tests -v
python -B verify_archive.py --check-artifacts
python -B -m src.data.prepare_data
python -B reproduce.py --model cnn --device cpu --limit 16 --name cpu_cnn
python -B reproduce.py --model b0-ls --device cpu --limit 16 --name cpu_b0
python -B reproduce.py --model cnn --device cuda --name checked_cnn
python -B reproduce.py --model b0-ls --device cuda --name checked_b0
python -B reproduce.py --model b0-ls --device cuda --gating --name checked_replay
python -B reproduce.py --model b0-ls --device cuda --selective-gating --name checked_gate
python -B -m experiments.explainability.run_e50 --name checked_e50
python -B -m experiments.explainability.run_e50 --summarize-saved --name checked_e50_saved
python -B -m experiments.calibration.run_e51 --name checked_e51
python -B -m experiments.efficient_inference.run_e52 --name checked_e52
python -B -m docs.audit.verify_followup --name followup_archives
python -B -m experiments.efficient_inference.summarize_e52 --name checked_e52_summary
python -B -m visualization.plot_followup --name followup_figures
python -B -m src.training.train --help
```

## 官方测试 CUDA 数值

| 固定权重入口 | 判对 / 10,000 | 原图 | 翻转 | 总视图 | 相对 E44 掩码 / 类别差异 |
| --- | ---: | ---: | ---: | ---: | --- |
| 四段 CNN 单视图 | 9,032 | 10,000 | 0 | 10,000 | — |
| B0 LS 单视图 | 9,569 | 10,000 | 0 | 10,000 | — |
| B0 LS 预测回放 | 9,596 | 10,000 | 10,000 | 20,000 | 0 / 0 |
| B0 LS 选择性门控 | 9,596 | 10,000 | 1,054 | 11,054 | 0 / 2 |

两处预测差异均与迁移前一致，官方零基索引 2282 从 9 变为 1，索引 6419 从 1 变为 9。动态翻转子批的浮点计算改变了接近的融合概率排序。预测回放另外执行 1,000 张校准与 4,000 张选模原图前向，得到 E44 冻结温度与阈值。E52 的延迟记录属于独立复测，历史结果保留。

## 静态核验与范围

- 78 个 Python 文件通过 Python 3.9 编译。检查 699 个相对链接和片段，其中两条历史内嵌链接通过兼容映射定位。活动 README 与技术文档通过。
- 796 个跟踪文件在干净检出中与 Git blob 一致。688 个迁移保护文件在两提交间 blob 一致，并通过基线文件大小和 SHA-256 核验。包括七份公开权重、七张正式报告图、固定划分、日志、数组和协议。 [指纹清单](audit/artifact_sha256.csv)
- 95 次原训练、跨平台全流程及依赖未公开续跑点的旧队列未执行。科学审查旧版全量重算入口在公开快照缺少 `milestone_E07_E18_E15.json` 等历史阶段输入。离线主验收和已存科学审查表可以直接读取。正式报告及其原图未修改。
