# 复现验收

下半部分记录重组前提交的执行情况。


## Git 与环境

- 公开基线 `8010c1cd4074e9efd970d1d759e55bfddec5fd1a`。从 GitHub 克隆到独立目录，网络全量传输重置后，以经 GitHub API 文件树核对的缓存运行 `git clone --reference <cache> --dissociate <GitHub URL>`。759 个公开 blob 的对象 ID 与工作副本逐一一致，克隆完成后不依赖缓存。验收仅使用 Git 对象和另行下载的公开数据。
- 实际验收代码提交 `73404960bec2d6625d3eee8d25f66b3f906ea380`。将该提交导入 GitHub 克隆后，重跑数据、离线核验、16 项功能测试与固定权重推理。另一独立检出启用 `core.autocrlf=true`，逐字节核对 762 个跟踪文件，全部等于 Git blob。新增 `.gitattributes` 前默认 Windows 检出曾把部分 LF 文件转换为 CRLF，导致划分字节校验失败。历史对象及权重摘要保持原值。
- Windows x64 26H2，build 26300。主要运行使用 Python 3.9.25、PyTorch 2.7.1+cu118、torchvision 0.22.1+cu118、NumPy 2.0.2、Pillow 11.3.0、CUDA wheel 11.8、cuDNN 9.1.0。GPU 为 NVIDIA GeForce RTX 4060 Laptop GPU，驱动 621.40。CUDA 前向在 FP32 张量下执行，cuDNN 允许 TF32，matmul 不允许 TF32。
- 绘图使用 Python 3.13.7、NumPy 2.2.3、Matplotlib 3.10.1、Pillow 11.1.0。新环境实测 `python -m pip install numpy==2.0.2` 后离线核验通过。另一独立环境按 README 安装 `requirements.txt`、升级 pip 至 26.0.1，安装 PyTorch 2.7.1+cpu 与 torchvision 0.22.1+cpu，16 项功能测试和两个 CPU 小样本前向均通过。CUDA 全量实测使用已有 cu118 环境，未重新安装 CUDA wheel。

## 实测命令

以下从仓库根目录运行。选择尚未使用的 `--name`，避免写入旧目录。

```powershell
python -B verify_archive.py
python -B -m unittest discover -s tests -v
python -B '02 环境与数据/prepare_data.py'
python -B reproduce.py --model cnn --device cpu --limit 16 --name smoke_cnn
python -B reproduce.py --model b0-ls --device cpu --limit 16 --name smoke_b0
python -B reproduce.py --model cnn --device cuda --name archived_cnn
python -B reproduce.py --model b0-ls --device cuda --name archived_b0
python -B reproduce.py --model b0-ls --device cuda --selective-gating --name archived_gate
python -B reproduce.py --model b0-ls --device cuda --gating --name archived_replay
```

| 检查 | 结果 |
| --- | --- |
| 离线归档复算 | E23/E26/E29/E31/E42 的判对数、逐类指标和混淆矩阵通过。E44 9,596/10,000、触发 1,054 张。E50 四组配对区间、E51 八行指标、E52 从 2,376 条墙钟记录复算的 27 行结果通过。该命令读取已有预测，未执行模型前向 |
| CPU 功能测试 | `Ran 16 tests`，全部通过。包括零／全／部分触发时的模型调用次数、实际翻转张量和预测 |
| 数据下载和划分 | 官方 URL 传输过慢，改用 README 中的公开镜像。原包 MD5 `c58f30108f718f92721af3b95e74349a`、SHA-256 `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`。索引及审计 JSON 与复算逐字节一致。训练／选模／校准／官方分别为 45,000／4,000／1,000／10,000，前三组互斥，各组十类均分 |
| 权重与链接 | [七份最佳权重](CHECKPOINTS.md)的文件大小、SHA-256 与 GitHub blob 对象均核验。README、实验索引、权重表中 68 处相对目标可定位，含七张正式报告图和数据证据 |
| CPU 固定权重前向 | E25 四段 CNN 和 E42 B0 LS 均从公开 `best.pt` 加载，前 16 张分别判对 16 张。这是小样本加载及前向检查 |
| 训练参数及保护 | E01 直接指向归档目录时，在加载数据或权重前拒绝写入。E25 和 B0 LS 的完整命令参数均由 CLI 成功解析，并在测试用占用目录处停止 |
| 绘图 | README 所列三条旧绘图命令在独立 Git 工作树执行。扩展绘图从历史 E50–E52 表格生成六张图，写入新目录 |

## CUDA 全量预测

下表统计官方测试集前向。回放另外对 1,000 张校准图及 4,000 张选模图执行原图前向，重新得到冻结温度 `0.7930370173007353` 和阈值 `0.05285263064314588`。选择性时直接使用冻结值。

| 推理 | 判对 / 10,000 | 原图 | 实际翻转 | 总视图 | 相对 E44 门控掩码 / 预测差异 |
| --- | ---: | ---: | ---: | ---: | --- |
| 四段 CNN 单视图 | 9,032 | 10,000 | 0 | 10,000 | — |
| B0 LS 单视图 | 9,569 | 10,000 | 0 | 10,000 | — |
| B0 LS 预测回放 | 9,596 | 10,000 | 10,000 | 20,000 | 0 / 0 |
| B0 LS 选择性门控 | 9,596 | 10,000 | 1,054 | 11,054 | 0 / 2 |

选择性路径的原图 logits 与 E44 逐元素相同。回放的全量翻转 logits 也与 E44 逐元素相同。差异来自 CUDA/cuDNN 在较小的动态翻转子批上的浮点计算。两个发生类别交换的样本真实类均为 9，合计判对数相同。

| 官方零基行号 | E44 → 选择性类别 | 两类融合概率 E44 → 选择性（按 E44 类、选择性类列出） | 翻转 logits 最大绝对差 |
| --- | --- | --- | ---: |
| 2282 | 9 → 1 | (0.486169, 0.485714) → (0.484879, 0.486994) | 0.00446749 |
| 6419 | 1 → 9 | (0.430554, 0.430428) → (0.430506, 0.430771) | 0.00496972 |

预测回放的 20,000 视图不能验证真实加速。选择性路径的视图数是实测计算量，吞吐与延迟另由 E52 记录。

## 扩展实验与范围

```powershell
$follow = '04 正式实验/results/E50_E52_final_model_followup'
python -B "$follow/run_e50.py" --name audit_e50
python -B "$follow/run_e50.py" --summarize-saved --name audit_e50_saved
python -B "$follow/run_e51.py" --name audit_e51
python -B "$follow/run_e52.py" --name audit_e52
python -B "$follow/summarize_e52.py" --name audit_e52_saved
python -B "$follow/plot_followup.py" --name audit_followup_plots
```

E50 完成 CPU 前向与归档表重算。E51 实际进行了 CE 的 CUDA 校准前向，CE/LS 温度为 1.7863714966399906／0.7930370173007353，输出两种数据范围的概率与风险统计。E52 完成三个批量、各三轮，共 2,376 条墙钟和 2,376 条分段记录，两种采集的触发计数逐批一致。本轮计时输出属于独立验收运行。历史吞吐结果仍见归档。

完整 E01/E25/E38 训练、新权重训练后评估、95 次历史训练及其他平台完整流程未执行。历史训练和正式 PDF 未修改。历史记录中的代码指纹对应当时的脚本，公开基线版本可用 `git show 8010c1c:<路径>` 查看。
