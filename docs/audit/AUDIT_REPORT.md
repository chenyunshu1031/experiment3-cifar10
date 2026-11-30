# CIFAR-10实验数据与结果一致性审计

审计日期为2026年11月30日（北京时间）。对象为实验三报告_CNN选型更新版.docx（历史路径 `05%20报告与交付/实验三报告_CNN选型更新版.docx`），SHA-256见下。只读检查了项目配置、代码、原始数据、逐轮日志、权重、预测、评估协议和嵌图。复算使用已有数据、预测和计时样本。计算参数与MAC时仅在PyTorch `meta`设备上构建模型并跟踪张量形状，权重使用`weights_only=True`读取元数据。未训练、未重新推理、未写回原始产物。

**审计对象SHA-256** `c6874df356367f16ef7341af8822ab125554c34c4e20c35cc9fe3855b739fb5e`

## 1. 审计结论与处理优先级

**最终单视图成绩95.69%通过核查。** 从官方归档核对了10,000个真实标签的顺序，使用E42的冻结权重对应预测重建了9,569个正确样本、10×10混淆矩阵、逐类准确率、错例、配对净增和置信区间。E23的20组官方预测及E26、E29、E31、E42四组单独评估均与产物的正确数、矩阵及协议检查点指纹一致。E44的策略表也与逐图掩码和预测正确数一致。

| 优先级 | 事项 | 对报告或复现的影响 | 建议 |
|---|---|---|---|
| P0 严重错误 | 本次未发现 | 主报告成绩、官方标签、核心冻结权重和逐图矩阵可追溯 | 保留冻结协议、权重和逐图预测。 |
| P1 重要问题 | §3.1把E12–E14写成CIFAR版，并把92.60%写成60轮 | 错认架构和预算，容易把94.65%与92.60%误当同条件重复 | 改为96×96标准入口，E14从第1轮全量训练43轮。保留E02的32×32去首池化、60轮和94.65%。 |
| P1 重要问题 | §2窄三段89.350%与89.300%未标精度 | 同一检查点的AMP和FP32口径混用，且不同基准会使蒸馏差值相差0.050 pp | 表1标GPU AMP，蒸馏段标同权重GPU FP32复算及19张净差。 |
| P1 重要问题 | §5.1图5仅写“组合+标签平滑”，紧邻最终模型 | 容易把E11的0.10平滑和T=0.7602套到E42的0.05平滑B0 | 写明图5左右模型、配置及校准集。E44的最终B0温度单列。 |
| P1 重要问题 | §5.3图7分差范围容易被读成最终最优权重 | 热图和解释定量使用E31普通交叉熵权重；ResNet也是E02，而第5章门控用E13 | 图注标三组运行ID。现有证据支持对这三份权重的解释，最终平滑权重的归因结果未核实。 |
| P1 重要问题 | §5.2的GPU计时与测试准确率拼在一表 | E22时延来自验证图，E23准确率和961张来自官方测试；E22没有分段计时 | 表注写明两个样本来源、批量64及每批毫秒，尾延迟归因写成待验证。 |
| P1 重要问题 | 四段CNN蒸馏区间的原始重抽样协议未归档 | 配对计数和“区间含零”可复算，报告端点可重现，原生成的种子、抽样次数与脚本未核实 | 归档一次明确设定下的重算过程和数值。 |
| P1 重要问题 | 交付候选ZIP和验收指纹滞后于当前Word | 候选包内Word SHA-256为`573d8f8e…`，验收记录为`745c9898…`，均与审计对象不同 | 提交前经确认再重建包和验收记录，重新验页。 |
| P2 表达优化 | “各组共享”“最优”“稳定”等缺少范围 | E27使用额外划分，E47验证均值最高是VGG11-BN，ECA和SE8收益依条件变化 | 区分主协议和E27、精度最高和成本折中、单轮结果和三种子结果。 |
| P2 表达优化 | 交互、归因和随机擦除机理容易读成因果结论 | 有固定协议的配对差与干预结果，缺少对局部归纳偏置、纹理依赖和硬件开销的独立识别 | 以现象和可检验假设措辞区分。补充现有E44和E45证据时标明协议。 |

## 2. 项目目录与实验索引

| 目录 | 读取内容与用途 |
|---|---|
| `01 任务规划`（历史路径 `01%20任务规划/`） | 课程要求追踪、最初E00–E24设计、后续任务清单和报告底稿。设计表包含计划时的“未实施”，完成状态以日志和产物为准。 |
| [`02 环境与数据`](../../data) | `prepare_data.py`、`benchmark.py`、官方压缩包、划分、输入基准、环境信息。 |
| `03 初期对比`（历史路径 `03%20初期对比/`） | 预跑协议、CNN／R00–R11／迁移预跑汇总和5份ImageNet权重。预跑结果与正式60轮结果分开。 |
| [`04 正式实验`](../../results) | README、训练与评估代码、细分运行目录、汇总JSON、CSV、NPZ、检查点与图表。运行配置见附录A。 |
| `05 报告与交付`（历史路径 `05%20报告与交付/`） | 当前Word、历史Word、验收记录、制图及提交生成工具与历史候选ZIP。 |
| 作业要求PDF（历史路径 `当代人工智能作业三.pdf`） | 第5页为基础项和提升项，第6页为评分标准。报告对应条目通过下表追踪。 |

| 实验编号 | 正式记录或入口 | 当前报告位置与用途 |
|---|---|---|
| E00 | `02 环境与数据/data/cifar10_{audit,split}_v1.json`、`prepare_data.py` | §1数据、归一化、互斥划分。 |
| E01–E02 | `E01_cnn32_seed42`、`E02_resnet32_seed42` | §2、§3.2、§4，自建原三段与32×32残差对照。 |
| E03–E06 | `milestone_E02_E14_E06.json`、运行目录、`run_training.py` | §3.2，BN／Dropout／衰减、LR前缀、固定与余弦、早停回放。 |
| E07–E11 | `milestone_E07_E18_E15.json`、E11三组、E23预测 | §3.3–3.4、§5.1，增强／平滑／SE／析因／组合消融。 |
| E12–E15 | `E13_transfer_pretrained_seed42`、两个E14运行、四个E15运行 | §3.1、§4、§5.2。E12是E13的冻结头部子阶段，保存独立权重。E15是旧主线重复，和E47五骨干复验不同。 |
| E16–E18 | `E16_validation_errors`、`E17_validation_explanations`、两个E18运行 | §2入口和§5.3错例来源。§4官测错分来自E32/E42。 |
| E19–E24 | `E19_calibration`、`E20_robustness`、`E21_gating`、`E22_inference_cost`、`E23_official_test`及交付目录 | §4–5、§6.3，E24是报告和复现交付。 |
| E25–E30 | `E25_cnn_design`、`E26_selected_cnn_test`、`E27_cnn_split_repeats`、`E28_cnn_regularization`、`E29_erasing_cnn_test`、`E30_cnn_erasing_repeats` | §2、§4及§5.1，自建CNN选型、测试、划分复验、正则与鲁棒性。 |
| E31–E32 | `E31_transfer_families`、`E32_official_error_review` | §3.1、§4、§5.3，预训练架构选择、普通交叉熵对照、官测复核与报告图。 |
| E33–E35 | `E33_E34_attention_backbones`、`E35_attention_variants` | §2、§3.4，SE比例、从零训练B0、ECA/CBAM和FP32遮挡复算。 |
| E36–E38 | `E36_transfer_optimization`、`E37_transfer_augmentation`、`E38_transfer_losses` | §3.2–3.3，调度／EMA／优化器、增强、Focal与平滑。 |
| E39–E43 | `E39_selected_model_explanations`、`E40_explanation_robustness`、`E41_transfer_loss_repeats`、`E42_transfer_loss_official_test`、`E43_attention_repeats` | §3.3–3.4、§4、§5.3，解释、损失复验、最终官测、注意力复验。 |
| E44–E45 | `E44_final_model_gating`、`E45_frequency_robustness` | §5–6的相关已存补充证据。报告表5仍为E22/E23，图6仍为E20。 |
| E46–E49 | `E46_E49_followup_training/E46`至`E49` | §2蒸馏、§3.1析因和五骨干、§3.3双视图一致性、§6选型与局限。 |

## 3. 核查口径

- **复算通过**表示可以从标签、逐图预测、逐轮CSV、计时数组或模型定义重建。**记录吻合**表示代码、冻结协议和汇总一致，缺少独立逐图输入或历史采集数据时另注明。**需更正**指文字与证据不符。**未核实**指现有记录无法建立所声称的结论或步骤。
- 表中路径从`03 作业三`起算。为便于定位，`R/`代表`04 正式实验/results/`，`C/`代表`04 正式实验/`，`D/`代表`02 环境与数据/data/`。附录A为实际运行ID，可直接打开各运行配置、日志、摘要和预测目录。
- 验证选权重采用准确率最大、干净验证交叉熵最小、轮次最早。`train.py`给所有验证组输入硬标签，训练端可用平滑、Focal、蒸馏或混合标签。Mixup/CutMix的**训练**准确率按预测类在软标签中的质量计分，干净验证和官方测试均按硬标签Top-1计分。运行间筛选按各脚本规则，E25/E31同分可比较参数量，E44策略用验证准确率再比NLL，不能把用来选检查点的准则直接套到所有选择问题。
- 逐类准确率为混淆矩阵对角线除以真实类行总数，测试集每行1,000。总准确率为正确数除以10,000。百分比与百分点分开，三种子标准差均使用样本标准差`ddof=1`。三种子范围只刻画固定协议下的运行波动。逐图配对区间固定权重，无法覆盖重复训练所带来的不确定性。
- 当前训练归档有109份运行配置。95个完成运行均通过配置、轮次、最佳权重SHA-256、权重键及形状、参数量、验证索引与标签、并列规则及重载预测准确率的交叉核对。14个是有日志和`last.pt`的筛选前缀，缺少完整日程的`summary.json`、`best.pt`和最终逐图结果符合阶段定位。附录A将这些组标为“前缀”。
- 权重和日志完整性核查不等于从头复现训练。文件时间与代码顺序支持记录中的冻结过程，无法排除未归档的外部访问历史。E19/E21当时的逐图校准或翻转分数、E20所有条件的逐图预测均未归档。相同模型的部分量可以借助E44/E45独立复核，需要注明精度、实现和样本条件。

## 4. 报告逐项核对表

### 4.1 数据协议、CNN与训练基线

| 报告位置 | 报告原值或主张 | 核实数值和口径 | 证据文件 | 状态 |
|---|---|---|---|---|
| §1 数据与预处理 | 60,000张32×32、种子20261124、45,000／4,000／1,000／10,000 | 官方压缩包MD5与记录及已用协议一致。逐类4,500／400／100／1,000，三份官方训练子集无重叠并覆盖50,000张。主训练RGB均值`[.491694736,.482434832,.446646886]`，总体标准差`[.247026792,.243428573,.261467662]`。另两种子20261125、20261126重新划分且各自重算统计。 | `D/cifar10_audit_v1.json`、`D/cifar10_split_v1.json`、`R/E27_cnn_split_repeats/*/cifar10_split_v1.json`、`C/train.py` | 复算通过。§1“各组共享”宜限定主体对照；迁移随机组也可用ImageNet统计。 |
| §2 图1 | 四段32/64/128/128、每段2个3×3卷积、池化、GAP与FC，584,170参数 | 输出空间16²、8²、4²、2²。分类头`128×10+10=1,290`，整网584,170。卷积无偏置是构造选项，紧邻BN使这项偏置通常可省。 | `02 环境与数据/benchmark.py`、`R/E25_four_stages_seed42/config.json`、`best.pt` | 复算通过。 |
| §2 表1两段 | 196,330；57.5M；85.725%；423.0秒 | 196,330；57,509,120 MAC；第54轮85.725%；422.969秒。 | `R/E25_two_stages_seed42/{metrics.csv,summary.json,val_predictions.npz}` | 复算通过。 |
| §2 表1原三段 | 288,746；38.6M；89.150%；377.7秒 | 288,746；38,634,752 MAC；第58轮89.150%；377.724秒。 | `R/E01_cnn32_seed42/{metrics.csv,summary.json,val_predictions.npz}` | 复算通过。 |
| §2 表1窄三段 | 162,994；21.9M；89.350%；285.1秒 | 162,994；21,898,176 MAC；第58轮GPU AMP 3,574/4,000；285.087秒。E49同权重以GPU FP32复算为3,572/4,000。 | `R/E25_narrow_seed42/{summary.json,val_predictions.npz,best.pt}`、`R/E46_E49_followup_training/E49/{evidence.json,val_predictions.npz}` | 复算通过，需标明精度。 |
| §2 表1四段／宽三段 | 584,170／647,386；43.4／86.3M；91.150%／91.325%；393.5／639.9秒 | 43,353,344／86,263,680 MAC，第56／58轮，393.487／639.873秒。宽三段多7张，约1.990倍MAC，四段为精度与成本折中。 | `R/E25_four_stages_seed42/summary.json`、`R/E25_wide_seed42/summary.json`、`R/E25_cnn_design/evidence.json` | 复算通过。E25按验证排名的`selected`是宽三段，E26显式选择四段折中。 |
| §2 三份划分 | 四段相对原三段+2.000、+1.125、+1.400 pp；相对宽三段−0.175、−0.575、+0.200 pp | 全部一致，训练种子固定42，变化的是划分种子。 | `R/E27_cnn_split_repeats/evidence.json`及三份划分的`val_predictions.npz` | 复算通过。 |
| §2 训练配置、图2和擦除 | SGD 0.9、WD .0005、批量128、60轮；.01→.05→.005；56轮91.150%及55轮91.950%；末10轮验证损失低.0435 | 配置与实际LR轨迹相符。E28擦除概率.25，末10轮擦除−原配置验证损失−.04352795、训练损失+.03337369。图2使用原四段的GPU AMP日志。 | `C/train.py`、`R/E25_four_stages_seed42/metrics.csv`、`R/E28_erase_seed42/metrics.csv`、`R/cnn_learning_curves/{evidence.json,report_curves.png}` | 复算通过。训练、验证的采样与增强不同，损失差是支持证据之一。 |
| §2 蒸馏教师与损失 | 冻结B0，同增强视图，T=4，软目标0.5 | `E38_smoothing005_seed42`，96×96、0.05平滑、第12轮，来自E42冻结清单；指纹`4ddd6b7c70e3862621f625c298a4a9fe57812fcf076d30b9a0bb442c450988f8`。损失`(1−α)CE(z_s,y)+αT² KL(p_t(T) ‖ p_s(T))`，α=.5，T²=16，`batchmean`。先把学生增强图反归一化，再双线性放大与教师归一化；教师`eval`、无梯度。 | `C/train.py`的`process`和`train`、`C/run_followup_training.py`、`R/E49_*_distilled_seed42/config.json`、`R/E42_transfer_loss_official_test/frozen_protocol.json` | 代码与哈希链通过。教师来源于后续方案冻结，蒸馏本身只用训练图和验证集评价。 |
| §2 蒸馏效果与区间 | 四段91.150→91.950，179／147，95%区间−.075至+1.675 pp；窄三段89.300→88.825 | 四段+32张/+0.800 pp，窄三段189纠错／208新增，净−19张/−0.475 pp。同模型FP32口径。以种子20261125逐图配对有放回重抽样10,000次，得[−.075,+1.675] pp。独立30,000次多项重抽样[−.100,+1.675]，共同支持区间含零。 | `R/E46_E49_followup_training/E49/{val_predictions.npz,evidence.json}` | 计数、准确率与区间可复算。原首次区间随机种子、抽样次数与生成脚本未核实。 |
| §2 蒸馏开销 | 6.56→12.72、4.75→11.46分钟，四段2.60／1.84 ms | 训练和验证累计分钟6.558→12.718与4.751→11.462。评估学生推理的各一轮128次，批量1中位2.60485／1.83555 ms，P90 4.11832／2.41252 ms。同结构和MAC；测量未交错不同权重。 | `R/E46_E49_followup_training/E49/evidence.json`的`times_ms`、`C/run_followup_training.py`、`C/benchmark_inference.py` | 复算通过。时延差的成因未核实。 |
| §2／§6 ResNet-18入口 | 标准入口86.55%；3×3加池化92.525%；去首池化94.65%；13:54→40:52 | 同32×32、60轮、SGD，分别11,181,642／11,173,962／11,173,962参数，37.017／140.187／555.423M MAC。后两组首阶段空间为16²／32²，面积4倍。耗时834.168／2,452.425秒，2.94倍。 | `R/E18_imagenet32_seed42/summary.json`、`R/E18_pool32_seed42/summary.json`、`R/E02_resnet32_seed42/summary.json`、`C/train.py:model_for` | 复算通过。标准入口E18在32×32上，和E14同入口不同分辨率。 |
| §2 E34从零B0 | 保留／关闭原生SE为89.900%／90.625% | 对应E34两组训练第57／60轮，共用32×32、首卷积步幅1、60轮，单种子42。E02为同预算94.65%验证。 | `R/E34_efficient32_seed42/summary.json`、`R/E34_efficient32_no_se_seed42/summary.json`、`R/E33_E34_attention_backbones/scratch_backbones.json` | 复算通过。仅用于此32×32从零训练对照。 |

### 4.2 迁移初始化、消融与多种子结果

| 报告位置 | 报告原值或主张 | 核实数值和口径 | 证据文件 | 状态 |
|---|---|---|---|---|
| §3.1 E12/E13对照E14 | “CIFAR版”冻结8轮，解冻35轮。冻结79.25／26.80，解冻95.40／83.78，60轮随机92.60 | 四个阶段数值正确，83.775%取两位小数为83.78%。E13/E14匹配组均为96×96、标准7×7步幅2加最大池化、SGD、批量64、ImageNet归一化，首8轮冻结骨干和BN，头／骨干峰值LR .02/.001。冻结阶段最佳第3／7轮；解冻阶段最佳第38／43轮。E14全量组为43轮、冻结0、头／骨干LR .05/.025，同尺寸与归一化。 | `R/milestone_E02_E14_E06.json`、`R/E13_transfer_pretrained_seed42/`、`R/E14_transfer_random_seed42/`、`R/E14_transfer_random_all_seed42/`、`02 环境与数据/benchmark.py:build_model` | **需更正**模型称呼及基准轮数。四个阶段权重SHA-256吻合。94.65%属于E02另一路线。 |
| §3.1 E46设置 | 同B0输入尺度×初始化，三种子，12轮，随机组也冻结2轮 | 12份配置仅`seed/input_size/pretrained/weight_sha256`变化。全部使用原生SE、标准B0入口、固定主划分、ImageNet均值[.485,.456,.406]／标准差[.229,.224,.225]、2轮冻结含BN、10轮解冻、批量64、基础增强、CE、AdamW、头.001／骨干.0003、WD .01、迁移余弦。96×96由原32×32插值得到。 | `R/E46_E49_followup_training/{protocol.json,E46/evidence.json,E46/val_predictions.npz}`、`C/run_followup_training.py`、`C/train.py` | 复算通过。冻结随机骨干是控制条件。 |
| §3.1 E46数值 | 均值±SD 53.892±1.217、81.325±.871、78.700±1.256、95.900±.164；交互−10.233 | 配对FP32逐图复算完全相符。放大输入随机／预训练增益+24.808／+14.575 pp，预训练低／高尺寸增益+27.433／+17.200 pp，交互−10.500、−11.275、−8.925 pp。各组约6.69、6.75、11.05、11.41分钟。 | `R/E46_E49_followup_training/E46/{evidence.json,val_predictions.npz}` | 复算通过。可描述边际收益缩小，“表征重叠”属解释假设，插值不新增独立原始信息。 |
| §3.1 表2 E47 | 五骨干各三种子、均值±SD及耗时 | VGG11-BN 95.700/96.050/96.150 →95.967±.236，15.32分；B0 96.050/95.925/95.725 →95.900±.164，11.41分；ResNet-18 95.250/94.950/95.225 →95.142±.166，4.77分；MobileNetV3-Large 95.175/94.950/95.250 →95.125±.156，6.96分；DeiT-Tiny 95.025/94.350/94.600 →94.658±.341，5.82分。VGG比B0多0.067 pp、慢3.915分，参数9,231,114对4,020,358。 | `R/E46_E49_followup_training/E47/{evidence.json,val_predictions.npz}`、`C/transfer_families.py`、`R/E31_transfer_families/evidence.json` | 复算通过。均值名次按这12轮日程，B0为折中，ViT波动原因未隔离。 |
| §3.2 BN／衰减／Dropout | BN首轮57.45/17.23、20轮83.10/81.93，WD .0001最佳86.70 | 日志对应57.450/17.225%、83.100/81.925%；WD 0／.0001／.0005为86.50／86.70／83.10%；Dropout .2／.4为82.175／82.725%。均为同CNN前20轮。 | `R/milestone_E02_E14_E06.json`、`R/E03_*/metrics.csv`、`R/E01_cnn32_seed42/metrics.csv` | 复算通过，精度请按保留位数理解。 |
| §3.2 LR与早停 | 0.05选优、余弦94.65、固定89.50，耐心5停17、省29分、最佳86.50；8/15/25保留57 | 前25轮的峰值LR .01/.05/.1为88.475/88.750/88.225%；余弦/固定 60轮完全吻合。早停回放patience5第17轮触发、最佳第12轮、省1,744.90秒；8、15、25均到60轮、最佳第57轮、节时0。 | `R/E02_resnet32_seed42/metrics.csv`、`R/E05_fixed_seed42/metrics.csv`、`R/E04_*/metrics.csv`、`C/run_training.py:replay_early_stop` | 复算通过。写成回放，0.05为预热峰值，固定组在预热后才固定。 |
| §3.2 B0调度／EMA／AdamW | 96.05/95.60，波动.628→.442 pp，AdamW95.675＞SGD94.250 | 与E36日志相符。EMA在第3–12轮相邻差下降，最佳准确率普通96.05%、EMA96.00%，纠错31／新增33。优化器是两组候选各筛6轮再续优选，不能把95.675当作报告中E31最终AdamW设置的96.05。 | `R/E36_transfer_optimization/{schedules.json,ema.json,optimizers.json}`、E36对应运行日志 | 数值通过，报告宜注明选参范围和EMA的精度取舍。 |
| §3.3 E07／E37增强 | 前25轮82.33、88.75、88.80、88.98；Mixup/RandAugment 96.175，CutMix 96.150／遮挡92.10、擦除92.85 | E07最佳依次82.325、88.750、88.800、88.975%，裁剪88.050、翻转86.750%。E37同位置FP32干净CE 96.050%，12×12基础86.20，擦除92.85、CutMix92.10、Mixup89.625、RandAugment87.90%。 | `R/milestone_E07_E18_E15.json`、`R/E07_*/metrics.csv`、`R/E37_transfer_augmentation/{evidence.json,validation_comparison.csv}`、`C/augmentation_recipes.py` | 已用E37的干净与遮挡logits复算。E07为短程选参，E37为迁移B0。 |
| §3.3 E38／E41损失 | CE96.05，Focal95.60/ECE1.03；平滑三种子+0.250/+0.325/+0.400 pp、ECE均增1.47 | FP32 logits复算平滑增益均值+0.325、样本SD0.075 pp，ECE差均值+1.47465 pp；Focal γ=2，低易样本权重，验证统一CE。Focal只做种子42，三种子优势针对CE。平滑目标为`(1−ε)onehot+ε/10`，每个其他类0.005。 | `R/E38_transfer_losses/{evidence.json,*_val_predictions.npz}`、`R/E41_transfer_loss_repeats/{evidence.json,*_val_predictions.npz}`、`C/train.py:classification_loss` | 复算/记录一致。当前Word 1.47 pp按两位小数取值，吻合。 |
| §3.3 E48双视图 | 96.300、96.450、96.450%; 分歧2.375、1.750、1.550%；时长11.33、21.60、21.65分 | 逐图复算吻合。各用各自校准温度，在相同400个额外视图门控时单视图训练／双监督／KL为96.450/96.675/96.600%；净+6/+9/+6张，相对各自单视图。对称KL为双向`KL`均值，目标端分别`detach`，附加权重0.5。 | `R/E46_E49_followup_training/E48/{val_predictions.npz,evidence.json}`、`C/train.py:process` | 复算通过。仅种子42，机制解释待验证。 |
| §3.4 E33/E35/E43与表3 | CBAM 94.35%及ECA、SE8、PSAFM均差/胜场 | CBAM第56轮94.350%为AMP。FP32配对干净/8/12像素遮挡均差：ECA +.108/+.300/+.233，3胜；SE8 −.067/+.350/+.425，1胜1平；PSAFM +.083/−.308/−.292，1胜1平。SE8 12×12种子差+2.075/+0.225/−1.025、SD1.560 pp，均值最大仍有反向。 | `R/E35_cbam_seed42/summary.json`、`R/E43_attention_repeats/{evidence.json,seed*_predictions.npz}`、`C/attention_modules.py` | 复算通过。注意力位于四个阶段末，与B0的原生SE不同。 |
| §3.4 SE16×擦除 | 验证 +.750/+.250/+.125，测试 +.530/−.210/−.060 pp | 用`100×(a11−a10−a01+a00)`复算。验证均值+.375、SD.331，测试均值+.0867、SD.391。验证最小差等于5个样本的交互净差。测试符号变化，支持对评估集敏感的陈述。 | `R/milestone_E07_E18_E15.json:E10_repeat`、对应12组验证NPZ、`R/E23_official_test/predictions/` | 复算通过。固定权重的集间差异与训练随机性应分开。 |

### 4.3 官方评估、可解释性和推理成本

| 报告位置 | 报告原值或主张 | 核实数值和口径 | 证据文件 | 状态 |
|---|---|---|---|---|
| §4 官方总成绩 | 原三段88.88、四段90.32、随机擦除90.50、43轮预训练94.55 | 对应8,888、9,032、9,050、9,455/10,000。四段相对原三段572纠错／428新增，净144。随机擦除相对四段457／439，净18。预训练标准入口的最佳权重第38轮，“43轮”是训练预算。E02去首池化的32×32从零组官方94.05%。 | `R/E23_official_test/predictions/E01_cnn32_seed42.npz`、`E02_resnet32_seed42.npz`、`E13_transfer_pretrained_seed42.npz`、`R/E26_selected_cnn_test/predictions.npz`、`R/E29_erasing_cnn_test/predictions.npz` | 复算通过。 |
| §4 最终模型 | B0 0.05平滑第12轮95.69%，CE95.52%，134／117，CI[−.14,+.49] pp | E42运行9,569正确，E31对照9,552。官方同图净17张，分层配对重抽样15,000次、种子42得到相同区间。0.17 pp增益应作点估计。 | `R/E42_transfer_loss_official_test/{frozen_protocol.json,official_predictions.npz,official_test.json}`、`R/E31_transfer_families/official_predictions.npz`、`C/test_transfer_loss_candidate.py` | 复算通过。 |
| §3.3／§4／§5.1 概率质量交叉核查 | 平滑可提高准确率、也会推高ECE | E42对E31的官方未校准ECE为3.53467%对2.40498%，NLL为.168657对.174286，逐类别Brier平方差求和后平均为.066086对.072407。固定置信度阈值以上的错误数量可以下降，ECE仍可能上升。三个量反映的现象不同。 | `R/E42_transfer_loss_official_test/official_predictions.npz`、`R/E31_transfer_families/official_predictions.npz`、`C/calibration.py:scores` | 复算通过。不要把E11的温度或E41验证升幅当作E42官方ECE。 |
| §4 表4／图3 | 十类准确率／计数、行真列预测；图3左四段右B0 | 按官方类顺序正确数969、972、958、896、960、918、975、976、983、962，各除以1,000。复建矩阵总数10,000、对角和9,569。右图与平滑版矩阵吻合，左图对应四段E26，猫→狗107。 | `R/E42_transfer_loss_official_test/{official_confusion.csv,official_class_accuracy.csv,official_predictions.npz}`、`R/E32_official_error_review/report_confusion_smoothing.png` | 复算通过。图3为计数标注和行归一化底色。 |
| §4 高置信错分／类别 | 431错、置信度>.90有76、此前193；猫↔狗56/54，汽车↔卡车16/21，猫90.40→89.60 | 431错、76/431=17.63%；对照448错、193个高置信错。`.90`边界无样本故`>`与`≥`计数相同。猫↔狗110/431=25.52%，汽车↔卡车37；按无向类对为前两位。猫判狗60→56，判其他类36→48；狗→猫65→54。 | `R/E42_transfer_loss_official_test/official_predictions.npz`、`R/E31_transfer_families/official_predictions.npz` | 复算通过。图3两模型同时改变骨干、训练与输入，误差下降是整套方案差异。 |
| §4 图4 910／3202 | 两图真类狗，41.1／33.9%，97.7% | 910平滑猫41.0857%、狗33.8547%，CE预测狗64.8217%，属于新增错分；3202两版均预测猫，平滑97.7232%，CE99.9699%。图4两个128×128半图与官方相应32×32图的最近邻放大逐像素相同。 | 官方归档`test_batch`、`R/E42_transfer_loss_official_test/{official_predictions.npz,official_test.json}`、DOCX第4嵌图 | 复算通过。毛色、背景、姿态属于个例观察。 |
| §5.1 图5左E19 | 43轮ResNet T=1.832、ECE 2.41→.74%、NLL .1805→.1438 | E13第38轮，CPU FP32得logits、float64算概率，拟合`val_cal`1000，在`val_select`4000评估。T=1.832365987，15等宽箱复算2.41310→.73691%，NLL .180484→.143786。E44的独立GPU FP32校准T=1.8323299，E44验证ECE 2.423→.720%，和E19有轻微实现/精度差异。 | `R/E19_calibration/{evidence.json,reliability_report.png}`、`C/calibration.py`、`R/E44_final_model_gating/predictions.npz` | ECE复算通过；E19温度/NLL为存档汇总，E19原始校准logits未留。 |
| §5.1 图5右E11 | “组合+标签平滑”T=.76，ECE7.40→1.44% | `E11_combo_seed42`第54轮。32×32 CIFAR入口ResNet-18，四阶段末SE16，随机裁剪+翻转+8×8随机擦除概率.50，标签平滑.10、SGD动量.9、WD .0005、批128、60轮，前5轮预热与余弦。T=.760199635、ECE 7.39937→1.44155%。E44最终B0的T=.793037017，验证ECE 3.76460→1.14412%。 | `R/E19_calibration/evidence.json`、`R/E11_combo_seed42/{config.json,summary.json}`、`C/train.py:prepare_batch`、`R/E44_final_model_gating/{frozen_protocol.json,predictions.npz}` | 图5数值吻合。**需注明E11的架构与平滑系数**，B0温度不可代用。 |
| §5.1 图6 E20扰动 | 狗88→52.75、猫89.25→81.25；R00/R01遮挡77.70→89.20；最强噪声／模糊−2.25／−4.20 pp | CPU FP32在固定4,000选模图、种子20261125共享噪声/遮挡位置。噪声σ.10为30.875→28.625，模糊σ1.5为22.675→18.475，遮挡边长12为77.700→89.200。记录的类准确率可还原整数计数。E45 GPU FP32独立对照为−2.20、−4.20、+11.50 pp，其中噪声略异。 | `R/E20_robustness/{evidence.json,robustness_curves.png,perturbation_preview.npz}`、`C/inference_studies.py`、`R/E45_frequency_robustness/{evidence.json,predictions.npz}` | 记录吻合，E20逐图预测未保存；机制只作假设。 |
| §5.1 E30擦除三种子 | 遮挡+9.725 pp，干净测试+.073 pp | 遮挡逐种子+10.200/+8.675/+10.300，均值+9.725、SD.911；干净测试+.180/−.070/+.110，均值+.07333、SD.129；干净验证+.800/−.425/+.025，均值+.133、SD.620。 | `R/E30_cnn_erasing_repeats/{evidence.json,*/paired_predictions.npz}` | 复算通过。遮挡稳定受益，干净测试幅度小。 |
| §5.2 E21验证门控 | 温度1.832，阈值.80，361额外视图达96.10%，同数随机95.30%–95.48% | E21 CPU记录支持，阈值在≤30%视图预算内按准确率、少视图、较低阈值排序，单视图95.375%，门控与全翻转均96.10%，随机95.300–95.475%。E44的独立GPU验证logits套同一T和.80得到359视图、96.075%，因此不能用这份logits冒充E21原始预测。 | `R/E21_gating/evidence.json`、`C/inference_studies.py:gating`、`R/E44_final_model_gating/predictions.npz` | 记录吻合；E21逐图原始验证分数缺失。 |
| §5.2 表5测试与门控错分 | 94.55／95.12／95.11%，额外0／961／10,000，纠错122/新增65，38.0%比2.0% | E23冻结权重与T、τ一致；E44的同权重官方原图logits与E23逐元素相同。用E44翻转logits按E23规则得到全量9,511、门控9,512，961触发，122/65，净57。原错365/961=37.98%，未触发180/9,039=1.991%。 | `R/E23_official_test/{frozen_protocol.json,evidence.json,predictions/E13_transfer_pretrained_seed42.npz}`、`R/E44_final_model_gating/predictions.npz` | 复算通过。官方随机同预算94.58–94.69%，与验证随机范围分开。 |
| §5.2 表5性能 | 批64中位6.96/9.43/13.73 ms，P90 7.22/15.42/14.28，吞吐9,248/5,938/4,653 | E22 RTX4060 Laptop GPU、每批48次FP32计时。从同一选模验证流取3,072张，正式计时原始数组48批，GPU驻留输入，记录预处理、前向、筛选、融合、同步。以总样本数除以总耗时得到吞吐，不用`64÷中位`。门控实测触发比例9.180%，不同于官方9.61%。P90差1.13822 ms，吞吐约增27.6%。 | `R/E22_inference_cost/evidence.json`原始`times_ms`、`C/benchmark_inference.py` | 数值复算通过。表注需把性能与官方测试的样本来源和单位分开。 |
| §5.2 尾延迟解释 | 动态子批可能解释门控P90上升 | E22未分段。已有E44分段记录，其中ResNet `cal_max`协议的P90为10.781 ms，低于该轮全翻转13.959 ms；B0 `cal_max`为15.413对16.414 ms。E44阈值、数据抽样和采集协议与E22不同。现有结果支持P90排序依实验条件。 | `R/E44_final_model_gating/{latency.json,frozen_protocol.json}`、`C/profile_gating_stages.py` | E22的具体慢批归因未核实。可引用E44为另一协议证据。 |
| §5.3 图7 模型、案例与目标 | 7590仅四段错蛙，39645三组错马，B0为CE | E39对应E25四段、第56轮，E02 CIFAR入口ResNet、第57轮，E31 B0 CE、第12轮，各权重指纹吻合。两个样本都是真实狗，heat目标为真实类logit。图7嵌图哈希与`grad_cam_report.png`完全相同，E40复用这三权重。历史原因记录只显示选择E31作为验证研究中的微调B0，并复用固定权重，未找到为何未改用E42的正式决策记录。 | `C/explain_selected_models.py:MODELS`、`R/E39_selected_model_explanations/{evidence.json,maps_and_occlusion.npz,grad_cam_report.png}`、`R/E40_explanation_robustness/evidence.json` | 复算通过，最终平滑权重归因与选择缘由未核实。 |
| §5.3 100图遮挡与解释方法 | 12×12高热区额外降4.38/2.82/1.95；0–50%渐进2.90/2.68/1.86，配对区间高于零 | 10类各10张。12×12配对差4.38364/2.82379/1.95197 logit分差，比同面积随机位置均值下降更多；约95%区间[3.58,5.25]、[1.98,3.67]、[.99,2.91]。渐进配对面积归一化2.89518/2.68181/1.86283，区间[2.364,3.435]、[2.094,3.247]、[1.314,2.405]。Score-CAM、IG比较固定2图、目标与基准，不能由此推出跨样本机制。 | `R/E39_selected_model_explanations/{maps_and_occlusion.npz,evidence.json}`、`R/E40_explanation_robustness/{attributions_and_deletion.npz,evidence.json}`、`C/explain_robustness.py` | 复算通过。单位为logit分差，非pp。 |
| §6 选型、环境、复现与未来工作 | 四段CNN 91.150／90.32，B0 95.900与95.69；Windows、PyTorch、GPU；交错计时、拒识等改进 | 各结果吻合。训练日志记录PyTorch 2.7.1+cu118与RTX4060 Laptop GPU。README路径可定位代码、协议和结果。E44与E45已提供受控单协议的部分佐证，跨种子蒸馏/一致性及CIFAR-10-C未见对应正式结果。 | `C/README.md`、各`config.json`、`R/E44_final_model_gating/`、`R/E45_frequency_robustness/` | 结论通过。展望保留为未实测事项。 |

## 5. 冻结时序和可追溯边界

| 协议 | 冻结时间（北京时间） | 冻结对象、可核证范围 |
|---|---|---|
| E23 | 11月25日21:45:13 | 主模型E13种子42第38轮，及其它19个模型。冻结E19的1.832365987、E21的0.80、融合和随机种子。预测与验证产物随后写出。`final_evaluation.py`校验协议与权重后评估。 |
| E26、E29 | 11月28日13:23:07、17:31:37 | 分别冻结四段和四段随机擦除。后者按E28验证选第55轮，参考预测指纹归档。 |
| E31 | 11月28日20:20:37 | 五骨干种子42验证比较确定普通CE的B0后，冻结第12轮的种子42权重，随后导出9,552正确的官方预测。 |
| E42 | 11月29日19:03:42 | 选择依据为E41三个种子在验证集对CE均为正，固定42与E31配对，归档E41证据与E31参考协议指纹。随后19:03:47写出平滑模型预测，最终统计文件19:04:29。E42是单视图，评估不使用门控阈值。 |
| E44 | 11月29日23:37:47 | 对E42最终B0和E13分别在校准集拟温度、验证集固定阈值后，再评估官方图。B0验证选择`cal_max`，不确定性`1−max_prob`阈值0.052853（等价最高概率约0.947147），测试额外1,054张、95.96%，全翻转95.96%。固定阈值与每个测试集合排序选10%的探索政策分开。后者用整批测试输入的分数确定触发数量，不用标签，并非固定阈值部署口径。 |

冻结协议、代码调用顺序、保存文件时间和SHA-256链相符。E42发生在此前E23、E26、E29、E31已评估相同官方测试集之后。现有证据支持“每次评估前按各自的验证规则冻结”，无法将该官方测试集称为全项目从未查看过的独立留出集。E44中熵门控在官方图多对1张，也不能据此回选最终门控规则。时间为本机存档时序，未使用外部不可篡改时间戳。

## 6. 图表、交付和口径差异

| 对象 | 证据核对 |
|---|---|
| 图1 | 结构示意中的2×池化与通道数可按`benchmark.py:cnn`验证。结构图片制作稿在工作区`tmp/lab3_report_style/cnn_architecture_insert/四段CNN架构.png`，与嵌图统一尺寸比较，8位RGB平均绝对差为0.068。 |
| 图2、3、5、6 | DOCX嵌图与`cnn_learning_curves/report_curves.png`、`E32_official_error_review/report_confusion_smoothing.png`、`E19_calibration/reliability_report.png`、`E20_robustness/robustness_curves.png`内容匹配。Word重采样导致SHA-256不同，分别以统一尺寸缩略图比较，8位RGB平均绝对差低于0.24。图的源数值另用日志和逐图记录核验。 |
| 图4、7 | 图4由两张官方图最近邻放大逐像素匹配。图7与E39报告图逐字节一致。 |
| 表1–5 | 表1结构/MAC和最佳日志、表2 E47 FP32三种子、表3 E43 FP32配对、表4 E42逐图官方和表5 E22/E23均已按原始源核对。 |
| README与候选ZIP | 正式实验README覆盖训练、权重、数据和评估入口。候选ZIP为早期冻结包，内部Word已落后。当前验收JSON中的Word指纹不一致，旧验收PDF不能证明当前Word页数。审计不更新报告与交付包。 |

## 7. 建议修改与是否需要补测

### 7.1 使用现有记录即可解决

1. **§3.1 E12–E14**改为“96×96标准入口ResNet-18。冻结骨干与BN 8轮，再解冻35轮。匹配对照冻结阶段79.25%／26.80%，解冻阶段95.40%／83.78%。从第1轮全量随机训练的43轮对照为92.60%”。另保留§2的“32×32去首池化、60轮从零训练验证94.65%”。
2. **§2的窄三段**在表1注“GPU AMP选模”。蒸馏处写“复用第58轮同一监督权重，在GPU FP32下89.300%，蒸馏后88.825%”。保留全部数字并标清评估精度。
3. **图5与图7**增加运行ID或配置短注。图5左为E13，右为E11的SE16、0.50擦除、0.10平滑与余弦组合。图7为E25/E02/E31，交叉熵B0的解释只限于E31参考模型。Grad-CAM定义可加ReLU，遮挡结果标logit分差。
4. **表5**加“官方准确率、触发数来自E23，延迟吞吐来自E22选模验证图上的批量64计时”。E44已经有相同两种骨干的固定预算与分段计时，可补一条既有结果或把后续任务具体表述为复测E22原协议。E45已有频带剔除和类别级结果，例如等RMS约.03的去低频／去高频下，加入擦除的相对差分别为+.400／−.600 pp，可作为单种子机制线索。
5. **归档E49区间的统计定义**。按固定键、种子、重抽样次数和原始权重指纹复算区间。一般差值用`100×(corrected−new_errors)/N`。统一使用“验证准确率”“官方测试准确率”和“百分点”。补齐E19/E21缺少逐图历史分数的说明。
6. **更新提交前检查**。在确认正式版本及授权后重新计算验收指纹并核对提交包中文件版本。报告生成脚本、阶段计划表和当前Word是不同层级的工件。验收应基于当前Word与实际提交内容。

### 7.2 只有要支持更强结论时才需新实验

| 待验证结论 | 还需什么和原因 |
|---|---|
| 最终 **E42 0.05平滑权重**与现有CE权重是否有相同热区、遮挡响应 | 直接复用E39/E40图像、层、目标和随机遮挡方案，用E42权重进行配对归因，属于额外推理与梯度测量，既有E31热图不能替代。 |
| E22门控的P90为何比全翻转慢、蒸馏前后相同结构为何时延不同 | 固定GPU、批次、阈值、预热和负载，交错重复并记录筛选、子批、前向、融合和慢批构成。E44有另一协议的分段计时，无法反推E22未采集的阶段时间。无需重训。 |
| 蒸馏净收益、KL一致性带来的门控差异能否跨训练种子复现 | 至少增加配对训练种子，分别调学生容量对应蒸馏权重、温度，并固定验证和翻转预算。现有E48/E49只有种子42，逐图区间不能替代跨训练种子证据。 |
| 随机擦除、架构归纳偏置或尺度效应能否推广到更广扰动/训练预算 | E45可支持其固定条件的差异，跨种子和CIFAR-10-C泛化需独立测试。证明特征重叠、局部偏置为成因，则需明确干预（改变层/频段/配对预训练设置）并预先固定终点。 |
| 平滑0.17 pp改进在新独立数据上是否稳定 | 可用已有E41验证复验加报告测试区间描述现有结论。若要声称稳定官方泛化，需要独立测试样本或预注册独立验证，避免用同一官方集重复挑选。 |

## 附录A 实际训练运行、配置与可追溯产物

学习率为配置值，`头/骨干`仅用于迁移。轮次列为`实跑/计划`。完整运行的最佳验证来自日志及重载AMP预测，短程取日志前缀最优；短程行无可核对的最终`best.pt`。参数和MAC由当前代码、配置、输入尺寸复算。MAC仅计卷积和线性映射，DeiT另计QKV、投影和两次注意力矩阵乘积；不计BN、激活、池化、插值、归一化、概率融合和设备开销。未报告每个运行的官方成绩时，在附录B按评估任务映射已保存官方预测。

| 运行ID | 模型／输入 | 种子／划分 | 批量／轮次 | 优化器／LR／WD | 增强／损失／调度 | 参数／MAC（M） | 最佳轮／验证Top-1 | 记录 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [E01_cnn32_seed42](../../results/E01_cnn32_seed42/config.json) | cnn32 32/64/128／32² | 42／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 288,746／38.635 | 58／89.150% | [摘要](../../results/E01_cnn32_seed42/summary.json) · [日志](../../results/E01_cnn32_seed42/metrics.csv) |
| [E02_resnet32_seed42](../../results/E02_resnet32_seed42/config.json) | resnet32／32² | 42／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 11,173,962／555.423 | 57／94.650% | [摘要](../../results/E02_resnet32_seed42/summary.json) · [日志](../../results/E02_resnet32_seed42/metrics.csv) |
| [E03_decay0_seed42](../../results/E03_decay0_seed42/config.json) | cnn32 32/64/128／32² | 42／20261124 | 128／20/60 | SGD／0.05／0.0 | basic／CE／warmup_cosine | 288,746／38.635 | 20／86.500% | 前缀 · [日志](../../results/E03_decay0_seed42/metrics.csv) |
| [E03_decay1e4_seed42](../../results/E03_decay1e4_seed42/config.json) | cnn32 32/64/128／32² | 42／20261124 | 128／20/60 | SGD／0.05／0.0001 | basic／CE／warmup_cosine | 288,746／38.635 | 20／86.700% | 前缀 · [日志](../../results/E03_decay1e4_seed42/metrics.csv) |
| [E03_drop02_seed42](../../results/E03_drop02_seed42/config.json) | cnn32 32/64/128／32²／Dropout0.2 | 42／20261124 | 128／20/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 288,746／38.635 | 15／82.175% | 前缀 · [日志](../../results/E03_drop02_seed42/metrics.csv) |
| [E03_drop04_seed42](../../results/E03_drop04_seed42/config.json) | cnn32 32/64/128／32²／Dropout0.4 | 42／20261124 | 128／20/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 288,746／38.635 | 19／82.725% | 前缀 · [日志](../../results/E03_drop04_seed42/metrics.csv) |
| [E03_no_bn_seed42](../../results/E03_no_bn_seed42/config.json) | cnn32 32/64/128／32²／无BN | 42／20261124 | 128／20/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 287,850／38.635 | 20／81.925% | 前缀 · [日志](../../results/E03_no_bn_seed42/metrics.csv) |
| [E04_lr0.01_seed42](../../results/E04_lr0.01_seed42/config.json) | resnet32／32² | 42／20261124 | 128／25/60 | SGD／0.01／0.0005 | basic／CE／warmup_cosine | 11,173,962／555.423 | 20／88.475% | 前缀 · [日志](../../results/E04_lr0.01_seed42/metrics.csv) |
| [E04_lr0.1_seed42](../../results/E04_lr0.1_seed42/config.json) | resnet32／32² | 42／20261124 | 128／25/60 | SGD／0.1／0.0005 | basic／CE／warmup_cosine | 11,173,962／555.423 | 22／88.225% | 前缀 · [日志](../../results/E04_lr0.1_seed42/metrics.csv) |
| [E05_fixed_seed42](../../results/E05_fixed_seed42/config.json) | resnet32／32² | 42／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_fixed | 11,173,962／555.423 | 56／89.500% | [摘要](../../results/E05_fixed_seed42/summary.json) · [日志](../../results/E05_fixed_seed42/metrics.csv) |
| [E07_crop_seed42](../../results/E07_crop_seed42/config.json) | resnet32／32² | 42／20261124 | 128／25/60 | SGD／0.05／0.0005 | crop／CE／warmup_cosine | 11,173,962／555.423 | 22／88.050% | 前缀 · [日志](../../results/E07_crop_seed42/metrics.csv) |
| [E07_erase50_seed42](../../results/E07_erase50_seed42/config.json) | resnet32／32² | 42／20261124 | 128／25/60 | SGD／0.05／0.0005 | erase50／CE／warmup_cosine | 11,173,962／555.423 | 18／88.975% | 前缀 · [日志](../../results/E07_erase50_seed42/metrics.csv) |
| [E07_erase_seed42](../../results/E07_erase_seed42/config.json) | resnet32／32² | 42／20261124 | 128／60/60 | SGD／0.05／0.0005 | erase／CE／warmup_cosine | 11,173,962／555.423 | 58／94.725% | [摘要](../../results/E07_erase_seed42/summary.json) · [日志](../../results/E07_erase_seed42/metrics.csv) |
| [E07_flip_seed42](../../results/E07_flip_seed42/config.json) | resnet32／32² | 42／20261124 | 128／25/60 | SGD／0.05／0.0005 | flip／CE／warmup_cosine | 11,173,962／555.423 | 24／86.750% | 前缀 · [日志](../../results/E07_flip_seed42/metrics.csv) |
| [E07_none_seed42](../../results/E07_none_seed42/config.json) | resnet32／32² | 42／20261124 | 128／25/60 | SGD／0.05／0.0005 | none／CE／warmup_cosine | 11,173,962／555.423 | 22／82.325% | 前缀 · [日志](../../results/E07_none_seed42/metrics.csv) |
| [E08_smooth0.05_seed42](../../results/E08_smooth0.05_seed42/config.json) | resnet32／32² | 42／20261124 | 128／25/60 | SGD／0.05／0.0005 | basic／LS0.05／warmup_cosine | 11,173,962／555.423 | 23／89.400% | 前缀 · [日志](../../results/E08_smooth0.05_seed42/metrics.csv) |
| [E08_smooth0.1_seed42](../../results/E08_smooth0.1_seed42/config.json) | resnet32／32² | 42／20261124 | 128／25/60 | SGD／0.05／0.0005 | basic／LS0.1／warmup_cosine | 11,173,962／555.423 | 23／89.425% | 前缀 · [日志](../../results/E08_smooth0.1_seed42/metrics.csv) |
| [E09_R10_seed42](../../results/E09_R10_seed42/config.json) | se32／32² | 42／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 11,218,502／555.466 | 54／94.550% | [摘要](../../results/E09_R10_seed42/summary.json) · [日志](../../results/E09_R10_seed42/metrics.csv) |
| [E09_SE8_seed42](../../results/E09_SE8_seed42/config.json) | se32／32²／r8 | 42／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 11,262,082／555.510 | 60／94.325% | [摘要](../../results/E09_SE8_seed42/summary.json) · [日志](../../results/E09_SE8_seed42/metrics.csv) |
| [E10_R00_seed2026](../../results/E10_R00_seed2026/config.json) | resnet32／32² | 2026／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 11,173,962／555.423 | 57／94.725% | [摘要](../../results/E10_R00_seed2026/summary.json) · [日志](../../results/E10_R00_seed2026/metrics.csv) |
| [E10_R00_seed3407](../../results/E10_R00_seed3407/config.json) | resnet32／32² | 3407／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 11,173,962／555.423 | 60／94.800% | [摘要](../../results/E10_R00_seed3407/summary.json) · [日志](../../results/E10_R00_seed3407/metrics.csv) |
| [E10_R01_seed2026](../../results/E10_R01_seed2026/config.json) | resnet32／32² | 2026／20261124 | 128／60/60 | SGD／0.05／0.0005 | erase／CE／warmup_cosine | 11,173,962／555.423 | 59／94.450% | [摘要](../../results/E10_R01_seed2026/summary.json) · [日志](../../results/E10_R01_seed2026/metrics.csv) |
| [E10_R01_seed3407](../../results/E10_R01_seed3407/config.json) | resnet32／32² | 3407／20261124 | 128／60/60 | SGD／0.05／0.0005 | erase／CE／warmup_cosine | 11,173,962／555.423 | 54／94.800% | [摘要](../../results/E10_R01_seed3407/summary.json) · [日志](../../results/E10_R01_seed3407/metrics.csv) |
| [E10_R10_seed2026](../../results/E10_R10_seed2026/config.json) | se32／32² | 2026／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 11,218,502／555.466 | 60／94.700% | [摘要](../../results/E10_R10_seed2026/summary.json) · [日志](../../results/E10_R10_seed2026/metrics.csv) |
| [E10_R10_seed3407](../../results/E10_R10_seed3407/config.json) | se32／32² | 3407／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 11,218,502／555.466 | 55／94.625% | [摘要](../../results/E10_R10_seed3407/summary.json) · [日志](../../results/E10_R10_seed3407/metrics.csv) |
| [E10_R11_seed2026](../../results/E10_R11_seed2026/config.json) | se32／32² | 2026／20261124 | 128／60/60 | SGD／0.05／0.0005 | erase／CE／warmup_cosine | 11,218,502／555.466 | 57／94.675% | [摘要](../../results/E10_R11_seed2026/summary.json) · [日志](../../results/E10_R11_seed2026/metrics.csv) |
| [E10_R11_seed3407](../../results/E10_R11_seed3407/config.json) | se32／32² | 3407／20261124 | 128／60/60 | SGD／0.05／0.0005 | erase／CE／warmup_cosine | 11,218,502／555.466 | 59／94.750% | [摘要](../../results/E10_R11_seed3407/summary.json) · [日志](../../results/E10_R11_seed3407/metrics.csv) |
| [E10_R11_seed42](../../results/E10_R11_seed42/config.json) | se32／32² | 42／20261124 | 128／60/60 | SGD／0.05／0.0005 | erase／CE／warmup_cosine | 11,218,502／555.466 | 59／95.375% | [摘要](../../results/E10_R11_seed42/summary.json) · [日志](../../results/E10_R11_seed42/metrics.csv) |
| [E11_combo_CE_seed42](../../results/E11_combo_CE_seed42/config.json) | se32／32² | 42／20261124 | 128／60/60 | SGD／0.05／0.0005 | erase50／CE／warmup_cosine | 11,218,502／555.466 | 57／94.950% | [摘要](../../results/E11_combo_CE_seed42/summary.json) · [日志](../../results/E11_combo_CE_seed42/metrics.csv) |
| [E11_combo_fixed_seed42](../../results/E11_combo_fixed_seed42/config.json) | se32／32² | 42／20261124 | 128／60/60 | SGD／0.05／0.0005 | erase50／LS0.1／warmup_fixed | 11,218,502／555.466 | 55／90.100% | [摘要](../../results/E11_combo_fixed_seed42/summary.json) · [日志](../../results/E11_combo_fixed_seed42/metrics.csv) |
| [E11_combo_seed42](../../results/E11_combo_seed42/config.json) | se32／32² | 42／20261124 | 128／60/60 | SGD／0.05／0.0005 | erase50／LS0.1／warmup_cosine | 11,218,502／555.466 | 54／95.075% | [摘要](../../results/E11_combo_seed42/summary.json) · [日志](../../results/E11_combo_seed42/metrics.csv) |
| [E13_transfer_pretrained_seed42](../../results/E13_transfer_pretrained_seed42/config.json) | transfer96／96²／IN／冻结8 | 42／20261124 | 64／43/43 | SGD／0.02/0.001／0.0005 | basic／CE／transfer_cosine | 11,181,642／333.108 | 38／95.400% | [摘要](../../results/E13_transfer_pretrained_seed42/summary.json) · [日志](../../results/E13_transfer_pretrained_seed42/metrics.csv) |
| [E14_transfer_random_all_seed42](../../results/E14_transfer_random_all_seed42/config.json) | transfer96／96²／随机／冻结0 | 42／20261124 | 64／43/43 | SGD／0.05/0.025／0.0005 | basic／CE／transfer_cosine | 11,181,642／333.108 | 43／92.600% | [摘要](../../results/E14_transfer_random_all_seed42/summary.json) · [日志](../../results/E14_transfer_random_all_seed42/metrics.csv) |
| [E14_transfer_random_seed42](../../results/E14_transfer_random_seed42/config.json) | transfer96／96²／随机／冻结8 | 42／20261124 | 64／43/43 | SGD／0.02/0.001／0.0005 | basic／CE／transfer_cosine | 11,181,642／333.108 | 43／83.775% | [摘要](../../results/E14_transfer_random_seed42/summary.json) · [日志](../../results/E14_transfer_random_seed42/metrics.csv) |
| [E15_E01_cnn32_seed42_seed2026](../../results/E15_E01_cnn32_seed42_seed2026/config.json) | cnn32 32/64/128／32² | 2026／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 288,746／38.635 | 56／89.675% | [摘要](../../results/E15_E01_cnn32_seed42_seed2026/summary.json) · [日志](../../results/E15_E01_cnn32_seed42_seed2026/metrics.csv) |
| [E15_E01_cnn32_seed42_seed3407](../../results/E15_E01_cnn32_seed42_seed3407/config.json) | cnn32 32/64/128／32² | 3407／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 288,746／38.635 | 57／89.975% | [摘要](../../results/E15_E01_cnn32_seed42_seed3407/summary.json) · [日志](../../results/E15_E01_cnn32_seed42_seed3407/metrics.csv) |
| [E15_E13_transfer_pretrained_seed42_seed2026](../../results/E15_E13_transfer_pretrained_seed42_seed2026/config.json) | transfer96／96²／IN／冻结8 | 2026／20261124 | 64／43/43 | SGD／0.02/0.001／0.0005 | basic／CE／transfer_cosine | 11,181,642／333.108 | 41／95.250% | [摘要](../../results/E15_E13_transfer_pretrained_seed42_seed2026/summary.json) · [日志](../../results/E15_E13_transfer_pretrained_seed42_seed2026/metrics.csv) |
| [E15_E13_transfer_pretrained_seed42_seed3407](../../results/E15_E13_transfer_pretrained_seed42_seed3407/config.json) | transfer96／96²／IN／冻结8 | 3407／20261124 | 64／43/43 | SGD／0.02/0.001／0.0005 | basic／CE／transfer_cosine | 11,181,642／333.108 | 41／95.325% | [摘要](../../results/E15_E13_transfer_pretrained_seed42_seed3407/summary.json) · [日志](../../results/E15_E13_transfer_pretrained_seed42_seed3407/metrics.csv) |
| [E18_imagenet32_seed42](../../results/E18_imagenet32_seed42/config.json) | resnet32 标准入口／32² | 42／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 11,181,642／37.017 | 56／86.550% | [摘要](../../results/E18_imagenet32_seed42/summary.json) · [日志](../../results/E18_imagenet32_seed42/metrics.csv) |
| [E18_pool32_seed42](../../results/E18_pool32_seed42/config.json) | resnet32 3×3加池化／32² | 42／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 11,173,962／140.187 | 60／92.525% | [摘要](../../results/E18_pool32_seed42/summary.json) · [日志](../../results/E18_pool32_seed42/metrics.csv) |
| [E25_four_stages_seed42](../../results/E25_four_stages_seed42/config.json) | cnn32 32/64/128/128／32² | 42／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 584,170／43.353 | 56／91.150% | [摘要](../../results/E25_four_stages_seed42/summary.json) · [日志](../../results/E25_four_stages_seed42/metrics.csv) |
| [E25_narrow_seed42](../../results/E25_narrow_seed42/config.json) | cnn32 24/48/96／32² | 42／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 162,994／21.898 | 58／89.350% | [摘要](../../results/E25_narrow_seed42/summary.json) · [日志](../../results/E25_narrow_seed42/metrics.csv) |
| [E25_two_stages_seed42](../../results/E25_two_stages_seed42/config.json) | cnn32 32/128／32² | 42／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 196,330／57.509 | 54／85.725% | [摘要](../../results/E25_two_stages_seed42/summary.json) · [日志](../../results/E25_two_stages_seed42/metrics.csv) |
| [E25_wide_seed42](../../results/E25_wide_seed42/config.json) | cnn32 48/96/192／32² | 42／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 647,386／86.264 | 58／91.325% | [摘要](../../results/E25_wide_seed42/summary.json) · [日志](../../results/E25_wide_seed42/metrics.csv) |
| [E27_split20261125_baseline_seed42](../../results/E27_split20261125_baseline_seed42/config.json) | cnn32 32/64/128／32² | 42／20261125 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 288,746／38.635 | 59／89.425% | [摘要](../../results/E27_split20261125_baseline_seed42/summary.json) · [日志](../../results/E27_split20261125_baseline_seed42/metrics.csv) |
| [E27_split20261125_four_stages_seed42](../../results/E27_split20261125_four_stages_seed42/config.json) | cnn32 32/64/128/128／32² | 42／20261125 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 584,170／43.353 | 59／90.550% | [摘要](../../results/E27_split20261125_four_stages_seed42/summary.json) · [日志](../../results/E27_split20261125_four_stages_seed42/metrics.csv) |
| [E27_split20261125_wide_seed42](../../results/E27_split20261125_wide_seed42/config.json) | cnn32 48/96/192／32² | 42／20261125 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 647,386／86.264 | 57／91.125% | [摘要](../../results/E27_split20261125_wide_seed42/summary.json) · [日志](../../results/E27_split20261125_wide_seed42/metrics.csv) |
| [E27_split20261126_baseline_seed42](../../results/E27_split20261126_baseline_seed42/config.json) | cnn32 32/64/128／32² | 42／20261126 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 288,746／38.635 | 55／90.000% | [摘要](../../results/E27_split20261126_baseline_seed42/summary.json) · [日志](../../results/E27_split20261126_baseline_seed42/metrics.csv) |
| [E27_split20261126_four_stages_seed42](../../results/E27_split20261126_four_stages_seed42/config.json) | cnn32 32/64/128/128／32² | 42／20261126 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 584,170／43.353 | 53／91.400% | [摘要](../../results/E27_split20261126_four_stages_seed42/summary.json) · [日志](../../results/E27_split20261126_four_stages_seed42/metrics.csv) |
| [E27_split20261126_wide_seed42](../../results/E27_split20261126_wide_seed42/config.json) | cnn32 48/96/192／32² | 42／20261126 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 647,386／86.264 | 59／91.200% | [摘要](../../results/E27_split20261126_wide_seed42/summary.json) · [日志](../../results/E27_split20261126_wide_seed42/metrics.csv) |
| [E28_erase_seed42](../../results/E28_erase_seed42/config.json) | cnn32 32/64/128/128／32² | 42／20261124 | 128／60/60 | SGD／0.05／0.0005 | erase／CE／warmup_cosine | 584,170／43.353 | 55／91.950% | [摘要](../../results/E28_erase_seed42/summary.json) · [日志](../../results/E28_erase_seed42/metrics.csv) |
| [E28_low_decay_erase_seed42](../../results/E28_low_decay_erase_seed42/config.json) | cnn32 32/64/128/128／32² | 42／20261124 | 128／60/60 | SGD／0.05／0.0001 | erase／CE／warmup_cosine | 584,170／43.353 | 57／91.825% | [摘要](../../results/E28_low_decay_erase_seed42/summary.json) · [日志](../../results/E28_low_decay_erase_seed42/metrics.csv) |
| [E28_low_decay_seed42](../../results/E28_low_decay_seed42/config.json) | cnn32 32/64/128/128／32² | 42／20261124 | 128／60/60 | SGD／0.05／0.0001 | basic／CE／warmup_cosine | 584,170／43.353 | 55／91.175% | [摘要](../../results/E28_low_decay_seed42/summary.json) · [日志](../../results/E28_low_decay_seed42/metrics.csv) |
| [E30_basic_seed2026](../../results/E30_basic_seed2026/config.json) | cnn32 32/64/128/128／32² | 2026／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 584,170／43.353 | 60／91.900% | [摘要](../../results/E30_basic_seed2026/summary.json) · [日志](../../results/E30_basic_seed2026/metrics.csv) |
| [E30_basic_seed3407](../../results/E30_basic_seed3407/config.json) | cnn32 32/64/128/128／32² | 3407／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 584,170／43.353 | 59／91.650% | [摘要](../../results/E30_basic_seed3407/summary.json) · [日志](../../results/E30_basic_seed3407/metrics.csv) |
| [E30_erase_seed2026](../../results/E30_erase_seed2026/config.json) | cnn32 32/64/128/128／32² | 2026／20261124 | 128／60/60 | SGD／0.05／0.0005 | erase／CE／warmup_cosine | 584,170／43.353 | 58／91.475% | [摘要](../../results/E30_erase_seed2026/summary.json) · [日志](../../results/E30_erase_seed2026/metrics.csv) |
| [E30_erase_seed3407](../../results/E30_erase_seed3407/config.json) | cnn32 32/64/128/128／32² | 3407／20261124 | 128／60/60 | SGD／0.05／0.0005 | erase／CE／warmup_cosine | 584,170／43.353 | 59／91.675% | [摘要](../../results/E30_erase_seed3407/summary.json) · [日志](../../results/E30_erase_seed3407/metrics.csv) |
| [E31_deit_tiny_seed42](../../results/E31_deit_tiny_seed42/config.json) | deit_tiny／96²／IN／冻结2 | 42／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE／transfer_cosine | 5,495,626／208.030 | 12／95.025% | [摘要](../../results/E31_deit_tiny_seed42/summary.json) · [日志](../../results/E31_deit_tiny_seed42/metrics.csv) |
| [E31_efficientnet_b0_seed42](../../results/E31_efficientnet_b0_seed42/config.json) | efficientnet_b0／96²／IN／冻结2 | 42／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE／transfer_cosine | 4,020,358／71.154 | 12／96.050% | [摘要](../../results/E31_efficientnet_b0_seed42/summary.json) · [日志](../../results/E31_efficientnet_b0_seed42/metrics.csv) |
| [E31_mobilenet_v3_large_seed42](../../results/E31_mobilenet_v3_large_seed42/config.json) | mobilenet_v3_large／96²／IN／冻结2 | 42／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE／transfer_cosine | 4,214,842／41.793 | 11／95.150% | [摘要](../../results/E31_mobilenet_v3_large_seed42/summary.json) · [日志](../../results/E31_mobilenet_v3_large_seed42/metrics.csv) |
| [E31_resnet18_seed42](../../results/E31_resnet18_seed42/config.json) | resnet18／96²／IN／冻结2 | 42／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE／transfer_cosine | 11,181,642／333.108 | 12／95.225% | [摘要](../../results/E31_resnet18_seed42/summary.json) · [日志](../../results/E31_resnet18_seed42/metrics.csv) |
| [E31_vgg11_bn_seed42](../../results/E31_vgg11_bn_seed42/config.json) | vgg11_bn／96²／IN／冻结2 | 42／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE／transfer_cosine | 9,231,114／1374.885 | 11／95.700% | [摘要](../../results/E31_vgg11_bn_seed42/summary.json) · [日志](../../results/E31_vgg11_bn_seed42/metrics.csv) |
| [E33_SE8_seed2026](../../results/E33_SE8_seed2026/config.json) | se32／32²／r8 | 2026／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 11,262,082／555.510 | 60／94.825% | [摘要](../../results/E33_SE8_seed2026/summary.json) · [日志](../../results/E33_SE8_seed2026/metrics.csv) |
| [E33_SE8_seed3407](../../results/E33_SE8_seed3407/config.json) | se32／32²／r8 | 3407／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 11,262,082／555.510 | 58／94.800% | [摘要](../../results/E33_SE8_seed3407/summary.json) · [日志](../../results/E33_SE8_seed3407/metrics.csv) |
| [E34_efficient32_no_se_seed42](../../results/E34_efficient32_no_se_seed42/config.json) | efficient32_no_se／32² | 42／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 3,383,818／31.352 | 60／90.625% | [摘要](../../results/E34_efficient32_no_se_seed42/summary.json) · [日志](../../results/E34_efficient32_no_se_seed42/metrics.csv) |
| [E34_efficient32_seed42](../../results/E34_efficient32_seed42/config.json) | efficient32／32² | 42／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 4,020,358／31.979 | 57／89.900% | [摘要](../../results/E34_efficient32_seed42/summary.json) · [日志](../../results/E34_efficient32_seed42/metrics.csv) |
| [E35_cbam_seed42](../../results/E35_cbam_seed42/config.json) | cbam32／32² | 42／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 11,218,894／555.643 | 56／94.350% | [摘要](../../results/E35_cbam_seed42/summary.json) · [日志](../../results/E35_cbam_seed42/metrics.csv) |
| [E35_eca_seed42](../../results/E35_eca_seed42/config.json) | eca32／32² | 42／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 11,173,980／555.427 | 56／94.750% | [摘要](../../results/E35_eca_seed42/summary.json) · [日志](../../results/E35_eca_seed42/metrics.csv) |
| [E36_adamw_lr0005_seed42](../../results/E36_adamw_lr0005_seed42/config.json) | efficientnet_b0／96²／IN／冻结2 | 42／20261124 | 64／12/12 | AdamW／0.0005/0.00015／0.01 | basic／CE／transfer_cosine | 4,020,358／71.154 | 12／95.675% | [摘要](../../results/E36_adamw_lr0005_seed42/summary.json) · [日志](../../results/E36_adamw_lr0005_seed42/metrics.csv) |
| [E36_ema_seed42](../../results/E36_ema_seed42/config.json) | efficientnet_b0／96²／IN／冻结2 | 42／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE + EMA0.995／transfer_cosine | 4,020,358／71.154 | 12／96.050% | [摘要](../../results/E36_ema_seed42/summary.json) · [日志](../../results/E36_ema_seed42/metrics.csv) |
| [E36_plateau_seed42](../../results/E36_plateau_seed42/config.json) | efficientnet_b0／96²／IN／冻结2 | 42／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE／transfer_plateau | 4,020,358／71.154 | 10／95.600% | [摘要](../../results/E36_plateau_seed42/summary.json) · [日志](../../results/E36_plateau_seed42/metrics.csv) |
| [E36_sgd_lr01_seed42](../../results/E36_sgd_lr01_seed42/config.json) | efficientnet_b0／96²／IN／冻结2 | 42／20261124 | 64／12/12 | SGD／0.01/0.003／0.01 | basic／CE／transfer_cosine | 4,020,358／71.154 | 12／94.250% | [摘要](../../results/E36_sgd_lr01_seed42/summary.json) · [日志](../../results/E36_sgd_lr01_seed42/metrics.csv) |
| [E36_sgd_lr02_seed42](../../results/E36_sgd_lr02_seed42/config.json) | efficientnet_b0／96²／IN／冻结2 | 42／20261124 | 64／6/12 | SGD／0.02/0.006／0.01 | basic／CE／transfer_cosine | 4,020,358／71.154 | 3／89.050% | 前缀 · [日志](../../results/E36_sgd_lr02_seed42/metrics.csv) |
| [E37_cutmix_seed42](../../results/E37_cutmix_seed42/config.json) | efficientnet_b0／96²／IN／冻结2 | 42／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | cutmix／CE／transfer_cosine | 4,020,358／71.154 | 12／96.150% | [摘要](../../results/E37_cutmix_seed42/summary.json) · [日志](../../results/E37_cutmix_seed42/metrics.csv) |
| [E37_erase_seed42](../../results/E37_erase_seed42/config.json) | efficientnet_b0／96²／IN／冻结2 | 42／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | erase／CE／transfer_cosine | 4,020,358／71.154 | 12／95.525% | [摘要](../../results/E37_erase_seed42/summary.json) · [日志](../../results/E37_erase_seed42/metrics.csv) |
| [E37_mixup_seed42](../../results/E37_mixup_seed42/config.json) | efficientnet_b0／96²／IN／冻结2 | 42／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | mixup／CE／transfer_cosine | 4,020,358／71.154 | 12／96.225% | [摘要](../../results/E37_mixup_seed42/summary.json) · [日志](../../results/E37_mixup_seed42/metrics.csv) |
| [E37_randaugment_seed42](../../results/E37_randaugment_seed42/config.json) | efficientnet_b0／96²／IN／冻结2 | 42／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | randaugment／CE／transfer_cosine | 4,020,358／71.154 | 12／96.175% | [摘要](../../results/E37_randaugment_seed42/summary.json) · [日志](../../results/E37_randaugment_seed42/metrics.csv) |
| [E38_focal2_seed42](../../results/E38_focal2_seed42/config.json) | efficientnet_b0／96²／IN／冻结2 | 42／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／Focal γ2.0／transfer_cosine | 4,020,358／71.154 | 12／95.600% | [摘要](../../results/E38_focal2_seed42/summary.json) · [日志](../../results/E38_focal2_seed42/metrics.csv) |
| [E38_smoothing005_seed42](../../results/E38_smoothing005_seed42/config.json) | efficientnet_b0／96²／IN／冻结2 | 42／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／LS0.05／transfer_cosine | 4,020,358／71.154 | 12／96.375% | [摘要](../../results/E38_smoothing005_seed42/summary.json) · [日志](../../results/E38_smoothing005_seed42/metrics.csv) |
| [E41_ce_seed2026](../../results/E41_ce_seed2026/config.json) | efficientnet_b0／96²／IN／冻结2 | 2026／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE／transfer_cosine | 4,020,358／71.154 | 11／95.925% | [摘要](../../results/E41_ce_seed2026/summary.json) · [日志](../../results/E41_ce_seed2026/metrics.csv) |
| [E41_ce_seed3407](../../results/E41_ce_seed3407/config.json) | efficientnet_b0／96²／IN／冻结2 | 3407／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE／transfer_cosine | 4,020,358／71.154 | 10／95.700% | [摘要](../../results/E41_ce_seed3407/summary.json) · [日志](../../results/E41_ce_seed3407/metrics.csv) |
| [E41_smoothing005_seed2026](../../results/E41_smoothing005_seed2026/config.json) | efficientnet_b0／96²／IN／冻结2 | 2026／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／LS0.05／transfer_cosine | 4,020,358／71.154 | 11／96.225% | [摘要](../../results/E41_smoothing005_seed2026/summary.json) · [日志](../../results/E41_smoothing005_seed2026/metrics.csv) |
| [E41_smoothing005_seed3407](../../results/E41_smoothing005_seed3407/config.json) | efficientnet_b0／96²／IN／冻结2 | 3407／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／LS0.05／transfer_cosine | 4,020,358／71.154 | 12／96.100% | [摘要](../../results/E41_smoothing005_seed3407/summary.json) · [日志](../../results/E41_smoothing005_seed3407/metrics.csv) |
| [E43_eca_seed2026](../../results/E43_eca_seed2026/config.json) | eca32／32² | 2026／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 11,173,980／555.427 | 55／94.850% | [摘要](../../results/E43_eca_seed2026/summary.json) · [日志](../../results/E43_eca_seed2026/metrics.csv) |
| [E43_eca_seed3407](../../results/E43_eca_seed3407/config.json) | eca32／32² | 3407／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 11,173,980／555.427 | 57／94.900% | [摘要](../../results/E43_eca_seed3407/summary.json) · [日志](../../results/E43_eca_seed3407/metrics.csv) |
| [E43_psafm_seed2026](../../results/E43_psafm_seed2026/config.json) | psafm32／32² | 2026／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 11,173,962／555.423 | 60／94.600% | [摘要](../../results/E43_psafm_seed2026/summary.json) · [日志](../../results/E43_psafm_seed2026/metrics.csv) |
| [E43_psafm_seed3407](../../results/E43_psafm_seed3407/config.json) | psafm32／32² | 3407／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 11,173,962／555.423 | 57／94.800% | [摘要](../../results/E43_psafm_seed3407/summary.json) · [日志](../../results/E43_psafm_seed3407/metrics.csv) |
| [E43_psafm_seed42](../../results/E43_psafm_seed42/config.json) | psafm32／32² | 42／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE／warmup_cosine | 11,173,962／555.423 | 52／95.025% | [摘要](../../results/E43_psafm_seed42/summary.json) · [日志](../../results/E43_psafm_seed42/metrics.csv) |
| [E46_b0_32_imagenet_seed2026](../../results/E46_b0_32_imagenet_seed2026/config.json) | efficientnet_b0／32²／IN／冻结2 | 2026／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE／transfer_cosine | 4,020,358／8.475 | 11／80.350% | [摘要](../../results/E46_b0_32_imagenet_seed2026/summary.json) · [日志](../../results/E46_b0_32_imagenet_seed2026/metrics.csv) |
| [E46_b0_32_imagenet_seed3407](../../results/E46_b0_32_imagenet_seed3407/config.json) | efficientnet_b0／32²／IN／冻结2 | 3407／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE／transfer_cosine | 4,020,358／8.475 | 12／81.625% | [摘要](../../results/E46_b0_32_imagenet_seed3407/summary.json) · [日志](../../results/E46_b0_32_imagenet_seed3407/metrics.csv) |
| [E46_b0_32_imagenet_seed42](../../results/E46_b0_32_imagenet_seed42/config.json) | efficientnet_b0／32²／IN／冻结2 | 42／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE／transfer_cosine | 4,020,358／8.475 | 12／81.950% | [摘要](../../results/E46_b0_32_imagenet_seed42/summary.json) · [日志](../../results/E46_b0_32_imagenet_seed42/metrics.csv) |
| [E46_b0_32_random_seed2026](../../results/E46_b0_32_random_seed2026/config.json) | efficientnet_b0／32²／随机／冻结2 | 2026／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE／transfer_cosine | 4,020,358／8.475 | 12／52.425% | [摘要](../../results/E46_b0_32_random_seed2026/summary.json) · [日志](../../results/E46_b0_32_random_seed2026/metrics.csv) |
| [E46_b0_32_random_seed3407](../../results/E46_b0_32_random_seed3407/config.json) | efficientnet_b0／32²／随机／冻结2 | 3407／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE／transfer_cosine | 4,020,358／8.475 | 12／54.175% | [摘要](../../results/E46_b0_32_random_seed3407/summary.json) · [日志](../../results/E46_b0_32_random_seed3407/metrics.csv) |
| [E46_b0_32_random_seed42](../../results/E46_b0_32_random_seed42/config.json) | efficientnet_b0／32²／随机／冻结2 | 42／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE／transfer_cosine | 4,020,358／8.475 | 12／54.900% | [摘要](../../results/E46_b0_32_random_seed42/summary.json) · [日志](../../results/E46_b0_32_random_seed42/metrics.csv) |
| [E46_b0_96_random_seed2026](../../results/E46_b0_96_random_seed2026/config.json) | efficientnet_b0／96²／随机／冻结2 | 2026／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE／transfer_cosine | 4,020,358／71.154 | 12／79.400% | [摘要](../../results/E46_b0_96_random_seed2026/summary.json) · [日志](../../results/E46_b0_96_random_seed2026/metrics.csv) |
| [E46_b0_96_random_seed3407](../../results/E46_b0_96_random_seed3407/config.json) | efficientnet_b0／96²／随机／冻结2 | 3407／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE／transfer_cosine | 4,020,358／71.154 | 11／77.225% | [摘要](../../results/E46_b0_96_random_seed3407/summary.json) · [日志](../../results/E46_b0_96_random_seed3407/metrics.csv) |
| [E46_b0_96_random_seed42](../../results/E46_b0_96_random_seed42/config.json) | efficientnet_b0／96²／随机／冻结2 | 42／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE／transfer_cosine | 4,020,358／71.154 | 12／79.400% | [摘要](../../results/E46_b0_96_random_seed42/summary.json) · [日志](../../results/E46_b0_96_random_seed42/metrics.csv) |
| [E47_deit_tiny_seed2026](../../results/E47_deit_tiny_seed2026/config.json) | deit_tiny／96²／IN／冻结2 | 2026／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE／transfer_cosine | 5,495,626／208.030 | 11／94.350% | [摘要](../../results/E47_deit_tiny_seed2026/summary.json) · [日志](../../results/E47_deit_tiny_seed2026/metrics.csv) |
| [E47_deit_tiny_seed3407](../../results/E47_deit_tiny_seed3407/config.json) | deit_tiny／96²／IN／冻结2 | 3407／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE／transfer_cosine | 5,495,626／208.030 | 10／94.600% | [摘要](../../results/E47_deit_tiny_seed3407/summary.json) · [日志](../../results/E47_deit_tiny_seed3407/metrics.csv) |
| [E47_mobilenet_v3_large_seed2026](../../results/E47_mobilenet_v3_large_seed2026/config.json) | mobilenet_v3_large／96²／IN／冻结2 | 2026／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE／transfer_cosine | 4,214,842／41.793 | 11／95.000% | [摘要](../../results/E47_mobilenet_v3_large_seed2026/summary.json) · [日志](../../results/E47_mobilenet_v3_large_seed2026/metrics.csv) |
| [E47_mobilenet_v3_large_seed3407](../../results/E47_mobilenet_v3_large_seed3407/config.json) | mobilenet_v3_large／96²／IN／冻结2 | 3407／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE／transfer_cosine | 4,214,842／41.793 | 12／95.250% | [摘要](../../results/E47_mobilenet_v3_large_seed3407/summary.json) · [日志](../../results/E47_mobilenet_v3_large_seed3407/metrics.csv) |
| [E47_resnet18_seed2026](../../results/E47_resnet18_seed2026/config.json) | resnet18／96²／IN／冻结2 | 2026／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE／transfer_cosine | 11,181,642／333.108 | 12／94.950% | [摘要](../../results/E47_resnet18_seed2026/summary.json) · [日志](../../results/E47_resnet18_seed2026/metrics.csv) |
| [E47_resnet18_seed3407](../../results/E47_resnet18_seed3407/config.json) | resnet18／96²／IN／冻结2 | 3407／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE／transfer_cosine | 11,181,642／333.108 | 10／95.225% | [摘要](../../results/E47_resnet18_seed3407/summary.json) · [日志](../../results/E47_resnet18_seed3407/metrics.csv) |
| [E47_vgg11_bn_seed2026](../../results/E47_vgg11_bn_seed2026/config.json) | vgg11_bn／96²／IN／冻结2 | 2026／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE／transfer_cosine | 9,231,114／1374.885 | 12／96.050% | [摘要](../../results/E47_vgg11_bn_seed2026/summary.json) · [日志](../../results/E47_vgg11_bn_seed2026/metrics.csv) |
| [E47_vgg11_bn_seed3407](../../results/E47_vgg11_bn_seed3407/config.json) | vgg11_bn／96²／IN／冻结2 | 3407／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／CE／transfer_cosine | 9,231,114／1374.885 | 12／96.150% | [摘要](../../results/E47_vgg11_bn_seed3407/summary.json) · [日志](../../results/E47_vgg11_bn_seed3407/metrics.csv) |
| [E48_two_view_consistency_seed42](../../results/E48_two_view_consistency_seed42/config.json) | efficientnet_b0／96²／IN／冻结2 | 42／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／LS0.05 + 双视图 + KL0.5／transfer_cosine | 4,020,358／71.154 | 12／96.450% | [摘要](../../results/E48_two_view_consistency_seed42/summary.json) · [日志](../../results/E48_two_view_consistency_seed42/metrics.csv) |
| [E48_two_view_supervised_seed42](../../results/E48_two_view_supervised_seed42/config.json) | efficientnet_b0／96²／IN／冻结2 | 42／20261124 | 64／12/12 | AdamW／0.001/0.0003／0.01 | basic／LS0.05 + 双视图／transfer_cosine | 4,020,358／71.154 | 12／96.475% | [摘要](../../results/E48_two_view_supervised_seed42/summary.json) · [日志](../../results/E48_two_view_supervised_seed42/metrics.csv) |
| [E49_four_stage_distilled_seed42](../../results/E49_four_stage_distilled_seed42/config.json) | cnn32 32/64/128/128／32² | 42／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE + KD T4/α.5／warmup_cosine | 584,170／43.353 | 57／91.950% | [摘要](../../results/E49_four_stage_distilled_seed42/summary.json) · [日志](../../results/E49_four_stage_distilled_seed42/metrics.csv) |
| [E49_narrow_three_stage_distilled_seed42](../../results/E49_narrow_three_stage_distilled_seed42/config.json) | cnn32 24/48/96／32² | 42／20261124 | 128／60/60 | SGD／0.05／0.0005 | basic／CE + KD T4/α.5／warmup_cosine | 162,994／21.898 | 58／88.825% | [摘要](../../results/E49_narrow_three_stage_distilled_seed42/summary.json) · [日志](../../results/E49_narrow_three_stage_distilled_seed42/metrics.csv) |

## 附录B 已保存官方单视图逐图预测索引

| 评估对象或归档 | 正确数 | 单视图Top-1 | 逐图记录 |
| --- | --- | --- | --- |
| E31_transfer_families | 9,552/10,000 | 95.52% | [NPZ](../../results/E31_transfer_families/official_predictions.npz) |
| E42_transfer_loss_official_test | 9,569/10,000 | 95.69% | [NPZ](../../results/E42_transfer_loss_official_test/official_predictions.npz) |
| E01_cnn32_seed42 | 8,888/10,000 | 88.88% | [NPZ](../../results/E23_official_test/predictions/E01_cnn32_seed42.npz) |
| E02_resnet32_seed42 | 9,405/10,000 | 94.05% | [NPZ](../../results/E23_official_test/predictions/E02_resnet32_seed42.npz) |
| E07_erase_seed42 | 9,379/10,000 | 93.79% | [NPZ](../../results/E23_official_test/predictions/E07_erase_seed42.npz) |
| E09_R10_seed42 | 9,351/10,000 | 93.51% | [NPZ](../../results/E23_official_test/predictions/E09_R10_seed42.npz) |
| E10_R00_seed2026 | 9,387/10,000 | 93.87% | [NPZ](../../results/E23_official_test/predictions/E10_R00_seed2026.npz) |
| E10_R00_seed3407 | 9,384/10,000 | 93.84% | [NPZ](../../results/E23_official_test/predictions/E10_R00_seed3407.npz) |
| E10_R01_seed2026 | 9,376/10,000 | 93.76% | [NPZ](../../results/E23_official_test/predictions/E10_R01_seed2026.npz) |
| E10_R01_seed3407 | 9,380/10,000 | 93.80% | [NPZ](../../results/E23_official_test/predictions/E10_R01_seed3407.npz) |
| E10_R10_seed2026 | 9,406/10,000 | 94.06% | [NPZ](../../results/E23_official_test/predictions/E10_R10_seed2026.npz) |
| E10_R10_seed3407 | 9,373/10,000 | 93.73% | [NPZ](../../results/E23_official_test/predictions/E10_R10_seed3407.npz) |
| E10_R11_seed2026 | 9,374/10,000 | 93.74% | [NPZ](../../results/E23_official_test/predictions/E10_R11_seed2026.npz) |
| E10_R11_seed3407 | 9,363/10,000 | 93.63% | [NPZ](../../results/E23_official_test/predictions/E10_R11_seed3407.npz) |
| E10_R11_seed42 | 9,378/10,000 | 93.78% | [NPZ](../../results/E23_official_test/predictions/E10_R11_seed42.npz) |
| E11_combo_CE_seed42 | 9,371/10,000 | 93.71% | [NPZ](../../results/E23_official_test/predictions/E11_combo_CE_seed42.npz) |
| E11_combo_seed42 | 9,396/10,000 | 93.96% | [NPZ](../../results/E23_official_test/predictions/E11_combo_seed42.npz) |
| E13_transfer_pretrained_seed42 | 9,455/10,000 | 94.55% | [NPZ](../../results/E23_official_test/predictions/E13_transfer_pretrained_seed42.npz) |
| E15_E01_cnn32_seed42_seed2026 | 8,852/10,000 | 88.52% | [NPZ](../../results/E23_official_test/predictions/E15_E01_cnn32_seed42_seed2026.npz) |
| E15_E01_cnn32_seed42_seed3407 | 8,855/10,000 | 88.55% | [NPZ](../../results/E23_official_test/predictions/E15_E01_cnn32_seed42_seed3407.npz) |
| E15_E13_transfer_pretrained_seed42_seed2026 | 9,476/10,000 | 94.76% | [NPZ](../../results/E23_official_test/predictions/E15_E13_transfer_pretrained_seed42_seed2026.npz) |
| E15_E13_transfer_pretrained_seed42_seed3407 | 9,472/10,000 | 94.72% | [NPZ](../../results/E23_official_test/predictions/E15_E13_transfer_pretrained_seed42_seed3407.npz) |
| E26_selected_cnn_test | 9,032/10,000 | 90.32% | [NPZ](../../results/E26_selected_cnn_test/predictions.npz) |
| E29_erasing_cnn_test | 9,050/10,000 | 90.50% | [NPZ](../../results/E29_erasing_cnn_test/predictions.npz) |

E30的种子2026、3407和42配对预测另见`R/E30_cnn_erasing_repeats/<seed>/paired_predictions.npz`。E44的门控策略逐图预测及触发掩码见`R/E44_final_model_gating/predictions.npz`，完整策略表见同目录`official_summary.csv`。附录B中的数值基于对应保存的logits，未把当前缺少官方预测的训练候选赋予测试分数。

## 附录C 关键档案指纹

| 文件 | SHA-256 |
| --- | --- |
| 划分20261124 · [JSON](../../data/cifar10_split_v1.json) | `ae8be7ba2678d276c527513843addf1199241ff984f3ea32156fbd2122fe270f` |
| 划分20261125 · [JSON](../../results/E27_cnn_split_repeats/20261125/cifar10_split_v1.json) | `a29d1d0f6eb645ac38f9718844862863ade167ac9b4cb9340d7bac93e2ebe1e8` |
| 划分20261126 · [JSON](../../results/E27_cnn_split_repeats/20261126/cifar10_split_v1.json) | `f8adf602266facf69bb88a0e34ebef8944aa12770992c902cbf07bb88bbf4f42` |
| CIFAR-10官方归档 | `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce` |
| deit_tiny_patch16_224-a1311bcf.pth（历史路径 `03%20%E5%88%9D%E6%9C%9F%E5%AF%B9%E6%AF%94/weights/deit_tiny_patch16_224-a1311bcf.pth`） | `a1311bcf4f24e3c95adaa75535db67bc4412d95535b98f7c1dfd1164dda41c97` |
| efficientnet_b0_rwightman-7f5810bc.pth（历史路径 `03%20%E5%88%9D%E6%9C%9F%E5%AF%B9%E6%AF%94/weights/efficientnet_b0_rwightman-7f5810bc.pth`） | `7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934` |
| mobilenet_v3_large-8738ca79.pth（历史路径 `03%20%E5%88%9D%E6%9C%9F%E5%AF%B9%E6%AF%94/weights/mobilenet_v3_large-8738ca79.pth`） | `8738ca797c879b547d18bbd15da5736ff2557b2036a9af72225393ca61759a04` |
| resnet18-f37072fd.pth（历史路径 `03%20%E5%88%9D%E6%9C%9F%E5%AF%B9%E6%AF%94/weights/resnet18-f37072fd.pth`） | `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` |
| vgg11_bn-6002323d.pth（历史路径 `03%20%E5%88%9D%E6%9C%9F%E5%AF%B9%E6%AF%94/weights/vgg11_bn-6002323d.pth`） | `6002323d9413ae02f657473d3ecbbd7f86ee496b8a0dc8dc6140a639a0fcf13d` |
| [E23_official_test/frozen_protocol.json](../../results/E23_official_test/frozen_protocol.json) | `41fa67c11956645a7dadd11208f0578f2b489b3731d5fe0c3d3fc82f08d531d7` |
| [E26_selected_cnn_test/frozen_protocol.json](../../results/E26_selected_cnn_test/frozen_protocol.json) | `5f435de98d65cb526fe0b3c863ba9522c3c227f7ce85fd4c3f36d4ea86c2530f` |
| [E29_erasing_cnn_test/frozen_protocol.json](../../results/E29_erasing_cnn_test/frozen_protocol.json) | `a268e44f040a5e0493c6ab43cff64632759e258db004c0d31733d1348de1a8ee` |
| [E31_transfer_families/frozen_protocol.json](../../results/E31_transfer_families/frozen_protocol.json) | `32d6f01ef501cf83561ac937df6ce01c5d6339e7844d32c1a579cd8c188307c6` |
| [E42_transfer_loss_official_test/frozen_protocol.json](../../results/E42_transfer_loss_official_test/frozen_protocol.json) | `80fde73ec7152bb82ea2e53298d5c24114a3454dfe92d46c116be3104e06c6ca` |
| [E44_final_model_gating/frozen_protocol.json](../../results/E44_final_model_gating/frozen_protocol.json) | `c49c4fdb1d41fe52edcf2d43965898b8187be49894214c7d8a66ce0f9e3fc921` |
| [E30_cnn_erasing_repeats/2026/frozen_protocol.json](../../results/E30_cnn_erasing_repeats/2026/frozen_protocol.json) | `8a3a707f324cae619a26bbcb2b2649fd2bc5bc2ccaf0e63d5415aa95f0babd32` |
| [E30_cnn_erasing_repeats/3407/frozen_protocol.json](../../results/E30_cnn_erasing_repeats/3407/frozen_protocol.json) | `1d2dfb7d7c535cf42bc4ec95d7e3dfab9c6b1d5274db98670c65d973f859af66` |
| [E30_cnn_erasing_repeats/42/frozen_protocol.json](../../results/E30_cnn_erasing_repeats/42/frozen_protocol.json) | `4ab0701d35471df6b7a8e9c005da4689a1175a56d2bed1459058bcda26fc933c` |
