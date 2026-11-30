# CIFAR-10公式与代码索引

记下标i为图像，k为类别，y为真实类，z为10维logits，p为概率，q为训练标签分布，n为样本数，pp为百分点。统计比例乘100后为百分率，对比例的差再乘100得pp。下面的路径和函数均可在项目中定位。

## 1 CNN、骨干与训练算子

| 定义 | 公式及实现口径 | 实验与代码 |
|---|---|---|
| 局部卷积 | 输出通道o在坐标(h,w)的响应为 Σ(c,u,v) W[o,c,u,v]X[c,h+u,w+v]。同一W复用所有位置。四段模型核3×3、步幅1、填充1、无偏置。 | E25、E27，[cnn](../experiments/training_optimization/benchmark.py#L15) |
| BN、ReLU、池化 | BN(x)=γ(x−μ)/√(σ²+ε)+β，训练统计汇集同通道N×H×W，推理读运行统计。若卷积加常量b，则(x+b)−E(x+b)=x−E(x)。ReLU=max(x,0)，池化为2×2局部最大值，步幅2。 | E03、E25，[cnn](../experiments/training_optimization/benchmark.py#L15)、[model_for](../src/training/train.py#L199) |
| GAP、线性映射 | g_c=(1/HW)Σ(h,w)X[c,h,w]，z=Wg+b。GAP头参数128×10+10。Flatten同一2×2网格时参数512×10+10。 | E25，[cnn](../experiments/training_optimization/benchmark.py#L15) |
| 参数与MAC | 普通无偏卷积P=k²C_inC_out，按单图计M=H_outW_outP。若分g组，用P=k²C_inC_out/g；带偏置P再加C_out，MAC仍只乘卷积核权重。BN仿射P=2C_out，线性P=C_inC_out+C_out，M=C_inC_out。E25累计584,170参数、43,353,344 MAC。 | E25，[architecture_cost](../experiments/cnn_design/compare_cnn_designs.py#L24) |
| 残差 | y=F(x)+S(x)，标准块在和上用ReLU。对和的梯度含∂S/∂x，维度一致S(x)=x，另有投影捷径。 | E02、E13、E18，[build_model](../experiments/training_optimization/benchmark.py#L37)、[model_for](../src/training/train.py#L199)、[transfer_families](../src/models/transfer_families.py) |
| MBConv、注意力缩放 | MBConv主要用逐点扩展、逐通道卷积、SE、逐点投影，维度匹配时加残差。逐通道卷积空间核参数约k²C，普通卷积等宽为k²C²。EfficientNet家族以α^φ、β^φ、γ^φ协调深度、宽度和分辨率，近似约束αβ²γ²≈2。E46只改输入尺度与初始化。 | E31、E42、E46，[transfer_families](../src/models/transfer_families.py)、[EfficientNet论文](https://proceedings.mlr.press/v97/tan19a.html) |
| DeiT块与注意力 | 块线性投影并加位置编码，单头Attention(Q,K,V)=softmax(QKᵀ/√d_k)V。E47 Patch16，96×96下36个图块加类标记，位置网格插值。 | E47，[transfer_families](../src/models/transfer_families.py) |
| SGD＋动量 | g_t=∇L(w_{t−1})+λw_{t−1}，首个动量缓冲v₁=g₁，其后v_t=μv_{t−1}+g_t，w_t=w_{t−1}−η_tv_t。项目μ=.9，E25/E02 λ=.0005。 | E03–E06、E25，[训练优化器](../src/training/train.py#L476) |
| AdamW | m_t=β₁m_{t−1}+(1−β₁)g_t，v_t=β₂v_{t−1}+(1−β₂)g_t²，分别除1−β₁^t、1−β₂^t，w_t=(1−η_tλ)w_{t−1}−η_t m̂_t/(√v̂_t+ε)。g_t为损失梯度。 | E31、E42、E46、E47，[训练优化器](../src/training/train.py#L476) |
| Warmup、固定与余弦 | e为1起始轮，W为预热轮，E为总轮，η₀为峰值。e≤W时η=η₀e/W；其后η=η₀[.1+.9(1+cos π·(e−W)/(E−W))/2]。固定候选预热后一直η₀。 | E04、E05、E25，[epoch_lr](../src/training/train.py#L190) |
| 迁移学习率 | e≤F时骨干LR=0、BN等冻结，头为η_head。解冻段两组各用自己的初始η乘[.1+.9(1+cos π·(e−F−1)/max(1,E−F−1))/2]。F=0全量组从首轮共同更新。 | E13、E14、E31、E42、E46，[set_transfer_schedule](../src/training/train.py#L292) |
| 最佳权重、停滞回放 | 对每轮最大化字典序(验证准确率,−验证CE,−轮次)。早停耐心P以连续P轮无字典序改善为停点，E06只遍历既有历史，不更改日程。 | E06及训练权重选择，[rank_key与回放](../experiments/training_optimization/run_training.py#L49)、[训练循环](../src/training/train.py#L520) |
| EMA | 首次复制w₁，其后w̄_t=.995w̄_{t−1}+.005w_t。训练步后更新并使用buffers，独立用平均权重验证。 | E36，[训练步](../src/training/train.py#L148)、[EMA构造](../src/training/train.py#L486) |
| Dropout | 使用伯努利掩码m并计算x′=mx/(1−p)，推理直接用x。设置在GAP后线性头前。 | E03，[model_for](../src/training/train.py#L228) |
| 图像归一化与擦除 | 浮点p=x_uint8/255，z=(p−μ_c)/σ_c。擦除窗口在原尺寸填μ_c，归一化后的内部像素为0，后续放大可混合边界像素。 | E07、E25、E28、E30、E37，[prepare_batch](../src/training/train.py#L245) |
| Mixup、CutMix、RandAugment | Mixup以λ∼Beta(α,α)同时混x与q。CutMix q′=λ′q₁+(1−λ′)q₂，λ′=1−实际替换面积/(HW)。α=.2/.5，每批p=.5。RandAugment在原图上用2操作、强度5档。 | E37，[augmentation_recipes](../src/data/augmentation_recipes.py)、[训练调用](../src/training/train.py#L113) |
| SE | a=GAP(X)，g=σ(W₂·ReLU(W₁a))，X′=X⊙g，瓶颈通道为C/r。本项目阶段末接入，EfficientNet原生层的位置按骨干定义。 | E10、E33、E34，[SE](../experiments/training_optimization/benchmark.py#L27)、[model_for](../src/training/train.py#L199) |
| ECA、CBAM | ECA为σ(Conv1d(GAP(X)))通道门，奇核k=int((log₂C+1)/2)按位或1。CBAM通道门为σ(MLP(GAP(X))+MLP(GMP(X)))，空间门用乘过通道门的特征在通道维的均值、最大值拼接后做7×7卷积和sigmoid。 | E35/E43，[注意力实现](../src/models/attention_modules.py#L8) |
| PSAFM | 令f=4X，d²=(f−mean_HW(f))²，s²=Σ_HW d²/max(HW−1,1)。输出f·tanh(d²/[4(s²+10⁻⁴)]+.5)，半精度输入用FP32算统计再转回。 | E43，[PSAFM](../src/models/attention_modules.py#L37) |

## 2 损失、概率与阈值

| 定义 | 公式及实现口径 | 实验与代码 |
|---|---|---|
| Softmax、CE | p_k=exp(z_k)/Σ_jexp(z_j)，CE(q,p)=−Σ_k q_k ln p_k，batch取均值，硬标签化简为−ln p_y。 | E25、E31，[classification_loss](../src/training/train.py#L98) |
| 标签平滑 | q_k=(1−ε)·1[k=y]+ε/K，训练ε=.05时K=10、q_y=.955、q_{k≠y}=.005。验证权重排序仍用普通CE。 | E38、E41、E42，[classification_loss](../src/training/train.py#L98) |
| Focal | L=−(1−p_y)^γln p_y，无类别权重，γ=2。实现先算逐样本CE，再用−expm1(−CE)稳定求1−p_y。 | E38，[classification_loss](../src/training/train.py#L98) |
| 双视图监督与KL | L=.5[CE(q,p)+CE(q,p_flip)]+κ·.5[KL(sg(p_flip)‖p)+KL(sg(p)‖p_flip)]，sg为目标分支停止梯度，κ=.5，q为.05平滑。KL(a‖b)=Σa ln(a/b)，对样本求平均。 | E48，[process](../src/training/train.py#L106) |
| 知识蒸馏 | L=(1−α)CE(y,p_s)+αT²KL(sg(p_t(T))‖p_s(T))，α=.5，T=4，T²=16，batchmean。教师E42最终标签平滑B0，学生E49四段或窄三段。 | E49，[process](../src/training/train.py#L106)、[E49记录](../results/E46_E49_followup_training/E49/evidence.json) |
| 温度缩放 | p(T)=softmax(z/T)，T*=argmin_{T>0} (−Σ ln p_{i,y_i}(T))/n_cal。对log T∈[−4,4]做55步三分搜索。E51用独立1,000图。 | E19、E44、E51，[fit_temperature](../experiments/calibration/calibration.py#L20)、[E51冻结](../results/E50_E52_final_model_followup/E51/E51_FROZEN_PROTOCOL.json) |
| Top-1及置信度 | 预测=argmax_k p_k，正确指示a_i=1[预测=y_i]，整体Accuracy=Σ a_i/n。置信c_i=max p_{i,k}。逐类准确率只以该真实类样本为分母。 | E23、E42、E51，[E51 metrics](../experiments/calibration/run_e51.py#L34) |
| ECE | b_i=min(⌊B c_i⌋,B−1)，ECE=Σ_b(n_b/n)·abs(mean_b(c)−mean_b(a))，空箱贡献0；B=15，敏感性B=10、20、30。 | E51，[reliability](../experiments/calibration/run_e51.py#L23) |
| NLL、Brier | NLL=−Σ_i ln p_{i,y_i}/n；Brier=Σ_iΣ_k(p_{i,k}−1[k=y_i])²/n，类维求和。 | E51，[metrics](../experiments/calibration/run_e51.py#L34) |
| 固定阈值的高置信错误 | H={i:c_i≥.90}。高置信错误数Σ_H(1−a_i)，覆盖率为abs(H)/n，该组错率为Σ_H(1−a_i)/abs(H)。 | E51，[metrics](../experiments/calibration/run_e51.py#L34) |
| 选择性风险与AURC | 置信从高到低稳定排序取i₁,…,iₙ，Coverage(k)=k/n，Risk(k)=Σ_{j≤k}(1−a_{i_j})/k。AURC=(1/n)Σ_{k=1}ⁿRisk(k)，每个前缀参与。 | E51，[metrics](../experiments/calibration/run_e51.py#L34) |
| 不确定度与门控 | u_max=1−c，u_entropy=−Σp_k ln p_k，u_margin=1−(p₍₁₎−p₍₂₎)，组合是max法与间隔法的平均。验证τ=(u₍₄₀₀₎+u₍₄₀₁₎)/2（降序）。最终u采用cal_max，m=1[u≥τ]。 | E44，[uncertainty及验证阈值](../experiments/efficient_inference/compare_final_gating.py#L21) |
| TTA概率、视图数 | p_out=(1−m)p_ori+m(p_ori+p_flip)/2；V_extra=Σm，V_total=n+Σm。相对全翻转总视图节省=(2n−V_total)/(2n)，官测44.73%。 | E44/E52，[evaluation](../experiments/efficient_inference/compare_final_gating.py#L48)、[E52 infer](../experiments/efficient_inference/run_e52.py#L21) |
| 吞吐、延迟与分段 | 批大小b_j、同步墙钟t_j（秒）得吞吐Σb_j/Σt_j。中位/P90/P95为批时延50/90/95分位。GPU事件、主机阶段与同步墙钟独立统计。 | E52，[timed_run及latency_summary](../experiments/efficient_inference/run_e52.py#L61) |

## 3 归因、干预与统计

| 定义 | 公式及实现口径 | 实验与代码 |
|---|---|---|
| Grad-CAM | α_k=(1/HW)Σ(h,w) ∂z_y/∂A_{k,h,w}，L=ReLU(Σ_kα_kA_k)，对L双线性插值到32×32，逐图减最小值再除极差，下界保护分母。真类logit为目标，E50取B0末端特征层。 | E39/E40/E50，[grad_cam](../experiments/explainability/explain_selected_models.py#L39) |
| Pearson与IoU | r=Σ_j(a_j−ā)(b_j−b̄)/√[Σ_j(a_j−ā)²·Σ_j(b_j−b̄)²]。分别取各热图前⌈.2×1,024⌉=205个像素，IoU=交集个数/并集个数。稳定行序打破并列，常量图对缺测。 | E50，[归因与重合实现](../experiments/explainability/run_e50.py)、[协议](../results/E50_E52_final_model_followup/E50/E50_FROZEN_PROTOCOL.json) |
| logit分差与热区干预 | m(z,y)=z_y−max_{k≠y} z_k。d_hot=m_clean−m_hot，d_rand为8个同面积随机窗降幅的均值，d_extra=d_hot−d_rand。每个遮挡输入重新找最高竞争类。 | E39/E50，[margin、occlusion_audit](../experiments/explainability/explain_selected_models.py#L33) |
| 渐进遮挡 | 16个8×8地块按热量排序，遮挡面积分数为[0,1,2,4,6,8,12,16]/16。每个面积计算热序与共享随机序的额外降幅D(a)，再取trapz_{a≤.5}(D(a),a)/.5。 | E40/E50，[deletion_audit](../experiments/explainability/explain_robustness.py#L107) |
| logit尺度核查 | s=√[(1/K)Σ_k(z_clean,k−mean(z_clean))²]，所有同图同模型遮挡分差均以干净s作分母，s≤10⁻⁸时缺测。抵消共同的正比例缩放。 | E50，[逐图分差与归一化](../experiments/explainability/run_e50.py#L160) |
| 析因交互 | 二因素四臂结果A₀₀,A₀₁,A₁₀,A₁₁。交互= A₁₁−A₁₀−A₀₁+A₀₀。因素1的边际均效应=[(A₁₀−A₀₀)+(A₁₁−A₀₁)]/2，另一个类似。各训练种子独立求差再汇总。 | E10/E46/E51，[统计表](audit/STATISTICAL_SUMMARY.csv)、[E51 contrasts](../experiments/calibration/run_e51.py#L15) |
| 样本标准差、配对 | d̄=(Σ_s d_s)/S，s_d=√[Σ_s(d_s−d̄)²/(S−1)]。同种子对照与同图配对是两种取样层。 | E27、E41、E43、E46、E47，[科学审查复算](audit/recompute_scientific_review.py)、[统计表](audit/STATISTICAL_SUMMARY.csv) |
| 纠错及新增 | 纠错数n₀₁=Σ1[a_base=0且a_candidate=1]，新增数n₁₀=Σ1[a_base=1且a_candidate=0]，效应为100(n₀₁−n₁₀)/n pp。 | E42/E44/E48/E49，[审查](audit/SCIENTIFIC_REVIEW.md) |
| 逐图Bootstrap | 每次有放回抽图索引，两臂或四臂共用。分层时各真实类按原样本量抽。每次重新聚合指标（ECE重新按抽样聚合箱内差），在效应分布取2.5%和97.5%线性分位。 | E50 10,000次、E51 5,000次，种子20261130；E49主复算10,000次不分层，种子20261125。[E50](../results/E50_E52_final_model_followup/E50/E50_FROZEN_PROTOCOL.json) · [E51](../experiments/calibration/run_e51.py#L52) · [E49复算来源](audit/SCIENTIFIC_REVIEW.md) |
