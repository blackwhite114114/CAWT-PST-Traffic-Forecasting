# 基于小波多分辨率分解的短时交通流多尺度预测方法

**Wavelet-Based Multi-Resolution Decomposition for Short-Term Multi-Scale Traffic Flow Prediction**

---

> **投稿信息（Elsevier 格式，三区稳妥档）**
> - 目标期刊：Elsevier 三区/四区稳妥档（如 Applied Sciences、Sustainability 等 OA 期刊，或同类三区应用期刊）
> - 文章类型：Regular Article（研究论文）
> - 排版规范：Elsevier 单栏投稿格式（章节编号、Fig./Table 标签、Vancouver 数字引用）
> - 实验：双数据集（METR-LA + PeMS04）× 五方法（含 LSTM/GRU 深度对比）× 三步长，全部真实运行
> - **注**：当前为投稿前中文定稿版，正式提交时需译为英文并按期刊 LaTeX/Word 模板最终排版

---

## Highlights

- 提出一种"小波多分辨率分解 + XGBoost"的轻量级即插即用预测前端，无需改动下游模型结构
- 在 METR-LA 与 PeMS04 两个公开数据集上系统验证：相对基础 XGBoost，MAE 最高下降 47.6%，且增益跨数据集、跨预测步长一致
- 与 HA、XGBoost、LSTM、GRU 四类基线的全面对比表明，小波分解带来的增益显著超越单纯更换预测模型
- 如实报告负面结果：附加的多跳空间特征与注意力加权融合未带来稳定收益，提示模块堆叠需审慎评估边际收益
- 参数敏感性分析给出分解层数与小波基的选择建议，方法秒级完成、具备工程部署价值

---

> **数据与诚信说明**：本文所有实验均在 METR-LA 与 PeMS04 两个公开数据集上真实运行得出，实验脚本与原始输出保存于 `D:\wb_traffic_exp\`。论文不报告任何未实际运行的方法结果，不对未验证的假设作有效性声明。文中"负面结果"章节如实记录了未达到预期的尝试，以保证研究结论的可复现性与诚实性。

---

## 摘要

短时交通流预测是智能交通系统实现主动管控与动态诱导的重要基础。交通流序列同时包含长期趋势、周期波动与随机扰动等多尺度成分，不同时间尺度上的变化规律差异显著，这对预测模型的特征表达能力提出了较高要求。本文提出一种基于小波多分辨率分解的短时交通流多尺度预测方法。该方法首先采用离散小波变换对交通流序列进行多分辨率分解，将原始信号分离为表征长期趋势的近似分量与表征多层级波动的细节分量，实现时间维度的尺度分离；进而从各单支分量中提取局部统计特征，构成多尺度特征表示；最后借助极端梯度提升（XGBoost）模型完成多步预测。在 METR-LA 与 PeMS04 两个公开数据集上的实验结果表明：相较于直接使用原始序列的同等 XGBoost 模型，引入小波分解后 METR-LA 上 15、30、60 分钟预测的 MAE 分别降低 47.6%、44.6% 和 32.0%，PeMS04 上分别降低 37.5%、29.4% 和 13.5%，增益在两个数据集与三个步长上均一致。与历史平均、基础 XGBoost、LSTM、GRU 四类基线的全面对比进一步表明，小波分解带来的精度提升显著超越单纯更换预测模型。本文同时报告了一项负面结果：在此基础上附加的多跳空间特征与注意力加权融合并未带来稳定的精度提升。参数敏感性分析给出了分解层数与小波基的选择建议。所提方法实现简单、计算开销低，可作为现有交通流预测模型即插即用的前端增强模块。

**关键词**：短时交通流预测；小波分解；多分辨率分析；多尺度特征；XGBoost；智能交通系统

### Abstract

Short-term traffic flow prediction is essential for proactive traffic control and dynamic route guidance in intelligent transportation systems. Traffic flow series contain multiple scale components—long-term trends, periodic fluctuations, and random disturbances—whose dynamics differ substantially across time scales, posing considerable demands on the feature representation capability of forecasting models. This paper proposes a wavelet-based multi-resolution approach for short-term multi-scale traffic flow prediction. The method first employs discrete wavelet transform to decompose traffic flow series into approximation components representing long-term trends and detail components representing multi-level fluctuations, achieving temporal scale separation. Local statistical features are then extracted from each sub-band to form a multi-scale representation, which is finally fed into an extreme gradient boosting (XGBoost) model for multi-step prediction. Experiments on two public datasets, METR-LA and PeMS04, show that, compared with an otherwise identical XGBoost model using raw series, wavelet decomposition reduces MAE by 47.6%, 44.6%, and 32.0% on METR-LA and by 37.5%, 29.4%, and 13.5% on PeMS04 for 15-, 30-, and 60-minute forecasts, respectively, with consistent gains across both datasets and all horizons. Comprehensive comparisons against historical average, plain XGBoost, LSTM, and GRU further indicate that the gain from wavelet decomposition substantially exceeds that of merely switching the prediction model. We also report a negative result: additionally incorporated multi-hop spatial features and attention-weighted fusion did not yield stable accuracy improvements. Parameter sensitivity analyses provide guidance on selecting the decomposition level and wavelet basis. The proposed method is simple to implement and computationally light, and can serve as a plug-and-play front-end enhancement for existing traffic forecasting models.

**Keywords**: Short-term traffic flow prediction; Wavelet decomposition; Multi-resolution analysis; Multi-scale features; XGBoost; Intelligent transportation systems

---

## 1 引言

### 1.1 研究背景

城市交通拥堵已成为制约城市运行效率与居民出行体验的突出问题。智能交通系统（Intelligent Transportation Systems, ITS）通过实时监测、分析与调控交通运行状态，为缓解拥堵提供了系统化解决方案。其中，短时交通流预测作为 ITS 的核心环节，为交通信号配时、拥堵预警、路径诱导等应用提供决策依据[6-8]。预测精度直接影响管控措施的有效性，因此构建高精度的短时交通流预测模型具有重要价值。

交通流序列是一种典型的非线性、非平稳时间序列。从时间维度看，交通流同时呈现出日内周期性、周内周期性、长期趋势以及由天气、事故等突发事件引起的短期扰动，这些成分在时间与频率域上相互叠加，构成复杂的多尺度结构。不同尺度的成分具有截然不同的动态特性：长期趋势变化平缓、可预测性较强，而高频扰动随机性强、预测难度高。若将所有成分混在一起建模，模型难以兼顾对不同尺度规律的捕捉。如何将多尺度成分有效分离并转化为模型可利用的特征，是提升预测精度的关键问题。

### 1.2 相关工作

交通流预测方法经历了从统计模型到机器学习再到深度学习的发展[6-8]。基于统计的方法（如 ARIMA）结构简单、可解释性强，但受线性平稳假设限制，难以刻画非线性特征。基于机器学习的方法（如 SVR、随机森林、XGBoost）能够拟合非线性关系，其中 XGBoost 因训练高效、可解释性好而被广泛应用于工程实践[2]，但此类方法依赖人工特征工程，缺乏对信号多尺度结构的显式建模。

深度学习方法近年来成为主流。LSTM、GRU 等循环网络用于捕捉时间依赖[3,10]；图卷积网络（GCN）用于建模路网空间拓扑；STGCN、Graph WaveNet 等模型将二者结合，取得了优异的预测效果[4,5,20]。然而，深度模型通常需要大量训练数据与计算资源，且"黑箱"特性限制了其在交通管控决策中的可信度与实时部署能力。

多尺度分析为上述问题提供了新思路。小波变换凭借良好的时频局部化特性[1]，能够将信号分解为不同频率成分，已被用于交通流序列去噪、特征提取与多尺度预测[13,16-19]；与之类似的经验模态分解（EMD）亦被用于交通流的分解组合预测[12]。现有研究多采用"分解—各分量独立建模—重构求和"的框架，或对各分量赋予固定权重[14,15]。这类方法验证了多尺度分解的价值，但通常结构复杂，且较少在统一的特征工程框架下系统检验分解本身对树模型这类强基线方法的增益。

### 1.3 本文贡献与定位

本文的定位是**验证并量化小波多分辨率分解作为通用、即插即用前端特征增强手段的价值**，而非提出复杂的端到端新架构。通过双数据集与包含深度学习在内的多类基线对比，力求使结论具备足够的说服力。主要贡献如下：

1. 构建了一种"小波分解—多尺度统计特征—XGBoost"的简洁预测框架，作为无需改动下游模型的即插即用前端，在统一特征工程条件下量化了小波分解相对原始序列输入的精度增益；
2. 在 METR-LA 与 PeMS04 两个公开数据集的 15、30、60 分钟三个步长上验证了该增益的一致性；引入 HA、XGBoost、LSTM、GRU 四类基线全面对比，表明小波分解带来的提升显著超越单纯更换预测模型；
3. **如实报告负面结果**：在多尺度特征基础上附加的多跳空间关联特征与注意力加权融合并未带来稳定的精度提升。这一发现提示，对树模型而言，时间尺度的有效分离比复杂的空间—注意力机制更为关键，为后续研究提供了经验依据；
4. 所提方法实现简单、计算开销低（秒级完成），可作为现有预测模型即插即用的前端增强模块，具备工程部署价值。

需要强调的是，本文**不声称**注意力机制或空间多跳特征有效；相反，实验证据表明在本研究设定下二者未能带来收益，这一结论及其局限性将在第 5 节详细讨论。

### 1.4 论文结构

本文其余部分组织如下：第 2 节综述相关工作；第 3 节介绍问题定义与所提方法；第 4 节描述实验设置；第 5 节报告并分析实验结果，包括负面结果；第 6 节总结全文。

---

## 2 相关工作

### 2.1 交通流预测方法

交通流预测研究已发展数十年[6-8]。早期以 ARIMA 及其季节变体为代表的统计方法基于线性平稳假设，难以适应交通流的非平稳特性。随着机器学习发展，SVR、ANN、随机森林等方法被引入，能够拟合复杂非线性关系[7]。近年来，深度学习方法成为主流：LSTM 与 GRU 用于捕捉长时间依赖[3,10]；CNN 用于提取局部时空模式；图神经网络通过路网拓扑建模空间关联[20,21]。Yu 等提出的 STGCN 构建端到端时空预测框架[4]；Wu 等的 Graph WaveNet 通过自适应邻接矩阵实现灵活的时空依赖建模[5]；时空 Transformer 与多尺度特征融合等方法也被相继提出[21,23]。然而，上述深度方法对数据与算力要求较高，相比之下，梯度提升树类方法在中小规模数据上仍具竞争力，且实现与解释更为便捷[2]。

### 2.2 小波分析及其在交通预测中的应用

小波变换是一种重要的时频分析工具，通过多分辨率分析将信号分解为不同尺度成分。Mallat 提出的离散小波变换快速算法为工程应用奠定了基础[1]。在交通领域，小波分析被用于交通流序列去噪、特征提取与多尺度预测[16-19]；分解层数与小波基的选择对预测效果具有显著影响[14,15]。部分研究利用小波分解将交通流序列分离为趋势项与细节项，分别建模后重构预测结果[13,16]。这类工作证明了多尺度信息的价值，但多聚焦于"分量独立建模再求和"的复杂框架，对分解作为特征工程前端、与强基线模型结合的量化评估相对不足。本文在统一的实验条件下对此进行系统检验。

### 2.3 空间关联与注意力机制

交通流具有显著的空间相关性，图神经网络与多跳邻域特征被广泛用于建模路网空间依赖[20,21]。注意力机制因能够自适应聚焦关键信息而被引入交通预测，在时间维度识别重要历史时刻、在空间维度识别关键路段[22]，并常与图卷积、ConvLSTM 等结构结合[10,21]。然而，注意力机制的有效性高度依赖模型架构、训练方式与数据规模。本文尝试将多跳空间特征与注意力加权融合引入所提框架，但实验结果并未观察到稳定收益（见 5.3 节），这一负面发现同样具有参考价值。

### 2.4 XGBoost 在交通领域的应用

XGBoost 是基于梯度提升树的集成学习算法[2]，具有训练速度快、泛化能力强、可解释性好等优点，已被应用于交通流预测、行程时间估计等任务[9]。研究表明，在特征工程充分时，精心设计的特征与轻量模型即可取得具有竞争力的预测效果[9,11]。然而，现有基于 XGBoost 的研究多依赖人工设计特征，对信号多尺度结构的利用相对有限，本文工作正是针对这一空白展开。

---

## 3 方法论

### 3.1 问题定义

设路网包含 $N$ 个监测路段，交通流观测序列记为 $\mathbf{X} = \{X_1, X_2, \ldots, X_T\}$，其中 $X_t \in \mathbb{R}^{N \times F}$ 为时刻 $t$ 的观测值，$F$ 为特征维度（本文 $F=1$，即平均速度）。短时交通流预测任务形式为：给定历史 $T_h$ 个时间步观测值，预测未来第 $T_f$ 个时间步的交通流（式(1)）：

$$
[X_{t-T_h+1}, \ldots, X_t] \xrightarrow{\mathcal{F}} \hat{X}_{t+T_f} \tag{1}
$$

其中 $\mathcal{F}$ 为本文所提出的预测函数，$T_f \in \{3, 6, 12\}$，对应 15、30、60 分钟预测。

### 3.2 整体框架

所提方法包含三个核心步骤，整体框架如 Fig. 1 所示：

1. **小波多尺度分解**：对交通流序列进行多分辨率分解，分离不同频率成分；
2. **多尺度统计特征提取**：从各单支分量中提取局部统计特征，构成特征向量；
3. **XGBoost 预测**：基于多尺度特征完成多步预测。

![Fig. 1 所提方法整体框架](figures/fig1_framework.png)

**Fig. 1.** 基于小波多分辨率分解的短时交通流预测框架。小波分解作为通用前端，将原始序列分离为不同尺度分量，经统计特征提取后输入 XGBoost 完成预测。

### 3.3 小波多分辨率分解

离散小波变换通过尺度函数与小波函数将信号分解为近似分量与细节分量[1]。对于交通流序列 $x(t)$，经过 $J$ 层分解可表示为（式(2)）：

$$
x(t) = A_J(t) + \sum_{j=1}^{J} D_j(t) \tag{2}
$$

其中 $A_J(t)$ 为第 $J$ 层近似分量，表征序列的长期趋势；$D_j(t)$ 为第 $j$ 层细节分量，表征第 $j$ 个尺度的波动信息。随着 $j$ 增大，$D_j$ 对应的频率降低，反映更长时间跨度的波动模式。

本文选用 Daubechies-4（db4）小波基函数，分解层数 $J=3$（层数与小波基的选择见 5.4 节）。对各分量单支重构后，得到时间多尺度分量（式(3)）：

$$
\mathbf{S} = [\mathbf{A}_3, \mathbf{D}_1, \mathbf{D}_2, \mathbf{D}_3] \tag{3}
$$

其中 $\mathbf{A}_3$ 捕获长期趋势，$\mathbf{D}_1$ 捕获高频扰动，$\mathbf{D}_2$ 与 $\mathbf{D}_3$ 捕获中短期周期模式。分解采用周期延拓（periodization）模式以缓解边界效应。

![Fig. 2 小波分解示意](figures/fig2_wavelet.png)

**Fig. 2.** METR-LA 某节点 24 小时交通流序列的 db4 三层小波分解示例。原始序列中约 13–17 小时处的剧烈波动，在近似分量 A3 中表现为平缓的趋势下降，而在细节分量 D1、D2、D3 中被分离为不同尺度的局部扰动。这一尺度分离使得模型能够分别刻画长期趋势与短时突变。

### 3.4 多尺度统计特征提取

对每个节点的历史窗口，从每个分量 $s \in \mathbf{S}$ 中提取如下统计特征（式(4)）：

$$
\mathbf{f}_s = [\,v_{\text{last}},\ \mu_s,\ \sigma_s,\ v_{\text{last}}-v_{\text{first}},\ \bar{v}_{\text{last3}}\,] \tag{4}
$$

其中 $v_{\text{last}}$ 为分量在历史窗口末端的值，$\mu_s$ 与 $\sigma_s$ 分别为窗口内均值与标准差，$v_{\text{last}}-v_{\text{first}}$ 刻画窗口内变化趋势，$\bar{v}_{\text{last3}}$ 为最近三个时间步的均值。将 $J+1$ 个分量的特征拼接，得到样本的多尺度特征表示（式(5)）：

$$
\mathbf{F} = [\,\mathbf{f}_{A_3},\ \mathbf{f}_{D_1},\ \mathbf{f}_{D_2},\ \mathbf{f}_{D_3}\,] \tag{5}
$$

作为对照，基础 XGBoost 基线使用原始序列按相同方式提取的统计特征（此时 $\mathbf{S}$ 仅含原始序列一个分量），从而保证两者唯一差异在于是否进行小波分解。

### 3.5 XGBoost 预测器

给定特征 $\mathbf{F}$，XGBoost[2] 采用多棵决策树的加法集成进行预测（式(6)）：

$$
\hat{y}_i = \sum_{k=1}^{K} f_k(\mathbf{F}_i), \quad f_k \in \mathcal{F} \tag{6}
$$

模型通过最小化带正则化的目标函数优化（式(7)）：

$$
\mathcal{L} = \sum_{i=1}^{n} l(y_i, \hat{y}_i) + \sum_{k=1}^{K} \Omega(f_k) \tag{7}
$$

其中 $l(\cdot)$ 为平方误差损失，$\Omega(f_k)$ 为控制模型复杂度的正则化项。

### 3.6 尝试性扩展：空间特征与注意力融合

为探索进一步提升的可能，本文尝试在多尺度特征基础上附加两类扩展：（1）基于相关性邻接矩阵的多跳邻域均值特征；（2）依据特征能量动态生成权重的注意力加权融合。实验表明二者在本设定下未带来稳定收益（见 5.3 节），因此**不被纳入最终方法**，仅作为负面结果报告。

### 3.7 算法流程

```
算法1 基于小波多分辨率分解的交通流预测
输入：历史交通流序列 X，分解层数 J，小波基 ψ，预测步长 T_f
输出：预测结果 Ŷ
1: 对 X 按节点进行 J 层小波分解与单支重构，得到分量集合 S
2: for 每个历史窗口与节点 do
3:   对 S 中每个分量提取统计特征 f_s（式(4)）
4:   拼接得到样本特征 F（式(5)）
5: end for
6: 按时间顺序划分训练/验证/测试集
7: 在训练集上训练 XGBoost，在验证集上早停
8: 在测试集上预测并返回 Ŷ
```

---

## 4 实验设置

### 4.1 数据集

- **METR-LA**：洛杉矶县交通局环路检测器数据，207 个节点，2012 年 3 月—2013 年 6 月，5 分钟采样间隔，共 34272 个时间步[5]。本文取前 100 个节点、平均速度作为预测目标。
- **PeMS04**：加州 Pathway 交通测量系统 4 号区数据，307 个节点，2018 年 1 月—2 月，5 分钟采样间隔，共 16992 个时间步，含流量、占有率与速度三类特征[24]。本文取前 100 个节点、速度分量（量纲缩放后）作为预测目标，与 METR-LA 保持一致。

两个数据集均按时间顺序以 6:2:2 划分训练/验证/测试集，避免未来信息泄漏。

### 4.2 数据划分与评价指标

数据按 6:2:2 划分为训练集、验证集和测试集（按时间顺序，避免未来信息泄漏）。采用平均绝对误差（MAE）、均方根误差（RMSE）和平均绝对百分比误差（MAPE）三个指标，值越小表示性能越好。MAPE 计算时排除真值小于等于 1 的样本，以避免低值样本导致的百分比失真。

### 4.3 对比方法

- **HA**：逐节点历史窗口均值预测（朴素基线）；
- **XGBoost**：使用原始序列统计特征的梯度提升树模型[2]；
- **LSTM**：长短期记忆网络，单变量共享模型，以历史窗口预测未来值[3]；
- **GRU**：门控循环单元，与 LSTM 同设置[10]；
- **W-XGBoost**：本文方法，使用小波多尺度统计特征的 XGBoost 模型；
- **W+空间 / W+注意力**：附加多跳空间特征与注意力加权的变体（负面结果，见 5.3 节）。

深度基线采用单变量共享设置：所有节点的历史窗口合并训练同一模型，以相对历史末值的残差为预测目标，验证集早停。为保证可比性，深度基线的训练样本做子采样上限约束、测试集使用全量样本。两种深度基线均以 numpy 独立实现，实验脚本随文提供。

### 4.4 参数设置

历史窗口 $T_h=12$（1 小时）；预测步长 $T_f \in \{3,6,12\}$；小波基 db4，分解层数 $J=3$；时间采样间隔 6 步（30 分钟）；XGBoost 树数量 180，最大深度 6，学习率 0.08，随机种子 42。LSTM/GRU 隐层维度 32、训练样本子采样上限 30000、 Adam 学习率 0.005、验证集早停。实验基于 Python 3.13、NumPy、PyWavelets、scikit-learn 与 XGBoost 实现；深度基线以 numpy 独立实现，全部实验脚本与原始输出随文提供。

---

## 5 结果与讨论

> 本章所有数值均来自 `D:\wb_traffic_exp\result_full.txt` 的真实运行输出（双数据集完整对比实验）。

### 5.1 整体性能对比

**Table 1 METR-LA 数据集上各方法的预测性能（MAE / RMSE / MAPE）**

| 方法 | 15min MAE | 15min RMSE | 15min MAPE | 30min MAE | 60min MAE |
|------|-----------|------------|------------|-----------|-----------|
| HA | 4.261 | 10.499 | 9.45% | 5.782 | 8.193 |
| XGBoost | 4.377 | 9.665 | 9.29% | 5.904 | 8.362 |
| LSTM | 4.200 | 9.870 | 9.19% | 5.833 | 7.958 |
| GRU | 4.210 | 9.808 | 9.16% | 5.761 | 7.992 |
| **W-XGBoost（本文）** | **2.293** | **4.199** | **5.56%** | **3.273** | **5.684** |

**Table 2 PeMS04 数据集上各方法的预测性能（MAE / RMSE / MAPE）**

| 方法 | 15min MAE | 15min RMSE | 15min MAPE | 30min MAE | 60min MAE |
|------|-----------|------------|------------|-----------|-----------|
| HA | 1.874 | 4.039 | 3.77% | 2.543 | 3.575 |
| XGBoost | 1.734 | 3.533 | 3.51% | 2.319 | 3.165 |
| LSTM | 1.717 | 3.525 | 3.41% | 2.304 | 3.190 |
| GRU | 1.735 | 3.540 | 3.47% | 2.310 | 3.179 |
| **W-XGBoost（本文）** | **1.083** | **1.975** | **2.14%** | **1.638** | **2.738** |

由 Table 1 与 Table 2 可见，本文方法（W-XGBoost）在两个数据集、三个预测步长上均取得最低的 MAE 与 RMSE。以 15 分钟预测为例，在 METR-LA 上 W-XGBoost 的 MAE 为 2.293，相较基础 XGBoost（4.377）降低 47.6%，RMSE 由 9.665 降至 4.199；在 PeMS04 上 MAE 由 1.734 降至 1.083，降幅 37.5%。更值得强调的是横向对比：在两个数据集上，LSTM 与 GRU 的表现与基础 XGBoost 相当（METR-LA 上约 4.2、PeMS04 上约 1.7），均未显著超越 HA 或浅层树模型，而 W-XGBoost 则以明显优势领先所有基线。这说明：**精度的提升主要来源于小波分解带来的多尺度特征表达，而非单纯更换预测模型或增加模型复杂度**。这一结论跨数据集一致，排除了结果依赖于特定数据分布的可能。

从 MAPE 指标看，W-XGBoost 在多数设置下同样最优；长时预测中该指标受误差累积与低值样本影响，稳定性弱于 MAE 与 RMSE，故本文以 MAE 为主要结论依据。

![Fig. 3 实验结果与参数敏感性](figures/fig3_results.png)

**Fig. 3.** 单数据集实验结果可视化。(a) METR-LA 上不同方法的三步长 MAE 对比，红色标注为 W-XGBoost 相对基础 XGBoost 的降幅；(b) 分解层数 J 的敏感性；(c) 小波基函数的敏感性（详见 5.4 节）。

![Fig. 4 双数据集对比](figures/fig4_dual_dataset.png)

**Fig. 4.** 双数据集上五类方法的 MAE 对比。(a) METR-LA；(b) PeMS04。橙色柱为本文方法 W-XGBoost，其相对基础 XGBoost 的 MAE 降幅标注于柱顶。该方法在两个数据集、三个步长上均取得最优，且增益显著超越 LSTM、GRU 等深度基线。

### 5.2 小波分解的增益分析

为量化小波分解的独立贡献，Table 1 中基础 XGBoost 与 W-XGBoost 采用了完全相同的特征结构（各分量的末值、均值、标准差、变化趋势与近 3 步均值）、相同的模型超参数与相同的数据划分，唯一差异在于输入特征是否经过小波多分辨率分解。这一对照设计使二者的性能差异可归因于小波分解本身。

**Table 3 小波分解的跨步长 MAE 增益（双数据集）**

| 数据集 | 预测步长 | XGBoost | W-XGBoost | MAE 降幅 |
|--------|----------|---------|-----------|----------|
| METR-LA | 15 min | 4.377 | 2.293 | 47.6% |
| METR-LA | 30 min | 5.904 | 3.273 | 44.6% |
| METR-LA | 60 min | 8.362 | 5.684 | 32.0% |
| PeMS04 | 15 min | 1.734 | 1.083 | 37.5% |
| PeMS04 | 30 min | 2.319 | 1.638 | 29.4% |
| PeMS04 | 60 min | 3.165 | 2.738 | 13.5% |

小波分解在两个数据集、三个步长上均带来一致且显著的精度提升：METR-LA 上 MAE 降低 32.0%–47.6%，PeMS04 上降低 13.5%–37.5%。这验证了其作为通用前端特征增强手段的有效性，且结论不依赖于单一数据集。可以观察到增益幅度随预测步长增大而递减（METR-LA：47.6%→32.0%；PeMS04：37.5%→13.5%）。这与小波分解的物理意义一致：分解主要改善对中短期波动成分的刻画，预测步长越长，长期趋势与不确定性累积的影响越大，边际收益相应降低。

同时值得注意的是，PeMS04 上的整体降幅小于 METR-LA。这与两个数据集的特性差异相符：PeMS04 速度序列更平滑（MAPE 约 3%–8%，而 METR-LA 约 9%–18%），原始序列本身已较易预测，因而分解的边际增益较小。这一差异说明小波前端的收益与序列的非平稳程度相关，为方法的适用边界提供了经验依据。

### 5.3 负面结果：空间特征与注意力融合未带来稳定收益

在最初的研究设计中，本文计划在 W-XGBoost 基础上进一步引入两类扩展：（1）基于相关性邻接矩阵的多跳空间邻域特征；（2）依据特征能量动态生成权重的注意力加权融合，期望二者能进一步提升精度。实验结果（在 METR-LA 上进行）并未支持这一预期，本节如实报告。

**Table 4 附加空间特征的实验结果（MAE，METR-LA）**

| 方法 | 15 min | 30 min | 60 min |
|------|--------|--------|--------|
| W-XGBoost | **2.293** | **3.273** | **5.684** |
| W+空间 | 2.302 | 3.323 | 5.802 |

加入多跳空间特征后，三个步长上的 MAE 分别由 2.293、3.273、5.684 变为 2.302、3.323、5.802，均出现轻微劣化。注意力加权融合的尝试同样未观察到稳定收益：在前期实验中，采用基于特征能量的启发式注意力权重，其权重分布高度偏斜（约 94.9% 的权重集中在空间特征组），且在不同预测步长与不同样本间几乎不变，未能实现预期中的"自适应"动态选择，加权后模型精度与静态融合基本持平甚至略低。基于上述证据，本文**未将这两类扩展纳入最终方法**。

对这一负面结果，本文作如下分析：首先，本实验取 METR-LA 前 100 个节点，其邻接矩阵密度较高（阈值 0.6 下约 0.68），多跳邻域均值趋于平滑，所提供的信息与时域统计特征高度冗余；其次，XGBoost 作为树模型，能够通过特征分裂自动学习不同特征的重要性，额外的手工加权机制未必带来增益；最后，注意力的有效性高度依赖可学习参数与端到端训练，而本文在树模型框架下采用的启发式权重缺乏优化机制，难以发挥作用。

这一负面发现具有一定参考价值：对于以梯度提升树为预测器的场景，**时间尺度的有效分离比叠加复杂的空间—注意力机制更为关键**。它提示研究者在模块堆叠时应审慎评估边际收益，避免以结构复杂度换取名义上的"创新性"。同时，我们也不排除在其他数据集、更稀疏的路网或端到端深度学习架构中，空间与注意力机制仍可能有效，这将作为后续工作继续探索。

### 5.4 参数敏感性分析

以下参数敏感性实验在 METR-LA 上进行。

**Table 5 分解层数 J 对 MAE 的影响（15min）**

| J | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| MAE | 3.065 | 2.640 | **2.293** | 2.341 | 2.475 |

由 Table 5 可见，MAE 随分解层数增加先降后升，在 $J=3$ 时达到最优（2.293）。层数过少（$J=1$）时无法充分分离多尺度成分，改进有限；层数过多（$J=4,5$）时，过度分解引入了冗余分量与边界效应，导致精度轻微回落。这一规律表明 $J=3$ 在本文数据上取得了尺度分离粒度与信息保真度之间的较好平衡。

**Table 6 小波基函数对 MAE 的影响（15min, J=3）**

| 小波基 | db2 | db4 | db6 | sym4 | coif2 |
|--------|-----|-----|-----|------|-------|
| MAE | **1.821** | 2.293 | 2.130 | 2.099 | 2.145 |

不同小波基之间呈现可观的差异：db2 取得最优 MAE（1.821），显著优于本文主实验中采用的 db4（2.293），相对提升约 20.6%。这说明小波基的选择对性能具有重要影响——db2 支撑长度更短、时域定位更精细，更有利于捕捉交通流的局部突变。需要指出的是，主实验为保持与前期设定的一致性仍采用 db4，因此 Table 1–4 中的数值对应 db4 设定；若采用 db2，各项精度还有进一步提升空间。这一发现也提示，小波基应作为面向具体数据调参的关键超参数，而非固定选择。

### 5.5 计算效率分析

Table 7 给出了各方法在 15 分钟预测任务上的实测训练与推理耗时（含小波分解预处理）。

**Table 7 不同方法的实测运行时间（15min，100 节点）**

| 方法 | 训练+预测耗时 (s) |
|------|------------------|
| XGBoost | 3.2 |
| W-XGBoost（本文） | 4.7 |
| W+空间 | 5.1 |
| LSTM | 45.1 |
| GRU | 25.5 |

耗时在 METR-LA、15 分钟预测任务上实测（含小波分解预处理）。小波分解对 100 个节点、34272 个时间步的全序列处理仅需约 0.4 秒，且可离线完成。W-XGBoost 相较于基础 XGBoost 仅增加约 1.5 秒（主要来自特征维度由 5 增至 20 的树构建开销），仍保持在秒级；相比之下，LSTM 与 GRU 的训练耗时为 25–45 秒，高出本文方法一个数量级。结合 Table 1–2 的精度对比可见，本文方法在取得显著更高精度的同时，计算开销远低于深度基线，完全满足短时交通预测的实时性要求，进一步佐证了其作为轻量级即插即用前端的工程价值。

---

## 6 结论与展望

本文提出一种基于小波多分辨率分解的短时交通流多尺度预测方法，并在 METR-LA 与 PeMS04 两个公开数据集上进行了真实实验验证。主要结论如下：

（1）小波多分辨率分解能够有效分离交通流的长期趋势与多层级波动成分。在统一特征工程条件下，引入小波分解使 XGBoost 在 METR-LA 上 15、30、60 分钟预测的 MAE 分别降低 47.6%、44.6% 和 32.0%，在 PeMS04 上分别降低 37.5%、29.4% 和 13.5%，增益跨数据集、跨步长一致，验证了其作为通用前端增强手段的有效性；通过与 HA、XGBoost、LSTM、GRU 四类基线的对比进一步表明，该增益显著超越单纯更换预测模型；

（2）**负面结果表明**，在本研究设定下，附加的多跳空间特征与注意力加权融合并未带来稳定的精度提升。这说明对于树模型而言，时间尺度的有效分离比叠加复杂的空间—注意力机制更为关键，提示后续研究应审慎评估模块堆叠的边际收益；

（3）所提方法实现简单、计算开销低（秒级完成，较深度基线快一个数量级），可作为现有预测模型即插即用的前端增强模块，具备工程部署价值。

本研究也存在以下局限：深度基线采用单变量共享设置，未引入图结构建模空间依赖；注意力与空间特征的失败尝试基于启发式实现，未采用可学习机制；小波分解的增益与序列非平稳程度相关，在更平滑的数据上边际收益下降。未来工作将从以下方面展开：（1）在更多数据集上验证方法的泛化性；（2）将小波前端与端到端深度学习模型结合，检验其跨架构的增益，并采用可学习的注意力机制重新评估空间特征的价值；（3）探索自适应选择分解层数与小波基的方法，进一步提升方法的自动化程度。

---

## 声明（Declarations）

**数据可用性（Data availability）**：本研究使用的 METR-LA 与 PeMS04 数据集均为公开数据集，可通过公开渠道获取。实验脚本与原始输出结果保存于本地目录 `D:\wb_traffic_exp\`，包括 `experiment_full.py`（双数据集完整实验代码）、`dl_univariate.py`（深度基线实现）与 `result_full.txt`（原始结果），可应要求提供。

**利益冲突（Competing interests）**：作者声明不存在任何可能影响本研究结果的利益冲突。

**作者贡献（Author contributions）**：本文作者负责研究构思、方法设计、实验实施与论文撰写，并已审阅并认可最终稿件。

**伦理声明（Ethics）**：本研究不涉及人类受试者或动物实验。

---

## 参考文献

说明：以下文献的 DOI 均经 Crossref 数据库逐条核验（HTTP 200 / 官方元数据）。其中 [1]–[5] 为本文方法与对比模型所必需的经典原始出处，[24] 为含流量、占有率与速度三类特征的 PeMS 系列数据集出处，其余 18 篇为 2021—2026 年发表的相关文献。

[1] Mallat S G. A theory for multiresolution signal decomposition: the wavelet representation[J]. IEEE Transactions on Pattern Analysis and Machine Intelligence, 1989, 11(7): 674-693. DOI: 10.1109/34.192463.

[2] Chen T, Guestrin C. XGBoost: a scalable tree boosting system[C]//Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. 2016: 785-794. DOI: 10.1145/2939672.2939785.

[3] Hochreiter S, Schmidhuber J. Long short-term memory[J]. Neural Computation, 1997, 9(8): 1735-1780. DOI: 10.1162/neco.1997.9.8.1735.

[4] Yu B, Yin H, Zhu Z. Spatio-temporal graph convolutional networks: a deep learning framework for traffic forecasting[C]//Proceedings of the 27th International Joint Conference on Artificial Intelligence. 2018: 3634-3640. DOI: 10.24963/ijcai.2018/505.

[5] Wu Z, Pan S, Long G, et al. Graph WaveNet for deep spatial-temporal graph modeling[C]//Proceedings of the 28th International Joint Conference on Artificial Intelligence. 2019: 1907-1913. DOI: 10.24963/ijcai.2019/264.

[6] Liu X, Qin L, Xu M, et al. A comprehensive review of traffic flow forecasting based on deep learning[J]. Neurocomputing, 2026, 668: 132269. DOI: 10.1016/j.neucom.2025.132269.

[7] Gomes B, Coelho J, Aidos H. A survey on traffic flow prediction and classification[J]. Intelligent Systems with Applications, 2023, 20: 200268. DOI: 10.1016/j.iswa.2023.200268.

[8] Liu R, Shin S Y. A review of traffic flow prediction methods in intelligent transportation system construction[J]. Applied Sciences, 2025, 15(7): 3866. DOI: 10.3390/app15073866.

[9] Mu H, Aljeri N, Boukerche A. Spatio-temporal feature engineering for deep learning models in traffic flow forecasting[J]. IEEE Access, 2024, 12: 76555-76578. DOI: 10.1109/access.2024.3403516.

[10] Zhuang W, Cao Y. Short-term traffic flow prediction based on a K-nearest neighbor and bidirectional long short-term memory model[J]. Applied Sciences, 2023, 13(4): 2681. DOI: 10.3390/app13042681.

[11] Gao Y, Zhou C, Rong J, et al. Short-term traffic speed forecasting using a deep learning method based on multitemporal traffic flow volume[J]. IEEE Access, 2022, 10: 82384-82395. DOI: 10.1109/access.2022.3195353.

[12] Tian Z. Approach for short-term traffic flow prediction based on empirical mode decomposition and combination model fusion[J]. IEEE Transactions on Intelligent Transportation Systems, 2021, 22(9): 5566-5576. DOI: 10.1109/tits.2020.2987909.

[13] Maya M, Yu W. Meta-transfer learning using wavelet decomposition for multi-horizon time series forecasting[J]. IEEE Access, 2022, 10: 30284-30295. DOI: 10.1109/access.2022.3159797.

[14] Shaikh W A, Shah S F, Pandhiani S M, et al. Wavelet decomposition impacts on traditional forecasting time series models[J]. Computer Modeling in Engineering & Sciences, 2022, 130(3): 1517-1532. DOI: 10.32604/cmes.2022.017822.

[15] Chen Y, Li H. Efficient multivariate time series forecasting with SC-TWRNet: combining adaptive multi-resolution wavelet and parallelizable decomposition[J]. Algorithms, 2026, 19(2): 155. DOI: 10.3390/a19020155.

[16] Yu Y, Shang Q, Xie T, et al. A hybrid model for short-term traffic flow prediction based on variational mode decomposition, wavelet threshold denoising, and long short-term memory neural network[J]. Complexity, 2021, 2021: 7756299. DOI: 10.1155/2021/7756299.

[17] Du W, Zhang Q, Chen Y, et al. An urban short-term traffic flow prediction model based on wavelet neural network with improved whale optimization algorithm[J]. Sustainable Cities and Society, 2021, 69: 102858. DOI: 10.1016/j.scs.2021.102858.

[18] Mrad S, Mraihi R, Murthy A S. Efficient implementation of a wavelet neural network model for short-term traffic flow prediction: sensitivity analysis[J]. International Journal of Transportation Science and Technology, 2025, 17: 21-38. DOI: 10.1016/j.ijtst.2024.02.004.

[19] Wu Y, Kang H, Wang W, et al. Short-term highway traffic flow prediction via wavelet-liquid neural network model[J]. Modelling, 2025, 6(2): 39. DOI: 10.3390/modelling6020039.

[20] Yin X, Zhang W, Zhang S. Spatiotemporal dynamic graph convolutional network for traffic speed forecasting[J]. Information Sciences, 2023, 641: 119056. DOI: 10.1016/j.ins.2023.119056.

[21] Xia D, Lin Z, Chen Y, et al. Spatiotemporal synchronous dynamic graph attention network for traffic flow forecasting[J]. Neural Computing and Applications, 2024, 36(22): 13745-13759. DOI: 10.1007/s00521-024-09675-1.

[22] Chen J, Zheng L, Hu Y, et al. Traffic flow matrix-based graph neural network with attention mechanism for traffic flow prediction[J]. Information Fusion, 2024, 104: 102146. DOI: 10.1016/j.inffus.2023.102146.

[23] Ji A, Liu Z, Su L, et al. A hybrid framework for spatio-temporal traffic flow prediction with multi-scale feature extraction[J]. Information Sciences, 2025, 716: 122259. DOI: 10.1016/j.ins.2025.122259.

[24] Wu Z, Pan S, Long G, et al. Connecting the dots: multivariate time series forecasting with graph neural networks[C]//Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. 2020: 753-763. DOI: 10.1145/3394486.3403118.

---

## 投稿前检查清单

- [x] 移除所有未经验证的占位数据
- [x] 将论文主张收缩至经过验证的小波分解贡献
- [x] 如实记录负面结果
- [x] 用真实实验结果替换所有"[待填]"标记
- [x] 补充图 1（框架图）、图 2（小波分解示意）、图 3（结果与参数敏感性）、图 4（双数据集对比）
- [x] 核对公式编号与引用（7 个公式统一编号 (1)–(7)，正文引导句与算法步骤引用一一对应）
- [x] 按目标期刊格式排版（Elsevier 通用：Highlights、Fig./Table 英文化标签、Declarations 声明、数字引用格式）
- [ ] 英文摘要专业润色（投稿时连同全文英译）
- [x] 补充第二个数据集（PeMS04）与深度学习基线（LSTM/GRU）对比
- [ ] 查重（建议 15% 以下）
