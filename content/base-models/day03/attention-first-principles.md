---
title: 第三讲 · 升维看本质：从粒子输运（OT）、隐式梯度下降到五大竞争架构
summary: 在熟悉基础机制后循序渐进升维：从零铺垫最优传输（OT）与球面粒子流、2 行代数推出前向=梯度下降、现代 Hopfield 与 Induction Heads，最后展开五大竞争架构的出发点与生死权衡。
tags: Day 3, Pretrain, Optimal Transport, First Principles, Architectures
order: 3
---

前两讲我们已经把 Causal Self-Attention 和最小 Decoder 拆到能亲手写出来的程度。但如果你想真正做基础模型研究、看懂 2025–2026 的架构大战，只知道“怎么算”还远远不够——你得知道**这套公式在数学和物理上到底等价于什么，以及它的弱点催生了哪些竞争对手。**

这一讲不甩干瘪黑话，我们从最直观的画面一步一步往上推，把 **四个第一性原理视角** 和 **五大竞争架构的出发点** 彻底讲透。

---

## 一、视角 1：把 Token 当成空间里的小球 → 走进最优传输（Optimal Transport）与粒子流

*(这条线能把你正在学的 Diffusion / Flow Matching 和 Transformer 彻底打通到同一个几何世界！)*

### 第 1 步：先建一个零门槛的物理画面
忘掉“矩阵乘法”，换一副眼镜看前向传播：
- 一个 token 的隐状态向量 $x_t \in \mathbb{R}^d$，就是 $d$ 维空间里的**一个点（一颗小球）**；
- 一条长度为 $T$ 的句子，就是漂浮在高维空间里的 **$T$ 颗小球**；
- 每一层的残差更新干了什么？看第二讲的公式：

$$x_t^{(\ell+1)} = x_t^{(\ell)} + \sum_{j=1}^{T} A_{t,j} \, v_j$$

翻译成物理动作就是：**第 $t$ 颗小球，朝着其他小球位置的加权平均方向，往前挪动了一小步！**
当你堆了 $L$ 层 Transformer（$\ell = 0, 1, \dots, L$），把层号 $\ell$ 看成离散的时间步，整个网络的前向传播就像在放一段物理动画——**看 $T$ 颗相互作用的小球在空间里一步步流动、靠拢、重新排布！**

### 第 2 步：什么是 Optimal Transport（最优传输）？它和 Flow Matching 有什么关系？
先用一句大白话说清 **最优传输（OT）**：
> 想象左边有一堆沙子（概率分布 $\mu$），右边有一个目标形状的坑（概率分布 $\nu$）。你想把左边的沙子全部搬进右边的坑里，并且要求**“搬运质量 × 搬运距离”的总运费最低**。

这个“最省钱的搬运账本”叫**传输计划（Transport Plan）**，写成矩阵 $P$（$P_{i,j}$ 表示从左边第 $i$ 处搬多少沙子到右边第 $j$ 处），它必须同时满足两个自然约束：
- **每一行加起来等于 1**（左边的每份沙子都要搬出去）；
- **每一列加起来等于 1**（右边的每个坑位都要正好被填满）。

这种“行和为 1、列和也为 1”的非负矩阵，在数学上叫**双随机矩阵（Doubly Stochastic Matrix）**。
- **Flow Matching 在哪用 OT？** 它是在**整个数据集的样本分布空间**里做动态最优传输：左边是纯高斯噪声沙堆 $\rho_0$，右边是真实图片/视频分布 $\rho_1$，Flow Matching 学一个速度场 $v_\theta(x, t)$，让每粒噪声沙子沿着最省力的**直线测地线**一路流向真实样本。

### 第 3 步：惊人的统一——Self-Attention 居然是 OT 的“半成品”！
现在回头看我们刚才那张 Attention 权重矩阵 $A = \operatorname{softmax}(QK^\top / \sqrt{d_k})$！
把一条句子里的 $T$ 颗 token 小球看成一堆离散的沙子（数学上叫经验概率测度 $\mu = \frac{1}{T}\sum_{t=1}^T \delta_{x_t}$）。观察矩阵 $A$ 的行列求和：
- **行和**：因为我们对每一行做了 softmax，**每一行加起来严格等于 1**（每颗球都从别人那里吸收了总计 1 份信息）；
- **列和**：**完全没有约束！** 有的 token（比如永远在 0 号位的 `BOS`）可能被后面 1000 个词同时疯狂关注，它的列和高达几百；而普通词的列和几乎是 0！

怎么在数学上快速求出带熵正则的最优传输计划（双随机矩阵）？最经典的算法叫 **Sinkhorn 算法**：把矩阵 $e^{S/\tau}$ 拿来，**先按行归一化 → 再按列归一化 → 再按行归一化 → 再按列归一化……** 反复迭代直到行和、列和全变成 1。

[Sander, Ablin, Blondel & Peyré（*Sinkformers*, ICML 2022, arXiv:2110.11773）](https://arxiv.org/abs/2110.11773) 一针见血地指出：
- **标准 Self-Attention 的 Softmax，数学上恰好就是 Sinkhorn 最优传输迭代只跑了“第 1 步（只做了一次行归一化）”！**
- 如果把 Sinkhorn 迭代跑完整，把 Attention 矩阵变成真正的**双随机矩阵（Sinkformer）**，Attention 层的粒子演化就严格等价于 **Wasserstein 概率测度空间上的梯度流（Wasserstein Gradient Flow）**！

### 第 4 步：这个视角直接帮你看穿两个困扰工程师多年的怪现象！
沿着这条几何路线，MIT 团队 [Geshkovski, Letrouit, Polyanskiy & Rigollet（*A Mathematical Perspective on Transformers*, arXiv:2312.10794）](https://arxiv.org/abs/2312.10794) 把带 LayerNorm 的 Transformer（LayerNorm 把向量归一化，相当于把所有小球约束在一个高维**单位球面 $\mathbb{S}^{d-1}$** 上）严格写成球面相互作用粒子系统，证明了两个极其深刻的结果：

1. **为什么纯堆 Self-Attention 会崩，必须交替插 FFN？**
   球面上的粒子在自注意力内积吸引下，会先经历一段漫长的**亚稳态聚类（Metastable Clustering）**——语义相关的词先聚成几个清晰的簇（这就是模型提取概念的黄金阶段！）。但如果只靠自注意力继续无限叠层，所有小球最终会**全部吸引合并成同一个点**——所有 token 变得一模一样，表征彻底失去区分度（这就是著名的 **Rank Collapse / Over-smoothing 坍缩现象**）！所以必须靠每一层的 **FFN 非线性变换**把聚在一起的粒子重新打散推开，靠 $W_V$ 矩阵的非对称特征值维持丰富动力学。
2. **为什么会出现 Attention Sink？**
   在单边归一化的粒子流里，因为没有列和约束，位于 0 号位且所有人都能看见的 `BOS` 很容易演化成一个“引力奇点（Leader Particle）”，把全序列多余的输运权重全吸到自己身上（而今天推荐精读的 **NeurIPS 2025 Best Paper · Qwen Gated Attention** 正是正面破解这一现象的前沿工作！）。

---

## 二、视角 2：两行代数亲眼看见——“前向传播 = 隐式梯度下降”

你常听说大佬讲“Transformer 前向传播本质上是在做梯度下降（In-Context Learning = Meta-Optimization）”，听起来很玄？其实**两行中学生代数就能亲眼看穿**！

### 第 1 步：先假装我们在推理时“现场训一个微型线性模型”
假设你读到第 $t$ 个词之前，已经见过了 $t$ 对历史键值对 $(k_1, v_1), (k_2, v_2), \dots, (k_t, v_t)$。现在你想在测试时**现场学一个线性映射矩阵 $S$**，让它输入钥匙 $k_j$ 就能输出对应的干货 $v_j$：

$$\hat{v}_j = S \, k_j$$

用最简单的负内积匹配损失 $\mathcal{L}(S) = -\sum_{j=1}^{t} v_j^\top (S k_j)$，对矩阵 $S$ 求个梯度：

$$\nabla_S \mathcal{L} = -\sum_{j=1}^{t} v_j k_j^\top$$

从全零初始矩阵 $S_0 = 0$ 出发，走**一步梯度下降**（步长 $\eta = 1$）：

$$S_t = S_0 - \eta \nabla_S \mathcal{L} = \sum_{j=1}^{t} v_j k_j^\top \qquad \Longleftrightarrow \qquad S_t = S_{t-1} + v_t k_t^\top$$

现在拿这个刚刚“现场训好”的小模型 $S_t$，来预测新来的查询 $q_t$：

$$y_t = S_t \, q_t = \left(\sum_{j=1}^{t} v_j k_j^\top\right) q_t = \sum_{j=1}^{t} (k_j^\top q_t)\, v_j$$

**停下来看最后一项！** 把 `softmax` 拿掉之后的**线性注意力（Linear Attention）**，一模一样就是 $\sum_{j=1}^t (k_j^\top q_t) v_j$！

### 第 2 步：把它升级回 Softmax Attention——瞬间打通三条大模型路线！
这个推导简直像打开了上帝视角，一下子把三类看似毫无关系的架构串成了一条直线：

1. **线性注意力 / SSM（如 Mamba / Gated DeltaNet）**：把历史压缩进一个**固定大小的线性权重矩阵 $S_t$**，每读一个新 token 就做一步在线梯度更新（DeltaNet 更是把上面简陋的负内积损失换成了更准的**均方误差 $\frac{1}{2}\|S k_t - v_t\|^2$**，推出来的更新律正好就是经典的 **Delta Rule**！）。
2. **标准 Softmax Attention**：干脆**不把历史压缩进有限矩阵 $S_t$**，而是把所有历史样本 $(k_j, v_j)$ 原封不动存成一份**非参数记忆数据库**，新查询 $q_t$ 来了直接用指数核 $e^{q_t^\top k_j / \sqrt{d_k}}$ 做**非参数核回归（Nadaraya-Watson Kernel Smoother）**。
3. **测试时训练（TTT / Google Titans）**：既然线性模型 $S_t$ 表达力有限、存太多样本又太贵，那为什么不**把隐状态 $S_t$ 直接升级成一个小型非线性 MLP**，在前向读入句子时现场跑一步梯度下降来更新这个小 MLP 的权重？

> [!KEY]
> **一句话记住这个大一统视角**：
> **序列建模的本质，就是在决定“把历史上下文记在什么样的记忆容器里”**——全存下来不压缩（Softmax Attention）、压进线性矩阵（SSM / DeltaNet）、还是边读边训一个小神经网络（TTT / Titans）！

---

## 三、再补两块同样经典的机理拼图

### 视角 3：现代连续 Hopfield 联想记忆网络
[Ramsauer 等人（*Hopfield Networks is All You Need*, ICLR 2021, arXiv:2008.02217）](https://arxiv.org/abs/2008.02217) 证明：一次 Softmax Attention 更新，数学上严格等价于**现代连续 Hopfield 联想记忆网络的一步能量最小化检索**。
- 你可以把它想象成大脑回忆：你手里有一个残缺的线索（Query），脑海里存着无数完整记忆（Keys/Values）。
- 缩放系数 $\beta = 1/\sqrt{d_k}$ 就是物理里的**逆温度**：$\beta$ 大（低温）时，检索极其尖锐，直接把最匹配的那一条记忆完整捞出来（精确回忆）；$\beta$ 小（高温）时，检索平滑发散，会把多条相关记忆融合成一个抽象概念（类比与泛化）。

### 视角 4：Anthropic Circuits——动态路由、QK/OV 分离与 Induction Heads
如果说 MLP 的权重矩阵训练完就**写死了**（不管来什么句子，通道间怎么连都固定不变），那 Self-Attention 最大的绝活就是**输入条件化的动态路由**——每来一句新话，网络现场按输入内容织出一张新的信息连线图。

[Anthropic《A Mathematical Framework for Transformer Circuits》（2021）](https://transformer-circuits.pub/2021/framework/index.html) 和 [《In-context Learning and Induction Heads》（Olsson et al., 2022）](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) 用具体电路展示了两层因果注意力如何联手完成通用复制（拿一句 `"哈利 波特 ... 哈利 -> [?]"` 来看）：
- **第 1 层（前词搬运头）**：在读到 `"波特"` 时，把紧挨在它前面的词 `"哈利"` 的特征搬过来，相当于给 `"波特"` 贴上一张隐形标签：“*我前面紧跟着是哈利*”；
- **第 2 层（归纳头 Induction Head）**：当后面再次出现 `"哈利"` 时，它的 **QK 电路（决定看哪）** 拿 `"哈利"` 去全历史搜索“谁身上贴着 *我前面是哈利* 的标签”，一击命中 `"波特"`；接着它的 **OV 电路（决定搬什么）** 直接把 `"波特"` 抄到输出 logits 里！

这就是 `[A][B] ... [A] → [B]` 的上下文学习底层电路——不需要背过 `"哈利波特"`，哪怕换成随机乱码，两层以上的 Transformer 照样能瞬间学会照抄！

---

## 四、谁在挑战 Softmax Causal Attention？五大竞争架构的出发点与生死权衡

现在你已经看穿了 Softmax Causal Attention 的全部底牌。它虽然强，却天生背着**四座沉重的大山**：
1. **预填充算力墙**：$O(T^2 d)$，序列长 10 倍，注意力计算暴涨 100 倍；
2. **显存与 IO 墙**：朴素实现要反复读写 $O(T^2)$ 的注意力矩阵；
3. **推理 KV Cache 墙**：因为它是“非参数全存数据库”，每多生成 1 个字，历史 KV 缓存就涨一格，长文本推理直接爆显存带宽；
4. **Softmax 结构软肋**：强制行和为 1 催生了 **Attention Sink**，且 `V -> O` 通路缺少非线性、存在低秩瓶颈。

2024–2026 年几乎所有前沿序列架构的出发点，都是在**挑其中一两座大山发起冲锋**。把这五大竞争门派放在同一张表里，以后你看任何新架构论文都能 10 秒定位：

| 竞争门派 | 2024–2026 代表作 | 它的出发点（专攻哪座大山？） | 它改了什么？ | 付出的新代价 / 生死瓶颈 | 2025–2026 工业实战怎么选？ |
|---|---|---|---|---|---|
| **1. SSM 与线性注意力** | Mamba-2、**Gated DeltaNet**、RWKV-7、**Olmo Hybrid**、Qwen3.5 | 专杀 **$O(T^2)$ 算力**与无限膨胀的 **$O(T)$ KV Cache** | 回到视角 2：把无限 KV 字典压缩成**固定大小的矩阵状态 $S_t$** + 门控遗忘 / Delta 覆写规则，实现 **$O(1)$ 推理显存** | **固定大小矩阵有信息论容量上限**：长文“大海捞针 / 电话簿精确查号（MQAR）”会被新写入覆写遗忘 | **纯 SSM 难打赢全任务，但 Hybrid 混排成主流！**（如 3:1 或 7:1 的 DeltaNet + Full Attention，既享线性速度又保精确检索） |
| **2. 测试时训练 / 神经记忆** | **TTT**（[arXiv:2407.04620](https://arxiv.org/abs/2407.04620)）、Google **Titans**（[arXiv:2501.00663](https://arxiv.org/abs/2501.00663)） | 嫌门派 1 的线性矩阵状态 $S_t$ 记忆容量太弱 | 把隐状态直接升级成一个**小型非线性 MLP**，前向读入句子时用自监督惊喜度（surprise）实时做梯度下降更新权重 | 硬件并行内核编排复杂，超大规模（70B+）训练吞吐与工程生态仍在打磨 | 极具潜力的下一代范式：把序列建模彻底统一进 **Online Meta-Learning** |
| **3. 原生稀疏 & 低秩注意力** | DeepSeek **MLA**、DeepSeek **NSA**（ACL 2025, [arXiv:2502.11089](https://arxiv.org/abs/2502.11089)）、Kimi **MoBA** | 不舍得放弃 Softmax 的精确检索，抓住**真实注意力 95% 接近 0 且低秩**的实证事实 | **MLA**：通道维把 KV 压进低秩潜向量+矩阵吸收省显存；**NSA**：从预训练第一天起原生训“粗压缩 + 细选块 + 局部滑窗”三路硬件对齐稀疏 | 动态路由超参与底层 Triton/CUDA 算子工程门槛极高 | **超长上下文（64K–1M）旗舰模型的绝对主力路线**（无损守住大海捞针能力） |
| **4. 门控与去噪 Softmax 改良** | Qwen **Gated Attention**（NeurIPS 2025 Best Paper, [arXiv:2505.06708](https://arxiv.org/abs/2505.06708)）、Diff Transformer | 专攻 Softmax 的**低秩线性瓶颈**与**Attention Sink**（不改 $O(T^2)$ 主结构） | 在 `SDPA` 输出后加极轻量的 query-dependent sigmoid 门控（或两组注意力相减消噪），让模型能自主把无用注意力关掉 | 仍是精确注意力，不单独解决超长序列二次方复杂度 | **性价比极高的“白嫖级”架构升级**（已落地 Qwen3-Next，大幅稳训 + 消除 Attention Sink） |
| **5. 扩散语言模型（Diffusion LLM）** | MDLM、LLaDA、Mercury、Gemini Diffusion | 直接掀翻 **Causal Mask 必须从左到右逐字生成**的桌子 | 去掉因果掩码，改用双向 Full Attention + 离散掩码去噪，一步并行吐出整段多 token | 同算力下似然（BPB）与严密长思维链（CoT）推理精度仍在追赶自回归模型 | 极速并行解码、全局代码编辑与任意位置填空的强力挑战者 |

> [!TIP]
> **学习路线怎么衔接？**
> - **今天（Day 3）**：先把最正宗的基准靶子——**Causal Softmax Self-Attention + 最小 Decoder** 从零自主抽象写通，并精读门派 4 的 **NeurIPS 2025 Best Paper（Gated Attention）**（或门派 3 的 **DeepSeek NSA** / MIT 的 **OT 粒子流理论**）；
> - **W3（第三周）**：你会亲手实现 **GQA + KV Cache**，并从 **线性 Delta 递推 / Toy MoE** 里选一项跑机制对照，把今天这张表里的权衡亲手摸一遍；
> - **W12（第十二周）**：再回过头把今天埋下的 **Optimal Transport → Flow Matching / DiT** 彻底写通！

---

**衔接到第四讲**：视角已经拉高，现在落地回工程现实——怎么画清整台最小 Decoder 的张量形状账，并用三道硬核“测谎仪”证明自己写的模型既没偷看未来，又真的突破了 Day 1 Bigram 的理论下界？下一讲收官。
