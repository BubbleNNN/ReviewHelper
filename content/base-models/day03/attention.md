---
title: 第一讲 · Causal Self-Attention 的深层本质与竞争架构版图
summary: 推导 Scaled Dot-Product Attention 之后，直接切入四个第一性原理视角（最优传输/粒子流、隐式梯度下降、现代 Hopfield、QK/OV 电路），并系统拆解四大竞争架构的出发点与生死权衡。
tags: Day 3, Pretrain, Attention, Optimal Transport, Architectures
order: 1
---

前两天我们把文本切成了整数、拼成了规整的 Batch、写出了数值稳定的 Masked Cross-Entropy。今天正式进入现代大语言模型的心脏：**Causal Self-Attention（因果自注意力）**。

这一讲不只停留在“$Q, K, V$ 怎么乘”，我们把深度直接拉到科研第一性原理：**先用 3 分钟钉死数学公式与数值坑，再从最优传输（Optimal Transport）、测试时梯度下降、现代 Hopfield 和电路机理四个维度看穿它本质上在做什么，最后把所有挑战它的前沿竞争架构拉到同一张擂台上，讲清各自的出发点与生死瓶颈。**

## 一、从 RNN 死胡同到 Scaled Dot-Product Attention

在 Transformer 之前，RNN/LSTM 像一根**单行水管**：所有历史信息强行挤进固定维度的隐状态 $h_t$，既会**长程失忆**，又因为 $h_t$ 依赖 $h_{t-1}$ 而**无法沿时间维并行**。Self-Attention 直接把任意两个位置的通信距离缩短为 **$O(1)$**，并让整条序列 $T$ 个位置在训练时一次性并行算完。

<div class="flow"><span>算匹配分<small>S = QKᵀ / √d_k [T, T]</small></span><i>→</i><span class="f-infra">因果屏蔽<small>未来位置填 -∞</small></span><i>→</i><span class="f-rl">行归一化<small>A = softmax(S)</small></span><i>→</i><span class="f-accent">加权聚合<small>O = A · V [T, d_v]</small></span></div>

$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M_{\text{causal}}\right) V$$

### 为什么要除以 $\sqrt{d_k}$？
若 $q, k \in \mathbb{R}^{d_k}$ 各分量独立且均值 $0$、方差 $1$，则点积方差 $\operatorname{Var}(q^\top k) = \sum_{i=1}^{d_k} 1 = d_k$。当 $d_k = 64$ 时点积标准差高达 $8$，随手就飙到 $\pm 20$，喂进 `softmax` 后概率瞬间坍缩成 one-hot、**梯度几乎归零**。除以 $\sqrt{d_k}$ 把方差拉回 $1$，保住健康的梯度区。

> [!WARN]
> **写代码必防的数值坑：全 `False` 掩码行会吐出 `NaN`！**
>
> 在标准因果掩码里每行至少能看见自己，不会出事；但接上 Day 2 的 **Packed Document Mask** 后，纯 `PAD` 行整行掩码全为 `False`。对全 `-inf` 行调 `softmax` 会产出 `0/0 = NaN` 并污染反向梯度！实现时务必检测 `has_valid = mask.any(dim=-1, keepdim=True)`，对空行安全置零；且在低精度下请用 `float("-inf")` 而非硬编码 `-1e9`。

---

## 二、四个第一性原理视角：Self-Attention 本质上到底在做什么？

如果你只把 Attention 当成“加权平均”，很难真正理解它为什么有效、为什么会在深层出毛病、以及下一代架构该往哪改。从四个跨领域视角同时看它，整座大厦会瞬间透明：

### 视角 1：最优传输（Optimal Transport）与球面粒子输运流
*(直接打通 Diffusion / Flow Matching 的几何宇宙！)*

学过 Flow Matching 你一定对这个视角极其亲切：**Flow Matching 是在“样本分布空间”里做动态最优传输（OT）**，学一个速度场把噪声分布 $\rho_0$ 沿着尽量直的测地线输运到数据分布 $\rho_1$。

令人拍案叫绝的是，**Transformer 干的其实是同一件几何事情，只不过舞台换成了“单条序列的 token 经验分布空间”**：
- 把一条长度 $T$ 的序列里的 $T$ 个隐状态向量 $x_1, \dots, x_T \in \mathbb{R}^d$ 看成高维空间里的 **$T$ 个相互作用的粒子**，整条序列就是一个离散概率测度 $\mu = \frac{1}{T}\sum_{t=1}^T \delta_{x_t}$；
- 每一层的残差更新 $x_t^{(\ell+1)} = x_t^{(\ell)} + \operatorname{Attn}(x^{(\ell)})_t$，在连续极限下就是一条**输运偏微分方程 / 粒子动力学 ODE**，每一层都在把这群粒子往前输运一小步！
- **精确的 OT 数学桥梁**：
  1. [Sander, Ablin, Blondel & Peyré（*Sinkformers*, ICML 2022, arXiv:2110.11773）](https://arxiv.org/abs/2110.11773) 指出：标准 Self-Attention 的 Softmax 矩阵只做了**单边（行）归一化**，它在数学上严格对应**熵正则最优传输（Entropic OT）里 Sinkhorn 迭代的第一步**！若把 Softmax 换成交替行列归一化得到**双随机矩阵（Doubly Stochastic Matrix）**，Attention 矩阵就成了精确的最优传输计划（OT Plan），而整层更新就是 **Wasserstein 空间上的梯度流**！
  2. [Geshkovski, Letrouit, Polyanskiy & Rigollet（MIT, *A Mathematical Perspective on Transformers*, arXiv:2312.10794）](https://arxiv.org/abs/2312.10794) 进一步把带 LayerNorm 的 Transformer 建模为**单位球面 $\mathbb{S}^{d-1}$ 上的相互作用粒子系统（Mean-Field / Wasserstein Gradient Flow）**，并严格证明了一个深刻现象：粒子在自注意力吸引下会经历漫长的**亚稳态聚类（Metastable Clustering）**——语义相关的 token 先聚成若干清晰的簇（这正是表征提纯的黄金窗口！），但如果只靠自注意力无限堆叠，最终所有粒子会彻底坍缩成同一点（**Rank Collapse / Over-smoothing**）。

> [!KEY]
> **OT / 粒子流视角直接给你的架构 Insight**：
> 1. 为什么不能只堆 Attention 层？因为纯自注意力粒子流天生走向聚团坍缩，必须靠 **FFN 非线性推开粒子**、靠**非对称的 $W_V$ 矩阵特征值**来维持表征多样性；
> 2. 为什么 **Attention Sink** 会出现？在粒子动力学下，位于 0 号位且人人可见的 `BOS` 天然演化成一个“引力奇点 / 领导者粒子（Leader Token）”，吸走多余的输运质量（这也是今天推荐精读的 **NeurIPS 2025 Best Paper · Gated Attention** 要正面破解的现象！）。

### 视角 2：测试时的隐式梯度下降（Test-Time Gradient Descent）
把 Softmax 拿掉，先看最简的**线性注意力**（Linear Attention）：

$$y_t = \left(\sum_{j=1}^{t} v_j k_j^\top\right) q_t = S_t \, q_t, \qquad \text{其中 } S_t = S_{t-1} + v_t k_t^\top$$

盯住递推式 $S_t = S_{t-1} + v_t k_t^\top$——它本质上是把隐状态 $S_t$ 当成一个线性模型的“快速权重（Fast Weights）”，每读入一个新键值对 $(k_t, v_t)$，就对着目标做**一步在线梯度下降（或 Hebbian 更新）**！
- **反观 Softmax Attention**：它干脆**不把历史压缩进有限矩阵 $S_t$**，而是把所有见过的样本 $(k_j, v_j)$ 原封不动存成一张**非参数记忆表**，新查询 $q_t$ 来了之后现场做**核回归（Nadaraya-Watson Kernel Smoother）**。
- 这彻底打通了 **In-Context Learning（ICL）的底层本质**：Transformer 前向传播时，注意力层真的在测试集上下文里做“隐式元优化”！

### 视角 3：现代连续 Hopfield 联想记忆网络
[Ramsauer 等人（*Hopfield Networks is All You Need*, ICLR 2021, arXiv:2008.02217）](https://arxiv.org/abs/2008.02217) 证明：一次 Softmax Attention 更新，数学上严格等价于**指数存储容量的现代连续 Hopfield 网络的一步能量最小化检索**。Query 是残缺线索，Keys 是存储模式，缩放因子 $1/\sqrt{d_k}$ 本质上是物理里的**逆温度 $\beta$**——温度越低越像精确查字典，温度越高越像取多个记忆的平滑叠加。

### 视角 4：Anthropic Circuits——动态路由、QK/OV 分离与 Induction Heads
对比 MLP 的静态权重，Self-Attention 是**输入条件化的动态计算图**。[Anthropic（2021 & 2022）](https://transformer-circuits.pub/2021/framework/index.html) 把每个头拆成两条独立电路：**QK 电路（$W_Q^\top W_K$）决定看哪**，**OV 电路（$W_O W_V$）决定搬什么**；两层因果注意力联手就会自发涌现出 **Induction Head（归纳头）**——第 1 层把前一个词贴到当前位置当标签，第 2 层再次见到 `[A]` 时直接去匹配贴着“前面是 `[A]`”标签的 `[B]`，一键实现 `[A][B] ... [A] → [B]` 的通用上下文复制。

---

## 三、谁在挑战 Softmax Causal Attention？四大竞争架构的出发点与生死权衡

Softmax Causal Attention 虽然强大，却背着三座大山：**① $O(T^2 d)$ 预填充算力墙；② $O(T^2)$ HBM 访存墙；③ 推理 Decode 时随长度线性暴涨的 $O(T)$ KV Cache 显存带宽墙**（外加标准 Softmax 强制和为 1 导致的 Attention Sink 与低秩线性瓶颈）。

2024–2026 年所有前沿架构创新，本质上都是在**对着这几座大山选一条路突围**。把它们放进同一张棋盘，你立刻就能看懂整个领域的演进逻辑：

| 竞争架构家族 | 代表工作（2024–2026） | 出发点（专攻 Attention 哪块死穴？） | 核心机制改变 | 付出的新代价 / 瓶颈 | 2025–2026 工业实战定位 |
|---|---|---|---|---|---|
| **1. 状态空间模型 & 线性注意力** | Mamba-2、**Gated DeltaNet**、RWKV-7、**Olmo Hybrid**、Qwen3.5 | 干掉 $O(T^2)$ 算力与无限增长的 $O(T)$ KV Cache | 用固定大小的矩阵状态 $S_t$ + 门控遗忘/Delta 规则在线覆写记忆，实现 **$O(1)$ 推理显存与线性复杂度** | **固定状态有信息论容量上限**：长文精确键值检索（大海捞针 / MQAR）会覆写遗忘 | **单打独斗难赢全任务，但 Hybrid 混排成主流**（如 3:1 / 7:1 的 DeltaNet + Full Attention，兼得速度与精确检索） |
| **2. 测试时训练 / 神经记忆层** | **TTT**（[arXiv:2407.04620](https://arxiv.org/abs/2407.04620)）、Google **Titans**（[arXiv:2501.00663](https://arxiv.org/abs/2501.00663)） | 顺着“隐式梯度下降”视角，嫌线性状态矩阵 $S_t$ 表达力太弱 | **把隐状态直接升级成一个小 MLP（神经记忆）**，前向读入 token 时用自监督惊喜度实时做梯度更新 | 硬件算子编排复杂、超大规模（70B+）训练吞吐与稳定性仍在打磨 | 极有潜力的前沿范式：把序列建模彻底统一成 **Online Meta-Learning** |
| **3. 原生稀疏 & 低秩注意力** | DeepSeek **MLA**、DeepSeek **NSA**（ACL 2025, [arXiv:2502.11089](https://arxiv.org/abs/2502.11089)）、Kimi **MoBA** | 不放弃 Softmax 精确检索，利用**真实注意力极度稀疏且低秩**的事实 | **MLA**：通道维压低秩潜向量+矩阵吸收省 KV；**NSA**：端到端原生训练“粗压缩 + 细选块 + 局部滑窗”三路硬件对齐稀疏 | 路由/选块超参和底层 Triton/CUDA kernel 工程门槛极高 | **超长上下文（64K–1M）大模型的绝对主力方案**（无损保住精确检索） |
| **4. 门控与去噪 Softmax 改良** | Qwen **Gated Attention**（NeurIPS 2025 Best Paper, [arXiv:2505.06708](https://arxiv.org/abs/2505.06708)）、Diff Transformer | 攻破标准 Softmax 的**低秩线性瓶颈**与**被迫倾倒权重的 Attention Sink** | 在 `SDPA` 输出后加极轻量的 query-dependent sigmoid 门控（或做两组注意力相减消噪） | 仍是 $O(T^2)$ 精确注意力，不单独解决超长序列复杂度 | **几乎零成本的“白嫖级”架构升级**（已直接落地 Qwen3-Next，大幅稳训+去 Sink） |
| **5. 扩散语言模型（Diffusion LLM）** | MDLM、LLaDA、Mercury、Gemini Diffusion | 直接掀翻 **Causal Mask 必须从左到右逐字生成**的假设 | 去掉因果掩码，用双向 Full Attention + 离散掩码去噪，一步并行吐出多 token | 同算力下 BPB 似然和强逻辑长思维链（CoT）仍在追赶自回归模型 | 极速并行解码、全局代码/文本编辑与填空场景的强势挑战者 |

> [!NOTE]
> **[我的理解 · 怎么把这张竞争版图记进骨子里？]**
>
> 未来三年你看任何新序列架构论文，只需要问它**两个底层问题**，10 秒就能给它精准定位：
> 1. **它的记忆载体是什么？** 是“**无损全存的 KV 字典**”（Full/Sparse Attention），还是“**固定大小的线性压缩矩阵**”（SSM/DeltaNet），还是“**边读边训的小神经网络**”（TTT/Titans）？——这直接决定了它在**精确回忆 vs 推理显存**上的帕累托位置。
> 2. **它的输运/去噪拓扑是什么？** 是“**单向因果自回归**”，还是“**双向并行迭代去噪**”（Diffusion LLM）？——这直接决定了它的**解码并行度与似然效率**。
>
> 今天我们先亲手把**最正宗的基准靶子——Causal Softmax Self-Attention**从零抽象写通；到了 W3，你会亲手写 GQA / KV Cache 与线性 Delta / MoE 替代块，亲身丈量这些权衡！

---

**衔接到第二讲**：看穿了 Attention 的本质与竞争版图，接下来看看单靠 Attention 为什么还不够——Multi-Head、残差流、Pre-LN、FFN 键值记忆和位置编码是如何拼成一台能稳定收敛的最小 Decoder 的。
