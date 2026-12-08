---
title: 第二讲 · 从单头到最小 Decoder：四块核心积木的数学推导与架构图
summary: 逐一证明四块积木为什么非加不可：Multi-Head 的低秩并行求和分解、Pre-LN vs Post-LN 的链式法则梯度推导与 1/√(2L) 方差缩放、FFN 键值记忆展开、无位置编码的置换等变性证明。
tags: Day 3, Pretrain, Architecture, Derivation
order: 2
---

单个 Causal Self-Attention 层只能算一次加权平均，离一台能真正稳定训练、记住知识的语言模型还差四块核心积木：**Multi-Head、Pre-LN 残差流、FFN、位置编码**。

这一讲按同一个铁律推进：**每加一块积木，都先问“不加它会出什么数学毛病”，再把核心公式一行一行推透，配上计算图。**

---

## 一、积木 1：Multi-Head Attention 的低秩并行求和分解

假设句子是 `"The trophy didn't fit into the brown suitcase because it was too [?]`。在预测最后一个词时，模型需要**同时**追踪局部语法（`was too` 后接形容词）、指代关系（`it → trophy`）和动词反义逻辑（`didn't fit`）。单个 Softmax 分布往往只把概率压在 1–2 个位置上，很难同时干好几件完全正交的活。

**Multi-Head 的做法**：把总宽度 $d$ 均匀切成 $H$ 个头，每头宽度 $d_k = d / H$（如我们 17M 小模型 $d=384, H=6, d_k=64$）。每个头 $h \in \{1, \dots, H\}$ 独立拥有投影矩阵 $W_Q^{(h)}, W_K^{(h)}, W_V^{(h)} \in \mathbb{R}^{d \times d_k}$，各自算完输出 $O^{(h)} \in \mathbb{R}^{T \times d_k}$，横向拼接后再过输出投影 $W_O \in \mathbb{R}^{d \times d}$。

### 一个极其重要的代数真相：多头 = $H$ 条独立低秩电路的**加法叠加**！

把 $W_O \in \mathbb{R}^{d \times d}$ 按行切成 $H$ 个水平分块 $W_O^{(h)} \in \mathbb{R}^{d_k \times d}$，按分块矩阵乘法展开：

$$\operatorname{MHA}(X) = \big[O^{(1)}, \dots, O^{(H)}\big] \begin{pmatrix} W_O^{(1)} \\ \vdots \\ W_O^{(H)} \end{pmatrix} = \sum_{h=1}^{H} O^{(h)} W_O^{(h)} = \sum_{h=1}^{H} A^{(h)} \, X \underbrace{\big(W_V^{(h)} W_O^{(h)}\big)}_{\text{秩} \le d_k \text{ 的 OV 电路}}$$

**这条等式直接给你两个一线直觉**：
1. **参数量一分没多花**：总线性投影参数是 $H(3 d d_k + d_k d) = 4 d^2$，和单头完全一样！
2. **Anthropic 的“残差流总线”视角（[Transformer Circuits, 2021](https://transformer-circuits.pub/2021/framework/index.html)）**：所有 $H$ 个头并不是“拼在一起互相纠缠”，而是**彼此完全独立地往同一条残差流 `x` 上做加法写入**！每个头拆成两条独立双线性电路：
   - **QK 电路** $W_Q^{(h)} (W_K^{(h)})^\top$：决定“看哪几个历史位置”；
   - **OV 电路** $W_V^{(h)} W_O^{(h)}$：秩不超过 $d_k$，决定“把什么低秩子空间信息搬进残差流”。

---

## 二、积木 2：Pre-LN vs Post-LN 的梯度推导与 $1/\sqrt{2L}$ 方差缩放

2017 年原版 Transformer 用的是 **Post-LN**（把 LayerNorm 放在残差加法外面），但今天 GPT-2、Llama、Qwen、DeepSeek 几乎全员改成了 **Pre-LN**（把 LayerNorm 放进残差分支里面）。为什么？对比一下两者的反向传播图和链式法则就彻底明白了！

<div class="diagram"><svg viewBox="0 0 680 230" width="680" height="230" xmlns="http://www.w3.org/2000/svg"><defs><marker id="ar3" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" class="d-arrow"/></marker></defs><text x="165" y="22" text-anchor="middle" class="d-text" font-weight="600">Post-LN（2017 原版：梯度穿过 LN 缩放）</text><rect x="115" y="182" width="100" height="32" rx="6" class="d-box"/><text x="165" y="202" text-anchor="middle" class="d-text">x_l</text><path d="M165,182 L165,112" class="d-line" marker-end="url(#ar3)"/><path d="M165,168 L245,168 L245,148" class="d-line" marker-end="url(#ar3)"/><rect x="198" y="114" width="96" height="32" rx="6" class="d-fill"/><text x="246" y="134" text-anchor="middle" class="d-text">SubLayer</text><path d="M245,114 L245,98 L182,98" class="d-line" marker-end="url(#ar3)"/><circle cx="165" cy="98" r="14" class="d-box"/><text x="165" y="102" text-anchor="middle" class="d-text" font-weight="700">+</text><path d="M165,84 L165,68" class="d-line" marker-end="url(#ar3)"/><rect x="108" y="34" width="114" height="32" rx="6" class="d-rl"/><text x="165" y="54" text-anchor="middle" class="d-text" font-weight="600">LayerNorm（拦路）</text><line x1="340" y1="16" x2="340" y2="218" stroke="var(--line)" stroke-dasharray="4 4"/><text x="510" y="22" text-anchor="middle" class="d-text" font-weight="600">Pre-LN（现代标配：无损梯度高速公路）</text><rect x="460" y="182" width="100" height="32" rx="6" class="d-box"/><text x="510" y="202" text-anchor="middle" class="d-text">x_l</text><path d="M510,182 L510,66" stroke="var(--infra)" stroke-width="2.6" fill="none" marker-end="url(#ar3)"/><text x="458" y="122" text-anchor="middle" class="d-muted">纯加法直通 I</text><path d="M510,168 L595,168 L595,152" class="d-line" marker-end="url(#ar3)"/><rect x="548" y="122" width="94" height="28" rx="6" class="d-infra"/><text x="595" y="140" text-anchor="middle" class="d-text">LayerNorm</text><path d="M595,122 L595,104" class="d-line" marker-end="url(#ar3)"/><rect x="548" y="74" width="94" height="28" rx="6" class="d-fill"/><text x="595" y="92" text-anchor="middle" class="d-text">SubLayer</text><path d="M595,74 L595,52 L526,52" class="d-line" marker-end="url(#ar3)"/><circle cx="510" cy="52" r="14" class="d-accent"/><text x="510" y="56" text-anchor="middle" class="d-text" font-weight="700">+</text></svg></div>

### 1. 链式法则对比（[Xiong et al., ICML 2020, arXiv:2002.04745](https://arxiv.org/abs/2002.04745)）
- **Pre-LN 展开**：把 $L$ 个子层一路展开，第 $L$ 层输出就是初始输入加上全部增量：
  $$x_L = x_0 + \sum_{\ell=1}^{L} F_\ell\big(\operatorname{LN}(x_{\ell-1})\big)$$
  对任意底层的 $x_0$ 求偏导，直接出现一个**无损单位矩阵 $I$**：
  $$\frac{\partial \mathcal{L}}{\partial x_0} = \frac{\partial \mathcal{L}}{\partial x_L}\left( \mathbf{I} + \sum_{\ell=1}^{L} \frac{\partial F_\ell(\operatorname{LN}(x_{\ell-1}))}{\partial x_0} \right)$$
  哪怕网络堆到 100 层，顶层梯度也能沿单位矩阵 $I$ 原封不动传回第 0 层，初始化时每层梯度尺度极其平稳，不再对 warmup 极度敏感。
- **Post-LN 的痛点**：因为 $\operatorname{LN}(c \cdot u) = \operatorname{LN}(u)$，对输入放大 $c$ 倍求导会吐出一个 **$1/c$ 的缩放因子**！在 Post-LN 里，主干每经过一层都要乘一次 LayerNorm 雅可比，Xiong 等人用平均场理论证明：初始化时靠近输出层的梯度显著偏大、越往底层越被压缩，没有精细 warmup 几步就会训炸！

### 2. Pre-LN 的副作用与 GPT-2 的 $\dfrac{1}{\sqrt{2L}}$ 缩放推导
Pre-LN 带来一个隐蔽问题：每层 Block 包含 **2 次残差加法**（Attention 一次 + FFN 一次），$L$ 层总共加了 **$2L$ 次**！
假设初始输入方差 $\operatorname{Var}(x_0) = 1$，每个残差分支输出 $\Delta x_k$ 彼此近似独立且方差为 $\sigma^2$，则第 $L$ 层残差流的方差会随深度线性膨胀：

$$\operatorname{Var}(x_L) = \operatorname{Var}(x_0) + \sum_{k=1}^{2L} \operatorname{Var}(\Delta x_k) = 1 + 2L\sigma^2$$

如果堆 48 层（$2L = 96$），顶层残差流激活值会被撑大近 10 倍！
**解法（[GPT-2 §2.3](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) & Karpathy `nanoGPT`）**：将每个残差分支的**最后一层输出投影**（Attention 的 $W_O$ 和 FFN 的 $W_2$）初始化标准差缩小 $\dfrac{1}{\sqrt{2L}}$（即 $\text{std} = \frac{0.02}{\sqrt{2L}}$）。此时每项方差变为 $\frac{\sigma^2}{2L}$，于是：

$$\operatorname{Var}(x_L) = 1 + 2L \cdot \frac{\sigma^2}{2L} = 1 + \sigma^2 = \mathbf{O(1)}$$

无论 8 层还是 80 层，残差流的方差彻底与深度解耦！

---

## 三、积木 3：FFN 展开后，数学上就是一张静态 Key-Value 记忆表！

每层 Attention 后面都紧跟着一个两层前馈网络（通常升维 4 倍，参数量 $8d^2$，占整台模型参数的 **2/3**）：

$$\operatorname{FFN}(x) = \operatorname{GELU}(x W_1 + b_1)\, W_2, \qquad W_1 \in \mathbb{R}^{d \times d_{\text{ff}}},\ W_2 \in \mathbb{R}^{d_{\text{ff}} \times d}$$

很多人只把它当黑盒 MLP，但 [Geva 等人（*Transformer Feed-Forward Layers Are Key-Value Memories*, EMNLP 2021](https://aclanthology.org/2021.emnlp-main.446/)）做了一步极其简单的矩阵展开——把 $W_1$ 按**列**拆成 $d_{\text{ff}}$ 个向量 $k_1, \dots, k_{d_{\text{ff}}}$，把 $W_2$ 按**行**拆成 $d_{\text{ff}}$ 个向量 $v_1, \dots, v_{d_{\text{ff}}}$，于是矩阵乘法精确等于：

$$\operatorname{FFN}(x) = \sum_{i=1}^{d_{\text{ff}}} \underbrace{\operatorname{GELU}\big(x^\top k_i + b_{1,i}\big)}_{\text{第 } i \text{ 条记忆的激活门控 } m_i(x)} \cdot \underbrace{v_i}_{\text{第 } i \text{ 条知识向量}}$$

**把这条公式和第一讲的 Attention 上下摆在一起看，整座 Transformer 的分工瞬间透明**：

| 对比维度 | Self-Attention（$O = \sum_{j=1}^T a_{t,j} v_j$） | FFN（$\sum_{i=1}^{d_{\text{ff}}} m_i(x) v_i$） |
|---|---|---|
| **查的是哪张表？** | **动态工作记忆**：当前句子里前面 $T$ 个 token 的 $K, V$ | **静态长期知识库**：训练时固化进权重的 $d_{\text{ff}}$ 条参数 $(k_i, v_i)$ |
| **混合方向** | **Token Mixing**（跨时间位置搬运信息） | **Channel Mixing**（单位置内部做非线性特征组合与事实检索） |
| **归一化方式** | Softmax（强迫 $T$ 个位置互相竞争总计 1 份权重） | 逐神经元独立 GELU/SwiGLU（可同时激活上百条独立知识！） |

---

## 四、积木 4：三行证明——为什么没有位置编码的 Transformer 是“词袋”？

假设把输入序列 $X \in \mathbb{R}^{T \times d}$ 的行顺序任意打乱，等价于左乘一个**置换矩阵** $P \in \{0,1\}^{T\times T}$（每行每列恰有一个 1，满足正交性质 $P^\top P = P P^\top = I$）。

看无因果掩码、无位置编码的自注意力作用在打乱后的序列 $PX$ 上会发生什么：

$$Q' = P X W_Q = P Q, \qquad K' = P K, \qquad V' = P V$$

$$\operatorname{Attn}(P X) = \operatorname{softmax}\!\left(\frac{(PQ)(PK)^\top}{\sqrt{d_k}}\right)(PV) = \operatorname{softmax}\!\left(P \frac{QK^\top}{\sqrt{d_k}} P^\top\right) P V$$

因为 `softmax` 按行独立运算且列求和与排列顺序无关，置换矩阵可以直接提出来：$\operatorname{softmax}(P S P^\top) = P \operatorname{softmax}(S) P^\top$！再结合 $P^\top P = I$：

$$\operatorname{Attn}(P X) = P \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) \underbrace{P^\top P}_{I} V = \mathbf{P \operatorname{Attn}(X)}$$

这就是**置换等变性（Permutation Equivariance）**：把 `"狗 咬 人"` 打乱成 `"人 咬 狗"`，每个词看到的邻居集合一模一样，输出只是跟着同样重排！（哪怕加上 Causal Mask 区分了先后，网络依然分不清一个词是在“前 1 步”还是“前 50 步”出现。）

因此必须在入口显式注入位置信息：
- **今天（Day 3 最小闭环）**：先用最干净透明的**可学习绝对位置嵌入** $x_0 = E[\text{ids}] + P[0 \dots T-1]$（GPT-2 路线），3 行代码就能把整条闭环跑通；
- **下周（W2 现代 Decoder 升级）**：我们再亲手把绝对位置嵌入换成 **RoPE**（直接旋转每层的 $Q, K$ 使内积只依赖相对距离 $q-k$），并同步把 LayerNorm → **RMSNorm**、GELU FFN → **SwiGLU**。

---

**衔接到第三讲**：现在你已经把最小 Decoder 的每一行公式都推透了。下一讲我们把视野拉到科研最前沿——**完整推导 Optimal Transport（最优传输）粒子流、线性注意力 = 一步梯度下降 → Gated DeltaNet → TTT/Titans**，把现代所有竞争架构的数学公式放上同一张桌面拆干净！
