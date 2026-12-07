---
title: 第一讲 · Causal Self-Attention 到底在算什么？
summary: 从 RNN 的固定状态瓶颈走到 Scaled Dot-Product Attention，推导除以 √d_k 的方差真相，并结合 Anthropic Circuits 与 Induction Heads 讲透注意力的本质与系统瓶颈。
tags: Day 3, Pretrain, Attention, Transformer
order: 1
---

前两天我们把文本切成了整数、拼成了规整的 Batch、写出了数值稳定的 Masked Cross-Entropy——但模型本身还停留在“只看当前这一个 token”的 Bigram 阶段。

今天正式跨入现代大语言模型的心脏：**Causal Self-Attention（因果自注意力）**。它到底解决了什么死胡同？公式里那个神秘的 $\sqrt{d_k}$ 到底在救什么命？从机理视角看，它本质上又在做什么？

## 一、研究动机：为什么 RNN 撞了南墙，Attention 成了破局者？

在 Transformer 之前，序列建模的霸主是 RNN / LSTM。它们处理句子的方式像一根**单行水管**：每读一个词，就把整段历史强行挤进一个固定长度的隐状态向量 $h_t$ 里。这带来两个硬伤：

1. **信息瓶颈（长程失忆）**：不管前面读了 10 个字还是 1,000 个字，全都得塞进同一个 $d$ 维向量里。等读到句尾需要回头查第 3 个词时，早期的信息已经被反复覆写稀释殆尽。
2. **串行锁死（吃不满 GPU）**：算 $h_{100}$ 必须先等 $h_{99}$ 算完，哪怕手握千张 GPU，时间步也只能一步步串行往前爬，完全没法并行训练。

2014 年，Bahdanau 等人在机器翻译里迈出第一步：解码时不再死盯最后一个隐状态，而是**回头给编码器所有历史位置动态打分、加权求和**——这就是注意力的雏形。

2017 年，[Vaswani 等人（*Attention Is All You Need*, NeurIPS 2017）](https://arxiv.org/abs/1706.03762) 干脆把循环结构整个砍掉：**让序列里的每一个位置直接和所有允许看见的历史位置两两对话。** 任意两个词之间的通信距离从 $O(T)$ 瞬间缩短到 **$O(1)$**，而且训练时整条序列 $T$ 个位置可以**一次性并行算完**！

## 二、拆开公式：一步步看清 Scaled Dot-Product Attention

给定当前序列的隐状态 $X \in \mathbb{R}^{T \times d}$，先用三组线性投影把它变成三份角色截然不同的向量：
- **Query ($Q = X W_Q$)**：我当前位置**想找什么信息**？（查询问题）
- **Key ($K = X W_K$)**：我这个历史位置**存了什么标签**？（地址索引）
- **Value ($V = X W_V$)**：如果选中了我，我**往外搬什么内容**？（实际载荷）

单头因果自注意力的完整计算只有四步：

<div class="flow"><span>算匹配分<small>S = QKᵀ / √d_k [T, T]</small></span><i>→</i><span class="f-infra">因果屏蔽<small>未来位置填 -∞</small></span><i>→</i><span class="f-rl">行归一化<small>A = softmax(S)</small></span><i>→</i><span class="f-accent">加权聚合<small>O = A · V [T, d_v]</small></span></div>

$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M_{\text{causal}}\right) V$$

其中 $M_{\text{causal}}$ 在允许看见的位置（$k \le q$）为 $0$，在未来位置（$k > q$）为 $-\infty$。

### 为什么要除以 $\sqrt{d_k}$？（别背口诀，三行算清楚！）

假设 $q, k \in \mathbb{R}^{d_k}$ 的每个分量彼此独立，均值为 $0$、方差为 $1$。它们的点积是 $d_k$ 个乘积之和：

$$q^\top k = \sum_{i=1}^{d_k} q_i k_i \implies \mathbb{E}[q^\top k] = 0,\quad \operatorname{Var}(q^\top k) = \sum_{i=1}^{d_k} \operatorname{Var}(q_i)\operatorname{Var}(k_i) = \mathbf{d_k}$$

这意味着点积的典型大小会随着维度按 $\sqrt{d_k}$ 膨胀！比如 $d_k = 64$ 时，标准差就是 **8**，随便两个随机向量的点积动辄飙到 `+20` 或 `-20`。

把这种极端大数喂进 `softmax`，最大那一项概率瞬间飙到 `0.999999`，其余项全变成 `0`——**softmax 彻底进入饱和区，反向传播的梯度几乎全为 0，网络从第 0 步就学不动了！** 除以 $\sqrt{d_k}$ 恰好把点积方差重新拉回 **1**，让 softmax 稳稳待在梯度最健康的区间里。

> [!WARN]
> **写代码时一个极阴险的数值坑：`masked_fill` 遇到全 `False` 行会吐出 `NaN`！**
>
> 在标准因果掩码里，每一行至少能看见自己（对角线是 `True`），所以 `softmax(-inf, ...)` 不会出事。
> 但昨天我们写过 **Packed Document Mask**——如果某一行是纯 `PAD`，整行掩码全是 `False`！你把一整行全填成 `-inf`，再调 `softmax`，算出来就是 `exp(-inf) / 0 = 0 / 0 = NaN`，反向传播直接把整张权重表染成 `NaN`！
>
> **工程防线**：如果允许出现全屏蔽行，对 `softmax` 后的权重补一句 `torch.where(valid_row, attn, 0.0)`，或者把被屏蔽行先置零再算。另外在 FP16 下绝对不要手写 `-1e9`（FP16 最大值才 65504，`-1e9` 直接溢出成 `-inf`），直接用 `float("-inf")` 或 `torch.finfo(scores.dtype).min` 更规范。

## 三、深层 Insight：Attention 本质上到底在做什么？

不要只把 Attention 记成“几个矩阵相乘”。结合学术界和一线实验室（尤其是 Anthropic 可解释性团队）的长期剖析，至少要从**三个更深的维度**看懂它：

### 1. 本质上是“输入条件化的动态路由”（对比 MLP）
普通线性层 / MLP 的权重矩阵 $W$ 在训练完之后是**写死的**——不管输入什么句子，特征之间的连接强度都固定不变。
但 Self-Attention 的混合矩阵 $A = \operatorname{softmax}(QK^\top / \sqrt{d_k})$ 是**根据当前输入实时动态算出来的**！它相当于每读入一个新句子，网络就现场织出一张全新的有向信息传递图：读到代词 `"it"` 时，临时把一条高权重专线连向前面 30 个词里的 `"the trophy"` 或 `"the suitcase"`。

### 2. QK 电路与 OV 电路分离，以及涌现的 Induction Heads
[Anthropic《A Mathematical Framework for Transformer Circuits》（2021）](https://transformer-circuits.pub/2021/framework/index.html) 和后续的 [《In-context Learning and Induction Heads》（Olsson et al., 2022）](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) 揭示了注意力最精妙的内部机制——每个注意力头其实由两条完全独立的双线性电路组成：
- **QK 电路（$W_Q^\top W_K$）**：只回答 **“该看哪一个历史位置？”**
- **OV 电路（$W_O W_V$）**：只回答 **“如果看了那个位置，该把什么信息搬过来、怎么改写当前位置的预测？”**

最震撼的发现是：**只要叠满 2 层因果注意力，模型就会在训练中自发涌现出“归纳头（Induction Head）”**：
- 第 1 层的一个头专门负责“把**前一个词**的内容复制到当前位置”（比如看到 `[A][B]` 时，在 `[B]` 的位置记下“我前面是 `[A]`”）；
- 第 2 层的归纳头在后面再次遇到 `[A]` 时，拿着 `[A]` 当 Query 去匹配前面被贴了“我前面是 `[A]`”标签的位置（也就是 `[B]`！），然后通过 OV 电路直接把 `[B]` 复制到输出预测里！

这就是 **`[A][B] ... [A] → [B]` 的上下文学习（In-Context Learning）核心电路**——也是为什么哪怕把输入换成人造乱码，两层以上的 Transformer 依然能瞬间学会照抄上下文里的模式！

### 3. 它的死穴在哪里？（为什么后面 W3 / W11 还要折腾 GQA / Mamba / FlashAttention？）
天下没有免费的午餐。让所有位置两两直接对话的代价是：
- **计算量 $O(T^2 d)$**：序列长度翻一倍，注意力矩阵乘翻 4 倍；
- **显存与 IO 墙 $O(T^2)$**：朴素实现要把整个 `[B, H, T, T]` 的注意力分数矩阵写回显存 HBM 再读出来做 softmax，长序列时显卡大部分时间都在搬数据而不是算乘法（这就是 W11 **FlashAttention** 要解决的 IO 瓶颈）；
- **推理缓存（KV Cache）随长度线性膨胀**：每生成一个新 token 都得把前面所有历史 $K, V$ 留着重新读一遍（这就是 W3 **GQA / MLA / Mamba / Hybrid** 演进的全部动机）。

> [!KEY]
> **[我的理解 · 什么时候该把注意力记成“精确检索”，而不是“平滑压缩”？]**
>
> 后面 W3 你会学到 RNN 的现代复兴（Mamba / Gated DeltaNet 等线性状态模型），它们把复杂度降回 $O(T)$，但依然无法在所有任务上干掉 Softmax Attention——根本原因就在今天这一讲：**Softmax Attention 允许模型保留整份未压缩的原始 KV 记忆表，按需做 $O(1)$ 距离的精确检索（Exact Retrieval）**。凡是“大海捞针、精确复制、跨百词指代”的任务，它就是不可替代的黄金组件。

---

**衔接到第二讲**：搞定了单个注意力头，为什么工业界还要把它切成多个头（Multi-Head），还要套上 Pre-Norm、残差连接、FFN 和位置编码？下一讲我们把最小 Decoder 的每一块积木拼成完整蓝图。
