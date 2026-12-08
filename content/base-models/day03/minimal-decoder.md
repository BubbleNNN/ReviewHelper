---
title: 第二讲 · Multi-Head、残差流与最小 Decoder 为什么非得这么拼？
summary: 讲清 Multi-Head 并行子空间路由、Anthropic 残差流总线视角、Pre-LN 救活深层训练的理论证据、GPT-2 的 1/√(2L) 初始化缩放、FFN 键值记忆假说与位置编码的必要性。
tags: Day 3, Pretrain, Architecture, Decoder
order: 2
---

单个 Causal Self-Attention 层只能算一次加权平均，离一个能真正写文章、做推理的语言模型还差四块关键拼图：**多头（Multi-Head）、残差连接 + 归一化（Residual & Pre-LN）、前馈网络（FFN）、位置编码（Positional Embedding）**。

这一讲不按零件说明书枯燥报菜名，而是直接回答每个组件背后的**“非它不可的理由”**与一线训练 Know-how。

## 一、Multi-Head：把单一焦点拆成多个并行专业小组

假设你正在预测句子 `"The trophy didn't fit into the brown suitcase because it was too [?]` 的下一个词。为了猜对 `big`（指代 trophy）还是 `small`（指代 suitcase），模型在同一个位置上**同时需要追踪多条完全不同的关系**：
- 一条线盯住**局部语法**（`was too` 后面该接形容词）；
- 一条线盯住**指代关系**（`it` 指向 `trophy`）；
- 一条线盯住**动词逻辑**（`didn't fit` 决定大小方向）。

如果只有一个注意力头，单个 `softmax` 分布往往只能把高权重压在一两个位置上，很难同时干好几件完全不同的事。

**Multi-Head Attention 的解法极优雅**：不增加总维度 $d$，而是把 $d$ 均匀切成 $H$ 份（每头维度 $d_k = d / H$，例如我们 17M 小模型 $d=384, H=6, d_k=64$）。每个头在自己独立的低秩子空间里各自做 QKV 投影和因果注意力，算完后把 $H$ 份输出直接拼接（concat）回 $d$ 维，最后过一个输出投影矩阵 $W_O \in \mathbb{R}^{d \times d}$ 汇总。

> [!NOTE]
> **一线工程视角：Multi-Head 并没有比单头多花线性投影参数！**
>
> 合并实现时，Q/K/V 依然只需要 $3 d^2$ 个参数，输出投影 $W_O$ 是 $d^2$ 个参数，总计 **$4 d^2$**——和单头一模一样！在代码里，你既可以把 QKV 写成三个独立的 `Linear(d, d)`，也可以合成一个 `Linear(d, 3*d)` 一次矩阵乘算完再 `split` + `view(B, T, H, d_k).transpose(1, 2)`。**两者数学 100% 等价**，后者在 GPU 上减少 kernel launch 次数更快；今天由你自己决定怎么抽象！

## 二、用“残差流（Residual Stream）”看透整个 Decoder Block

大多数教材把 Transformer 画成一层压一层的“汉堡包”，但 [Anthropic《A Mathematical Framework for Transformer Circuits》（2021）](https://transformer-circuits.pub/2021/framework/index.html) 提出了一个好用十倍的视角——**把残差连接想象成一条贯穿从底到顶的“共享内存总线（Residual Stream）”**：

<div class="flow"><span>Token + Pos Emb<small>写入总线 x₀</small></span><i>→</i><span class="f-infra">x + Attn(LN(x))<small>跨位置搬运信息并累加</small></span><i>→</i><span class="f-rl">x + FFN(LN(x))<small>单位置查表计算并累加</small></span><i>→</i><span>重复 L 层</span><i>→</i><span class="f-accent">Final LN → LM Head<small>从总线读出 Logits</small></span></div>

在这个视角下，每一层的 Attention 和 FFN 都只是**插在总线上的读写插件**：
- 先从总线 `x` 读出当前状态（过一次 LayerNorm）；
- 算出一份增量 $\Delta x$，用加法 `x = x + Δx` 写回总线；
- **甚至连 Multi-Head 里的 $H$ 个头，本质上都是各自独立往总线里做加法的并行插件**（因为分块拼接再乘 $W_O$ 等价于 $\sum_{h=1}^H O_h W_O^{(h)}$）！

### 为什么现代模型全抛弃了原论文的 Post-LN，改用 Pre-LN？

2017 年原版 Transformer 把 LayerNorm 放在残差加法**外面**：$x' = \operatorname{LN}(x + \operatorname{SubLayer}(x))$（**Post-LN**）。
而从 GPT-2、Llama 到今天几乎所有现代 Decoder，全都把 LayerNorm 挪进了残差分支**里面**：$x' = x + \operatorname{SubLayer}(\operatorname{LN}(x))$（**Pre-LN**），并在最后一层输出前补一个 `Final LN`。

为什么？[Xiong 等人（*On Layer Normalization in the Transformer Architecture*, ICML 2020, arXiv:2002.04745）](https://arxiv.org/abs/2002.04745) 用平均场理论一针见血地给出了证明：
- **Post-LN 的死穴**：反向传播经过主干时，梯度每退一层就要被 `LayerNorm` 的雅可比矩阵缩放一次，导致**初始化时顶层参数梯度暴大、底层梯度极小**。如果没有极其精细的学习率 warmup，训练前几步直接炸成 NaN！
- **Pre-LN 的救赎**：主干残差通路变成了一条**毫无阻挡的纯加法高速公路**（$\frac{\partial x_L}{\partial x_0}$ 里直接含有一个单位矩阵 $I$），梯度初始化就极其健康平稳，哪怕不加 warmup 也能稳稳训起来！

> [!TIP]
> **顶级一线 Know-how（GPT-2 §2.3 & Karpathy `nanoGPT`）：残差输出投影为什么要乘 $\dfrac{1}{\sqrt{2L}}$？**
>
> Pre-LN 虽然救活了梯度，却带来一个小副作用：一个 $L$ 层的 Decoder 里，总线 `x` 一共经历了 **$2L$ 次残差加法**（每层 1 次 Attention + 1 次 FFN）。如果每次加进来的增量方差都是 $1$，到了第 $L$ 层，总线激活的方差就会膨胀成 $2L$ 倍！
>
> 所以 [GPT-2 论文 §2.3](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) 和 Andrej Karpathy 的 [`nanoGPT`](https://github.com/karpathy/nanoGPT) 都藏着一行极其关键的初始化细节：把每个残差分支的**最后一个线性投影层**（Attention 的 $W_O$ 和 FFN 的第二层输出投影）的权重初始化标准差按 **$\dfrac{0.02}{\sqrt{2L}}$** 缩小，保证不管堆 8 层还是 80 层，残差流方差始终稳如泰山！

## 三、FFN（前馈网络）到底在干什么？为什么它占了模型三分之二的参数？

看完 Attention，很多人会疑惑：既然 Attention 这么神，为什么每层后面非得拖一个结构极其笨重的两层 MLP（先升维 $d \to 4d$，过 GELU/ReLU 激活，再降维 $4d \to d$），参数量高达 $8 d^2$，整整是 Attention（$4 d^2$）的两倍？

从系统分工看，Transformer 的每一层都在做一场**空间与通道的接力**：
- **Attention = Token Mixing（跨位置搬运信息）**：只做线性加权平均，本身几乎没有非线性特征变换能力；
- **FFN = Channel Mixing（单位置深度思考与查表）**：对每个 token 独立做高维非线性映射，把 Attention 刚搬过来的多源上下文线索“融合成新概念”。

更深一层，[Geva 等人（*Transformer Feed-Forward Layers Are Key-Value Memories*, EMNLP 2021）](https://aclanthology.org/2021.emnlp-main.446/) 发现了一个极其震撼的事实：**FFN 的第一层矩阵 $W_1$ 就像几千上万把“模式检测钥匙（Keys）”，第二层矩阵 $W_2$ 就像对应的“知识值（Values）”**！
- 当某个隐状态触发了第 $i$ 个神经元（例如检测到“法国首都”的语义模式），$\operatorname{GELU}(x W_1)_i$ 就会亮起，把 $W_2$ 的第 $i$ 行（对应“巴黎”的特征向量）直接加进残差流！
- 这也是为什么现代大模型（包括 MoE 架构）疯狂扩容的都是 FFN 层——**Attention 是短期工作记忆和搬运工，FFN 是海量的长期参数化事实记忆库！**

## 四、没有位置编码的 Transformer 是“词袋”

最后一块拼图：如果直接把词嵌入送进 Self-Attention，你会发现一个尴尬的数学事实——**自注意力本身对序列顺序完全失明**（数学上叫**置换等变性 Permutation Equivariance**）。

拿句子 `"狗咬人"` 和 `"人咬狗"` 来说：如果不加位置信息、只看两两内积 $q_i^\top k_j$，在集合意义下每个词看见的邻居完全一样（加上因果掩码虽然能区分谁在谁前面，但模型根本分不清“前 1 个词”和“前 50 个词”的距离远近！）。

为了把位置信息注入残差流，有两代主流做法：
1. **第一代（GPT-2 路线 · 今天最小 Decoder 采用）**：建一张可学习的位置嵌入表 $P \in \mathbb{R}^{T_{\max} \times d}$，在入口直接相加 $x_0 = E[\text{token\_ids}] + P[0 \dots T-1]$。极其直观、3 行代码就能跑通整个最小闭环；缺点是超出训练长度 $T_{\max}$ 就查不到表，没法外推。
2. **第二代（Llama / Qwen / DeepSeek 现代标配 · 下周 W2 升级）**：**RoPE（旋转位置编码）**，把相对位置信息直接旋转进每一层的 $Q$ 和 $K$ 里，同时把 LayerNorm 升级为 **RMSNorm**、把普通 GELU FFN 升级为 **SwiGLU**。

> [!KEY]
> **今天（Day 3）的架构边界**：我们先用最干净、零黑盒的 **Pre-LN + Learned Pos Emb + Causal Multi-Head Attention + GELU FFN + Weight Tying** 搭出最小 Decoder 闭环，把数据流、张量形状、梯度和防泄漏测试焊死；下周 W2 再逐一替换成 RMSNorm / RoPE / SwiGLU 并做受控消融！

---

**衔接到第三讲**：积木和最小 Decoder 的结构都清楚了。现在我们把视野从“怎么算”拉高到第一性原理——看看这套结构在**最优传输（OT）、隐式梯度下降和现代 Hopfield** 眼里到底在做什么，以及五大竞争架构分别从哪里向它发起挑战。
