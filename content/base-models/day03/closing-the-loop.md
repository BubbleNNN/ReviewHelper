---
title: 第四讲 · 接通最小闭环：怎么证明你的 Decoder 真的在学、没偷看答案？
summary: 走完最小 Decoder 的完整张量形状与参数账，用三道铁证检验模型正确性：零未来泄漏测试、axp/bxq 理论下界腰斩（0.34657 → 0.17329），以及 Overfit One Batch 采样验证。
tags: Day 3, Evaluation, Debugging, Pretrain
order: 4
---

拼完第一台属于自己的 Transformer Decoder 时，最容易犯的错误就是“跑通了没报错，看 loss 降了就以为万事大吉”。

记住昨天引用过的 Karpathy 铁律：**Transformer 是全宇宙最擅长“静默作弊”的架构。** 因果掩码加错了一个维度、多头 reshape 写成了 `view` 忘了 `transpose`（把不同位置的特征搅成一锅粥！）、或者位置编码索引越界——程序全都会照常跑完。

这一讲我们先把整台最小 Decoder 的**张量形状地图**画死，再给你三道**一秒验真伪的硬核测谎仪**。

## 一、最小 Decoder 完整张量形状地图

动手写抽象之前，先把每个张量从入口到出口的形状烂熟于心（记 $B$=batch size，$T$=序列长度，$d$=模型宽度 `d_model`，$H$=头数 `n_heads`，$d_k = d/H$，$V$=词表大小）：

| 所在阶段 | 输入形状 | 核心操作 | 输出形状 |
|---|---|---|---|
| **输入嵌入** | `input_ids: [B, T]` (long) | `tok_emb(ids) + pos_emb(0..T-1)` | `[B, T, d]` |
| **QKV 投影** | `x_norm: [B, T, d]` | 线性投影 + 按头切分并转置 | `Q, K, V: [B, H, T, d_k]` |
| **注意力打分** | `Q, K: [B, H, T, d_k]` | `(Q @ K.transpose(-2, -1)) / sqrt(d_k)` | `scores: [B, H, T, T]` |
| **因果掩码 + Softmax** | `scores: [B, H, T, T]` | 屏蔽 `~attn_mask` 后沿最后一维 softmax | `attn: [B, H, T, T]` |
| **多头汇总** | `attn @ V: [B, H, T, d_k]` | `transpose(1, 2).contiguous().view(B, T, d)` + `W_o` | `[B, T, d]` |
| **FFN（4× 扩维）** | `x_norm: [B, T, d]` | `Linear(d, 4d) → GELU → Linear(4d, d)` | `[B, T, d]` |
| **输出投影（LM Head）** | `x_final: [B, T, d]` | `Final LN` + `Linear(d, V, bias=False)` | `logits: [B, T, V]` |

> [!WARN]
> **手写 Multi-Head Attention 头号高发 Bug：`view` 与 `transpose` 的顺序写反！**
>
> 当你把 `[B, T, d]` 拆成多头时，**千万不能直接 `.view(B, H, T, d_k)`**！
> 内存里相邻的是同一个 token 的 $d$ 个特征，必须先 `.view(B, T, H, d_k)` 把每个 token 自己的特征切成 $H$ 份，**然后再 `.transpose(1, 2)` 交换 `T` 和 `H` 维**，得到 `[B, H, T, d_k]`！
> 写反了的话，张量形状完全一样、代码一丁点不报错，但不同时间步的 token 特征会被切碎混在一起——**瞬间破坏因果性、造成隐蔽未来泄漏！**（下面第一道测谎仪 1 秒就能把它抓现行！）

**顺手算一下最小 Decoder 的参数量**（假设输入输出权重共享、忽略极小的 LN 偏置）：

$$N \approx \underbrace{V d}_{\text{词表嵌入}} + \underbrace{T_{\max} d}_{\text{位置嵌入}} + L \cdot \big(\underbrace{4 d^2}_{\text{MHA}} + \underbrace{8 d^2}_{\text{FFN}}\big) = (V + T_{\max})d + 12 L d^2$$

今天在 Mac CPU 上做教学验证，用极小配置（例如 $L=2, d=64, H=4, d_k=16, V=259$）只有不到 **12 万参数**，前向反向毫秒级跑完；但它的架构抽象和下周要搬上 4060 GPU 的 17M / 66M / 120M 模型**一脉相承**！

## 二、三道铁证：把所有静默 Bug 挡在正式训练之外

### 测谎仪 1：零未来泄漏测试（Causal Leakage Check）

把随机初始化的模型切到 `eval()`（关闭 dropout），任造一条长度为 $T$ 的输入序列 `x`，跑一次前向拿到 `logits_1`。然后**只改动第 $k$ 个位置（例如最后一个位置 $T-1$）的 token ID**，得到 `x_perturbed`，再前向拿到 `logits_2`：
- **铁律**：对于所有在它之前的位置 $0, 1, \dots, k-1$，必须满足：
  $$\max_{t < k} \big| \text{logits}_1[:, t, :] - \text{logits}_2[:, t, :] \big| = \mathbf{0}$$
- **哪怕差了 `1e-5` 都不行！** 只要前面动了一丝一毫，立刻去查三处：① `attn_mask` 是不是加反了（把下三角屏蔽了）；② `view` 和 `transpose` 是不是写反了；③ `LayerNorm` 是不是错按序列维 `dim=1` 而不是特征维 `dim=-1` 做了归一化！

### 测谎仪 2：`axp / bxq` 理论下界腰斩测试（最优雅的上下文能力证明！）

还记得 Day 1 那两篇只有 3 个字节的神奇文档 `axp` 和 `bxq` 吗？
- **Day 1（Bigram，只能看当前 1 个 token）**：看到 `x` 时根本不知道前面是 `a` 还是 `b`，所以 `BOS` 和 `x` 两处都是五五开（4 个 $\ln 2$ + 4 个 $0$），8 个有效位置的理论最低平均损失死卡在：
  $$\mathcal{L}^*_{\text{Bigram}} = \frac{4 \ln 2}{8} = \frac{\ln 2}{2} \approx \mathbf{0.34657\text{ nats}}$$
- **Day 3（Causal Decoder，能回头看全部历史前缀）**：

| 输入位置 | 模型能看到的完整前缀 | 正确答案 | 理论最优概率 | 最低 NLL |
|---|---|---|---|---|
| 0 | `[BOS]` | 1 次 `a`、1 次 `b` | `a: 0.5, b: 0.5` | $\ln 2$ |
| 1 | `[BOS, a]` 或 `[BOS, b]` | 永远是 `x` | `x: 1.0` | $0$ |
| 2 | `[BOS, a, x]` 或 `[BOS, b, x]` | **分别确定是 `p` 或 `q`！** | **1.0（歧义彻底消除！）** | **$0$** |
| 3 | `[BOS, a, x, p]` 或 `[BOS, b, x, q]` | 永远是 `EOS` | `EOS: 1.0` | $0$ |

现在 8 个有效位置里，**只剩开头的 2 个 `BOS` 处还是五五开**，其余 6 个位置全部 100% 确定！因此理论最低损失精准腰斩为：

$$\mathcal{L}^*_{\text{Decoder}} = \frac{2 \ln 2}{8} = \frac{\ln 2}{4} \approx \mathbf{0.17329\text{ nats}}$$

> [!KEY]
> **为什么这个测试比任何文字解释都爽？**
> - 如果你的 Decoder 训完卡在 `0.346` 下不去 → 你的 Attention **根本没学会看历史**（多半是残差盖过了注意力、或者 mask 把历史屏蔽了）！
> - 如果你的 Decoder 训完跌穿了 `0.173` 甚至接近 `0.0` → 你的模型**在 `BOS` 处偷看到了未来**（未来泄漏或没把两篇文档一起算）！
> - 只有当你的 Decoder **稳稳停在 `0.1733` 左右，且给 `[BOS, a, x]` 预测 `p` 的概率接近 `1.0`、给 `[BOS, b, x]` 预测 `q` 的概率接近 `1.0`**，你才拿到了铁证：你的 Self-Attention 真正活过来了！

### 测谎仪 3：Overfit One Batch + 第一次自回归采样

挑一小批 2–4 句互不相同的真实文本（例如几句代码或中英文句子），用你昨天和今天亲手写的整套闭环：

<div class="flow"><span>Day 1 BPE<small>encode</small></span><i>→</i><span class="f-infra">Day 2 Batch<small>BOS / EOS / PAD</small></span><i>→</i><span class="f-rl">Day 3 Decoder<small>logits [B, T, V]</small></span><i>→</i><span class="f-accent">Day 2 Masked CE<small>backward + AdamW</small></span></div>

在 Mac CPU 上训 150–300 步：
1. 初始第 0 步 loss 应该贴近 $\ln V$；
2. 几秒钟内 loss 应该丝滑压到 **`< 0.05`**（过拟合单 batch 成功！）；
3. 写一个最简自回归生成循环（给定前缀前向 → 取最后一个位置 logits → argmax / 温度采样拼回输入 → 遇到 `EOS` 停止），亲眼看着自己从零写出来的 Transformer 把训练句一字不差地续写出来，并在 `EOS` 处干脆停住！

---

**准备动手！** 明天（Day 3）的代码实践采用全新的 **“行为契约 + 自由工程抽象”** 模式——我们不再帮你把内部类全写死，而是把模块设计权交给你，同时把每一个输入/输出张量的意义、形状和 dtype 标得清清楚楚。详见下一篇 [实践 · Day 3 执行卡](#base-day03-lab)。
