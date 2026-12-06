---
title: 第三讲 C · 三种 Mask 与“零步查错”方法论
summary: 彻底区分 Causal Mask、Padding Mask 与 Loss Mask，讲透为什么 EOS 不会自动阻断注意力、Llama 3 与 FlexAttention 如何做文档掩码，以及 Karpathy 的四项零步验收法。
tags: Day 2, Evaluation, Masking, Debugging
order: 3
---

前两讲我们造好了 Batch，写好了 Loss。但在你把整条管线接上真正的神经网络之前，必须先解决两个极度致命的问题：

1. **代码里到处都在传 `mask`，到底有几种 mask？谁管谁？**
2. **神经网络最可怕的不是报错崩溃，而是“跑得通、loss 也在降，但其实算错了”——怎么在训练第 0 步之前，就拿铁证证明管线没 bug？**

## 一、一张表彻底分清三种 Mask

新手写 Transformer 最容易把 `attention_mask`、`padding_mask`、`causal_mask`、`loss_mask` 搅成一锅粥。记住一个最简单的判别口诀：**看它卡在流水线的哪一站、管的是“眼睛”还是“成绩单”！**

<div class="flow"><span>Input IDs [B, T]</span><i>→</i><span class="f-infra">Attention 层<small>受 Causal + Padding (+ Doc) Mask 控制</small></span><i>→</i><span>Logits [B, T, V]</span><i>→</i><span class="f-accent">Loss 计算<small>只受 Loss Mask 控制</small></span></div>

| Mask 名称 | 典型形状 | 控制什么？ | 作用位置 | 漏掉它会发生什么？ |
|---|---|---|---|---|
| **Causal Mask** | $[T, T]$ | **时间可见性**：位置 $t$ 只能看 $j \le t$，绝不能偷看未来 | Attention score（softmax 前加 $-\infty$） | 模型直接抄下一个词，loss 光速归零，推理彻底废掉 |
| **Padding Mask** | $[B, T]$ | **输入有效性**：标记哪些输入位置是凑数的 `PAD` | Attention score（让有效 token 别去 attend `PAD`） | 真实 token 把注意力浪费在 `PAD` 噪声上；若用左填充更会打乱位置 |
| **Loss Mask** | $[B, T]$ | **监督有效性**：标记哪些位置的预测误差要算进梯度 | Cross-Entropy 分子与分母 | 模型拼命去学怎么预测 `PAD`（或者在 SFT 里去背用户的 Prompt） |

> [!KEY]
> **必须刻进脑子的区分：Padding Mask 和 Loss Mask 绝不是同一个东西！**
>
> 今天在纯 Pretrain + Right Padding 里，你会发现 `loss_mask` 为 1 的位置和有效输入几乎高度重合（除了文档尾部的 `EOS` 输入位）。但这只是巧合！
>
> 到了第 8 周做 **SFT（监督微调）** 时，一条样本长这样：`[Prompt: "写一首关于春天的诗"] + [Assistant: "春风又绿江南岸..."] + [PAD...]`：
> - **Prompt 部分**：`padding_mask = 1`（模型**必须看见**用户的提问，不然答什么？），但 **`loss_mask = 0`**（我们不要求模型去背诵用户的提问，只监督 Assistant 的回答！）；
> - **PAD 部分**：`padding_mask = 0` 且 `loss_mask = 0`。
>
> 从今天起把这两个 mask 分开设计，后面写 SFT 和 RL 时你就不会踩进一个大坑。

*(小细节补充：严格来说，如果采用 **Right Padding + Causal Mask**，有效正文位置 $t$ 的右侧才是 `PAD`，它本来就被因果掩码挡住了，压根看不到后面的 `PAD`；但养成显式构造 `padding_mask` 的习惯极其重要——一旦以后遇到推理批处理常见的 **Left Padding**，或者给 `PAD` 位置本身做前向，少了 `padding_mask` 就会立刻出乱子。)*

## 二、最容易被直觉骗过的陷阱：`EOS` 不会自动筑起 Attention 墙！

前面讲到大规模预训练常用 **Sequence Packing**：把一篇《红烧肉菜谱》和一篇《Python 异步编程》用 `EOS` 隔开，首尾相接地塞进同一条 8,192 长度的序列里：

```text
[BOS] 准备 五花肉 切块 ... [EOS] [BOS] import asyncio def main ... [EOS]
```

很多初学者会下意识觉得：“中间不是插了 `EOS` 吗？模型看到 `EOS` 就知道前面那篇结束了，不会串味吧？”

**大错特错！** 在 Transformer 的矩阵乘法里，`EOS` 只是嵌入表里普普通通的一行向量，它没有任何硬件级的“隔断魔法”。只要 Attention 里用的是标准下三角 Causal Mask，**`import asyncio` 这个位置照样可以把注意力打到前面的 `五花肉` 上**！

### 工业界真实演进：以前懒得隔离，为什么现在 Llama 3 / SmolLM3 全都加上了？

这里藏着一段非常真实的一线工程权衡史：
- **早期大模型（GPT-3 / Llama 1 / Llama 2 时代）**：大家确实没加文档隔离掩码，全靠模型自己学着“看到 `EOS` 就尽量别往前看”。原因很现实：在 2K–4K 短上下文下，实测加不加对短任务困惑度差别不大；而且如果为了隔离文档去构造一个稠密的 4D float mask `[B, 1, T, T]`，既吃爆显存，又没法直接调用最早期的 FlashAttention！
- **长上下文时代彻底变天**：当上下文拉到 8K、64K、128K 时，一条打包序列里可能塞进几十篇风马牛不相及的短文档。此时跨文档注意力干扰（cross-document distraction）会显著拖累长程检索与训练稳定性。
- **现代大厂标配——Intra-document Masking（块对角文档掩码）**：
  - Meta 在 [Llama 3 技术报告（arXiv:2407.21783）](https://arxiv.org/abs/2407.21783) 中明确写道：预训练 8,192 序列时，专门使用掩码**确保 self-attention 绝不跨越文档边界**；
  - Hugging Face 在 [《The Smol Training Playbook》](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) 里同样把 **intra-document masking** 列为从 4K 扩展到 64K 长上下文时的关键稳定性组件；
  - 工程瓶颈也已经彻底打通：FlashAttention 提供了 `flash_attn_varlen_func`（用 `cu_seqlens` 传每篇文档的起止位置，零多余显存），PyTorch 团队（Horace He 等人）更是在 2024 年推出了 [FlexAttention（PyTorch 官方博客）](https://pytorch.org/blog/flexattention/)，几行 Python 就能写出 `doc_id[q_idx] == doc_id[kv_idx] & (q_idx >= kv_idx)` 并自动编译成高性能融合 Triton kernel！

> [!NOTE]
> **怎么记住块对角文档掩码的数学条件？**
>
> 给打包序列里的每个位置标上它所属的文档编号 `doc_id[t]`。那么位置 $q$ 允许看见位置 $k$ 的充要条件只有一行：
>
> $$\text{allow}(q, k) \iff (q \ge k) \ \land\ (\text{doc\_id}[q] == \text{doc\_id}[k]) \ \land\ \text{is\_valid}(k)$$
>
> 把这句话翻译成图像，就是下三角矩阵被文档边界切成了一串互不打扰的**块对角小三角形**！今天在代码里我们也会让你亲手写出这个布尔掩码，肉眼打印出来看一眼，一辈子都不会忘。

## 三、Karpathy 的铁律：用“四项零步验收”扼杀静默 Bug

[Andrej Karpathy 在名篇《A Recipe for Training Neural Networks》](https://karpathy.github.io/2019/04/25/recipe/) 里说过一句所有深度学习工程师都刻在工位上的话：

> **“神经网络训练最折磨人的地方在于它会静默失败（fail silently）。”**

普通后端代码写错了会直接抛异常崩溃；但深度学习代码里哪怕写错了 label shift、忘加 padding mask、loss 分母除错了 batch size、梯度传歪了一维——程序依然欢快地跑着，loss 曲线甚至还会丝滑地往下降，只是你白白烧了十小时显卡，训出一个莫名其妙的次品。

所以在真正把管线接到 Transformer 上之前，你必须用**四项数学上 100% 确定、不依赖任何玄学直觉的零步验收**，把整条数据与损失管线锁死：

### 检查 1：均匀预测检查（Verify Loss @ Init）
构造全为同一常数（比如全 0，甚至全 `42.0`）的 `logits`，对任意合法的 `targets` 和非空 `loss_mask`，无论 batch 多大、词表 $V$ 是多少，每个有效位置的交叉熵都必须精确等于 **$\ln V$**。
- **抓什么 bug**：log-sum-exp 写错、忘减目标 logit、log 底数用错（写成 `log2` 或 `log10`）、或者分母除错了总格子数 $B \times T$ 而不是有效位置数 $\sum m_{b,t}$！

### 检查 2：手写 vs PyTorch 库函数双对照（Loss + 梯度）
用随机生成的 `logits`（开启 `requires_grad=True`）、含 padding 的 `targets` 和 `loss_mask`，分别跑你手写的 `masked_cross_entropy` 和 `F.cross_entropy(..., ignore_index=-100)`：
- **不仅要比标量 loss 一致（误差 $< 10^{-6}$），更要比 `logits.grad` 逐元素一致！**
- **抓什么 bug**：前向恰好凑对了数值，但反向被 `.detach()`、整数截断或就地操作（in-place op）偷偷断掉了梯度，或者归一化系数错了一个常数倍。

### 检查 3：Padding 不变性（核心防污染测试）
固定前面有效位置的 `logits` 和 `targets` 完全不变，做两件事：
1. 把被 mask 掉的 padding 位置的 `logits` 改成极端值（比如 `+1e4`、`-1e4` 甚至随机数）；
2. 给整个 batch 右侧额外多拼几列纯 padding，甚至多拼一整行全 padding 的空样本。

结果必须同时满足：**标量 loss 一比特都不变，有效位置的 `logits.grad` 一比特都不变，且所有 padding 位置的 `logits.grad` 严格等于 `0.0`！**
- **抓什么 bug**：分母错用了 `B * T`、`logits * mask` 在 `0 * inf` 处炸出 `NaN`、或者 padding 位置偷偷泄露了梯度。

### 检查 4：边界与文档契约检查
用极小手工样本逐项断言：
- 双文档 `[11, 12, 13]` 和 `[21]` 的有效监督位置总数**严格等于 6**；
- 每篇文档末尾的 **`EOS` 必须落在 `loss_mask == True` 里**（绝不能被当成 PAD 屏蔽）；
- 空文档 `[]` 仍有 1 个合法转移 `BOS → EOS`；
- **全零 mask**（没有任何有效位置）时有明确、可预期的处理，绝不静默返回 `NaN` 把模型权重染脏！

---

> [!TIP]
> **这四项检查全部绿灯之后**：如果还有多余时间，可以顺手把管线接上昨天那个极简 `BigramLM`，在真实小语料上跑 50 步看看 loss 是不是干净利落地往下掉。这不是今天必做项——今天的头等大事，是把这条从“编码文本”到“稳定梯度”的血管彻底验收合格，为后面接入真正的 Causal Attention 与现代 Decoder 铺平跑道！
