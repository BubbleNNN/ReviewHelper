---
title: 第一讲 A · 文档怎样变成训练 Batch？
summary: 从冻结词表出发，讲清文档级划分、BOS/EOS/PAD 的真实职责与工业血案（pad=eos 无限生成、BOS 充当 Attention Sink）、Padding vs Packing 选型，以及双文档 Batch 手算。
tags: Day 2, Data, Batching, Packing
order: 1
---

昨天我们把一段文本变成了冻结的整数 ID 序列。今天推进到训练闭环的下一半：**把一堆长短不一的文档，变成喂给神经网络的整齐张量 Batch，并且确保每一个预测监督信号都准确无误。**

别小看“拼 Batch”这件脏活累活——大厂预训练里一半莫名其妙的收敛异常、推理停不下来、验证集虚高，根源全都埋在这一步。

## 一、为什么必须按“文档”划分 train / dev？

拿到一份语料，千万别先把所有文档拼成一条长 token 流、切成一个个定长窗口，再随机抽 10% 的窗口当验证集！

那样做会制造严重的**同篇泄漏（document leakage）**：同一篇论文或同一个 Python 文件的前半段在训练集、后半段在验证集。模型只要记住这篇文档里特有的变量名、人名或写作腔调，验证集 loss 就会虚低，让你误以为泛化变好了。

**正确的数据流顺序是写死的**：

<div class="flow"><span>原始文档集合</span><i>→</i><span class="f-infra">文档级划分<small>train / dev 彻底隔离</small></span><i>→</i><span>只在 train 上训 Tokenizer<small>冻结规则与词表</small></span><i>→</i><span class="f-rl">独立编码各文档<small>加 BOS / EOS</small></span><i>→</i><span class="f-accent">构造 Batch<small>Inputs / Targets / Masks</small></span></div>

注意两条铁律：
1. **Tokenizer 只能在 train 文档上拟合**，冻结后再去编码 train 和 dev；否则验证集的词频分布就已经悄悄泄漏进了词表合并规则里。
2. **严禁跨文档拼接却不记边界**——后面第三讲我们会专门拆解“什么时候可以拼文档（Packing），拼完之后又必须补哪道掩码”。

## 二、BOS、EOS、PAD：三个特殊符号背后的真实职责与血案

把文档塞进矩阵前，必须引入三个特殊 token，而且它们的 ID **必须互不冲突，且绝对不能占用 `0..255` 这些基础 byte 的编号**（比如接在普通词表尾部：`BOS = V_base`、`EOS = V_base + 1`、`PAD = V_base + 2`）。

| 符号 | 全称 | 在训练里真正干的活 |
|---|---|---|
| **BOS** | Beginning of Sequence | 站在文档第 0 位，充当“空前缀”，让模型能对**第一个正文 token** 给出条件概率 $p(z_1 \mid \text{BOS})$ |
| **EOS** | End of Sequence | 站在文档末尾，**必须作为预测目标计入 loss**——教会模型“说到这里该闭嘴了” |
| **PAD** | Padding | 纯粹为了把长短不一的文档补齐成规整矩阵 $[B, T]$，**既不该被有效 token 注意到，也绝不能计入 loss** |

看起来像常识？但工业界围绕这三个符号踩出过两个极其经典的深坑：

> [!WARN]
> **工业界高频血案：`pad_token = eos_token` 导致模型永远不会停止生成！**
>
> GPT-2、Llama 等很多开源基模在预训练时全程用连续打包流（Packing），词表里原本**没有专门的 `PAD` token**。于是网上大量微调教程图省事，上来就写一行 `tokenizer.pad_token = tokenizer.eos_token`。
>
> **灾难随之而来**：后面的 Data Collator 为了忽略 padding，通常写一句 `labels[labels == pad_token_id] = -100`。结果因为 `pad == eos`，它**顺手把每条样本末尾真正的 `EOS` 目标也全屏蔽了**！模型整个训练过程压根没收到过预测 `EOS` 的梯度，上线推理时一口气吐到 `max_new_tokens` 都停不下来（这是 Hugging Face 论坛与开源社区最著名的“无限复读”惨案之一）。
>
> **铁律**：哪怕自己写微型实验，也从第一天起给 `BOS`、`EOS`、`PAD` 分配**三个彼此独立的 ID**。

> [!NOTE]
> **深层 Insight：BOS 不只是“开头标记”，还是 Transformer 的“注意力垃圾桶”（Attention Sink）**
>
> MIT HAN Lab 在 [StreamingLLM（Xiao et al., ICLR 2024, arXiv:2309.17453）](https://arxiv.org/abs/2309.17453) 里发现了一个惊人现象：推理时只要用滑动窗口把序列最开头的几个 token（尤其是 0 号位的 `BOS`）丢出 KV cache，Llama 等模型的困惑度会瞬间炸成乱码。
>
> 原因直击 Softmax 的数学本质：**注意力权重强制加和等于 1**。当某个注意力头在当前上下文里找不到真正值得关注的词时，它没法把权重全设成 0，只能找一个“每一条样本、每个位置都能看见的固定靶子”把多余的注意力分数倾倒上去——于是永远站在第 0 位的 `BOS` 就被模型自发训练成了 **Attention Sink（注意力汇聚槽）**！
>
> 这也是为什么工业界在序列打包（Packing）时非常纠结：如果一整条 8K 的打包序列只在最开头放一个 `BOS`，后半截文档离那个 sink 越来越远；如果每篇文档前都放 `BOS` 并配文档掩码，每篇文档就都能拥有自己干净的局部 sink。

## 三、手算一遍：两篇不等长文档如何变成 Batch？

假设两篇文档的正文已经用冻结的 BPE 编成了整数序列：
- **文档 A**：`[11, 12, 13]`（长度 3）
- **文档 B**：`[21]`（长度 1）

第一步，给每篇文档前后加上 `BOS` 和 `EOS`，得到完整序列：
- 完整 A：`[BOS, 11, 12, 13, EOS]`（长度 5 → 包含 **4 个**相邻转移）
- 完整 B：`[BOS, 21, EOS]`（长度 3 → 包含 **2 个**相邻转移）

第二步，错位构造输入 `Input = seq[:-1]` 和目标 `Target = seq[1:]`，再按本 batch 最大输入长度（这里是 4）做右侧填充（Right Padding），得到整整齐齐的 `[B=2, T=4]` 张量：

| 文档 | Input (`[B, T]`) | Target (`[B, T]`) | Loss Mask (`[B, T]`) | 这一行在监督什么？ |
|---|---|---|---|---|
| **A** | `[BOS, 11, 12, 13]` | `[11, 12, 13, EOS]` | `[1, 1, 1, 1]` | 4 个转移：`BOS→11`, `11→12`, `12→13`, `13→EOS` |
| **B** | `[BOS, 21, EOS, PAD]` | `[21, EOS, PAD, PAD]` | `[1, 1, 0, 0]` | 2 个转移：`BOS→21`, `21→EOS`；后两位忽略 |

**盯住第二行（文档 B）最容易写错的第 2 列（索引 2）**：
- `Input[1, 2]` 放的是 `EOS`（或者直接放 `PAD` 也行，因为这一步不计入 loss）；
- 它对应的 `Target[1, 2]` 是 `PAD`，**`Loss Mask[1, 2]` 必须是 `0`**！
- 为什么？因为文档 B 在第 1 列（`21 → EOS`）就已经预测完结束符了。**永远不要让模型在 `EOS` 后面去预测 `PAD`**——否则模型会学会在说完一句话后吐出一连串无意义的填充符。
- 算总数：文档 A 有 4 个有效监督位，文档 B 有 2 个有效监督位，整个 batch 一共 **6 个有效监督位置**（公式：每篇正文长度为 $L_i$ 的文档，含 `BOS→首词` 和 `末词→EOS`，恰好贡献 **$L_i + 1$** 个有效预测位！）。

## 四、工业选型：什么时候用 Padding，什么时候必须用 Packing？

看上面那张表，文档 B 有一半的格子（50%）都在算 `PAD`！如果真实语料里有一篇 4,096 token 的长论文和 31 篇 100 token 的短新闻凑进同一个 batch，右侧 padding 会让 **90% 以上的 GPU 算力和显存全烧在无意义的 `PAD` 上**。

因此，实战里要按阶段和规模果断选型（参考 [Hugging Face《The Smol Training Playbook》](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)）：

| 方案 | 怎么做 | 优点 | 瓶颈 / 代价 | 什么时候选它？ |
|---|---|---|---|---|
| **Right Padding + Loss Mask** | 每条样本占一行，短的右侧补 `PAD` | 逻辑最简单、文档天然完全隔离、单测好查错 | 长度方差大时 GPU 有效利用率暴跌 | **今天（Day 2）打通管线、调试单元测试、短样本 SFT** |
| **Sequence Packing（拼接打包）** | 把多篇文档用 `EOS` 隔开首尾拼满定长窗口（如 4K / 8K） | 几乎 0 padding 浪费，有效吞吐飙升 | **如果不改 Attention Mask，后一篇会偷看前一篇**（跨文档污染） | **大规模 Pretrain、长上下文 Midtrain、高吞吐 SFT** |

> [!KEY]
> **工程节奏建议**：今天下午我们**先用 Right Padding 把 batch 构造、mask 和 loss 彻底写对、测透**。先把正确性焊死，等后面上真 GPU 训 S/M/L 大语料时，再无缝切到 Packing + Intra-document Masking（第三讲会提前把这块掩码原理讲透）。

---

**衔接到第二讲 B**：现在我们手里已经有了规整的 `inputs`、`targets` 和 `loss_mask`，送进模型得到 `logits [B, T, V]` 之后，怎样算出数值稳定、梯度精准、且不会悄悄扭曲文档权重的交叉熵损失？下一讲直接推公式、拆血案。
