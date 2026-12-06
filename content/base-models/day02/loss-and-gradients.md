---
title: 第二讲 B · 预测目标怎样变成稳定的 Loss？
summary: 手推 logsumexp 交叉熵与概率残差梯度，深挖三个一线训练 Know-how：长训 Logit Drift 与 z-loss、Unsloth 2024 梯度累积平均大 Bug，以及 Cut Cross-Entropy / Liger Kernel 如何破解显存黑洞。
tags: Day 2, Pretrain, Cross-Entropy, Stability, Infra
order: 2
---

拿到 `[B, T, V]` 的原始打分 `logits`、整数答案 `targets [B, T]` 和 `loss_mask [B, T]`，很多人觉得：“调一句 `F.cross_entropy` 不就完事了吗，有什么好讲的？”

恰恰相反——**交叉熵这一行代码，藏着现代大模型训练里最经典的三个隐蔽大坑**：一个搞崩数值精度（Logit Drift），一个悄悄训偏模型（梯度累积里的平均方式 Bug），还有一个直接吃爆你的显卡（Logits 显存黑洞）。

这一讲我们从最干净的数学推导起步，一口气把这三个一线 Know-how 全挖透。

## 一、数学推导：从 Softmax 到极简梯度

先看单个有效位置。模型输出长度为 $V$ 的实数向量 $l = (l_0, \dots, l_{V-1})$，正确答案的索引是 $y$。经 softmax 变成概率分布：

$$p_k = \frac{e^{l_k}}{\sum_{j=0}^{V-1} e^{l_j}}$$

负对数似然（单个位置的交叉熵）就是取正确类别概率的负对数：

$$\ell = -\log p_y = -\log \frac{e^{l_y}}{\sum_{j=0}^{V-1} e^{l_j}} = \underbrace{\log \sum_{j=0}^{V-1} e^{l_j}}_{\operatorname{logsumexp}(l)} - l_y$$

### 1. 为什么必须用 `logsumexp` 减去最大值？

如果直接算 `torch.exp(l)`，哪怕某个 logit 涨到 `100`（在 FP16 里只要超过 `11.09` 就直接溢出了！），`exp(l)` 立刻变 `inf`，`inf / inf` 瞬间给你吐出 `NaN`。

利用恒等式（令 $m = \max_j l_j$）：

$$\operatorname{logsumexp}(l) = m + \log \sum_{j=0}^{V-1} e^{l_j - m}$$

减完最大值后，每个指数项 $l_j - m \le 0$，所以 $e^{l_j - m} \in (0, 1]$，**彻底杜绝指数上溢**；同时至少有一项等于 $e^0 = 1$，求和一定 $\ge 1$，**彻底杜绝 $\log(0) = -\infty$ 下溢**！

### 2. 对每个 logit 求偏导，得到最美的梯度公式

对任意第 $k$ 个候选类的打分 $l_k$ 求导：

$$\frac{\partial \ell}{\partial l_k} = \frac{\partial}{\partial l_k}\Big(\log \sum_j e^{l_j}\Big) - \frac{\partial l_y}{\partial l_k} = \frac{e^{l_k}}{\sum_j e^{l_j}} - \mathbf{1}[k = y] = p_k - \mathbf{1}[k = y]$$

> [!KEY]
> **看穿交叉熵梯度的物理直觉（概率残差推拉器）**：
> - **对正确答案 $k = y$**：梯度是 $p_y - 1 \le 0$。梯度下降（减去梯度）就会把 $l_y$ **往上拉**；而且猜得越离谱（$p_y$ 越小），拉得越狠；一旦 $p_y \to 1$，拉力自动归零。
> - **对所有错误答案 $k \neq y$**：梯度是 $+p_k > 0$。梯度下降会把所有错误类的打分**往下推**；模型对哪个错误答案越自信（$p_k$ 越大），打压得越惨。
> - **总和守恒**：$\sum_{k=0}^{V-1}(p_k - \mathbf{1}[k=y]) = 1 - 1 = 0$。每一行的梯度严格零和——把概率质量从错误候选搬到正确答案上，整体不抬高也不压低整行均值。

## 二、一线 Know-how 1：减最大值就绝对安全了吗？为什么大厂还要加 `z-loss`？

刚刚我们夸了 softmax 的**平移不变性**（所有 logits 同时加 1000，概率和梯度都不变）。但这个漂亮的数学性质，在 **BF16 长周期预训练**里却会变成一颗定时炸弹——**Logit Drift（打分漂移）**。

因为交叉熵对“整行 logits 整体变大”完全没有惩罚，经过几万步更新和权重衰减/优化器噪声积累，模型输出的 logits 经常会集体飘到几十甚至几百。虽然 `logsumexp` 减完最大值不会瞬间 `inf`，但 **BF16 只有 7 位尾数（约 3 位有效十进制数字）**——数值飘大之后，相近 logits 之间的差值会被粗暴舍入，引发精度塌方和突如其来的 **Loss Spike（训练尖峰）**。

**大厂怎么治这个病？**
Google 在 [PaLM（Chowdhery et al., JMLR 2023, arXiv:2204.02311）](https://arxiv.org/abs/2204.02311) 里提出了一个极其巧妙的正则项 **z-loss**（后来被 AI2 的 **OLMo**、Chameleon 等开源大模型广泛采用）：

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \frac{1}{2}\beta \, (\log Z)^2, \qquad \text{其中 } \log Z = \operatorname{logsumexp}(l),\ \beta \approx 10^{-4}$$

它就像在 $\log Z = 0$ 处拴了一根极轻的弹簧：平时几乎不影响语义概率，一旦整行 logits 企图整体漂走，z-loss 立刻轻轻把它拉回数值精度最舒服的 0 附近！这就是为什么懂公式之外，还得懂低精度硬件的真实脾气。

## 三、一线 Know-how 2：Token 平均 vs 文档平均，以及轰动全网的 Unsloth 梯度累积 Bug

把单个位置的损失 $\ell_{b,t}$ 汇总成一个标量 $\mathcal{L}$ 时，用 `loss_mask` $m_{b,t} \in \{0, 1\}$ 屏蔽掉 padding，标准做法是**按全局有效 token 平均（Token-level Mean）**：

$$\mathcal{L}_{\text{token}} = \frac{\sum_{b,t} m_{b,t}\,\ell_{b,t}}{\sum_{b,t} m_{b,t}}$$

你可能会问：如果我改成**先对每篇文档内部求平均，再对所有文档求平均（Document-level Mean）**，有什么区别？

$$\mathcal{L}_{\text{doc}} = \frac{1}{B} \sum_{b=1}^{B} \left(\frac{\sum_t m_{b,t}\,\ell_{b,t}}{\sum_t m_{b,t}}\right)$$

**拿两个数字算一遍你就懂了**：
假设一个 batch 里有两篇文档——文档 A 有 **100 个**有效 token，文档 B 只有 **2 个**有效 token：
- 按 **Token 平均**：全 batch 共 102 个 token，每个 token 的梯度权重都是 $\frac{1}{102}$，一视同仁；
- 按 **文档平均**：文档 A 和文档 B 各占 $\frac{1}{2}$ 的话语权，结果文档 B 里那 2 个 token **每个权重高达 $\frac{1}{4}$**，而文档 A 里每个 token 权重只有 $\frac{1}{200}$——**短文档的单个 token 话语权被硬生生放大了 50 倍！**

> [!WARN]
> **2024 年 10 月轰动开源界的惨案：Unsloth 揭露的“梯度累积 Bug”**
>
> 在 2024 年 10 月之前，几乎所有主流训练框架（包括 Hugging Face `transformers`）在做**梯度累积（Gradient Accumulation）**时，代码逻辑都是：
> 1. 算第 $i$ 个 micro-batch 的平均 loss $\mathcal{L}_i$（分母是本 micro-batch 的有效 token 数 $N_i$）；
> 2. 反向传播 `(_L_i / K).backward()`，把 $K$ 个 micro-batch 的平均 loss 再求平均。
>
> [Unsloth 在官方博客《Gradient Accumulation Fixes》](https://unsloth.ai/blog/gradient) 里一针见血地指出：当不同 micro-batch 的有效 token 数 $N_1, \dots, N_K$ 不相等时（比如变长序列、或者 SFT 做了 prompt masking），**“均值的均值”根本不等于“全局 token 均值”**！
>
> $$\frac{1}{K}\sum_{i=1}^{K}\frac{\sum \ell^{(i)}}{N_i} \ \neq\ \frac{\sum_{i=1}^{K}\sum \ell^{(i)}}{\sum_{i=1}^{K} N_i}$$
>
> 一个只有 5 个有效 token 的短 micro-batch，在梯度更新里获得了和一个 2,000 token 长 micro-batch 完全相同的权重！结果就是 `batch_size=1, grad_accum=16` 训出来的模型显著差于 `batch_size=16, grad_accum=1`，多卡 DDP 同样中招！
>
> 这次披露直接推动了 Hugging Face `transformers v4.46+` 全局重构 loss 归一化接口：正确做法永远是**先累计整个大 batch（跨 micro-batch、跨 GPU）的总有效 token 数 $N_{\text{total}}$，再拿总 loss 和除以 $N_{\text{total}}$**！
>
> *（顺带呼应一下 RL：后面学 GRPO / Dr.GRPO 时你会再次撞见一模一样的幽灵——`seq-mean` 还是 `token-mean` 直接决定模型会不会疯狂刷废话凑长度。）*

## 四、一线 Know-how 3：Cross-Entropy 才是大词表训练真正的显存黑洞

你可能以为 Transformer 最吃显存的是 Attention 矩阵。在今天的大词表时代，**真正把显卡撑爆的头号元凶往往是最后这层 Cross-Entropy！**

算一笔扎心的显存账：
假设训练 Gemma 2（词表 $V = 256,000$），单批总 token 数 $B \times T = 32,768$。仅把 FP32 的 `logits` 矩阵 `[32768, 256000]` 存进显存就需要：

$$32{,}768 \times 256{,}000 \times 4\text{ bytes} \approx \mathbf{33.5\text{ GB}}$$

还没算反向传播要存的 softmax 概率和梯度，光这一步就把一整张消费级显卡甚至 24GB 3090 直接炸穿！

**工业界是怎么破解这个瓶颈的？**（本质思路和 FlashAttention 完全同源——**绝不把巨大的中间矩阵写回 HBM 显存**）：
1. **Apple Cut Cross-Entropy（CCE，[arXiv:2411.09009](https://arxiv.org/abs/2411.09009)）**：把最后一层的线性投影 $h W^\top$ 和 `logsumexp` 融进同一个片上 SRAM kernel，沿着词表维分块在线累加 `logsumexp`，同时只单独算出正确目标 $y$ 的 logit；反向时利用 softmax 稀疏性跳过几乎为 0 的词表项。结果在 Gemma 2 (2B) 上，**把 loss 计算显存从 24 GB 暴砍到 1 MB**，整体分类头显存从 28 GB 降到 1 GB，且数学精度不降！
2. **LinkedIn Liger Kernel（[GitHub](https://github.com/linkedin/Liger-Kernel)）**：用 Triton 实现的 **Fused Linear Cross-Entropy (FLCE)**，沿着 token 维分块算完投影与交叉熵梯度就地释放，一行代码替换后，整体训练峰值显存直降 **40–60%**、吞吐反而涨 **15–22%**。

> [!TIP]
> **落回我们今天的单卡实践**：今天在 Mac CPU 上词表只有 256–320，我们当然要亲手写出清晰透明的 `masked_cross_entropy(logits, targets, loss_mask)` 来吃透每一行数学和梯度；等你未来在 8GB 4060 上扩词表、拉大 batch 时，如果突然 OOM，第一时间就该想到：“是不是 `[B, T, V]` 的 logits 爆炸了？我可以把序列按 chunk 切开算 cross-entropy 或者上融合 kernel！”

## 五、和 PyTorch 库函数对齐时的两个细节

今天下午手写完 `masked_cross_entropy` 后，你要拿它和 PyTorch 官方的 `F.cross_entropy` 逐比特对照 **loss 数值** 和 **对 `logits` 的梯度**。有两个接口约定别写反了：

1. **形状约定**：PyTorch 的 `F.cross_entropy(input, target, ignore_index=-100)` 接收的是**原始未做 softmax 的 logits**，且要求类别维 $V$ 在第 1 维（所以常写成 `logits.reshape(-1, V)` 与 `targets.reshape(-1)`）。
2. **`ignore_index` 的对齐**：把 `loss_mask == False` 的位置对应的 `targets` 替换成 `-100`，`F.cross_entropy(..., ignore_index=-100, reduction="mean")` 就会自动只对**非 `-100` 的有效位置求平均**。
3. **极端边界（全零 mask）**：如果一个 batch 里所有位置都是 padding（`sum(loss_mask) == 0`），直接做除法会出 `0 / 0 = NaN`（PyTorch 默认也会返回 `nan`！）。在你自己的实现里，必须明确约定好全零 mask 的行为（比如显式抛出清晰报错，或按接口规范返回 0 并保持零梯度，绝不能静默产出 `NaN` 污染权重）。

---

**衔接到第三讲 C**：Batch 拼好了，Loss 和梯度也推导清楚了——但怎么向自己证明整条管线里没有藏着“偷偷泄漏未来”或“跨文档串味”的静默 bug？最后一讲我们来彻底分清三种 Mask，并建立四道零步防火墙。
