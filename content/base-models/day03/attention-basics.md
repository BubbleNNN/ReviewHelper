---
title: 第一讲 · 从零推导 Causal Self-Attention：每一步碰壁与前反向全推
summary: 不跳步、不甩黑话：从静态平均的失败推到 Q/K/V 解耦，用 Softmax 雅可比矩阵亲手算出 √d_k 如何救活 100 万倍梯度，附完整 SVG 计算图、3-token 手算与反向传播链式法则。
tags: Day 3, Pretrain, Attention, Derivation
order: 1
---

前两天我们已经把一段原始文本切成了 token ID、拼成了规整的 Batch、写好了 Masked Cross-Entropy——但 Day 1 的 Bigram 模型有个致命短板：**位置 $t$ 只看当前这 1 个 token，对前面的所有上下文完全失明。**

这一讲我们完全从最基础的向量、点积、Softmax 和链式法则出发，沿着**“先试最简单的做法 → 找出它的反例与硬伤 → 推导出下一代解法”**的严格逻辑，一步不落地推完 **Causal Self-Attention** 的前向与反向。

---

## 一、问题定义：怎么让静态词向量根据上下文“活”过来？

输入是一段长度为 $T$ 的序列，经过 Embedding 查表后得到矩阵 $X = [x_1, x_2, \dots, x_T]^\top \in \mathbb{R}^{T \times d}$，其中第 $t$ 行 $x_t \in \mathbb{R}^d$ 是第 $t$ 个词的静态词向量。

我们要造一个模块 $f: \mathbb{R}^{T \times d} \to \mathbb{R}^{T \times d}$，产出新的上下文表示 $O = [o_1, \dots, o_T]^\top$，满足两条铁律：
1. **因果性（Causality）**：位置 $t$ 的输出 $o_t$ 只能依赖前缀 $x_1, \dots, x_t$，绝不能偷看 $x_{t+1}, \dots, x_T$；
2. **上下文消歧**：同一个词（比如 `"它"`）在不同句子里应该变成完全不同的向量。

### 尝试 1：最简单的做法——固定权重加权平均，为什么不行？

最直觉的融合方式，是把前面所有词向量按某种**固定权重** $w_{t,j}$ 加权求和（比如等权平均 $w_{t,j}=1/t$，或类似 1D 卷积的固定衰减权重）：

$$o_t = \sum_{j=1}^{t} w_{t,j}\, x_j$$

**直接构造一个反例把它打穿**：看两句结构完全对称的话：
- 句子 A：`[1:小猫] [2:追着] [3:老鼠] [4:跑] [5:，] [6:它] [7:累了]`（`"它"` 指位置 1 的 `"小猫"`）
- 句子 B：`[1:小猫] [2:追着] [3:老鼠] [4:跑] [5:，] [6:它] [7:钻进了洞]`（`"它"` 指位置 3 的 `"老鼠"`）

在静态权重里，$w_{6,1}$ 和 $w_{6,3}$ 早在训练完就写死了——只取决于位置号 `(6, 1)` 和 `(6, 3)`，**完全不管句子里实际说了什么**！结果两句话在位置 6 混合出的结果一模一样，根本无法消歧。

**早年 RNN/LSTM 的出路与死胡同**：RNN 通过递归 $h_t = \tanh(W_h h_{t-1} + W_x x_t)$ 动态筛选信息，但把所有历史强行塞进单个固定维度向量 $h_t$，既导致**长程覆写失忆**，又因为 $h_t$ 必须等 $h_{t-1}$ 算完而**彻底锁死时间维并行**。

> [!KEY]
> **第一条核心结论**：融合权重 $a_{t,j}$ 不能是写死的常数，**必须是输入内容 $(x_t, x_j)$ 的动态函数**；而且我们希望位置 $t$ 直接一步访问所有 $j \le t$，通信路径从 $O(T)$ 降到 $O(1)$。

---

## 二、尝试 2：直接拿输入向量算点积 $s_{t,j} = x_t^\top x_j$，为什么依然不行？

既然要让权重依赖 $(x_t, x_j)$，最省事的动态打分就是直接算向量内积，再过 `softmax` 归一化成概率权重：

$$s_{t,j} = x_t^\top x_j, \qquad a_{t,j} = \frac{e^{s_{t,j}}}{\sum_{r=1}^{t} e^{s_{t,r}}}, \qquad o_t = \sum_{j=1}^{t} a_{t,j}\, x_j$$

停下来用数学检查一下这个方案，你会立刻撞上**三个硬伤**：

1. **硬伤 1（自注意坍缩）**：假设词向量经过归一化后模长近似相等（$\|x_t\| \approx \|x_j\| = c$）。由 Cauchy-Schwarz 不等式：
   $$x_t^\top x_j \le \|x_t\|\|x_j\| = c^2 = x_t^\top x_t$$
   **每个词和自己的点积几乎永远是最大的！** 结果 `softmax` 把绝大部分权重死死粘在对角线 $a_{t,t}$ 上，根本搬不动别人的信息。
2. **硬伤 2（强迫关系对称）**：内积天然对称 $x_t^\top x_j = x_j^\top x_t$。但在语言里，依赖关系几乎总是**单向不对称的**——动词强烈关注它的宾语、代词强烈关注前面的主语，反过来却未必。
3. **硬伤 3（“按什么找”和“搬什么走”强行耦合）**：`"它"` 找到 `"小猫"` 靠的是**句法角色匹配**（代词找主语），但找到以后，我们要从 `"小猫"` 搬走的是**语义属性**（动物、会疲惫），而不是再把“我是主语”这个标签原封不动搬过来！

### 破局：用三组线性矩阵把三个角色彻底解耦（$Q, K, V$）

给同一个输入 $X \in \mathbb{R}^{T \times d}$ 乘上三个**独立可学习**的投影矩阵 $W_Q \in \mathbb{R}^{d \times d_k}$、$W_K \in \mathbb{R}^{d \times d_k}$、$W_V \in \mathbb{R}^{d \times d_v}$：

$$Q = X W_Q \in \mathbb{R}^{T \times d_k}, \qquad K = X W_K \in \mathbb{R}^{T \times d_k}, \qquad V = X W_V \in \mathbb{R}^{T \times d_v}$$

- **$Q$（Query，检索单）**：当前位置声明“我要找什么样的特征”；
- **$K$（Key，书脊标签）**：历史位置声明“我身上有什么特征可被匹配”；
- **$V$（Value，正文干货）**：被匹配中后，真正往外搬运的内容载荷。

现在打分变成 $s_{t,j} = q_t^\top k_j = x_t^\top (W_Q W_K^\top) x_j$。因为双线性矩阵 $W_Q W_K^\top$ **不再要求对称，也不要求半正定**，上面的三个硬伤瞬间全部消失！

<div class="diagram"><svg viewBox="0 0 700 220" width="700" height="220" xmlns="http://www.w3.org/2000/svg"><defs><marker id="ar1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" class="d-arrow"/></marker></defs><rect x="14" y="84" width="84" height="52" rx="7" class="d-box"/><text x="56" y="106" text-anchor="middle" class="d-text" font-weight="600">输入 X</text><text x="56" y="123" text-anchor="middle" class="d-muted">[T, d]</text><path d="M98,96 L142,42" class="d-line" marker-end="url(#ar1)"/><path d="M98,110 L142,110" class="d-line" marker-end="url(#ar1)"/><path d="M98,124 L142,178" class="d-line" marker-end="url(#ar1)"/><rect x="146" y="16" width="108" height="48" rx="7" class="d-accent"/><text x="200" y="37" text-anchor="middle" class="d-text" font-weight="600">Q = X W_Q</text><text x="200" y="54" text-anchor="middle" class="d-muted">[T, d_k]</text><rect x="146" y="86" width="108" height="48" rx="7" class="d-accent"/><text x="200" y="107" text-anchor="middle" class="d-text" font-weight="600">K = X W_K</text><text x="200" y="124" text-anchor="middle" class="d-muted">[T, d_k]</text><rect x="146" y="156" width="108" height="48" rx="7" class="d-rl"/><text x="200" y="177" text-anchor="middle" class="d-text" font-weight="600">V = X W_V</text><text x="200" y="194" text-anchor="middle" class="d-muted">[T, d_v]</text><path d="M254,40 L294,62" class="d-line" marker-end="url(#ar1)"/><path d="M254,110 L294,88" class="d-line" marker-end="url(#ar1)"/><rect x="298" y="48" width="120" height="54" rx="7" class="d-fill"/><text x="358" y="70" text-anchor="middle" class="d-text" font-weight="600">QKᵀ / √d_k</text><text x="358" y="88" text-anchor="middle" class="d-muted">+ Causal Mask [T, T]</text><path d="M418,75 L450,75" class="d-line" marker-end="url(#ar1)"/><rect x="454" y="48" width="96" height="54" rx="7" class="d-infra"/><text x="502" y="70" text-anchor="middle" class="d-text" font-weight="600">Softmax</text><text x="502" y="88" text-anchor="middle" class="d-muted">A [T, T] 行和=1</text><path d="M550,75 L584,116" class="d-line" marker-end="url(#ar1)"/><path d="M254,180 L584,142" class="d-line" marker-end="url(#ar1)"/><rect x="588" y="100" width="98" height="58" rx="7" class="d-box"/><text x="637" y="124" text-anchor="middle" class="d-text" font-weight="600">O = A · V</text><text x="637" y="143" text-anchor="middle" class="d-muted">[T, d_v]</text></svg></div>

---

## 三、尝试 3：不除以 $\sqrt{d_k}$ 到底怎么把梯度杀死的？（精确推导！）

几乎人人都会背“除以 $\sqrt{d_k}$ 防止 Softmax 饱和”，但**到底为什么会饱和、梯度到底缩小了多少倍？** 我们用两步严谨数学亲眼算出来。

### 第 1 步：推导点积方差随维度线性增长
假设初始化后，$q, k \in \mathbb{R}^{d_k}$ 的每个分量彼此独立，满足 $\mathbb{E}[q_r]=\mathbb{E}[k_r]=0$、$\operatorname{Var}(q_r)=\operatorname{Var}(k_r)=1$。那么点积 $z = q^\top k = \sum_{r=1}^{d_k} q_r k_r$ 的均值与方差为：

$$\mathbb{E}[z] = \sum_{r=1}^{d_k} \mathbb{E}[q_r]\mathbb{E}[k_r] = 0$$

$$\operatorname{Var}(z) = \sum_{r=1}^{d_k} \operatorname{Var}(q_r k_r) = \sum_{r=1}^{d_k} \mathbb{E}[q_r^2]\mathbb{E}[k_r^2] = \sum_{r=1}^{d_k} 1 \cdot 1 = \mathbf{d_k}$$

因此，点积的标准差是 $\sqrt{d_k}$。如果单头宽度 $d_k = 64$，点积的典型波动幅度就是 **$\pm 8$**，最大值轻易飙到 `+16` 以上！

### 第 2 步：推导 Softmax 的雅可比矩阵，代入具体数字看梯度暴跌！
记某一行打分向量为 $s = (s_1, \dots, s_T)$，经 Softmax 得到 $a_i = \frac{e^{s_i}}{\sum_r e^{s_r}}$。对任意 $s_j$ 求偏导（商法则，自己手推一遍绝不会忘）：
- 当 $j = i$ 时：
  $$\frac{\partial a_i}{\partial s_i} = \frac{e^{s_i}\sum_r e^{s_r} - (e^{s_i})^2}{(\sum_r e^{s_r})^2} = a_i(1 - a_i)$$
- 当 $j \neq i$ 时：
  $$\frac{\partial a_i}{\partial s_j} = \frac{0 - e^{s_i}e^{s_j}}{(\sum_r e^{s_r})^2} = -a_i a_j$$

合并成一个极优雅的公式：

$$\frac{\partial a_i}{\partial s_j} = a_i(\delta_{ij} - a_j)$$

**现在把具体数字代进去，亲眼看灾难怎么发生**（取 $d_k = 64$，所以 $\sqrt{d_k} = 8$）：

| 情况 | 某行打分 $s$ | Softmax 权重 $a$ | 最大项的局部梯度 $a_1(1 - a_1)$ | 后果 |
|---|---|---|---|---|
| **不缩放** | `[16.0, 0.0, -4.0]` | `[0.99999989, 1.1e-7, 2.0e-9]` | **$1.1 \times 10^{-7}$** | 梯度衰减 **7 个数量级**，$W_Q, W_K$ 直接学不动！ |
| **除以 $\sqrt{64}=8$** | `[2.0, 0.0, -0.5]` | `[0.824, 0.111, 0.065]` | **$0.145$** | **梯度瞬间复活 130 万倍！** |

这就是 $\dfrac{1}{\sqrt{d_k}}$ 背后的完整数学账——把点积方差重新拉回 $1$，保证无论头宽 $d_k$ 是 16、64 还是 128，初始化时的 Softmax 雅可比都在 $O(1)$ 级别。

---

## 四、3-Token 完整手算 + 反向传播链式法则

### 1. 前向手算（$T=3, d_k=4, \sqrt{d_k}=2$）
假设算完 $QK^\top / 2$ 得到下左表，加上 Causal Mask（右上角严格填 $-\infty$）并逐行做 Softmax 得到下右表：

<div class="diagram"><svg viewBox="0 0 680 170" width="680" height="170" xmlns="http://www.w3.org/2000/svg"><defs><marker id="ar2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" class="d-arrow"/></marker></defs><text x="105" y="20" text-anchor="middle" class="d-text" font-weight="600">原始 S = QKᵀ/2</text><rect x="25" y="32" width="52" height="36" class="d-accent"/><text x="51" y="54" text-anchor="middle" class="d-text">2.0</text><rect x="79" y="32" width="52" height="36" class="d-fill"/><text x="105" y="54" text-anchor="middle" class="d-muted">4.0</text><rect x="133" y="32" width="52" height="36" class="d-fill"/><text x="159" y="54" text-anchor="middle" class="d-muted">1.0</text><rect x="25" y="70" width="52" height="36" class="d-accent"/><text x="51" y="92" text-anchor="middle" class="d-text">1.0</text><rect x="79" y="70" width="52" height="36" class="d-accent"/><text x="105" y="92" text-anchor="middle" class="d-text">1.0</text><rect x="133" y="70" width="52" height="36" class="d-fill"/><text x="159" y="92" text-anchor="middle" class="d-muted">3.0</text><rect x="25" y="108" width="52" height="36" class="d-accent"/><text x="51" y="130" text-anchor="middle" class="d-text">3.0</text><rect x="79" y="108" width="52" height="36" class="d-accent"/><text x="105" y="130" text-anchor="middle" class="d-text">1.0</text><rect x="133" y="108" width="52" height="36" class="d-accent"/><text x="159" y="130" text-anchor="middle" class="d-text">1.0</text><path d="M196,88 L236,88" class="d-line" marker-end="url(#ar2)"/><text x="216" y="78" text-anchor="middle" class="d-muted">Mask</text><text x="330" y="20" text-anchor="middle" class="d-text" font-weight="600">加 Causal Mask</text><rect x="250" y="32" width="52" height="36" class="d-accent"/><text x="276" y="54" text-anchor="middle" class="d-text">2.0</text><rect x="304" y="32" width="52" height="36" class="d-rl"/><text x="330" y="54" text-anchor="middle" class="d-muted">-∞</text><rect x="358" y="32" width="52" height="36" class="d-rl"/><text x="384" y="54" text-anchor="middle" class="d-muted">-∞</text><rect x="250" y="70" width="52" height="36" class="d-accent"/><text x="276" y="92" text-anchor="middle" class="d-text">1.0</text><rect x="304" y="70" width="52" height="36" class="d-accent"/><text x="330" y="92" text-anchor="middle" class="d-text">1.0</text><rect x="358" y="70" width="52" height="36" class="d-rl"/><text x="384" y="92" text-anchor="middle" class="d-muted">-∞</text><rect x="250" y="108" width="52" height="36" class="d-accent"/><text x="276" y="130" text-anchor="middle" class="d-text">3.0</text><rect x="304" y="108" width="52" height="36" class="d-accent"/><text x="330" y="130" text-anchor="middle" class="d-text">1.0</text><rect x="358" y="108" width="52" height="36" class="d-accent"/><text x="384" y="130" text-anchor="middle" class="d-text">1.0</text><path d="M420,88 L466,88" class="d-line" marker-end="url(#ar2)"/><text x="443" y="78" text-anchor="middle" class="d-muted">Softmax</text><text x="562" y="20" text-anchor="middle" class="d-text" font-weight="600">权重 A (行和=1)</text><rect x="480" y="32" width="54" height="36" class="d-infra"/><text x="507" y="54" text-anchor="middle" class="d-text">1.00</text><rect x="536" y="32" width="54" height="36" class="d-box"/><text x="563" y="54" text-anchor="middle" class="d-muted">0.00</text><rect x="592" y="32" width="54" height="36" class="d-box"/><text x="619" y="54" text-anchor="middle" class="d-muted">0.00</text><rect x="480" y="70" width="54" height="36" class="d-infra"/><text x="507" y="92" text-anchor="middle" class="d-text">0.50</text><rect x="536" y="70" width="54" height="36" class="d-infra"/><text x="563" y="92" text-anchor="middle" class="d-text">0.50</text><rect x="592" y="70" width="54" height="36" class="d-box"/><text x="619" y="92" text-anchor="middle" class="d-muted">0.00</text><rect x="480" y="108" width="54" height="36" class="d-infra"/><text x="507" y="130" text-anchor="middle" class="d-text" font-weight="600">0.79</text><rect x="536" y="108" width="54" height="36" class="d-infra"/><text x="563" y="130" text-anchor="middle" class="d-text">0.105</text><rect x="592" y="108" width="54" height="36" class="d-infra"/><text x="619" y="130" text-anchor="middle" class="d-text">0.105</text><text x="340" y="162" text-anchor="middle" class="d-muted">位置 2 的输出：o₂ = 0.79·v₀ + 0.105·v₁ + 0.105·v₂（精确把位置 0 的干货搬了过来）</text></svg></div>

### 2. 反向传播怎么穿过 Attention？（四行矩阵链式法则！）
已知上游传回的输出梯度 $dO = \frac{\partial \mathcal{L}}{\partial O} \in \mathbb{R}^{T \times d_v}$，沿着计算图原路倒推：

1. **穿过 $O = A V$**：
   $$dV = A^\top \, dO \in \mathbb{R}^{T \times d_v}, \qquad dA = dO \, V^\top \in \mathbb{R}^{T \times T}$$
2. **穿过逐行 Softmax**（直接套用上面刚推出来的雅可比 $\frac{\partial a_i}{\partial s_j} = a_i(\delta_{ij} - a_j)$）：
   对第 $t$ 行的任意列 $j$：
   $$dS_{t,j} = a_{t,j}\left(dA_{t,j} - \sum_{r=1}^{T} a_{t,r}\, dA_{t,r}\right)$$
   *(看物理含义！括号里是“位置 $j$ 的回报 $dA_{t,j}$ 减去本行平均回报”——就像强化学习里的带基线策略梯度！凡是比平均值更有帮于降 loss 的历史位置 $j$，它的打分 $S_{t,j}$ 就会被拉高，不如平均值的就被压低！)*
3. **穿过 $S = Q K^\top / \sqrt{d_k}$**：
   $$dQ = \frac{1}{\sqrt{d_k}}\, dS \cdot K, \qquad dK = \frac{1}{\sqrt{d_k}}\, dS^\top \cdot Q$$

> [!WARN]
> **手写代码必防的隐蔽坑：全 `False` 掩码行遇到 `softmax(-inf)` 会炸 `NaN`！**
>
> 在普通因果掩码里，每行至少能看见自己（对角线为 `True`），所以分母 $\sum e^s > 0$。
> 但一旦接上 Day 2 的 **Packed Document Mask**，纯 `PAD` 行整行掩码全为 `False`！把整行 `scores` 填成 `-inf` 再调 `softmax`，算出 `0/0 = NaN`，反向传播直接把权重染成 `NaN`。
>
> **3 行标准防线**：
> 1. `has_valid = mask.any(dim=-1, keepdim=True)`；
> 2. 屏蔽成 `-inf` 后，用 `scores = torch.where(has_valid, scores, 0.0)` 防止全空行出 `0/0`；
> 3. Softmax 完再用 `weights = torch.where(has_valid, weights, 0.0)` 把全空行输出和梯度彻底清零！

---

**结构伏笔（直通今天前沿精读）**：仔细盯一眼上面的图——$O = A V$ 对 $V$ 只做了一次线性加权平均，而且 Softmax 强迫每行和严格为 1（哪怕当前位置根本不需要历史信息，也必须把 100% 权重硬分出去，催生了 **Attention Sink**）。今天推荐精读的 **NeurIPS 2025 Best Paper（Qwen Gated Attention）**，正是从这里一刀切入的！

**衔接到第二讲**：单个 Attention 头的完整前反向已经水落石出。下一讲我们逐块拼装 **Multi-Head、残差流 + Pre-LN、FFN、位置编码**，每一块都给完整推导与结构图！
