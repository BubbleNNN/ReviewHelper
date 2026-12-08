---
title: 第三讲 · 第一性原理深挖：最优传输粒子流、隐式梯度下降与竞争架构推导
summary: 绝不隔靴搔痒！完整用拉格朗日乘子推导出 Softmax = Sinkhorn 第 1 步与球面 Wasserstein 粒子流坍缩，再从线性注意力 = 一步梯度下降一路严格推出 Gated DeltaNet、TTT/Titans 与稀疏/扩散竞争架构。
tags: Day 3, Pretrain, Optimal Transport, DeltaNet, First Principles
order: 3
---

前两讲我们把 Causal Self-Attention 和最小 Decoder 的每一块积木都推清楚了。这一讲不列浮于表面的“名词菜单”，而是把**最深刻的两条第一性原理主线**直接推到数学基岩——每一条都从最简优化问题出发、一行一行算出结果、配上几何图，最后顺理成章推出 2024–2026 年所有主流竞争架构的真实公式与出发点。

---

## 主线一：从最优传输（Optimal Transport）到球面粒子流

*(这条线把你正在学的 Diffusion / Flow Matching 与 Transformer 统一在同一个几何宇宙里。)*

### 1. 先精确定义：什么是熵正则最优传输（Entropic OT）？

给定两堆各有 $T$ 份质量的离散沙堆（概率分布 $\mu = \frac{1}{T}\mathbf{1}$ 和 $\nu = \frac{1}{T}\mathbf{1}$），把第 $i$ 处的沙子搬到第 $j$ 处的单位运费记为 $C_{ij}$。我们要找一个非负的搬运方案（传输矩阵）$P \in \mathbb{R}_+^{T \times T}$，使**总运费最小**，同时加上一项**熵正则**（系数 $\varepsilon > 0$，让搬运方案平滑可微）：

$$\min_{P \in \mathbb{R}_+^{T \times T}} \sum_{i,j=1}^{T} P_{ij} C_{ij} + \varepsilon \sum_{i,j=1}^{T} P_{ij}(\log P_{ij} - 1)$$

受限于两条守恒约束（左边的沙子全搬完、右边的坑位全填满，即 $P$ 缩放后为**双随机矩阵 Doubly Stochastic Matrix**）：

$$\sum_{j=1}^{T} P_{ij} = 1 \quad (\forall i,\ \text{行和}=1), \qquad \sum_{i=1}^{T} P_{ij} = 1 \quad (\forall j,\ \text{列和}=1)$$

### 2. 四行拉格朗日乘子推导：亲眼看见 Softmax 恰好是 Sinkhorn 第 1 步！

给行约束配拉格朗日乘子 $\alpha_i$、给列约束配乘子 $\beta_j$，写出拉格朗日函数：

$$\mathcal{J}(P, \alpha, \beta) = \sum_{i,j} P_{ij} C_{ij} + \varepsilon \sum_{i,j} P_{ij}(\log P_{ij} - 1) - \sum_i \alpha_i \Big(\sum_j P_{ij} - 1\Big) - \sum_j \beta_j \Big(\sum_i P_{ij} - 1\Big)$$

对每个元素 $P_{ij}$ 求偏导并令其等于 $0$：

$$\frac{\partial \mathcal{J}}{\partial P_{ij}} = C_{ij} + \varepsilon \log P_{ij} - \alpha_i - \beta_j = 0 \implies P_{ij}^* = \underbrace{e^{\alpha_i / \varepsilon}}_{u_i} \cdot \underbrace{e^{-C_{ij} / \varepsilon}}_{K_{ij}} \cdot \underbrace{e^{\beta_j / \varepsilon}}_{v_j}$$

现在取单位球面上的欧氏距离平方当运费：$C_{ij} = \frac{1}{2}\|q_i - k_j\|^2 = \text{const} - q_i^\top k_j$，并令熵正则温度 $\varepsilon = \sqrt{d_k}$。代入 $K_{ij}$ 立刻得到：

$$K_{ij} \propto \exp\!\left(\frac{q_i^\top k_j}{\sqrt{d_k}}\right)$$

**停下来看这一步奇迹**——求解未知缩放向量 $u, v$ 的标准算法就是 **Sinkhorn 迭代**（交替满足行和=1、列和=1）：
1. **初始全设 $v^{(0)} = \mathbf{1}$**；
2. **第 1 步（只做行归一化）**：解 $\sum_j u_i^{(1)} K_{ij} = 1 \implies u_i^{(1)} = \frac{1}{\sum_r K_{ir}}$，此时矩阵变成：
   $$P_{ij}^{(1)} = \frac{\exp(q_i^\top k_j / \sqrt{d_k})}{\sum_{r=1}^{T} \exp(q_i^\top k_r / \sqrt{d_k})} = \mathbf{\operatorname{Softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right)_{ij}}$$
3. **第 2, 3, … 步（交替列归一化、行归一化）**：$v^{(k)} \leftarrow \mathbf{1} / (K^\top u^{(k)})$，$u^{(k+1)} \leftarrow \mathbf{1} / (K v^{(k)})$，收敛到精确的双随机最优传输矩阵！

> [!KEY]
> **这就是 [Sander 等人（*Sinkformers*, ICML 2022, arXiv:2110.11773）](https://arxiv.org/abs/2110.11773) 揭开的数学真相**：
> **标准 Self-Attention 的 Softmax，在数学上就是熵正则最优传输（Sinkhorn 算法）只跑了“半步（仅行归一化）”的结果！**

<div class="diagram"><svg viewBox="0 0 680 205" width="680" height="205" xmlns="http://www.w3.org/2000/svg"><text x="165" y="20" text-anchor="middle" class="d-text" font-weight="600">标准 Softmax（Sinkhorn 仅做行归一化）</text><text x="165" y="36" text-anchor="middle" class="d-muted">行和=1，但列和失控 → BOS 吸走全句权重（Attention Sink）</text><rect x="35" y="48" width="46" height="32" class="d-rl"/><text x="58" y="68" text-anchor="middle" class="d-text" font-weight="700">1.00</text><rect x="83" y="48" width="46" height="32" class="d-box"/><text x="106" y="68" text-anchor="middle" class="d-muted">0.00</text><rect x="131" y="48" width="46" height="32" class="d-box"/><text x="154" y="68" text-anchor="middle" class="d-muted">0.00</text><rect x="179" y="48" width="46" height="32" class="d-box"/><text x="202" y="68" text-anchor="middle" class="d-muted">0.00</text><text x="242" y="68" class="d-muted">=1</text><rect x="35" y="82" width="46" height="32" class="d-rl"/><text x="58" y="102" text-anchor="middle" class="d-text" font-weight="700">0.75</text><rect x="83" y="82" width="46" height="32" class="d-accent"/><text x="106" y="102" text-anchor="middle" class="d-text">0.25</text><rect x="131" y="82" width="46" height="32" class="d-box"/><text x="154" y="102" text-anchor="middle" class="d-muted">0.00</text><rect x="179" y="82" width="46" height="32" class="d-box"/><text x="202" y="102" text-anchor="middle" class="d-muted">0.00</text><text x="242" y="102" class="d-muted">=1</text><rect x="35" y="116" width="46" height="32" class="d-rl"/><text x="58" y="136" text-anchor="middle" class="d-text" font-weight="700">0.65</text><rect x="83" y="116" width="46" height="32" class="d-accent"/><text x="106" y="136" text-anchor="middle" class="d-text">0.15</text><rect x="131" y="116" width="46" height="32" class="d-accent"/><text x="154" y="136" text-anchor="middle" class="d-text">0.20</text><rect x="179" y="116" width="46" height="32" class="d-box"/><text x="202" y="136" text-anchor="middle" class="d-muted">0.00</text><text x="242" y="136" class="d-muted">=1</text><rect x="35" y="150" width="46" height="32" class="d-rl"/><text x="58" y="170" text-anchor="middle" class="d-text" font-weight="700">0.60</text><rect x="83" y="150" width="46" height="32" class="d-accent"/><text x="106" y="170" text-anchor="middle" class="d-text">0.10</text><rect x="131" y="150" width="46" height="32" class="d-accent"/><text x="154" y="170" text-anchor="middle" class="d-text">0.10</text><rect x="179" y="150" width="46" height="32" class="d-accent"/><text x="202" y="170" text-anchor="middle" class="d-text">0.20</text><text x="242" y="170" class="d-muted">=1</text><text x="58" y="198" text-anchor="middle" class="d-text" font-weight="700">列和 3.0!</text><text x="106" y="198" text-anchor="middle" class="d-muted">0.50</text><text x="154" y="198" text-anchor="middle" class="d-muted">0.30</text><text x="202" y="198" text-anchor="middle" class="d-muted">0.20</text><line x1="330" y1="16" x2="330" y2="196" stroke="var(--line)" stroke-dasharray="4 4"/><text x="505" y="20" text-anchor="middle" class="d-text" font-weight="600">Sinkhorn OT（完整交替行列归一化）</text><text x="505" y="36" text-anchor="middle" class="d-muted">行和=1 且 列和=1（双随机矩阵：精确熵正则 OT 计划）</text><rect x="380" y="48" width="46" height="32" class="d-infra"/><text x="403" y="68" text-anchor="middle" class="d-text">0.42</text><rect x="428" y="48" width="46" height="32" class="d-infra"/><text x="451" y="68" text-anchor="middle" class="d-text">0.28</text><rect x="476" y="48" width="46" height="32" class="d-infra"/><text x="499" y="68" text-anchor="middle" class="d-text">0.18</text><rect x="524" y="48" width="46" height="32" class="d-infra"/><text x="547" y="68" text-anchor="middle" class="d-text">0.12</text><text x="588" y="68" class="d-muted">=1</text><rect x="380" y="82" width="46" height="32" class="d-infra"/><text x="403" y="102" text-anchor="middle" class="d-text">0.28</text><rect x="428" y="82" width="46" height="32" class="d-infra"/><text x="451" y="102" text-anchor="middle" class="d-text">0.34</text><rect x="476" y="82" width="46" height="32" class="d-infra"/><text x="499" y="102" text-anchor="middle" class="d-text">0.22</text><rect x="524" y="82" width="46" height="32" class="d-infra"/><text x="547" y="102" text-anchor="middle" class="d-text">0.16</text><text x="588" y="102" class="d-muted">=1</text><rect x="380" y="116" width="46" height="32" class="d-infra"/><text x="403" y="136" text-anchor="middle" class="d-text">0.18</text><rect x="428" y="116" width="46" height="32" class="d-infra"/><text x="451" y="136" text-anchor="middle" class="d-text">0.22</text><rect x="476" y="116" width="46" height="32" class="d-infra"/><text x="499" y="136" text-anchor="middle" class="d-text">0.35</text><rect x="524" y="116" width="46" height="32" class="d-infra"/><text x="547" y="136" text-anchor="middle" class="d-text">0.25</text><text x="588" y="136" class="d-muted">=1</text><rect x="380" y="150" width="46" height="32" class="d-infra"/><text x="403" y="170" text-anchor="middle" class="d-text">0.12</text><rect x="428" y="150" width="46" height="32" class="d-infra"/><text x="451" y="170" text-anchor="middle" class="d-text">0.16</text><rect x="476" y="150" width="46" height="32" class="d-infra"/><text x="499" y="170" text-anchor="middle" class="d-text">0.25</text><rect x="524" y="150" width="46" height="32" class="d-infra"/><text x="547" y="170" text-anchor="middle" class="d-text">0.47</text><text x="588" y="170" class="d-muted">=1</text><text x="403" y="198" text-anchor="middle" class="d-text">=1.0</text><text x="451" y="198" text-anchor="middle" class="d-text">=1.0</text><text x="499" y="198" text-anchor="middle" class="d-text">=1.0</text><text x="547" y="198" text-anchor="middle" class="d-text">=1.0</text></svg></div>

### 3. 再进一步：球面粒子动力学与 Rank Collapse 的严格证明思路

MIT 团队 [Geshkovski, Letrouit, Polyanskiy & Rigollet（*A Mathematical Perspective on Transformers*, arXiv:2312.10794）](https://arxiv.org/abs/2312.10794) 把带 LayerNorm 的残差块连续化（层号 $\ell \to$ 连续时间 $t$，LayerNorm 相当于把向量投影到单位球面 $\mathbb{S}^{d-1}$ 上），得到每颗 token 粒子 $x_i(t) \in \mathbb{S}^{d-1}$ 的微分方程：

$$\dot{x}_i(t) = \mathbf{P}_{x_i^\perp}\!\left( \frac{1}{Z_i(t)} \sum_{j=1}^{T} e^{\beta \langle x_i(t), x_j(t) \rangle}\, V x_j(t) \right), \qquad \mathbf{P}_{x^\perp}(y) = y - \langle y, x\rangle x$$

**看最纯净的吸引情形（$V = I$）**：定义一个衡量所有粒子互相靠近程度的交互能量 $E_\beta(x) = \frac{1}{2\beta}\sum_{i,j} e^{\beta \langle x_i, x_j \rangle}$。直接求梯度：

$$\nabla_{x_i}^{\mathbb{S}^{d-1}} E_\beta = \mathbf{P}_{x_i^\perp}\!\left(\sum_{j=1}^{T} e^{\beta \langle x_i, x_j \rangle} x_j\right) = Z_i(t) \cdot \dot{x}_i(t)$$

因为 $Z_i(t) > 0$，立刻得到**能量单调递增**：

$$\frac{d}{dt} E_\beta(x(t)) = \sum_{i=1}^{T} \left\langle \nabla_{x_i}^{\mathbb{S}^{d-1}} E_\beta,\ \dot{x}_i(t) \right\rangle = \sum_{i=1}^{T} Z_i(t)\,\|\dot{x}_i(t)\|^2 \ge 0$$

<div class="diagram"><svg viewBox="0 0 680 185" width="680" height="185" xmlns="http://www.w3.org/2000/svg"><defs><marker id="ar4" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" class="d-arrow"/></marker></defs><circle cx="110" cy="95" r="56" fill="none" stroke="var(--line)" stroke-width="1.5" stroke-dasharray="3 3"/><circle cx="72" cy="54" r="5" fill="var(--accent)"/><circle cx="148" cy="54" r="5" fill="var(--rl)"/><circle cx="56" cy="108" r="5" fill="var(--accent)"/><circle cx="164" cy="108" r="5" fill="var(--rl)"/><circle cx="96" cy="149" r="5" fill="var(--infra)"/><circle cx="128" cy="148" r="5" fill="var(--infra)"/><text x="110" y="174" text-anchor="middle" class="d-text">l = 0：初始分散在球面</text><path d="M180,95 L230,95" class="d-line" marker-end="url(#ar4)"/><circle cx="310" cy="95" r="56" fill="none" stroke="var(--line)" stroke-width="1.5" stroke-dasharray="3 3"/><circle cx="268" cy="64" r="5" fill="var(--accent)"/><circle cx="262" cy="72" r="5" fill="var(--accent)"/><circle cx="354" cy="64" r="5" fill="var(--rl)"/><circle cx="360" cy="72" r="5" fill="var(--rl)"/><circle cx="306" cy="151" r="5" fill="var(--infra)"/><circle cx="314" cy="151" r="5" fill="var(--infra)"/><text x="310" y="174" text-anchor="middle" class="d-text">中层：亚稳态聚类（黄金区！）</text><path d="M380,95 L430,95" class="d-line" marker-end="url(#ar4)"/><circle cx="510" cy="95" r="56" fill="none" stroke="var(--line)" stroke-width="1.5" stroke-dasharray="3 3"/><circle cx="510" cy="39" r="8" fill="var(--bad)"/><text x="510" y="99" text-anchor="middle" class="d-muted">所有粒子合并为 1 点</text><text x="510" y="174" text-anchor="middle" class="d-text">l → ∞：Rank Collapse 坍缩</text><text x="340" y="16" text-anchor="middle" class="d-muted">Flow Matching 在“样本分布空间”做 OT 输运 ｜ Transformer 在“单句 token 测度空间”做粒子流输运</text></svg></div>

**现在三条此前零散的经验规律，全被这一条能量不等式串成因果铁律**：
1. **为什么纯堆 Self-Attention 一定会废？** 因为 $E_\beta$ 单调递增，全局极大值就是所有粒子缩成同一点（矩阵秩塌缩到 1，**Rank Collapse**）。必须靠每一层的 **FFN** 把聚成团的粒子重新推开、靠非对称 $W_V$ 打破纯吸引！
2. **为什么 Transformer 特别吃“刚刚好的深度”？** 真正有用的表征出现在中间漫长的**亚稳态聚类阶段**（同类语义粒子抱团、不同类保持分离）。
3. **为什么因果掩码下 `BOS` 会变成 Attention Sink？** 如上图左半所示，单边行归一化缺乏列约束，位于 0 号位且人人可见的 `BOS` 天然变成吸走多余输运质量的引力奇点——这正是今天精读的 **NeurIPS 2025 Best Paper（Qwen Gated Attention）** 用 query-dependent 门控打破的核心痛点！

---

## 主线二：从“线性注意力 = 一步梯度下降”严格推出三大竞争架构

现在换第二副眼镜——**记忆容器与在线优化视角**。这一段我们用最硬核的代数，一口气把 **Softmax Attention → Linear Attention → Gated DeltaNet → TTT / Titans** 的演进公式全部手推出来！

### 1. 为什么 Softmax Attention 推理慢？结合律被 Softmax 卡死了！

对比一下矩阵乘法的**结合顺序**：
- **Softmax Attention**：$O = \operatorname{softmax}(Q K^\top / \sqrt{d_k}) V$。因为 `softmax` 非线性夹在 $QK^\top$ 外面，**你被迫先算出巨大的 $T \times T$ 矩阵**（算力 $O(T^2 d)$，推理必须存下越来越长的全部历史 KV Cache，显存 $O(T d)$）。
- **去掉 Softmax（线性注意力）**：用核特征映射 $\phi(\cdot)$ 代替 Softmax，$o_t = \sum_{j=1}^{t} (\phi(q_t)^\top \phi(k_j)) v_j$。利用乘法结合律，把求和挪到后面：
  $$o_t = \underbrace{\left(\sum_{j=1}^{t} v_j \phi(k_j)^\top\right)}_{S_t \in \mathbb{R}^{d_v \times d_k}} \phi(q_t) = S_t \, \phi(q_t), \qquad \mathbf{S_t = S_{t-1} + v_t \phi(k_t)^\top}$$
  **奇迹发生**：推理时再也不用存长度 $T$ 的 KV Cache！只需要维护一张**固定大小的矩阵 $S_t \in \mathbb{R}^{d_v \times d_k}$**，显存降到 **$O(1)$**，整句复杂度降到 **$O(T d^2)$**！

<div class="diagram"><svg viewBox="0 0 680 175" width="680" height="175" xmlns="http://www.w3.org/2000/svg"><text x="165" y="20" text-anchor="middle" class="d-text" font-weight="600">Softmax Attention：非参数全存数据库</text><rect x="28" y="38" width="44" height="58" rx="5" class="d-accent"/><text x="50" y="71" text-anchor="middle" class="d-muted">k₁,v₁</text><rect x="78" y="38" width="44" height="58" rx="5" class="d-accent"/><text x="100" y="71" text-anchor="middle" class="d-muted">k₂,v₂</text><rect x="128" y="38" width="44" height="58" rx="5" class="d-accent"/><text x="150" y="71" text-anchor="middle" class="d-muted">k₃,v₃</text><text x="192" y="71" text-anchor="middle" class="d-text">…</text><rect x="212" y="38" width="44" height="58" rx="5" class="d-accent"/><text x="234" y="71" text-anchor="middle" class="d-muted">k_t,v_t</text><rect x="262" y="38" width="44" height="58" rx="5" class="d-box" stroke-dasharray="3 3"/><text x="284" y="71" text-anchor="middle" class="d-muted">+新词</text><text x="165" y="122" text-anchor="middle" class="d-text">KV Cache 随长度 T 线性膨胀 O(T)</text><text x="165" y="142" text-anchor="middle" class="d-muted">优点：精确无损检索（大海捞针无敌）</text><text x="165" y="158" text-anchor="middle" class="d-muted">缺点：长文显存与带宽直接爆炸</text><line x1="340" y1="16" x2="340" y2="164" stroke="var(--line)" stroke-dasharray="4 4"/><text x="512" y="20" text-anchor="middle" class="d-text" font-weight="600">线性注意力 / SSM / DeltaNet：固定压缩状态</text><rect x="448" y="36" width="128" height="64" rx="8" class="d-infra"/><text x="512" y="62" text-anchor="middle" class="d-text" font-weight="600">状态矩阵 S_t</text><text x="512" y="81" text-anchor="middle" class="d-muted">固定大小 [d_v, d_k]</text><text x="512" y="122" text-anchor="middle" class="d-text">推理显存恒定 O(1)，复杂度 O(T)</text><text x="512" y="142" text-anchor="middle" class="d-muted">优点：百万上下文推理飞快、不爆显存</text><text x="512" y="158" text-anchor="middle" class="d-muted">缺点：存满后旧记忆被覆写（受限容量）</text></svg></div>

### 2. 亲手推出来：为什么 $S_t = S_{t-1} + v_t k_t^\top$ 等价于在线梯度下降，又为什么会崩？

把状态矩阵 $S$ 看成一个线性记忆模型 $\hat{v} = S k$。当第 $t$ 个键值对 $(k_t, v_t)$ 到来时，假设我们用极简的负内积损失 $\ell_{\text{dot}}(S) = -v_t^\top (S k_t)$ 做一步梯度下降（学习率 1）：

$$\nabla_S \ell_{\text{dot}} = -v_t k_t^\top \implies S_t = S_{t-1} - \nabla_S \ell_{\text{dot}} = S_{t-1} + v_t k_t^\top$$

**立刻做一次体检：把 $(k_t, v_t)$ 写进去之后，马上拿 $k_t$ 再查一遍，结果对不对？**

$$S_t k_t = (S_{t-1} + v_t k_t^\top) k_t = \underbrace{S_{t-1} k_t}_{\text{历史旧记忆的串扰噪声！}} + \|k_t\|^2 v_t$$

**抓到死穴了！** 只有当所有历史钥匙 $k_1, \dots, k_t$ **两两严格正交**时，旧记忆串扰项 $S_{t-1} k_t$ 才等于 0。但 $d_k$ 维空间里最多只能放 $d_k$ 个正交向量——一旦序列长度 $T > d_k$（比如 $d_k=64, T=4096$），线性叠加就会疯狂互相串扰，记忆彻底糊成浆糊！

### 3. 一行换掉损失函数 → 直接推导出 2025 最火的 Gated DeltaNet！

怎么解决写入新记忆时被旧记忆 $S_{t-1} k_t$ 干扰？**把上面粗暴的内积损失，换成标准的均方误差（MSE）损失**，要求更新后的模型对 $k_t$ 真的预测出 $v_t$：

$$\ell_{\text{MSE}}(S) = \frac{1}{2}\|S k_t - v_t\|_2^2$$

对矩阵 $S$ 求梯度，走一步学习率为 $\beta_t$ 的在线梯度下降：

$$\nabla_S \ell_{\text{MSE}} = (S_{t-1} k_t - v_t) k_t^\top$$

$$S_t = S_{t-1} - \beta_t (S_{t-1} k_t - v_t) k_t^\top = \mathbf{S_{t-1}\big(I - \beta_t k_t k_t^\top\big) + \beta_t v_t k_t^\top}$$

**看懂这一项的物理美感**：$(I - \beta_t k_t k_t^\top)$ 是在写入新值 $v_t$ 之前，**先沿着 $k_t$ 方向把 $S_{t-1}$ 里原有的旧值精准擦除（Householder 反射/投影擦除）**！这就是 **DeltaNet**（Delta Rule）！

再给历史状态补上一个由当前输入决定的全局衰减门 $\alpha_t \in (0, 1)$（像 Mamba-2 那样一键清空不再需要的旧上下文），就严格得到了 2025 年横扫前沿混合架构（**Qwen3.5 / Kimi Linear / Olmo Hybrid**）的 **Gated DeltaNet** 核心公式：

$$S_t = \alpha_t S_{t-1}\big(I - \beta_t k_t k_t^\top\big) + \beta_t v_t k_t^\top$$

### 4. 再往前推一步：如果连线性矩阵 $S_t$ 都不够用？→ TTT 与 Google Titans！

既然 $S_t$ 只是在做在线梯度下降的线性模型 $f_S(k) = S k$，那为什么不干脆**把隐状态本身换成一台小型两层非线性 MLP $f_W(k)$**？
- **TTT（[Sun et al., arXiv:2407.04620](https://arxiv.org/abs/2407.04620)）**：前向读入每个 token 时，对小 MLP 的参数 $W$ 现场做一步自监督梯度下降 $W_t = W_{t-1} - \eta \nabla_W \ell(f_{W_{t-1}}(k_t), v_t)$；
- **Google Titans（[Behrouz et al., arXiv:2501.00663](https://arxiv.org/abs/2501.00663)）**：更进一步，把在线梯度更新加上**动量（Momentum）与遗忘门**——梯度越大的 token 代表“越出乎意料（Surprise 越高）”，系统就越用力把它刻进神经长期记忆！

---

## 三、收束全景：2025–2026 五大竞争架构的出发点与工程选型

有了上面两条完整推导打底，现在看整个 2025–2026 序列架构大战就再也没有黑盒了——每条路线都是在做极清晰的数学取舍：

| 竞争路线 | 代表工作 | 专攻哪块死穴？ | 核心公式 / 机制特征 | 为什么还没“一统江湖”？（真实瓶颈） |
|---|---|---|---|---|
| **1. Hybrid（线性 Delta + 少量全注意力）** | **Gated DeltaNet**、Mamba-2、**Olmo Hybrid**、Qwen3.5 | 砍掉 75%–88% 的 KV Cache 与 $O(T^2)$ 算力 | 多数层用 $S_t = \alpha_t S_{t-1}(I-\beta_t k_t k_t^\top)+\beta_t v_t k_t^\top$，每隔 3–7 层插 1 层 Full Softmax Attention | 纯线性状态依然打不过精确检索（电话簿查号），必须靠少量全注意力层兜底；最优混排比例仍在探索 |
| **2. 神经记忆（TTT / Titans）** | **TTT**、Google **Titans** | 嫌线性矩阵 $S_t$ 容量太小 | 把状态矩阵换成前向实时梯度更新的非线性 MLP $W_t$ | 硬件分块并行算子极复杂，超大规模（70B+）训练吞吐与工程生态尚不成熟 |
| **3. 原生稀疏 & 低秩全注意力** | DeepSeek **MLA**、DeepSeek **NSA**（ACL 2025, [arXiv:2502.11089](https://arxiv.org/abs/2502.11089)）、Kimi **MoBA** | 不放弃非参数精确检索，专吃“95% 注意力接近 0 + 低秩”红利 | **MLA** 压通道潜向量+矩阵吸收；**NSA** 端到端原生训“粗压缩 + 细选块 + 滑窗”三路硬件对齐稀疏 | 路由选块与自定义 Triton/CUDA 内核工程门槛极高 |
| **4. 门控 / 去噪 Softmax 改良** | Qwen **Gated Attention**（NeurIPS 2025 Best Paper, [arXiv:2505.06708](https://arxiv.org/abs/2505.06708)） | 专攻主线一揭露的 **Attention Sink** 与 `V → O` 线性低秩瓶颈 | 在 `SDPA` 输出后加极轻量 head-specific sigmoid 门控 $Y \odot \sigma(X W_\theta)$ | 不改变 $O(T^2)$ 复杂度本身，但性价比极高（可与其他路线正交叠加！） |
| **5. 扩散语言模型（Diffusion LLM）** | MDLM、LLaDA、Mercury、Gemini Diffusion | 直接掀翻 Causal Mask 逐字生成的带宽墙 | 双向 Full Attention + 离散掩码并行去噪，一次吐出多 token | 同算力下语言建模似然（BPB）与严密长思维链（CoT）推理仍在追赶自回归模型 |

*(附：现代连续 Hopfield 网络视角 [Ramsauer et al., arXiv:2008.02217](https://arxiv.org/abs/2008.02217) 与 Anthropic 两层 Induction Head 电路 [Olsson et al., 2022](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) 同样印证了上述规律——Softmax 的温度 $1/\sqrt{d_k}$ 掌控“精确捞记忆 vs 语义平滑”，而两层 QK/OV 接力实现 `[A][B]…[A]→[B]` 复制的能力正是纯状态压缩架构最难完美替代的王牌！)*

---

**衔接到第四讲**：现在既有扎实的底层手算，也有贯通 OT 与在线优化的顶层视野。最后我们落回代码现实——画清最小 Decoder 的张量形状地图，用三道硬核“测谎仪”把你的第一台 Transformer 彻底验收合格！
