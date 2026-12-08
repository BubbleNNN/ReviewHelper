---
title: 实践 · Day 3 执行卡：前沿精读 Gated Attention + 合并完成 Day 2 & Day 3 代码
summary: 上午独立精读 NeurIPS 2025 Best Paper（Qwen Gated Attention，或 OT 理论/DeepSeek NSA 备选），下午收尾 Day 2 数据/损失代码并按“设计蓝图 + 行为契约”自主抽象实现最小 Decoder。
tags: Day 3, Pretrain, Attention, Lab
order: 5
---

今天是第一周最过瘾的一天：**上午啃一篇 2025 顶会最前沿的 Attention 论文，下午把 Day 1 BPE + Day 2 Batch/Loss/Mask + Day 3 最小 Decoder 彻底连成端到端闭环！**

<div class="flow"><span class="f-infra">上午 · 前沿精读<small>Gated Attention (NeurIPS 2025 Best Paper)</small></span><i>→</i><span>下午前半 · 收尾 Day 2<small>Batch / Loss / Masks</small></span><i>→</i><span class="f-rl">下午后半 · 自主设计 Day 3<small>Causal Attention + Decoder</small></span><i>→</i><span class="f-accent">端到端闭环验收<small>无泄漏 + 0.17329 + 采样</small></span></div>

---

## 一、上午：独立全文精读（严格按 12-06 前沿选文原则！）

经典 2017 年 *Attention Is All You Need* 降为按需机制参考，不占今天的完整精读位。今天直接啃一篇**真正改写了 2025/2026 工业界 Attention 设计**的顶会工作：

### 主推精读（NeurIPS 2025 Best Paper · 直接连回 Day 2 Attention Sink 与今天手写的 SDPA！）
***Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free***
- **作者**：Alibaba Qwen Team（已落地 Qwen3-Next）
- **原文**：[arXiv:2505.06708](https://arxiv.org/abs/2505.06708) · [PDF 原文](https://arxiv.org/pdf/2505.06708)
- **不剧透，带着这 3 个硬核问题去读全文**：
  1. 作者在 Attention 的 5 个不同位置测试了 30 多种门控变体，为什么偏偏加在 **SDPA 输出之后**（$Y' = Y \odot \sigma(X W_\theta)$）的 head-specific 门控效果最好、且几乎不涨算力？
  2. 原文认为门控生效靠两大核心机制（**打破低秩线性瓶颈** + **引入 Query 依赖的稀疏性**）——作者用了什么受控消融实验把这两者拆开、排除“只是多了参数”的替代解释？
  3. 它为什么能把困扰学界两年的 **Attention Sink**（首 token 吃掉 40%+ 注意力）压到几乎消失？这种“去 Sink”在**长上下文外推**和**大训练学习率稳定性**上带来了什么实证证据，又有没有局限？

### 同等级前沿备选（如果你想换个角度切入，任选一篇替换即可）
- **数学几何 / OT 方向（呼应你的 Diffusion Optimal Transport 兴趣！）**：***A Mathematical Perspective on Transformers***（Geshkovski, Letrouit, Polyanskiy & Rigollet, MIT, [arXiv:2312.10794](https://arxiv.org/abs/2312.10794)）——从**球面相互作用粒子系统 + Wasserstein 梯度流 / 最优传输**严格推导 Transformer 的聚类与 Rank Collapse。
- **系统与稀疏注意力方向（ACL 2025）**：***Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention***（DeepSeek-AI, [arXiv:2502.11089](https://arxiv.org/abs/2502.11089)）——如何在硬件层与算法层联合设计端到端可训练稀疏注意力。

---

## 二、下午前半：快速收尾 Day 2 代码（`day02_data_loss/`）

`day02_data_loss/` 里的 `batching.py`、`losses.py`、`masks.py` 已全部补齐**逐参数的物理意义、精确形状、dtype 和数值样例注释**。先快速冲完这 11 项检查：

```bash
cd /Users/zhaomingxuan/Desktop/正儿八经聚集处/软件项目/FoundationModelFromZeroToHero/day02_data_loss
uv run python checks.py --part batch   # 验双文档 [11,12,13] & [21] -> 6 个有效位
uv run python checks.py --part loss    # 验 ln(V) / PyTorch梯度双对齐 / Padding不变性 / 全零mask
uv run python checks.py --part all     # 全部 11 项绿灯！
```

---

## 三、下午后半：自主抽象设计 Day 3 最小 Decoder（`day03_minimal_decoder/`）

从今天起采用 **“设计蓝图 + 极简黑盒契约”** 模式——不再帮你把内部类写死，把 PyTorch 工程抽象权交还给你：

1. **先花 5–10 分钟读 `DESIGN.md`**：先自己回答里面的 5 个工程抽象思考题（模块拆分、QKV 合并 vs 拆分、因果掩码缓存、Weight Tying & `0.02/√(2L)` 初始化、`generate` 截断），卡壳再展开折叠提示。
2. **在 `model.py` 里自由设计并实现**：只锁最外层 2 个带详尽 Tensor Spec 注释的黑盒契约（`scaled_dot_product_attention` 和 `MinimalDecoderLM`），内部类名、辅助方法、Config 组织完全由你定。
3. **跑通黑盒验收与端到端演示**：

```bash
cd /Users/zhaomingxuan/Desktop/正儿八经聚集处/软件项目/FoundationModelFromZeroToHero/day03_minimal_decoder
uv run python checks.py --part env       # 确认复用 Day 1 BPE + Day 2 Loss/Mask
uv run python checks.py --part attn      # 对照官方 F.scaled_dot_product_attention + 全 False 行防 NaN
uv run python checks.py --part decoder   # 验形状、Weight Tying、零未来泄漏（max_diff = 0）
uv run python checks.py --part train     # 验 axp/bxq 压穿 0.34657 逼近 0.17329 + Overfit + 采样！
uv run python main.py toy-axp-bxq && uv run python main.py overfit-demo
```

---

## 四、科研同步提醒与今晚反馈

- **科研线（周二）**：离周四文献调研汇报只剩两天；先收尾 **PhyScene** 调研矩阵，再按进度推进 **ProcTHOR** / **SceneMosaic**。
- **今晚收工带给我的反馈**：
  1. **前沿精读卡**：今天读了哪篇（主推 Gated Attention 还是 OT/NSA 备选）、你的核心 insight、最关键证据和一个疑问；
  2. **代码抽象复盘**：你自己把 `MinimalDecoderLM` 拆成了哪几个类？QKV 选了合并还是拆分、为什么？
  3. **关键实测数字**：`day02` 11 项、`day03` 零未来泄漏差值、`axp/bxq` 最终 loss（是否稳停 `~0.1733`？）、Overfit 续写结果。
