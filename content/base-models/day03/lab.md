---
title: 实践 · Day 3 执行卡：合并完成 Day 2 + Day 3 代码，自主设计最小 Decoder
summary: 早上精读 Attention Is All You Need（或现代替代论文），下午收尾 Day 2 数据/损失代码并按“设计蓝图 + 行为契约”从零抽象实现 Causal Self-Attention 与最小 Decoder。
tags: Day 3, Pretrain, Attention, Lab
order: 4
---

今天是第一周最过瘾的一天：**把 Day 1 的 BPE、Day 2 的 Batch/Loss/Mask、Day 3 的 Causal Attention 与最小 Decoder 彻底连成一整条端到端闭环！**

根据你昨晚的反馈，今天的代码实践做了两项重大升级：
1. **把工程抽象权还给你**：Day 3 不再给你塞满“15 个写死签名的填空题”。我们提供一份分层引导的 **`DESIGN.md`（架构蓝图 + 思考题 + 可选折叠提示）**，内部的类怎么拆、QKV 合并还是拆分、配置怎么组织，**全部由你自己设计**；验收脚本只校验最外层黑盒的数学契约！
2. **每一个接口都补齐完整 Tensor Spec 注释**：Day 2（已同步升级）和 Day 3 的每个函数/契约，都明确标出了每个输入/输出参数的**物理意义、精确形状（shape）、dtype、取值范围和具体示例**。

<div class="flow"><span class="f-infra">上午 · 论文精读<small>Attention Is All You Need</small></span><i>→</i><span>下午前半 · 收尾 Day 2<small>Batch / Loss / Masks</small></span><i>→</i><span class="f-rl">下午后半 · 自主设计 Day 3<small>Causal Attention + Decoder</small></span><i>→</i><span class="f-accent">端到端闭环验收<small>无泄漏 + 0.17329 + 采样</small></span></div>

---

## 一、上午：独立全文精读

- **主推论文（W1 #3）**：***Attention Is All You Need***（Vaswani et al., NeurIPS 2017, [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)）
  - **带着三个问题去读**：
    1. 除了并行度之外，作者在 Table 1 里从哪三个维度对比了 Self-Attention、RNN 和 CNN？其中哪一项是 Self-Attention 的弱项？
    2. 论文为什么选用了正弦/余弦绝对位置编码，而不是直接学一个位置嵌入表？（原文给出了一条关于“线性变换表示相对位置”的理由，看看它够不够强。）
    3. 对比论文 §3/§5 里的原始设计（Post-LN、Warmup 公式、Label Smoothing、Encoder-Decoder）和今天现代 LLM Decoder，哪些设计被历史保留了，哪些被淘汰了，为什么？
- **如果你已经把原版 Transformer 读透**（按 12-06 选文更新原则，不为了打卡重读经典），可直接无缝二选一替换：
  - **替代 A（偏优化与架构稳定性）**：***On Layer Normalization in the Transformer Architecture***（Xiong et al., ICML 2020, [arXiv:2002.04745](https://arxiv.org/abs/2002.04745)）
  - **替代 B（偏深度机理与可解释性）**：***In-context Learning and Induction Heads***（Olsson et al., Anthropic 2022, [在线全文](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)）

---

## 二、下午前半：快速收尾 Day 2 代码（`day02_data_loss/`）

我们已经把 `day02_data_loss/` 里的 `batching.py`、`losses.py`、`masks.py` 全部补上了**逐参数的意义、形状、dtype 和数值样例注释**。直接按三步冲完即可：

```bash
cd /Users/zhaomingxuan/Desktop/正儿八经聚集处/软件项目/FoundationModelFromZeroToHero/day02_data_loss
uv run python checks.py --part batch   # 验双文档 [11,12,13] & [21] -> 6 个有效位
uv run python checks.py --part loss    # 验 ln(V) / PyTorch梯度双对齐 / Padding不变性 / 全零mask
uv run python checks.py --part all     # 全部 11 项绿灯！
```

---

## 三、下午后半：自主设计 Day 3 最小 Decoder（`day03_minimal_decoder/`）

进入新目录 `FoundationModelFromZeroToHero/day03_minimal_decoder/`：

1. **先花 10 分钟读 [DESIGN.md]**（不要跳过！）：自己决定怎么把一个 Decoder 拆成干净的 PyTorch 模块（`Config` / `Attention` / `MLP` / `Block` / `LM`），想清楚每层持有哪些权重、张量怎么流动。卡壳时再展开里面的分级提示。
2. **在 `model.py` 里从零写出你的实现**：只需满足最外层 3 个轻量验收契约（每个都带极详细的 Tensor Spec 注释）：
   - `scaled_dot_product_attention(q, k, v, attn_mask=None)`
   - `MinimalDecoderLM(vocab_size, d_model, n_heads, n_layers, max_seq_len, ...)`（实现 `forward(input_ids, attn_mask=None)` 与 `generate(prompt_ids, max_new_tokens, eos_id=None)`）
3. **逐级跑通自动化黑盒验收**（测试只看数学契约，绝不限制你的内部类名和私有方法！）：

```bash
cd /Users/zhaomingxuan/Desktop/正儿八经聚集处/软件项目/FoundationModelFromZeroToHero/day03_minimal_decoder
uv run python checks.py --part env       # 确认同时无缝复用 Day 1 BPE + Day 2 Loss/Mask
uv run python checks.py --part attn      # 验 SDPA 数学精度（对照 PyTorch 官方 SDPA）与全屏蔽行防 NaN
uv run python checks.py --part decoder   # 验形状、梯度流通、零未来泄漏测试（改末位前文差=0）
uv run python checks.py --part train     # 验 axp/bxq 突破 0.34657 逼近 0.17329 + Overfit One Batch + 采样！
```

跑通后，还可以直接用交互入口亲眼观察完整闭环：
```bash
uv run python main.py toy-axp-bxq        # 看 loss 压穿 Bigram 下界 0.34657，精准停在 ~0.1733！
uv run python main.py overfit-demo       # 用 Day 1 BPE + Day 2 Batch/Loss + Day 3 Decoder 过拟合并续写文本
```

---

## 四、科研同步提醒（周二 / 周三向汇报倾斜）

今天是周二，离周四正式文献调研汇报只剩两天：
- 如果昨天 **PhyScene** 没完全读完，先优先收尾 PhyScene 并补齐调研矩阵；已完成则按计划推进 **ProcTHOR**（或提前开启 **SceneMosaic**，确保明天周三能产出 4–6 页可汇报版本）。

---

## 五、今晚收工带给我的反馈

1. **精读读书卡**：今天读了哪篇、读到哪、核心 insight、最关键证据和一个疑问；
2. **代码抽象复盘**：你自己把 `MinimalDecoderLM` 拆成了哪几个类？QKV 选了合并还是拆分、为什么？
3. **核心实测数字**：`day02` 11 项结果、`day03` 无未来泄漏最大差值、`axp/bxq` 最终 loss（有没有稳稳压到 `~0.1733`？）、Overfit One Batch 采样出来像不像原句；
4. **日历更新**：直接去基模首页的学习日历里勾选完成项，有需要调整后续日期的告诉我！
