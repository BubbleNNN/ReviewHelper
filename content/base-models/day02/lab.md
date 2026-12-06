---
title: 实践 · Day 2 执行卡：数据/损失管线脚手架与双精读指南
summary: 早上独立精读 SuperBPE 与科研 PhyScene，下午按三个 25+25 分钟工作块完成 Batch 构造、手写 Masked Cross-Entropy 与四种 Mask/零步验收。
tags: Day 2, Data, Pretrain, Evaluation, Lab
order: 4
---

今天的目标非常聚焦：**直接沿用 Day 1 的 Byte-BPE（不再重写分词器）**，把“能编码文本”推进到“能稳定产出无 bug 的训练 Batch、Mask、Loss 和梯度”。

外围的文件读取、命令行入口、PyTorch 参考对照和全套自动化验收测试已经给你搭好在本地项目的新目录 `day02_data_loss/` 里，你只需要专注把核心算法写透。

<div class="flow"><span class="f-infra">上午 · 论文精读<small>SuperBPE（独立读全文）</small></span><i>→</i><span>下午 A · Batch 构造<small>BOS / EOS / PAD 与错位</small></span><i>→</i><span class="f-rl">下午 B · 稳定 Loss<small>logsumexp + token/doc 平均</small></span><i>→</i><span class="f-accent">下午 C · 四项验收<small>三种 Mask + 梯度双对齐</small></span></div>

---

## 一、上午：独立精读 SuperBPE（不剧透，带问题读）

今天的基模主线论文是 ***SuperBPE: Space Travel for Language Models***（Alisa Liu et al., COLM 2025, [arXiv:2503.13423](https://arxiv.org/abs/2503.13423)）。

按十三周计划的精读纪律，这里**不给你做代读摘要**。打开 PDF 前，先把这三个问题贴在草稿纸顶部，读完自己填读书卡：

1. **动机与旧墙**：昨天我们学过 GPT-2 为了防止常见词和标点乱粘，专门用正则预分词禁止跨空格合并。为什么作者认为这堵墙现在反而成了瓶颈？
2. **核心取舍**：如果一上来就取消空格边界直接跑 BPE，肯定会出大问题；作者怎么设计训练过程来平衡“学好基础子词”和“学出跨词超词（superwords）”？
3. **证据与限制**：论文宣称的压缩率提升和下游涨点是在什么**固定预算口径**下测出来的？这种跨空格合并有没有可能在某些任务（比如拼写、编辑、代码或低频组合）上带来副作用？

---

## 二、下午：三个工作块（每个 25 分钟理论 + 25 分钟编码）

进入项目目录 `FoundationModelFromZeroToHero/day02_data_loss/`，先跑一遍环境自检确认脚手架通畅：

```bash
cd day02_data_loss
uv run python checks.py --part env
```

你会看到它无缝复用了 `../bpe/tokenizer.py`（如果 Day 1 的 BPE 还没全填完也没关系，核心单测支持直接传整数 ID 序列独立运行！）。

### 工作块 A：文档 → 训练 Batch（`batching.py`）

对应理论：[第一讲 A · 文档怎样变成训练 Batch？](#base-day02-batching)

你要完成 `day02_data_loss/batching.py` 里的 3 个 TODO：
1. **`SpecialTokens` / `assign_special_tokens(base_vocab_size)`**：给 `BOS`、`EOS`、`PAD` 分配互不冲突、且绝不占用 `0..255` 和普通词表区域的 ID。
2. **`encode_document_pair(doc_ids, bos_id, eos_id)`**：把单篇正文 IDs 变成 `(inputs, targets)`（长度都是 `len(doc_ids) + 1`，完整包含 `BOS → 首词` 和 `末词 → EOS`）。
3. **`build_padded_batch(docs, bos_id, eos_id, pad_id)`**：把多篇不等长文档打包成规整张量字典：
   - `inputs`: `[B, T]`（`torch.long`）
   - `targets`: `[B, T]`（`torch.long`）
   - `loss_mask`: `[B, T]`（`torch.bool`）
   - `padding_mask`: `[B, T]`（`torch.bool`，标记哪些输入位不是 padding）

**验收标准**：运行 `uv run python checks.py --part batch`，检查双文档 `[11, 12, 13]` 和 `[21]` 的输出是否与手算表完全一致（有效位置数 = 6、EOS 计入、第二行后两位 mask = 0、空文档 `[]` 仍有 1 个转移）。

```bash
uv run python checks.py --part batch
uv run python main.py inspect-batch
```

### 工作块 B：稳定 Cross-Entropy 与平均口径（`losses.py`）

对应理论：[第二讲 B · 预测目标怎样变成稳定的 Loss？](#base-day02-loss-and-gradients)

你要完成 `day02_data_loss/losses.py` 里的 3 个 TODO：
1. **`stable_log_softmax_nll(logits, targets)`**：手写数值稳定的 `logsumexp(l) - l_y`（先减最大值，保留完整 autograd 计算图，**禁止直接调 `F.cross_entropy` 或 `F.log_softmax`**）。
2. **`masked_cross_entropy(logits, targets, loss_mask)`**：按全局有效 token 平均 $\frac{\sum m_{b,t}\ell_{b,t}}{\sum m_{b,t}}$；明确处理**全零 mask**（返回标量 0 且梯度全 0，绝不出 `NaN`）。
3. **`document_mean_cross_entropy(logits, targets, loss_mask)`**：实现“先按每篇文档平均、再对非空文档平均”的对照版本，亲眼跑一下长短文档权重差异（以及用它模拟 Unsloth 梯度累积 Bug 的数值偏差！）。

**验收标准**：
```bash
uv run python checks.py --part loss
uv run python main.py compare-weighting
```

### 工作块 C：三种 Mask 构造与四项零步验收（`masks.py`）

对应理论：[第三讲 C · 三种 Mask 与“零步查错”方法论](#base-day02-masks-and-verification)

你要完成 `day02_data_loss/masks.py` 里的 2 个 TODO：
1. **`make_causal_mask(seq_len)`**：构造 `[T, T]` 布尔下三角掩码（`True` 表示允许 attend）。
2. **`make_packed_document_mask(doc_ids, pad_doc_id=-1)`**：给定每位的文档编号 `doc_ids [B, T]`（padding 位置记为 `-1`），构造 `[B, T, T]` 的**块对角因果文档掩码**，确保任意位置既不能偷看未来、也不能跨越文档边界、也不能 attend 到 padding！

然后一键跑完今天要求的**全部四项硬核检查**（均匀预测 $\ln V$、手写 vs PyTorch loss+梯度双对齐、Padding 不变性、边界+文档掩码检查）：

```bash
uv run python checks.py --part all
uv run python main.py inspect-masks
```

### 可选扩展（提前做完再跑）
如果前面四项检查全部绿灯且还有余力，跑一条极简模型 smoke test，把今天的数据与损失管线真正接进一个迷你模型，观察 loss 是否丝滑下降：

```bash
uv run python main.py smoke-train --steps 60
```

---

## 三、科研两小时：PhyScene（CVPR 2024）

今天科研线继续推进周四文献调研汇报，默认精读 **PhyScene**（CVPR 2024，合并版含补充材料共 18 页）：
- **75 分钟**：独立全文精读；
- **25 分钟**：先写出你自己的核心 insight，再补齐调研矩阵的一行——重点记录：**输入输出与场景范围、可交互性的操作化定义与证据、布局与真实感证据、未覆盖条件、原文页码、与你当前项目的关系**。

---

## 四、晚上收工带给我的 5 条反馈

1. **SuperBPE**：读到哪一节/附录？你的核心 insight、最关键证据和一个还没想通的疑问；
2. **代码验收**：一份 batch 打印示例、有效位置数，以及四项检查（含 loss / 梯度误差）的实测结果；
3. **理论体感**：今天三块里哪部分已经彻底透了，哪部分还有点模糊？
4. **科研进度**：PhyScene 的阅读完成状态 + 调研矩阵对应的一行；
5. **时间账**：哪一块明显超出了 25+25 分钟的预计？
