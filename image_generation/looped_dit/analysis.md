# Looped Diffusion Transformer：循环计算让小模型超越大模型

**arXiv**: [2609.40305](https://arxiv.org/abs/2609.40305)  
**GitHub**: [OpenSenseNova/Looped-DiT](https://github.com/OpenSenseNova/Looped-DiT)  
**项目主页**: https://looped-dit.github.io/  
**作者**: Yong Xien Chng, Tianyi Chen, Wenwen Tong, Haiwen Diao, Zhongang Cai, Lei Yang, Ziwei Liu, Lewei Lu, Dahua Lin, Gao Huang  
**机构**: SenseNova / NTU S-Lab / CUHK MMLab / 清华大学（推断）  
**时间**: 2026-09-30  
**权重**: [sensenova/Looped-DiT-B16](https://huggingface.co/sensenova/Looped-DiT-B16) / [B32](https://huggingface.co/sensenova/Looped-DiT-B32)

---

## 1. 一句话定位

Looped-DiT 在每个去噪步内将**共享的中间 Transformer blocks 循环执行 N 次**，以不增加参数的方式让模型「更深」：260M 参数的循环模型在多个文生图 benchmark 上超越 1.7B（6.5×）的非循环模型，同时仅用其 1/4.9 的推理计算量。

---

## 2. 核心主张与动机

### 2.1 Scaling 路线的三条轴

T2I 模型的常规 Scaling 只走两条轴：增加**参数量**（模型更大）或增加**去噪步数**（推理更长）。本文探索第三条轴：在**单步去噪内**通过循环共享参数来增加**计算深度**，无需增参数。

类比：LLM 中用更多 token 位置 × 层数 ≈ 增加推理 FLOP；这里的「循环」等价于在单步推理内「再走一遍网络」，让内部表示在同一时间步里逐步精化。

### 2.2 Naive Looping 的两个问题

直接把中间 blocks 循环 N 次**不可靠**，原因：

1. **中间循环监督不足**：只有最后一个循环有损失信号，中间循环的输出缺乏梯度约束，训练不稳定
2. **注意力更新侵蚀局部信息**：循环执行时 attention 更新会逐步覆盖局部空间信息（position probe R² 随循环次数下降），导致图像细节退化

Looped-DiT 用两个模块分别解决这两个问题。

---

## 3. 方法详解

### 3.1 整体架构（三段式）

```
输入 latent
    ↓
[Pre-loop blocks]        # 固定执行一次（B: 6块，L: 8块）
    ↓
[Looped blocks] × N      # 循环 N 次共享权重（B: 5块，L: 7块）
    ↓
[Post-loop blocks]       # 固定执行一次（B: 6块，L: 8块）
    ↓
输出预测
```

以 B 型为例（B/32、B/16）：三段 `[6, 5, 6]`，每次前向共执行 `6 + 5×N + 6` 个 block 计算，但总参数只有 17 个不同 block。N=4 时前向深度 = 32 blocks，参数量不变。

| 变体 | Patch | 参数 | Block 配置 |
|------|-------|------|-----------|
| B/32 | 32 | ~260M | [6,5,6]，输出 512×512 |
| B/16 | 16 | ~260M | [6,5,6]，输出 512×512 |
| L/16 | 16 | 更大 | [8,7,8]，输出 512×512 |

文本编码器：frozen FLAN-T5-Large；骨干：pixel-space MMDiT（来自 MiniT2I）。

### 3.2 Deep Supervision（解决监督不足）

每次循环结束后，当前状态经过 Post-loop blocks 解码为图像预测，所有中间预测都训练同一个目标（干净图像 / Flow Matching）：

$$\mathcal{L} = \sum_{n=1}^{N} w_n \cdot \mathcal{L}_{\text{flow}}(D(h_n))$$

权重方案对比：
- **Final weighting**：只给最后一次循环权重 1，其余 0 → 相当于无 Deep Supervision
- **Uniform weighting**：所有循环等权 → 有效，但不是最优
- **Final + Mean（作者选择）**：最后一次循环额外加权 → 实验最优

Deep Supervision 给每个中间循环状态提供了梯度路径，避免梯度消失和中间 block 的退化。

### 3.3 Self-Modulating Attention / XSA（解决注意力侵蚀）

普通 Self-Attention 每次循环都对 Q/K/V 做完整更新，N 次后局部空间信息被全局 attention 逐渐「抹平」。

**XSA（Exclusive Self-Attention）**：在循环内的 self-attention 层引入逐头（per-head）的门控机制，让模型学习在每次循环中「要更新多少」：

$$h \leftarrow h + g \odot \text{Attn}(h)$$

其中 $g \in [0,1]^{\text{heads}}$ 是可学习的门控，控制每个 head 的 attention 更新量。消融证明 XSA 比无门控的 naive looping 在 8 次循环后仍能保持高 position probe R²（局部信息完整性）。

---

## 4. 训练配置

### 预训练

| 阶段 | 数据集 | 步数 | LR | 节点 |
|------|--------|------|----|------|
| B/32 | CC12M（LLaVA-NeXT 重标注） | 250k | 4e-4 | 2 |
| B/16, L/16 | CC12M + FLUX-Reason-6M | 500k | 4e-4 / 2e-4 | 4 / 8 |

通用配置：全局 batch=1024，5k warmup，AdamW (β=0.9/0.95)，grad clip 0.1，bf16，噪声 scale=2.0，logit-normal 时间步（均值 -0.8，标准差 0.8），10% prompt dropout。

### 微调

- **Std-120K**（BLIP3o-60K + DALL-E 3 + ShareGPT-4o-Image 的 T2I 部分，权重 0.06/0.016/0.04）
- B/16、L/16 额外加 **Fine-T2I**（ma-xu/fine-t2i）
- 从预训练权重 + EMA + 优化器状态接续，无 warmup，40-80k 步

### 推理默认

Euler 采样，100 步，CFG=6.0，loop depth=4，EMA 权重，bf16。**loop depth 在推理时可自由调整（无需重训）**。

---

## 5. 评测结果

### 5.1 主要 Benchmark（EMA，100 步，CFG 6.0，loop=4）

| 模型 | Patch | GenEval | DPG | PRISM | CoRe | Spatial | TIIF | Avg |
|------|-------|---------|-----|-------|------|---------|------|-----|
| B/32 | 32 | 85.1 | 85.3 | 54.4 | 44.5 | 52.3 | 76.1 | 66.3 |
| B/16 | 16 | 87.4 | 87.0 | 67.0 | 53.5 | 54.6 | 79.7 | 71.5 |

- **GenEval**：Mask2Former + CLIP 评测器
- **DPG-Bench**：mPLUG-large VQA judge
- **PRISM-Bench**：Qwen2.5-VL-72B-Instruct judge
- **T2I-CoReBench (CoRe)**：Qwen3-VL-32B-Thinking judge
- **SpatialGenEval (Spatial)**：Qwen2.5-VL-72B，5 rollout，4/5 多数
- **TIIF-Bench (short)**：GPT-4o

**核心对比**：260M 循环模型 vs 1.7B 非循环模型（6.5× 参数），多个 benchmark 上循环模型领先，推理计算量仅为 1/4.9。

### 5.2 效率优势（项目页数据）

**4 loops × 13 步 > 1 loop × 100 步，计算量减少 4.1×。**

即：在相同 FID/质量水平下，增加 loop depth 比增加去噪步数更高效——循环不仅不浪费 FLOP，还比多步采样更好用。

---

## 6. 延伸发现：Latent Reasoning 行为

项目页展示了两个令人惊讶的涌现现象：

### 6.1 多循环修正错误

在相同噪声初始化下，从 loop×1 到 loop×4 的生成对比（`assets/method.png` 对角部分）显示：**更多 loop 轮数可以修正计数错误、布局错误和文字拼写错误**，完全没有推理 token。

LongText-Bench 上文字正确率：loop×1 → loop×4，**提升 3.1×**。

### 6.2 与 Chain-of-Thought 叠加

| 配置 | 性能提升 |
|------|---------|
| CoT（重写 prompt，不循环） | +2.1 |
| Looping（原始 prompt，循环） | +4.0 |
| Both（重写 prompt + 循环） | **+5.5** |

循环和 CoT 的收益**可叠加**，说明两者作用机制不同（一个在 token 空间推理，一个在 latent 表示空间精化）。

---

## 7. 与同类工作对比

| 工作 | 应用层 | 循环机制 | 主要创新 |
|------|--------|---------|---------|
| **Looped-DiT**（本文） | T2I 图像生成 | 中间 blocks × N，每步去噪内 | Deep Supervision + XSA |
| [DyLoMo-DiT](../dylomo_dit/analysis.md) | T2I 图像生成 | 循环中间层 + MoE FFN | 动态循环次数 + 稀疏专家 |
| [MoLT](../../llm/molt/analysis.md) | LLM | 循环层（MoLT-R/KV/U 变体） | 循环间传递可查询 KV 记忆 |

**与 DyLoMo-DiT 的关键区别**：
- DyLoMo-DiT 的「Dynamic」是手写阶跃规则（t < 500 跑 3 遍，否则 1 遍），且把省下的参数给了 MoE FFN
- Looped-DiT 的核心是解决 naive looping 的两个失败原因（Deep Supervision + XSA），且 loop depth 在推理时灵活可调
- DyLoMo-DiT 未做与非循环更深基线的对比；Looped-DiT 专门对比了「更深但不循环」的模型

---

## 8. 局限与开放问题

**当前局限**：
- **分辨率**：仅 512×512，当前主流 T2I 模型已到 1024×1024+
- **基础模型选择**：pixel-space MMDiT + FLAN-T5-Large，不如 VAE latent + T5-XXL/CLIP 的流行组合；结果与 FLUX/SD3 等量级不直接可比
- **L/16 未公开**：checkpoint 在 README 中不可用，仅有 B/32 和 B/16
- **「6.5× 参数」对比语境未说明**：1.7B 的非循环基线来源和评测协议需核对

**开放问题**：
- Loop depth 的最优数量是否与任务相关（文字、计数、空间对比）？
- 能否在推理时动态选择每步的 loop depth（类似 DyLoMo-DiT 的思路）？
- latent reasoning 行为是否可以更系统地量化和理解？
- 在 latent space 模型（VAE + DiT）上能否同样有效？

---

## 9. 关键问题 Q&A

**Q: 为什么 Deep Supervision 对 looping 特别重要？**  
A: 没有 Deep Supervision 时，损失梯度只通过最后一次循环传播，中间循环 blocks 相当于「免费计算」——没有学习信号约束它们的行为。多次循环的 blocks 本质上是共享参数，每次 forward 都要对同一套参数施加梯度，中间无监督会导致它们优化成「对第 1 次和第 N 次都有利」的折中状态，不如让每次循环都有一个直接目标。

**Q: XSA 和 LayerScale（残差门控）有什么本质区别？**  
A: LayerScale 是全局标量，对整个 attention 输出缩放；XSA 是逐头可学习门控，不同 head 可以有不同的更新幅度。后者允许「某些 head 大幅更新（做全局语义精化），另一些 head 几乎不更新（保留局部位置信息）」——这种灵活性是维持 position probe R² 的关键。

**Q: loop depth 在推理时可以超过训练 depth 吗？**  
A: 可以。README 明确说「other depths work without retraining」，训练 depth=4，但用更多/更少 loop 可以灵活权衡质量和计算量。这类似于 LLM 推理时增加 chain-of-thought 步数——无需重训，但超出训练范围的效果可能不单调。

**Q: 这和 Recurrent/状态空间模型（Mamba/RWKV）有何关系？**  
A: 表面上都涉及「序列内状态循环」，但本质不同。Mamba/RWKV 是把序列维度上的顺序依赖替换为递归，改变了注意力的复杂度；Looped-DiT 是在相同输入上**重复执行同一套 blocks**，属于「计算量分配」问题（同等 FLOP，循环配置 vs 更深配置），不改变注意力机制类型。

**Q: 为什么 4 loops × 13 步比 1 loop × 100 步更好？**  
A: 增加 loop depth 和增加去噪步数都增加了计算量，但信息利用方式不同。多步去噪是把推理拆成更细粒度的噪声→信号转换，每步只纠正一小部分误差；多 loop 是在单步内让表示在全分辨率下完整细化，对空间结构（计数、布局、文字）有更直接的修正能力。作者的解释是循环更接近「latent 层面的思考」，对结构性任务比逐步去噪更高效。
