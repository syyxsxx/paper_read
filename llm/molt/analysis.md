# MoLT: Mixture-of-Loops Transformer —— loop 之间传 KV，而不只是传残差

**论文**: [arXiv:2611.34923v1](https://arxiv.org/abs/2611.34923)（cs.LG，2026-11-25，35 页：正文第 1–21 页，参考文献第 21–24 页，附录第 25–35 页）
**作者**: Lianghui Zhu（华科、字节 Seed）, Shijie Wang†（字节 Seed，project lead）, Xinggang Wang（华科，通讯作者）, Jinze Bai（字节 Seed）, Bo Wang（多伦多大学）, Xiang Bai（华科）—— **华科 + 字节 Seed + 多伦多大学**。同组前作是 [MoDA](https://arxiv.org/abs/2603.15619)（Mixture-of-Depths Attention），本文 MoLA 的"序列 KV 和深度 KV 放进同一个 softmax"直接沿用它
**代码**: [hustvl/MoLT](https://github.com/hustvl/MoLT)，本笔记读的是仓库唯一的提交 [`1313b83`](https://github.com/hustvl/MoLT/tree/1313b83adf05f666726bf009014f5f50ae345b23)（2026-11-25）。⚠️ **仓库没有 LICENSE 文件**（它 fork 的上游 BlaGPT 也没有），默认保留所有权利，不能直接用于产品
⚠️ **代码只覆盖论文很小一部分**：只放了 S 号（约 113M）的 U-MoLT 最小实现、论文 Table 2 第 (26) 行的配置（3B token）和融合 MoLA 的 Triton kernel。MoLT-R、MoLT-KV、MoL-Hybrid 解码、700M / 1.5B / 3B MoE 的大规模训练、Qwen3.5 续训都没有放（README 的 TODO 原文），也没有放任何权重。所以论文 Table 4–8 的数字都无法用这份代码核对

> 📖 **怎么读**：如果对 LLM 的 KV cache、residual stream、looped Transformer 不熟，先读 [§2 补充知识](#2-补充知识读这篇之前需要的背景)，再读 §3–§4。§5 是代码对照，§6 是实验，§7 是我的判断。

---

## 1. 一句话定位

**Looped Transformer 是把同一组层在一次前向里反复用 N 遍，用"多算几遍"换"更深的计算"，参数不变。它有两个老问题：loop 之间只靠残差流（一个向量）传信息，信息被一遍遍压缩、稀释；每个 token 必须按顺序跑完 N 个 loop，推理慢 N 倍。MoLT 的回答是：loop 之间改传 attention 的 K/V（键和值），让后面的层按需去"查"前面算过的东西。** 由此得到三个变体：

- **MoLT-R**：保留残差，再让每层直接读"本 loop 更浅的层"和"上一个 loop 所有层"在同一个 token 上留下的 KV。效果最好，推理仍要 N 遍。
- **MoLT-KV**：每个 loop 都从 token embedding 重新开始（embedding restart），只通过"**更早的 token** 在上一 loop 的输出投影出来的 KV"接收反馈。于是一个 token 不再依赖自己的上一 loop，推理时每个新 token 只走一遍网络（MoL 解码）。
- **U-MoLT**：拆成"循环的 encoder 负责造记忆"和"不循环、只做 cross-attention 的 decoder 负责出预测"。作者推荐的默认方案。

| 设置（论文表） | 对照 | MoLT | 备注 |
|---|---|---|---|
| 700M dense，400B token，10 任务平均准确率（Table 4） | OLMo3 56.6 | MoLT-R **59.2** / U-MoLT 59.1 | 同 token 数；训练算力约 2 倍 |
| 700M，10 域平均 PPL（Table 5） | 15.64 | MoLT-R **14.84** / U-MoLT 14.86 | 越低越好 |
| 1.5B dense，准确率 / PPL | 61.2 / 13.86 | U-MoLT **62.6 / 13.15** | |
| 3B MoE（660M active），准确率 / PPL | 60.1 / 13.99 | U-MoLT **62.2 / 13.24** | |
| 700M 追平 OLMo3 400B 终点验证 CE 所需 token（Table 11） | 400B | U-MoLT 232.8B（**1.7×**） | 另一组配对实验 |
| Qwen3.5-0.8B-Base 续训 100B，11 域平均 CE（Table 8） | 2.496 | U-MoLT-CT1 **2.480** | 1.4× token 效率 |
| S 号（约 113M）推理，4,096 token prompt + 64 步解码（Table 7） | OLMo3 1.0006 s | U-MoLT + MoL-Hybrid-2 **0.9966 s** | H20，batch 1 |

🔴 **读完全文和代码后，我认为要打五个折扣**：

1. **"1.7× token 效率"不是"1.7× 算力效率"。**
   - 700M 的配对实验里，U-MoLT 训练理论 FLOPs 是 OLMo3 的 **2.01 倍**，GPU 时 1.99 倍（14,026 vs 7,049 H20 GPU 时），峰值显存 1.34 倍；评测时每个 token 跑 57 个 block，OLMo3 只跑 38 个（1.5 倍）（Table 11）。
   - U-MoLT 在 **198.9B token** 时就已经花掉了 OLMo3 全程 400B token 的 FLOPs，但它要到 232.8B token 才追平 OLMo3 的终点 CE。作者在附录承认：严格的等算力对比需要单独跑一个在该预算处完成学习率衰减的实验，论文没有跑。所以"同样算力下谁更好"目前没有证据。
   - Table 4、5 的大模型对比也是同 token 数、不同算力；Qwen 续训的额外算力没有报告。
2. **大模型的质量数字和"时延与 OLMo3 持平"不是同一个设置测出来的。**
   - Table 4、5 的 700M / 1.5B / 3B MoE 结果都用**固定 2-loop** 的最后一个 loop 出预测。700M U-MoLT 评测时每个 token 的计算是 OLMo3 的 1.5 倍（Table 11），MoLT-R 按 2 个完整 loop 推算约 2 倍。
   - 时延与 OLMo3 持平靠的是 MoL-Hybrid 解码，而这种解码的质量和时延**只在 S 号（约 113M）上测过**：8 个窗口、7,168 个 target，ΔCE 在 −0.0005 到 +0.0014 之间（Table 6），用的还是另一对"截断反馈梯度"的 checkpoint。"更大的模型在同样时延下更好"没有被直接证明。
3. **MoL 解码算的是另一个函数，相当于训练外的外推。**
   - 训练只监督 2 个 loop：loop 2 读的是 loop 1 的输出。MoL 解码时，每个 token 读的是前面 token **由自己递推出来的输出**，等价于"把 loop 展开到 t+2 次以上"的稳定解（附录 B.1 的 Proposition 1）。作者明确说 2-loop 训练"没有训练这条递推链"，类似自回归里的 exposure bias（附录 B.2）。
   - 实测在 S 号、896 个续写 token 的范围内几乎没有退化，但更大模型、更长生成上没有数据。
4. **下游准确率没有多 seed，700M U-MoLT 的提升有近一半来自 COPA。**
   - 700M U-MoLT 比 OLMo3 平均高 2.5 个点，其中 COPA 一项高 12 个点（81.0 vs 69.0），去掉 COPA 后其余 9 项平均只高 1.5 个点（我算的）。COPA 在 SuperGLUE 里的验证集只有 100 题；如果评测用的是它（论文没写），12 个点就是 12 道题。
   - Table 2 的消融全是单 seed（seed 11），很多结论建立在 0.003–0.02 的 CE 差异上。
5. **代码只放了最小版 U-MoLT，没有许可证**（见文首）。代码里推理有两条路：`generate(schedule="unrolled")` 每生成一个 token 都把整个前缀按固定 2-loop 重算一遍，不用 KV cache；`schedule="recurrent"` 是从空 cache 开始的 MoL 解码，prompt 只能逐 token 处理。论文主推的 MoL-Hybrid 没有实现。

📌 **站得住的部分**：

- **"loop 之间传什么"这个拆法清楚，而且有严格的理论支撑。** "每个 loop 从 embedding 重来 + 只读更早 token 的上一 loop 记忆"让 loop 之间的依赖变成**严格下三角**，于是逐 token 解码只需一遍网络，并且能证明它等于"展开足够多次 loop"的结果（附录 B.1，证明只用了归纳法，不需要收敛性假设）。
- **三个规模、两种架构上方向一致。** 同 token 数下，U-MoLT 在 700M、1.5B、3B MoE 上每个验证域的 PPL 都更低，下游平均都更高；3B MoE 的 10 个任务全部提升（Table 4、5）。
- **消融里有很一致的规律。** U-MoLT 的 decoder KV 来源在全部 6 组对照里都是"每层独立投影（re-proj.）> 共享投影（shared）> decoder 自己的隐状态（self）"（Table 2）。
- **推理成本的账算得很细。** U-MoLT 在等分 encoder/decoder、MoL-Hybrid-2 下，prefill 的 block 深度、每步解码的 block 数、常驻 KV cache 都和同层数的非循环模型相同（附录 B.3）。
- **代码干净、kernel 正确。** 发布的 BlaGPT 目录与上游 `f89d38c` 相比只多了 6 个 U-MoLT 文件，上游文件一个没改（我用 diff 核对过）。MoLA kernel 用 log-sum-exp 合并两组**不相交**的 key，是精确的（§5.4）。

---

## 2. 补充知识：读这篇之前需要的背景

### 2.1 语言模型在做什么：next-token prediction、CE、PPL

LLM 把一段文本切成 token `x_0, x_1, …, x_{T−1}`，每个位置 t 预测下一个 token `x_{t+1}`。模型输出一个词表上的概率分布 `p(· | x_≤t)`，训练目标是交叉熵：

$$
\mathrm{CE} = -\frac{1}{T}\sum_{t} \log p\left(x_{t+1} \mid x_{\le t}\right), \qquad \mathrm{PPL} = e^{\mathrm{CE}}
$$

- **CE**（cross-entropy）越低越好。PPL（perplexity，困惑度）是它的指数，可以理解为"模型在每个位置平均在几个候选里犹豫"。CE 降 0.045 对应 PPL 降约 4.4%。
- **因果性**：位置 t 只能看 `x_≤t`，不能偷看未来。训练时所有位置并行计算，靠 attention 上的因果 mask 保证这一点。
- **teacher forcing**：训练时每个位置的输入都是**真实**的前缀，而不是模型自己生成的前缀，这样所有位置才能并行算。

### 2.2 一层 Transformer 里发生了什么：residual stream、attention、FFN

```text
x (B, T, D)  ← token embedding e(x_t)，这条向量流叫 residual stream
  │
  ├─► Norm ─► Attention：每个位置算 q、k、v；位置 t 的 q 和所有 j ≤ t 的 k 做点积 → softmax → 加权求和 v
  │                └─ 输出加回 x（残差连接）
  └─► Norm ─► FFN（逐位置的两层 MLP）─► 输出加回 x
  （重复 L 层）
最后一层的 x ─► Norm ─► LM head（D → 词表）─► 下一个 token 的分布
```

- **residual stream（残差流）**：每层不替换 x，而是往 x 上"加"自己的更新。所以 x 是一条贯穿所有层的"总线"，层与层之间的信息都要通过它传递。
- **Q / K / V**：query 表示"我要找什么"，key 表示"我这里有什么"，value 表示"找到后取走什么"。attention 权重是 `softmax(q·k / √h)`，h 是每个 head 的维度。
- **信息稀释**：所有东西都要挤进同一条 D 维向量。层越多，早期层的细节越容易被后面的更新覆盖或冲淡。这是本文说的 information dilution。

### 2.3 KV cache、prefill 和 decode

自回归生成时，每生成一个 token 都要对所有历史位置做 attention。历史位置的 k、v 不会再变，所以把每层每个位置的 k、v 存下来，这就是 **KV cache**。

- **prefill**：先把整段 prompt 一次性并行喂进去，建立 KV cache。计算量大但并行度高，通常受算力限制。
- **decode**：之后每步只处理 1 个新 token，读取整个 KV cache。计算量小但要读大量显存，通常受显存带宽和 kernel 启动开销限制。
- **KV cache 大小** ∝ 层数 × 序列长度 × KV head 数 × head 维度 × 2（K 和 V）。层数翻倍，cache 也翻倍。

### 2.4 Looped Transformer：同一组层用 N 遍

```text
普通 12 层：  e → [L0 L1 … L11] → LM head                 参数 12 层，计算 12 层
2-loop 12 层：e → [L0 … L11] → [L0 … L11] → LM head        参数 12 层，计算 24 层
              （第二遍用的是同一套权重）
```

- 早期的 Universal Transformer、ALBERT 就做过跨层共享权重；近两年在 LLM 上重新流行（recurrent depth、looped MoE 等），卖点是**参数不变、计算深度变深**。
- **代价**：训练和推理计算都乘以 N。最朴素的做法是把上一个 loop 的输出直接当下一个 loop 的输入，即本文的 **loop residual**。这样 token t 在 loop 2 必须等它自己在 loop 1 算完，**解码时每个 token 要按顺序跑 N 遍**。如果每个 loop 各存一份 KV cache，cache 也是 N 倍。

### 2.5 Teacher forcing 与 exposure bias（理解 loop forcing 用）

- teacher forcing 让训练可以并行，代价是训练和推理看到的输入分布不一样：训练时前缀永远是真实文本，推理时前缀是模型自己生成的。这种偏差叫 **exposure bias**。
- 本文的 **loop forcing** 是同样的思路：MoL 解码时，token t 读的是前面 token 由模型自己递推出来的输出，要逐 token 串行算；训练时改用"上一个 loop 并行算好的输出"代替，于是训练能在所有位置上并行（§4.6）。它同样带来训练和推理不一致的问题（§4.9）。
- 你熟悉的视频自回归生成里也有同一类问题：teacher forcing 训练、自回归推理，就有 train-test gap（参见 [DMD few-step AR 横向对照](../../video_generation/dmd_few_step_ar/analysis.md) 里的讨论）。

### 2.6 文中出现的工程名词

| 名词 | 一句话解释 |
|---|---|
| GQA（grouped-query attention） | 多个 query head 共用一组 K/V head，减小 KV cache。S 号配置是 12 个 query head、3 个 KV head |
| QK-norm | 对每个 head 的 q、k 先做 RMSNorm 再算点积，防止 attention logit 过大。本文还靠它让"序列 KV"和"深度 KV"的 logit 在同一尺度上比较 |
| RoPE | 旋转位置编码：按位置把 q、k 旋转一个角度，点积只依赖相对位置 |
| SwiGLU | 一种带门控的 FFN：`down(silu(gate(x)) * up(x))` |
| MoE，active / total 参数 | 每个 token 只激活少数几个专家。"3B MoE（660M active）"指总参数 3B、每个 token 实际参与计算的约 660M |
| OLMo3 | AllenAI 的开源 LLM 训练配方。本文的大规模对照基线就是按它的配方训的非循环模型 |
| Muon | 一种对二维权重矩阵做正交化更新的优化器，S 号实验用它 |
| Gated DeltaNet（GDN） | 一种线性注意力 / 状态空间式的序列层，Qwen3.5 的 24 层里有 18 层是它 |
| CE token 效率 | "达到同样 CE 需要少看多少 token"。不等于"少花多少算力" |

### 2.7 Token 效率和算力效率是两回事

- **token 效率**：同样看 400B token，谁的 loss 更低；或者达到同样 loss，谁看的 token 更少。
- **算力效率**：同样花 X FLOPs，谁的 loss 更低。
- looped 模型每个 token 要多算几遍，所以天然在 token 效率上占便宜，在算力效率上不一定。本文的 1.7× 是 token 效率（§1 折扣 1）。如果你的瓶颈是**数据不够**（同样的数据想榨出更多性能），token 效率有意义；如果瓶颈是**算力**，要看等算力对比，而本文没有给。

### 2.8 用 diffusion 来类比

- diffusion 里同一个 DiT 在几十个去噪步上反复使用，是**跨时间步**的权重共享；looped Transformer 是在**同一次前向里**把同一组层用 N 遍，目的是加深计算。另一篇工作 [DyLoMo-DiT](../../image_generation/dylomo_dit/analysis.md) 就是把 loop 搬进 DiT。
- 本文的"把上一个 loop 的输出做成 KV 给后面查"，和视频自回归生成里"把历史帧的 KV cache 当记忆来读"是同一种思路，只不过这里的"历史"是上一个 loop。

---

## 3. 核心问题：loop 之间到底该传什么

![Fig 1: MoLT 家族](./figures/fig1_family.png)

> **Fig 1**：四种结构都画成"Embedding → 若干层 → LM head"，橙色虚线是"从 loop r−1 到 loop r 的反馈"，绿色是"本 token 上的 local KV"，蓝色是 decoder KV。(a) Loop Model：上一个 loop 的输出直接加回输入（loop residual），层内是普通 attention。(b) MoLT-R：在 (a) 的基础上，每层还能读同一 token 在其他层留下的 KV（j = t）。(c) MoLT-KV：每个 loop 从 Embedding 重新开始，反馈只通过 loop KV 进来，而且只读更早的位置（j < t）。(d) U-MoLT：左边是循环的 MoLT Encoder，右边是只做 cross-attention 的 MoLT Decoder，decoder 读 encoder 输出投影出的 KV。

| | Loop residual（传残差） | Loop KV（传 KV） |
|---|---|---|
| 下一个 loop 的输入 | 上一 loop 的输出 `z^{r−1}_t` | token embedding `e(x_t)`（重新开始） |
| 上一 loop 的信息怎么进来 | 直接作为残差流的起点 | 作为 attention 里可查询的 K/V（"记忆 KV"） |
| token t 能读上一 loop 的哪些位置 | 自己（通过残差），MoLT-R 还能读自己的各层 KV | 只读**更早**的位置 j < t，不读自己 |
| token t 是否依赖"自己的上一 loop" | 是 → 解码时 N 个 loop 必须顺序跑 | 否 → 解码时每个 token 只跑一遍（MoL 解码） |
| 代表 | Loop Model、MoLT-R | MoLT-KV、U-MoLT |

作者把 loop residual 的问题归为两点：

1. **表达力**：所有计算都挤进一条残差流，跨层、跨 loop 反复压缩，造成信息稀释。
2. **效率**：token 依赖自己上一 loop 的输出，解码只能把 N 个 loop 顺序跑完。

MoLT-R 只解决第 1 点，MoLT-KV 和 U-MoLT 同时解决第 2 点。

---

## 4. 方法

### 4.1 记号

- loop 编号 `r ≥ 1`，层编号 `ℓ ∈ {0, …, L−1}`。层与层之间参数不同，同一层在不同 loop 之间共享参数。
- `X^{r,ℓ}_t`：loop r、第 ℓ 层、位置 t 的输入（残差流）。`z^r = Norm(X^{r,L})`：loop r 的归一化输出。
- **local KV**：某层用自己的输入投影出来的 K/V，即普通 attention 里的那组 K/V。写出它的层叫 **writer**，读它的层叫 **reader**。读取层自己的 local KV 叫 **own KV**。
- **memory KV**：用上一 loop 的输出 `z^{r−1}` 经过一组**专门的**投影矩阵得到的 K/V（只在 loop KV 下出现）。

### 4.2 MoLA：把"序列 KV"和"深度 KV"放进同一个 softmax

MoLA（Mixture-of-Loops Attention）每层读两类来源：

- **序列 KV `S`**：沿 token 维度的上下文，即普通 attention 的那部分。
- **深度 KV `D`**：**同一个 token** 在其他层（或其他 loop）留下的 local KV，让当前层能直接查到更浅层的中间结果，而不必只靠残差流。

两类 KV 拼在一起，用一个 softmax 统一分配注意力（Eq 5）：

$$
o^{r,\ell}_t = \frac{\sum_{(k,v) \in S \sqcup D} \exp\left(s(q^{r,\ell}_t, k)\right) v}{\sum_{(k,v) \in S \sqcup D} \exp\left(s(q^{r,\ell}_t, k)\right)}, \qquad s(q,k) = \frac{q^{\top} k}{\sqrt{h}}
$$

- `⊔` 表示把两组 KV 拼起来。query 决定每个来源分到多少权重，**没有额外的门控参数**。
- 正因为共用一个 softmax，两类 key 的 logit 尺度要可比，所以每个 q、k head 都先做 RMSNorm（QK-norm）再加 RoPE。深度 key 在写入时已经归一化和旋转过，读的时候不再重复。
- 深度读取的开销很小：每层最多多读 ℓ+1 个 key，而序列部分要读 T 个，所以额外开销只占序列 attention 的 `O(L/T)`（附录 B.3）。

### 4.3 MoLT-R：保留残差，额外读各层的 local KV（Eq 1）

```text
X^{r,0}_t = e(x_t)        若 r = 1
X^{r,0}_t = z^{r-1}_t     若 r > 1     ← loop residual
每层：X̂ = X + MoLA(X; 序列 = 本层 j ≤ t 的 local KV;
                      深度 = 本 loop 更浅层在 t 的 local KV ⊔ 上一 loop 所有层在 t 的 local KV)
      X ← X̂ + FFN(X̂)
```

- 上一 loop 的 local KV 保留原始投影，不重新投影；上一 loop 已经算完，所以可以读比当前层更深的层。
- 不加任何参数。代价是推理仍要 N 个 loop 顺序跑，每个 loop 各一份 KV cache。

### 4.4 MoLT-KV：每个 loop 重新开始，只读更早 token 的记忆（Eq 2、4）

```text
X^{r,0}_t = e(x_t)                       ← embedding restart（每个 loop 都从 embedding 开始）
loop 1：序列 KV = 本层 local KV，只看 j < t（严格前缀）
loop r > 1：序列 KV = 用 z^{r-1}_j 经专门投影 W_K,mem / W_V,mem 得到的 memory KV，只看 j < t
深度 KV = 本 loop、本 token、第 0…ℓ 层的 local KV（包括 own KV）
```

两条规则共同去掉了"同位置的跨 loop 依赖"：

1. **embedding restart**：token t 在 loop r 的残差流从 `e(x_t)` 开始，不再继承自己上一 loop 的状态。
2. **严格前缀**：memory KV 只读 j < t，不读位置 t 自己在上一 loop 的输出。

于是 token t 在 loop r 的输出只取决于"自己的 embedding"和"更早 token 在上一 loop 的输出"。own KV 放进深度 KV，保证当前 token 自己的信息仍然能被 attention 读到。token 0 在严格前缀下序列 KV 为空，也靠 own KV 保证 attention 不是空集。

每个反馈层多一对 memory 投影矩阵，这是 MoLT-KV 唯一新增的参数（S 号稀疏配置下合计约 0.886M，见 §5.2）。

![Fig 3: 各变体能读到哪些 KV](./figures/fig3_visibility.png)

> **Fig 3**：列是 token 位置 0–5，行是层；上半是当前 loop r，下半是上一个 loop r−1。被考察的 query `Q` 在当前 loop 的第 2 层、token 3。紫色是本 loop 的序列 KV，绿色是本 loop、本 token 的 local KV，橙色是上一 loop 的 local KV 或 memory KV，蓝色是 decoder KV，灰色表示读不到。(a) Loop Model：只读本层 j ≤ 3 的序列 KV，上一 loop 的信息只能通过残差（虚线箭头）进来。(b) MoLT-R：再读 token 3 在本 loop 第 0、1 层的 local KV，以及上一 loop 第 0–3 层的 local KV。(c) MoLT-KV：每层输入是 embedding `e_j`；读上一 loop 输出 `z^{r−1}` 在 j < 3 的 memory KV（token 3 处打叉），加上 token 3 在本 loop 的 local KV（含 own）。(d) U-MoLT：encoder 与 (c) 相同，另有 decoder 的 query `Q_D` 读由 `z^r` 投影、位置 j ≤ 3 的 decoder KV。

### 4.5 U-MoLT：把"造记忆"和"出预测"拆开（Eq 6、7）

![Fig 4: U-MoLT 结构](./figures/fig4_umolt.png)

> **Fig 4**：(a) 整体结构（loop r > 1）：左边 MoLT Encoder 有 L_E 层，每个 loop 从 Embedding 重新开始；encoder 输出 `X^{r,L_E}` 经 Norm 得到 `z^r`，`z^r` 一方面沿橙色虚线变成下一个 loop 的 memory KV（只读 j < t），另一方面沿蓝线给右边的 MoLT Decoder 提供 decoder KV（读 j ≤ t）。decoder 从未归一化的 `X^{r,L_E}` 起步，共 L_D 层，最后接 LM head。(b) encoder block：本 token 第 0…ℓ 层的 local KV（绿）和上一 loop 的 memory KV（橙）在 `⊔` 处拼接，送进 MoLA kernel。(c) decoder block：只有 causal cross-attention 和 FFN，每层用自己的投影矩阵从共享的 `z^r` 得到 K/V。

```text
encoder（L_E 层，循环 N 次）：MoLT-KV 那一套，输出 z^r = Norm(X^{r, L_E})
decoder（L_D 层，不循环、不反馈）：
   Y^{r,0} = X^{r, L_E}                       ← 从未归一化的 encoder 输出起步
   第 d 层：q 来自 Y^{r,d}；k、v = 本层独立投影(z^r)，读 j ≤ t   ← cross-only
   Y^{r,d+1} = Y + CrossAttn + FFN
logits = LM_head(Norm(Y^{r, L_D}))
```

为什么这样拆有用，作者的解释是：

- 普通网络的深层要同时干两件事：**为预测服务**，表示要逐渐坍缩成"下一个 token 的分布"，会丢掉当前 token 的细节；**为记忆服务**，深层的 KV 又要给后续 token 当干净的上下文。
- MoLT-KV 里这个冲突更尖锐：`z^r` 既直接喂 LM head，又要作为下一 loop 的记忆。
- U-MoLT 让 `z^r` 停在网络中段，只负责当记忆；decoder 的隐状态既不给后续 token 提供 KV，也不回流到 encoder，可以放心地往预测方向特化。
- 消融支持这一点：decoder 用"每层独立投影 encoder 输出"（re-proj.）始终最好，比"用 decoder 自己的隐状态做 self-attention"（self）低 0.014–0.021 CE，比"所有层共享一组投影"（shared）低 0.009–0.018 CE（Table 2）。

**decoder 可以省掉（Proposition 2）**：decoder 的输出从不回流，位置 t 的预测只依赖 t 处的 encoder 输出和 j ≤ t 的 decoder KV。所以推理时，中间 loop 的 decoder 可以完全不跑，prefill 时 decoder 也只需在最后一个 prompt 位置跑一次，结果不变。

### 4.6 Loop forcing：怎么并行地训练（Eq 8）

每个 loop 都接 LM head（U-MoLT 里是 decoder + LM head）并算 next-token CE，按权重求和：

$$
\mathcal{L} = \sum_{r=1}^{N} \alpha_r \mathcal{L}_r, \qquad \alpha_r = \frac{w_r}{\sum_{k} w_k}, \qquad \mathcal{L}_r = -\frac{1}{|\Omega|}\sum_{t \in \Omega} \log p^r_{\theta}\left(x_{t+1} \mid x_{\le t}\right)
$$

- **loop forcing** 就是在 MoLT-KV / U-MoLT 上让每个 loop 的权重都为正。loop 2 用 loop 1 **并行算好**的输出 `z^1` 作为记忆，而不是用逐 token 串行算出来的前缀。训练从"T 步串行"变成"N 次并行"。
- 跨 loop 的梯度可以放开（open），也可以截断（detached）。放开时，后面 loop 的 loss 也会调整前面 loop 的输出。
- 每个 loop 都受监督，又共用同一个读出头，会促使 `z^1` 和 `z^2` 保持对齐，这是 MoL 解码能外推的前提之一（§4.9）。
- **权重是取舍**：loop1 : loop2 从 1:1 调到 1:4，loop 2 的 CE 从 3.279 降到 3.272，loop 1 从 3.306 升到 3.322（Table 3）。

### 4.7 三种解码方式

| 解码方式 | prefill | 每个新 token | 适用 | 代价 |
|---|---|---|---|---|
| 固定 N-loop | N 遍并行 | 跑 N 遍网络，每个 loop 各维护一份 KV cache | 所有变体 | 解码 N 倍计算、N 份 cache |
| MoL（Mixture-of-Loops） | 从空 cache 开始，prompt 逐 token 处理 | 只跑 1 遍：读前面 token 的 memory KV，再把自己的输出投影成 memory KV 追加进 cache | MoLT-KV、U-MoLT | prompt 不能并行，4,096 token 的 prefill 要 46–73 s（Table 7） |
| MoL-Hybrid-k（k = 1 或 2） | 用 k 个 loop 并行算 prompt，然后把 `z^k` 投影成 prompt 的 memory KV | 同 MoL，只跑 1 遍 | MoLT-KV、U-MoLT | 不再与"空 cache 的 MoL"严格等价，用它换并行 prefill |

U-MoLT 在等分 `L_E = L_D = L/2`、MoL-Hybrid-2 时，prefill 的 block 深度、每步解码的 block 数、常驻 KV cache 都和 L 层的非循环模型相同。常驻 KV cache 的大小（附录 Eq 11，T 是序列长度，`H_kv`、h 是 KV head 数和 head 维度）：

```text
固定 N-loop：C = 2 · T · H_kv · h · (N · L_E + L_D)
MoL / MoL-Hybrid：C = 2 · T · H_kv · h · (L_E + L_D)    ← 和非循环 L 层模型一样
```

剩下的额外开销是每步多出 `L_E` 次 memory KV 投影和很小的深度 attention。

### 4.8 为什么"一遍"就够：严格下三角递推（附录 B.1）

在 loop KV 下，loop r 里位置 t 的输出只依赖"自己的 embedding"和"更早位置在上一 loop 的输出"：

```text
z^r_t = F_t( x_t , z^{r-1}_{<t} )        r ≥ 2，F_t 对所有 r 相同
```

用 3 个 token 走一遍：

```text
loop 1：   z¹₀, z¹₁, z¹₂ 并行算出
loop 2：   z²₀ = F₀(x₀)                 ← 没有前缀，已经是最终值 z*₀
           z²₁ = F₁(x₁, z¹₀)            ← z¹₀ 还不是最终值
           z²₂ = F₂(x₂, z¹₀, z¹₁)
loop 3：   z³₁ = F₁(x₁, z²₀) = F₁(x₁, z*₀) = z*₁   ← 位置 1 在第 3 = 1+2 个 loop 稳定
loop 4：   z⁴₂ = F₂(x₂, z*₀, z*₁) = z*₂            ← 位置 2 在第 4 = 2+2 个 loop 稳定
```

- **Proposition 1**：位置 t 在第 t+2 个 loop 之后就不再变化，并且最终值唯一。证明只用归纳法，不需要"迭代收敛"之类的假设，因为依赖关系是严格下三角的。
- **MoL 解码**就是按 token 顺序直接算这些最终值：`z*_0 = F_0(x_0)`，`z*_1 = F_1(x_1, z*_0)`，`z*_2 = F_2(x_2, z*_0, z*_1)`……每个 token 只走一遍网络。它等价于"把 loop 展开到 t+2 次以上"的结果（Corollary 1）。
- 这也是"超出训练 loop 数"（beyond the training loop horizon）的含义：从前缀信息的传递路径看，MoL 解码相当于展开了很多次 loop。最长因果路径是 `(t − j + 1) · L` 个 block，而非循环模型最多 L 个。

### 4.9 但 MoL 解码 ≠ 训练时的固定 2-loop

| | 训练（固定 2-loop） | MoL 解码 |
|---|---|---|
| token t 读的前缀记忆 | `z^1_{<t}`：loop 1 的输出（用普通 attention 算出来） | `z*_{<t}`：前面 token 由 F 自己递推出来的输出 |
| F 见过这种输入吗 | 见过 | 训练时只见过一次反馈（z¹ → z²），没见过多次递推的输出 |

作者在附录 B.2 明确说："2-loop 训练只监督一步反馈，没有训练更长递推链带来的额外收益"。他们靠三点来缓解训练和推理的不一致：

1. 每个 loop 共用读出头并都受监督，促使 `z^1` 和 `z^2` 对齐。
2. embedding restart 让每个 token 的残差流从 `e(x_t)` 出发，前缀记忆只能通过 attention 进来，不会层层覆盖当前 token。
3. 输出 Norm 和 QK-norm 让激活和 logit 有界。

实测结果（S 号、896 个续写 token）：MoL / MoL-Hybrid 和固定 2-loop 的 CE 差在 −0.0005 到 +0.0014 之间（Table 6）。这说明在这个范围内外推没有坏掉，但也说明它**没有带来额外收益**：多出来的有效深度并没有让 CE 更低。

---

## 5. 代码导读（commit `1313b83`）

### 5.1 仓库结构和来源

```text
MoLT/
├── Mixture-of-Loops Transformer.pdf        # 论文
├── assets/                                 # README 配图（本笔记的 6 张图都来自这里）
├── libs/mola_triton/__init__.py            # 融合 MoLA kernel：FlashAttention + Triton，191 行
└── language_tasks/BlaGPT/                  # 整个 BlaGPT 实验框架（上游 erogol/BlaGPT @ f89d38c）
    ├── bla_gpt/u_molt.py                   # ★ U-MoLT 全部模型代码，487 行
    ├── configs/umolt_s.json                # ★ 论文 Table 2 (26) 的配置
    ├── tests/test_mola_triton.py           # kernel 前后向与 eager 实现的对照测试（需要 CUDA）
    ├── README_UMOLT.md / UMOLT_UPSTREAM.json / requirements-umolt.txt
    └── …（hymba、llada、zamba2、rwkv7 等几十个与本文无关的上游模型，不用看）
```

- **来源核对**：我把 `language_tasks/BlaGPT` 和上游 `f89d38c` 逐文件 diff，差异只有上面带 ★ 的 2 个文件，加上 `README_UMOLT.md`、`UMOLT_UPSTREAM.json`、`requirements-umolt.txt`、`tests/test_mola_triton.py`，共 6 个新增文件，上游文件一个没改，与 README 的说法一致。
- **代码与论文实验的关系**：`README_UMOLT.md` 说代码是"从现有研究代码的 eager 路径中抽出来、精简到 U-MoLT 所需部分"，参数名按论文术语重写过，"旧的研究 checkpoint 不能直接 load_state_dict"。所以这是**重写的精简版**，不是跑出论文数字的那份代码。
- **复现**：只能复现 S 号 Table 2 (26)：3B FineWeb token（512 × 1024 × 5,722 步），需要自己准备 BlaGPT 格式的数据分片。训练需要 CUDA / NCCL。

### 5.2 关键代码位置

以下链接都指向 commit `1313b83`。

| 论文概念 | 代码位置 | 说明 |
|---|---|---|
| MoLA 联合 softmax（eager 版） | [`u_molt.py:169-196`](https://github.com/hustvl/MoLT/blob/1313b83adf05f666726bf009014f5f50ae345b23/language_tasks/BlaGPT/bla_gpt/u_molt.py#L169-L196) | 序列 logit 和深度 logit 拼接后做一次 softmax（L188），再分别乘回各自的 V（L189-190）。`strict=True` 时 mask 为 j < t（L180） |
| memory KV 投影（loop KV 新增的参数） | [`u_molt.py:223-227`](https://github.com/hustvl/MoLT/blob/1313b83adf05f666726bf009014f5f50ae345b23/language_tasks/BlaGPT/bla_gpt/u_molt.py#L223-L227)、[`u_molt.py:239-242`](https://github.com/hustvl/MoLT/blob/1313b83adf05f666726bf009014f5f50ae345b23/language_tasks/BlaGPT/bla_gpt/u_molt.py#L239-L242) | 只有反馈层才有 `memory_k_proj`、`memory_v_proj`、`memory_k_norm` |
| kernel 分派 | [`u_molt.py:244-251`](https://github.com/hustvl/MoLT/blob/1313b83adf05f666726bf009014f5f50ae345b23/language_tasks/BlaGPT/bla_gpt/u_molt.py#L244-L251) | 并行前向、CUDA、BF16/FP16 时走 Triton kernel，否则走 eager |
| MoLT Encoder 一次 loop | [`u_molt.py:287-314`](https://github.com/hustvl/MoLT/blob/1313b83adf05f666726bf009014f5f50ae345b23/language_tasks/BlaGPT/bla_gpt/u_molt.py#L287-L314) | L288 embedding restart；L293-302 选序列 KV（cache / memory / 本层 own）；L303-309 组深度 KV；L311 反馈层用 strict；L313 每层把 own KV 存入 `bank`；L314 返回原始输出和 `boundary_norm` 后的 `z^r` |
| MoLT Decoder | [`u_molt.py:325-334`](https://github.com/hustvl/MoLT/blob/1313b83adf05f666726bf009014f5f50ae345b23/language_tasks/BlaGPT/bla_gpt/u_molt.py#L325-L334) | 每层 `project_kv(source)` 独立投影 `z^r`（re-proj.），query 来自 decoder 残差流；`last_token_only` 只在最后位置出预测 |
| 固定 N-loop 前向 + loop forcing 损失 | [`u_molt.py:371-403`](https://github.com/hustvl/MoLT/blob/1313b83adf05f666726bf009014f5f50ae345b23/language_tasks/BlaGPT/bla_gpt/u_molt.py#L371-L403) | L389-391 没有 target 时只在最后一个 loop 跑 decoder（decoder omission）；L398 是否截断跨 loop 梯度；L399-402 训练用加权 CE，评测只看最后一个 loop |
| MoL 解码（逐 token 递推） | [`u_molt.py:415-433`](https://github.com/hustvl/MoLT/blob/1313b83adf05f666726bf009014f5f50ae345b23/language_tasks/BlaGPT/bla_gpt/u_molt.py#L415-L433) | 一遍 encoder + 一遍 decoder；L428-430 在**整个** encoder 跑完后才把本 token 的输出投影成 memory KV 写入 cache，保证不会读到自己 |
| 生成 | [`u_molt.py:446-482`](https://github.com/hustvl/MoLT/blob/1313b83adf05f666726bf009014f5f50ae345b23/language_tasks/BlaGPT/bla_gpt/u_molt.py#L446-L482) | `unrolled` 每步把整个前缀按固定 N-loop 重算（L466-467，没有 KV cache）；`recurrent` 是空 cache 的 MoL 解码 |
| 融合 MoLA kernel | [`mola_triton/__init__.py:130-168`](https://github.com/hustvl/MoLT/blob/1313b83adf05f666726bf009014f5f50ae345b23/libs/mola_triton/__init__.py#L130-L168) | 前向：FlashAttention 算序列部分，Triton 合并深度部分；反向：用联合输出和联合 LSE 调 FlashAttention 的反向，再用 Triton 补深度部分梯度 |
| 严格前缀（j < t）的实现 | [`mola_triton/__init__.py:171-191`](https://github.com/hustvl/MoLT/blob/1313b83adf05f666726bf009014f5f50ae345b23/libs/mola_triton/__init__.py#L171-L191) | 把 query 整体错开一位，"j < t"就变成普通因果 attention；位置 0 没有序列 key，只读深度 KV |
| S 号配置 | [`configs/umolt_s.json`](https://github.com/hustvl/MoLT/blob/1313b83adf05f666726bf009014f5f50ae345b23/language_tasks/BlaGPT/configs/umolt_s.json) | 6+6 层、768 宽、12/3 GQA、反馈层和 MoLA 层都是 `[0, 2, 4]`、`detach_loop_memory=false`、loop loss 权重 `[1, 1]`、Muon lr 1e-3 |

**参数量对账（按代码静态推算，未实际运行）**：S 号配置里 3 个反馈层各有一对 memory K/V 投影（768 → 3 × 64 = 192），共 `3 × 2 × 768 × 192 = 884,736`；加上 3 个 `memory_k_norm`（各 64）和 encoder 出口的 `boundary_norm`（768），合计 885,696 ≈ **0.886M**，与 Table 2 (26) 的 ∆Params 一致。

### 5.3 一次训练前向的数据流（S 号配置，2 个 loop）

```text
input_ids (B, T) ─ embed ─► e (B, T, 768)
  ┌─────────────── loop r = 1, 2（共享同一套 encoder 权重）───────────────┐
  │ x = e                                   ← embedding restart            │
  │ for i in 0..5（encoder 层）:                                            │
  │   x̃ = attn_norm(x)                        （pre-norm）                   │
  │   q = RoPE(Norm(W_Q x̃))                  (B, T, 12, 64)               │
  │   own = (RoPE(Norm(W_K x̃)), W_V x̃)       (B, T, 3, 64) × 2             │
  │   i ∈ {0,2,4}（反馈层，也是 MoLA reader）：                              │
  │     r = 1：序列 KV = own，mask j < t                                     │
  │     r = 2：序列 KV = memory_proj(z¹)，mask j < t                         │
  │     深度 KV = bank（本 loop、本 token 更浅层的 own）+ own                 │
  │   i ∈ {1,3,5}：普通因果 self-attention，mask j ≤ t，不读深度 KV          │
  │   x = x + o_proj(MoLA(...));  x = x + FFN(x);  bank.append(own)         │
  │ z^r = Norm(x)                            ← 给下一个 loop 当记忆源         │
  │ decoder 6 层：y = x（未归一化）；每层 K/V = 本层投影(z^r)，mask j ≤ t     │
  │ logits^r = LM_head(Norm(y))  →  CE_r                                    │
  └────────────────────────────────────────────────────────────────────────┘
loss = (1 · CE_1 + 1 · CE_2) / 2
```

### 5.4 Triton kernel 是怎么把两类 KV 合进一个 softmax 的

- **前向**：先调 PyTorch 内部的 FlashAttention 算序列部分，得到输出 `O_seq` 和每行的 log-sum-exp `ℓ_seq`。然后 Triton kernel 逐个读入深度 slot，用在线 softmax 的方式更新"当前最大值、分母、加权和"，最后得到联合输出和联合 LSE（[`:33-70`](https://github.com/hustvl/MoLT/blob/1313b83adf05f666726bf009014f5f50ae345b23/libs/mola_triton/__init__.py#L33-L70)）。
- **为什么这样合并是精确的**：序列 key（其他位置）和深度 key（本位置各层的 local KV）是**两组不相交的 key**。对不相交的集合，按 LSE 合并两路结果恰好等于对并集做一次 softmax。[Sink-Sparse Hybrid](../../inference_acceleration/sink_sparse_hybrid/analysis.md) 那篇的问题在于两路 key 有重叠却用了同一个合并公式；这里不存在这个问题。
- **反向**：softmax attention 的梯度只需要最终输出和最终 LSE，所以直接把联合输出、联合 LSE 交给 FlashAttention 的反向，序列部分的梯度就自动按联合 softmax 计算；深度部分的梯度由另一个 Triton kernel 补上（[`:73-115`](https://github.com/hustvl/MoLT/blob/1313b83adf05f666726bf009014f5f50ae345b23/libs/mola_triton/__init__.py#L73-L115)）。
- 测试（[`tests/test_mola_triton.py`](https://github.com/hustvl/MoLT/blob/1313b83adf05f666726bf009014f5f50ae345b23/language_tasks/BlaGPT/tests/test_mola_triton.py)）在 CUDA 上对照 eager 实现检查前向输出、梯度和分派逻辑；我本地没有 CUDA，没有跑。

### 5.5 代码和论文的差异

| 项目 | 论文 | 代码 |
|---|---|---|
| 变体 | MoLT-R、MoLT-KV、U-MoLT | 只有 U-MoLT |
| 解码 | fixed-loop、MoL、MoL-Hybrid-1/2 | `unrolled`（固定 N-loop，每步重算整个前缀）和 `recurrent`（空 cache 的 MoL）；**没有 MoL-Hybrid** |
| 默认超参 | Table 2 用 `detach=false`、loop 权重 1:1；§4.4 的解码实验用截断梯度的 checkpoint | `UMoLTConfig` 默认 `detach_loop_memory=True`、权重 `[1.0, 2.0]`（[`u_molt.py:62-71`](https://github.com/hustvl/MoLT/blob/1313b83adf05f666726bf009014f5f50ae345b23/language_tasks/BlaGPT/bla_gpt/u_molt.py#L62-L71)）；`umolt_s.json` 覆盖成 Table 2 (26) 的设置。直接 `UMoLTConfig()` 得到的不是论文主表的配置 |
| 规模 | S 号到 3B MoE，外加 Qwen3.5 续训（含 GDN 层的混合架构） | 只有纯 attention 的 S 号 |
| 权重 | — | 未发布 |

README 也特别提醒：逐 token 递推的结果**一般不等于**固定 2-loop 的结果，不能拿两者逐元素相等当正确性检查（§4.9 说的就是这件事）。

---

## 6. 实验

### 6.1 设置

| | S 号消融 | 大规模预训练 | Qwen 续训 |
|---|---|---|---|
| 模型 | OLMo3 风格 pre-norm，宽 768，GQA、QK-norm、SwiGLU；12 层，或 6 层 loop + 6 层 decoder；约 113M | 700M、1.5B dense；3B MoE（660M active） | Qwen3.5-0.8B-Base（24 层：18 层 GDN + 6 层 full attention） |
| 数据 / token | FineWeb，GPT-2 tokenizer，上下文 1,024，3B token | OLMo-mix-0625-official，Dolma2 tokenizer，上下文 4,096，400B token | 100B token，Qwen tokenizer，上下文 4,096 |
| 训练 | BF16、Muon、seed 11、相同初始化；2-loop 默认 1:1 | OLMo3 工程管线（700M 细节见 §6.5） | AdamW，全局 batch 1.05M token，峰值 lr 1e-4，1.05B token warmup，余弦衰减到 1e-5 |
| 评测 | 最后一个 loop 的验证 CE | 10 个下游任务（PIQA、HellaSwag、WinoGrande、OpenBookQA、BoolQ、SciQ、ARC-E/C、COPA、MMLU）的最终 checkpoint 准确率；10 个域的 PPL | 11 个域的验证 CE |

### 6.2 S 号组件消融（Table 2）

列含义：Depth source 中"×"表示不读深度 KV，"cur. layer"只读 own KV，"X layer"再读本 loop 更浅层，"X loop"再读上一 loop；Placement 中"dense"表示每层都加，"sparse"表示隔层加；Decoder KV 中"self"是 decoder 自己的 self-attention，"shared"是所有 decoder 层共享一组对 encoder 输出的投影，"re-proj."是每层独立投影。∆ 相对同 loop 数的基线：1-loop 对 (1)，2-loop 对 (2)。CE 是第 5,722 步的验证 CE，Step 是每次更新的耗时。

| ID | Loops | 反馈形式 | Depth source | Placement | Decoder KV | ∆Params (M) | ∆FLOPs (%) | CE ↓ | Step (ms) |
|---|---|---|---|---|---|---|---|---|---|
| **OLMo3 基线（12 层）** | | | | | | | | | |
| (1) | 1 | × | × | × | × | 0.000 | 0.00 | 3.318 | 494 |
| (2) | 2 | Residual | × | × | × | 0.000 | 0.00 | 3.299 | 942 |
| **MoLT-R（12 层）** | | | | | | | | | |
| (3) | 2 | Residual | X layer | dense | × | 0.000 | +0.08 | 3.293 | 984 |
| (4) | 2 | Residual | X layer | sparse | × | 0.000 | +0.03 | 3.295 | 965 |
| (5) | 2 | Residual | X loop | dense | × | 0.000 | +0.16 | **3.284** | 1,029 |
| (6) | 2 | Residual | X loop | sparse | × | 0.000 | +0.08 | 3.286 | 984 |
| **MoLT-KV（12 层）** | | | | | | | | | |
| (7) | 2 | KV | × | dense | × | +3.540 | 0.00 | 3.322 | 968 |
| (8) | 2 | KV | × | sparse | × | +1.770 | 0.00 | 3.310 | 954 |
| (9) | 2 | KV | cur. layer | dense | × | +3.540 | +1.36 | 3.308 | 998 |
| (10) | 2 | KV | cur. layer | sparse | × | +1.770 | +0.68 | 3.296 | 973 |
| (11) | 2 | KV | X layer | dense | × | +3.540 | +1.43 | 3.302 | 1,051 |
| (12) | 2 | KV | X layer | sparse | × | +1.770 | +0.71 | 3.291 | 997 |
| (13) | 2 | KV | X loop | dense | × | +3.540 | +1.52 | 3.297 | 1,101 |
| (14) | 2 | KV | X loop | sparse | × | +1.770 | +0.75 | **3.286** | 1,018 |
| **U-MoLT（6+6 层）** | | | | | | | | | |
| (15) | 2 | KV | cur. layer | dense | self | +1.771 | +0.68 | 3.300 | 969 |
| (16) | 2 | KV | cur. layer | dense | shared | +0.296 | −0.44 | 3.297 | 951 |
| (17) | 2 | KV | cur. layer | dense | re-proj. | +1.771 | +0.68 | 3.282 | 968 |
| (18) | 2 | KV | cur. layer | sparse | self | +0.886 | +0.34 | 3.298 | 956 |
| (19) | 2 | KV | cur. layer | sparse | shared | −0.589 | −0.78 | 3.293 | 935 |
| (20) | 2 | KV | cur. layer | sparse | re-proj. | +0.886 | +0.34 | 3.282 | 964 |
| (21) | 2 | KV | X layer | dense | self | +1.771 | +0.70 | 3.293 | 986 |
| (22) | 2 | KV | X layer | dense | shared | +0.296 | −0.42 | 3.291 | 959 |
| (23) | 2 | KV | X layer | dense | re-proj. | +1.771 | +0.70 | 3.279 | 982 |
| (24) | 2 | KV | X layer | sparse | self | +0.886 | +0.35 | 3.296 | 969 |
| (25) | 2 | KV | X layer | sparse | shared | −0.589 | −0.77 | 3.289 | 940 |
| (26) | 2 | KV | X layer | sparse | re-proj. | +0.886 | +0.35 | 3.279 | 965 |
| (27) | 2 | KV | X loop | dense | self | +1.771 | +0.72 | 3.294 | 995 |
| (28) | 2 | KV | X loop | dense | shared | +0.296 | −0.40 | 3.291 | 976 |
| (29) | 2 | KV | X loop | dense | re-proj. | +1.771 | +0.72 | **3.273** | 1,001 |
| (30) | 2 | KV | X loop | sparse | self | +0.886 | +0.36 | 3.294 | 967 |
| (31) | 2 | KV | X loop | sparse | shared | −0.589 | −0.76 | 3.285 | 947 |
| (32) | 2 | KV | X loop | sparse | re-proj. | +0.886 | +0.36 | 3.276 | 968 |

读表：

- **循环本身有用，但贵**：(1) → (2) CE 从 3.318 降到 3.299，参数不变（都是 112.972M），每步耗时从 494 ms 涨到 942 ms。
- **深度 KV 有用**：MoLT-R 加上读上一 loop 后最好到 3.284，不加参数。MoLT-KV 如果不读深度 KV（(7)、(8)），连 2-loop 基线都不如，dense 的 (7) 甚至不如 1-loop 基线。原因是 loop KV 只读严格前缀，读不到当前位置，own KV 是当前 token 进入 attention 的唯一通道。
- **放置位置和反馈形式要一起选**：MoLT-R 用 dense 最好；MoLT-KV 在 4 种深度来源下都是 sparse 更好（CE 低 0.011–0.012，参数少 1.770M，还更快）。
- **U-MoLT 的 decoder KV 用 re-proj. 最稳**：6 组对照全部是 re-proj. < shared < self。
- **全表最好的是 (29)**（dense、读上一 loop、re-proj.，3.273），但它读了上一 loop 的 local KV，**不支持 MoL 解码**；只读本 loop 的变体才支持。代码发布的是 (26)（sparse、X layer、re-proj.，3.279）。
- **⚠️ 全是单 seed**。不少结论建立在 0.003–0.01 的 CE 差上，噪声水平不知道。

### 6.3 Loop loss 权重（Table 3，配置同 (26)）

| loop1 : loop2 | 1:1 | 1:2 | 1:4 |
|---|---|---|---|
| loop 1 CE | **3.306** | 3.315 | 3.322 |
| loop 2 CE | 3.279 | 3.276 | **3.272** |

### 6.4 放大到 700M / 1.5B / 3B MoE（Table 4、5）

![Fig 2: 质量与时延总览](./figures/fig2_results.png)

> **Fig 2**：(a) 雷达图，左半边是 10 个域的 PPL，右半边是 10 个任务的准确率，比较 700M 和 3B MoE 的 OLMo3 与 U-MoLT，越靠外越好。⚠️ 每个轴都按观测到的最小、最大值单独线性缩放，很小的差别也会画得很大。(b) S 号模型 4,096 token prefill + 64 步解码的总时延（ms）：固定 2-loop 的三种循环模型都在 1,975 ms 左右，U-MoLT 固定 2-loop 是 1,467.5 ms，MoL-Hybrid 把它们拉回到 989.5–1,006.6 ms，OLMo3 是 1,000.6 ms。

**Table 4：下游准确率（%，越高越好）**

| 模型 | PIQA | HellaSwag | WinoGrande | OpenBookQA | BoolQ | SciQ | ARC-E | ARC-C | COPA | MMLU | 平均 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| OLMo3-700M | 70.7 | 53.1 | 55.8 | 36.2 | 56.0 | 89.3 | 66.4 | 35.4 | 69.0 | 33.9 | 56.6 |
| MoLT-R-700M | **72.5** | **55.8** | **58.0** | 36.2 | **62.0** | **92.5** | **69.6** | **38.1** | 73.0 | 34.3 | **59.2** |
| U-MoLT-700M | 72.4 | 55.0 | 56.0 | **37.2** | 59.4 | 90.2 | 69.1 | 35.5 | **81.0** | **35.4** | 59.1 |
| OLMo3-1.5B | 73.9 | 59.9 | 58.4 | 37.4 | 63.7 | 91.8 | **74.2** | 40.4 | 76.0 | 36.6 | 61.2 |
| U-MoLT-1.5B | **74.8** | **61.8** | **59.0** | **39.0** | **65.7** | **93.0** | **74.2** | **42.1** | **79.0** | **37.0** | **62.6** |
| OLMo3-3B MoE | 72.9 | 59.3 | 59.5 | 35.4 | 63.1 | 89.8 | 70.1 | 36.7 | 77.0 | 36.7 | 60.1 |
| U-MoLT-3B MoE | **73.2** | **62.0** | **59.9** | **37.6** | **64.4** | **90.5** | **73.9** | **41.8** | **80.0** | **38.2** | **62.2** |

**Table 5：10 个域的验证 PPL（越低越好）**

| 模型 | C4 | ICE | M2D2-S2ORC | Pile | WikiText-103 | Books | CC | peS2o | Reddit | Stack | 平均 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| OLMo3-700M | 18.68 | 18.59 | 21.25 | 9.43 | 12.36 | 16.50 | 21.53 | 8.78 | 25.51 | 3.75 | 15.64 |
| MoLT-R-700M | **17.82** | 17.59 | 19.77 | **9.04** | 11.70 | **15.63** | **20.53** | 8.47 | **24.26** | 3.63 | **14.84** |
| U-MoLT-700M | 17.89 | **17.44** | **19.75** | **9.04** | **11.56** | 15.74 | 20.62 | **8.44** | 24.48 | **3.62** | 14.86 |
| OLMo3-1.5B | 16.53 | 16.72 | 18.75 | 8.49 | 10.62 | 14.23 | 19.05 | 7.94 | 22.77 | 3.45 | 13.86 |
| U-MoLT-1.5B | **15.81** | **15.52** | **17.77** | **8.11** | **9.92** | **13.50** | **18.16** | **7.63** | **21.71** | **3.34** | **13.15** |
| OLMo3-3B MoE | 16.61 | 17.67 | 18.42 | 8.48 | 10.91 | 14.32 | 19.11 | 7.98 | 22.93 | 3.44 | 13.99 |
| U-MoLT-3B MoE | **15.76** | **16.47** | **17.59** | **8.08** | **10.05** | **13.53** | **18.16** | **7.64** | **21.82** | **3.31** | **13.24** |

读表（逐项差值是我算的）：

- **PPL 全面更低**：三个规模的每个域都是 U-MoLT 更低，平均 PPL 降 0.78（700M）、0.71（1.5B）、0.75（3B MoE）。
- **下游平均提升**：700M U-MoLT +2.5、MoLT-R +2.6，1.5B +1.4，3B MoE +2.1 个点。
- **单项拆开看**：700M U-MoLT 的 +2.5 里 COPA 贡献了 1.2（+12.0 个点），去掉 COPA 后其余 9 项平均 +1.5；MoLT-R 去掉 COPA 后是 +2.5；3B MoE 去掉 COPA 后是 +2.0；1.5B 去掉 COPA 后是 +1.1。3B MoE 的提升最均匀（10 项全涨，ARC-C +5.1 最大）。
- **MoLT-R 和 U-MoLT 在 700M 上几乎打平**（59.2 vs 59.1，PPL 14.84 vs 14.86），但 U-MoLT 支持 MoL 解码；评测时每个 token 的计算，U-MoLT 是 OLMo3 的 1.5 倍，MoLT-R 按 2 个完整 loop 推算约 2 倍。
- **这些都是固定 2-loop 下的数字**，不是 MoL / MoL-Hybrid 解码下的。

### 6.5 700M 的收敛速度和真实算力（附录 A，Table 11）

![Fig 6: 700M 训练与验证曲线](./figures/fig6_700m_curves.png)

> **Fig 6**：左为平滑后的最后一个 loop 的训练 CE，右为 11 个域的平均验证 CE，横轴是训练 token（80B–400B）。蓝线 OLMo3-700M，橙线 U-MoLT-700M。绿色箭头标出 U-MoLT 追平 OLMo3 终点所需的 token：训练 CE 是 1.5×，验证 CE 是 1.7×；灰色箭头是 400B 时的差距（0.035 和 0.045）。

| 项目（Table 11） | OLMo3 | U-MoLT | 比值 / 差 |
|---|---|---|---|
| 唯一可训练参数 | 700.53M | 711.02M | +1.50% |
| 结构 | 38 层，1 个 loop | 19 层 encoder + 19 层 decoder，2 个 loop | 共享权重 |
| 每 token 执行的 block 数（训练 / 评测） | 38 / 38 | 76 / 57 | 2.00× / 1.50× |
| 理论训练 FLOPs（PFLOPs） | 2.446 × 10⁶ | 4.918 × 10⁶ | **2.01×** |
| 总墙钟时间（小时） | 110.1 | 219.2 | 1.99× |
| 总算力（H20 GPU 时，64 卡） | 7,049 | 14,026 | **1.99×** |
| 峰值显存（GiB） | 43.6 | 58.4 | 1.34× |
| 追平 OLMo3 400B 终点 CE 所需 token | 400.0B | 232.8B | 1.7×（−41.8%） |

- 训练配置：OLMo-mix-0625-official 的一个固定 400B 切分，上下文 4,096，全局 batch 4.19M token，95,368 步；AdamW（β = 0.9 / 0.95，wd 0.1，裁剪 1.0），2,000 步 warmup 到 3e-4，余弦衰减到 3e-5。OLMo3 基线宽 1,024，16 个 query head、8 个 KV head。U-MoLT 在 encoder 偶数层放稀疏 MoLA。
- ⚠️ 这组实验用的是**另一个数据切分**，和 Table 4、5 不是同一组 run（附录 A 原文）。
- 附录 A.2：在 55 个答案似然（bits per byte）评测里 U-MoLT 赢 44 个，平均 BPB 从 1.094 降到 1.075，对应 1.6× token 效率。BPB 衡量的是给定正确答案的似然，不是生成正确率。
- **等算力怎么看**：U-MoLT 在 198.9B token 时就用完了 OLMo3 的全部 FLOPs，此时它还没追平 OLMo3 的终点（要到 232.8B）。但 198.9B 处它的学习率还没衰减完，所以这个比较也不完全公平。结论是**等算力下的优劣未知**。

### 6.6 MoL 解码：质量和时延（§4.4，Table 6、7）

**Table 6：同一 checkpoint、四种解码方式在续写文本上的质量与总时延**（8 个窗口，每个窗口 128 token prompt 只作上下文，后面 896 个 token 用 teacher forcing 打分，共 7,168 个 target；H20，batch 1）

| 模型 | 解码方式 | CE ↓ | PPL ↓ | ∆CE | ∆PPL | 每窗口总时间（s） |
|---|---|---|---|---|---|---|
| MoLT-KV | 固定 2-loop | 3.320 | 27.67 | 0 | 0 | 31.510 |
| MoLT-KV | MoL | 3.321 | 27.68 | +0.0002 | +0.006 | 19.109 |
| MoLT-KV | MoL-Hybrid-1 | 3.322 | 27.71 | +0.0014 | +0.039 | **16.786** |
| MoLT-KV | MoL-Hybrid-2 | 3.321 | 27.68 | +0.0002 | +0.005 | 16.852 |
| U-MoLT | 固定 2-loop | 3.280 | 26.58 | 0 | 0 | 23.430 |
| U-MoLT | MoL | 3.280 | 26.58 | +0.0002 | +0.006 | 18.143 |
| U-MoLT | MoL-Hybrid-1 | 3.280 | 26.57 | −0.0002 | −0.004 | **16.053** |
| U-MoLT | MoL-Hybrid-2 | 3.280 | 26.56 | −0.0005 | −0.012 | 16.873 |

- 这里用的是另一对 S 号 checkpoint：**截断了跨 loop 梯度**，与 Table 2 的"放开梯度"不同。MoLT-KV 在偶数层放反馈，U-MoLT 的 6 层 encoder 全部放反馈。
- MoL-Hybrid 相对固定 2-loop：MoLT-KV 省 46.7% / 46.5%，U-MoLT 省 31.5% / 28.0%。U-MoLT 省得少，是因为它的固定 2-loop 已经省掉了第一个 loop 的 decoder（每步 18 个 block，而 MoLT-KV 是 24 个）。

**Table 7：prefill 和 64 步解码的时延（s，S 号，H20，BF16，batch 1）**

| 模型 | 解码方式 | Prefill(128) | Decode(128) | Total(128) | Prefill(4,096) | Decode(4,096) | Total(4,096) |
|---|---|---|---|---|---|---|---|
| OLMo3 | 固定 1-loop | 0.0129 | 0.9776 | 0.9905 | 0.0181 | 0.9825 | 1.0006 |
| Loop OLMo3 | 固定 2-loop | 0.0245 | 1.9617 | 1.9862 | 0.0347 | 1.9396 | 1.9743 |
| MoLT-R | 固定 2-loop | 0.0256 | 1.8707 | 1.8963 | 0.0356 | 1.9412 | 1.9768 |
| MoLT-KV | 固定 2-loop | 0.0297 | 1.8290 | 1.8587 | 0.0362 | 1.9439 | 1.9801 |
| MoLT-KV | MoL | 2.2539 | 0.9370 | 3.1909 | 72.8810 | 0.9592 | 73.8402 |
| MoLT-KV | MoL-Hybrid-1 | 0.0161 | 0.9542 | 0.9703 | 0.0193 | 0.9702 | **0.9895** |
| MoLT-KV | MoL-Hybrid-2 | 0.0328 | 0.9650 | 0.9978 | 0.0378 | 0.9688 | 1.0066 |
| U-MoLT | 固定 2-loop | 0.0242 | 1.4291 | 1.4533 | 0.0245 | 1.4430 | 1.4675 |
| U-MoLT | MoL | 1.4386 | 0.9509 | 2.3895 | 46.2151 | 0.9633 | 47.1784 |
| U-MoLT | MoL-Hybrid-1 | 0.0182 | 0.9674 | 0.9856 | 0.0183 | 0.9712 | **0.9895** |
| U-MoLT | MoL-Hybrid-2 | 0.0268 | 0.9675 | 0.9944 | 0.0265 | 0.9701 | 0.9966 |

- **解码时间由每步跑几个 block 决定**：固定 2-loop 每步 24 个 block（MoLT-KV）或 18 个（U-MoLT），MoL 类每步 12 个，和 12 层的 OLMo3 一样，时间也就和 OLMo3 接近。
- **纯 MoL 只适合短 prompt**：它的 prompt 要逐 token 处理，4,096 token 时 prefill 要 72.9 s（MoLT-KV）/ 46.2 s（U-MoLT）。实际可用的是 MoL-Hybrid。
- ⚠️ 测量条件很窄：113M 模型、batch 1、单卡 H20、只有 64 步解码。每步约 15 ms，对 113M 模型来说明显由框架和 kernel 启动开销主导（我的推断），所以这张表反映的是"每步跑多少个 block"，不是生产推理系统在大 batch 下的吞吐。

### 6.7 在 Qwen3.5-0.8B-Base 上续训（§4.5，Table 8）

![Fig 5: Qwen 续训的验证 CE 曲线](./figures/fig5_qwen_ct.png)

> **Fig 5**：11 个域的验证 CE，从 25B token 画到 100B token。蓝线是保持原架构续训的 Qwen3.5-CT，绿线 U-MoLT-CT1，橙线 U-MoLT-CT2。绿色箭头标出 CT1 追平 Qwen3.5-CT 终点所需的 token，各域提速 1.28×（Stack）到 1.51×（ICE）。两种 U-MoLT 从 25B 起就已经低于基线。

| 方法 | C4 | ICE | M2D2-S2ORC | Pile | WikiText-103 | Books | CC | peS2o | Reddit | Stack | Wiki | 平均 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-CT | 2.759 | 2.967 | 2.995 | 2.057 | 2.401 | 2.710 | 2.939 | 2.039 | 3.170 | 1.042 | 2.376 | 2.496 |
| U-MoLT-CT1 | **2.741** | **2.945** | **2.983** | **2.042** | **2.380** | **2.690** | **2.920** | **2.025** | **3.154** | **1.036** | **2.359** | **2.480** |
| U-MoLT-CT2 | 2.745 | 2.946 | 2.985 | 2.045 | 2.383 | 2.694 | 2.923 | 2.028 | 3.157 | 1.040 | 2.363 | 2.483 |

- **怎么改造**：把 24 层拆成 12 层 encoder + 12 层 decoder，每半各有 9 层 GDN 和 3 层 full attention。encoder 里的 3 层 full attention 当反馈层（读上一 loop 的 memory KV），9 层 GDN 在 loop 之间重置状态。decoder 的 attention 层用 re-proj.。
- **CT1 和 CT2 的区别**：CT1 的 decoder GDN 用 decoder 自己的输入建记忆（所以不是严格的 cross-only）；CT2 改用 encoder 输出建记忆，但 GDN 的长度 4 因果卷积仍留下 28 token 的跨位置依赖，也做不到精确的"只在最后位置跑 decoder"。CT1 在 11 个域上都更好，平均低 0.003。
- 只加了 3.15M 参数（752.39M → 755.54M，+0.42%）。
- ⚠️ 只报了验证 CE，没有下游任务；2-loop 带来的额外续训算力没有报告。

---

## 7. 争议与权衡

| 问题 | 我的判断 |
|---|---|
| 是不是"免费"提升 | 不是。参数几乎不加，但训练算力约 2 倍；推理在固定 2-loop 下是 1.5–2 倍，用 MoL-Hybrid 才能拉回 1 倍，而 MoL-Hybrid 的质量只在 113M 上验证过 |
| 1.7× token 效率怎么用 | 数据受限、算力相对充足时有价值（同样的数据榨出更多性能）；算力受限时，论文没有给出等算力对比 |
| MoL 解码靠不靠谱 | 理论上清楚（严格下三角，Proposition 1），S 号上实测几乎无损；但它算的是训练时没见过的递推，大模型、长生成、采样解码下的表现未知 |
| 三个变体怎么选 | 追求效果、能接受 N 倍推理：MoLT-R；纯 attention 模型、要推理效率：U-MoLT + MoL-Hybrid；混合架构（GDN 等）：作者自己也说 cross-only decoder 在这类骨干上会受影响（CT2 不如 CT1），可能更适合 plain MoLT |
| 消融结论稳不稳 | 单 seed，差异小；但"re-proj. > shared > self"在 6 组里全部成立，"MoLT-KV 不读深度 KV 会变差"也很一致 |
| 和"更大的非循环模型"比 | 论文没比。用 2 倍算力训一个更大（例如 1.5 倍宽或深）的非循环模型，可能同样甚至更好。作者在讨论里把"多加参数还是多加 loop"列为未来工作 |

## 8. 对我们的启示（基于我对业务的理解，未经实验）

- **对 DiT 也适用的思路**：DiT 同样是"同一组层反复使用"（跨去噪步），已有工作把 loop 搬进 DiT（[DyLoMo-DiT](../../image_generation/dylomo_dit/analysis.md)：循环中间层、低噪声多跑两遍，但收益大半来自新配方，见那篇的折扣 1–2）。MoLA 的"每层直接读更浅层的 KV"和 [MMoE](../../image_generation/mmoe/analysis.md) 里收益最大的 attention-residual 是同一类跨深度连接，在 DiT 上也许值得一试。
- **训练小模型时**：如果游戏领域的文本 / 多模态数据有限、算力相对充足，"多一个 loop 换 token 效率"是可选项；但要自己做等算力对比，不能直接引用 1.7×。
- **工程上先别用**：没有许可证、没有权重、MoL-Hybrid 没实现，目前只适合读和做小规模复现。

---

## 9. 一句话总结

**MoLT 把 looped Transformer 的 loop 间通信从"传一条残差流"改成"传可被 attention 查询的 KV"：MoLT-R 读同 token 各层、各 loop 的 KV 来提升表达力；MoLT-KV / U-MoLT 让每个 loop 从 embedding 重来、只读更早 token 的上一 loop 记忆，使 loop 间依赖变成严格下三角，从而每个新 token 只需跑一遍网络。同 token 数下它在 700M–3B MoE 上全面优于 OLMo3（700M 的 token 效率 1.7×），但训练算力约是 2 倍、等算力优劣未知；"效果更好 + 时延持平"两件事只在不同规模上分别验证过；代码只放了最小版 U-MoLT 且没有许可证。**

---

## 10. 在仓库图谱里的位置

| | 关系 |
|---|---|
| **[DyLoMo-DiT](../../image_generation/dylomo_dit/analysis.md)** | 同为 looped Transformer，那篇用在 DiT 上：循环中间层 + 多头稀疏 MoE，低噪声步多跑两遍；loop 之间仍只靠残差传信息。本文关心的是 LLM 里 loop 之间传什么、怎么让解码不变慢 |
| [BDH-CQ](../bdh_cq/analysis.md) | 都在"不输出 token 的前提下多算几遍"：BDH-CQ 在 latent workspace 里迭代推理；本文在网络深度方向循环 |
| [MMoE](../../image_generation/mmoe/analysis.md) | 把 LLM 的效率机制（MoE、attention-residual）搬进 DiT，收益最大的 attention-residual 和 MoLA 的跨深度读取是同一类连接 |
| [Sink-Sparse Hybrid](../../inference_acceleration/sink_sparse_hybrid/analysis.md) | 都用 log-sum-exp 合并两路 attention 结果：那篇两路 key 有重叠，合并有偏；本文 MoLA kernel 的两路 key 不相交，合并精确 |
| [AnchorKV](../../inference_acceleration/anchorkv/analysis.md) | 都在压 KV cache：AnchorKV 压每份 cache 的字节数；U-MoLT 用 MoL 解码把循环模型的 N 份 cache 降回 1 份 |

⚠️ **仓库缺口**：Universal Transformer、recurrent depth（Geiping et al.）、Mixture-of-Recursions、MoDA、YOCO / Universal YOCO、LCKV、Parallel Loop Transformer、OLMo3 都还没有笔记。

---

## Q&A

（暂无）

---
