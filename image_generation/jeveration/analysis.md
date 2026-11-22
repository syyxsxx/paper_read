# Jeveration: System One Models Now Generate

**论文**: Jeveration: System One Models Now Generate  
**作者**: Yuhe Liu\*, Qi Li\*, Shihua Zhang, Xinchao Wang†  
**机构**: National University of Singapore  
**时间**: 2026-11  
**链接**: [arXiv:2611.24738](https://arxiv.org/abs/2611.24738)

---

## 1. 一句话定位

把 Jev 系列 System One 决策模型的**并行单次前向**能力扩展到图像生成:用冻结 Qwen3.5-4B + 共享 LoRA 适配器,将整张图像作为一个联合决策,在单次前向传播里并行预测所有 N=128 个离散图像 code,同时兼容 image-to-image 生成与稠密预测,512px 推理 78 ms(比 Janus-Pro-7B 快 **122×**)。

![Fig 1: Jeveration teaser](./figures/fig1_teaser.png)

> **Fig 1 逐段解读**：
>
> **(顶部大图/collage)**——由 Jeveration 生成的图像拼成的 "Jeveration" 文字 logo，展示生成质量与多样性。
>
> **(中行三组任务)**——Structure→image(左):以 HED 边缘图/深度图/灰度图为条件生成彩色图，红框显示输入结构；Style transfer(中):Anime/Studio Ghibli/Watercolor 三种风格迁移，红框是原图；Dense prediction(右):NYUv2 上单次前向同时产出语义分割/深度/法线，同一 checkpoint。
>
> **(a) Model scale vs latency**——x 轴 log 延迟，y 轴参数量。Jeveration(红色星形)以 5.2B 参数坐落在左下角 Pareto 前沿，比 FLUX/MMaDA 参数大但比全部 unified 模型快；"122× faster" 箭头指向最慢的 Janus-Pro-7B。
>
> **(b) GenEval vs latency**——Jeveration 以 0.74 GenEval 坐落在左上最优点，兼顾了质量（高于 SANA/FLUX/JanusFlow）和速度（比所有 unified 模型快）。

---

## 2. 要解决的问题

现有图像生成范式有两个痛点:

| 范式 | 问题 |
|------|------|
| 自回归(AR) | 逐 token 顺序生成 → 延迟随序列长度线性增长 |
| 扩散/流匹配 | 多步去噪迭代 → 每张图需 4~50+ 次前向 |

这两种范式都需要多次模型评估。而 System One 决策模型(Jev)可以在一次前向传播里并行返回所有决策——但此前这种能力仅用于分类/打分等理解任务，从未用于生成。

**核心难点**：全局一致性。给定同一 prompt，存在无数有效图像；并行独立预测的各位置 code 可能对应不同图像的局部，拼在一起不连贯（见 Fig 2 右侧 "no joint decision"）。

---

## 3. 与前作的关系

| 工作 | 路线 | 区别 |
|------|------|------|
| Jev [1] | System One 决策模型(理解) | Jeveration 把相同框架扩展到生成 |
| MaskGIT [5] / Muse [6] | 掩码生成 Transformer(多轮) | Jeveration 只用 1 次前向，掩码模型仅用于训练 |
| Di[M]O [57] | 把掩码扩散模型蒸馏成单步离散图像生成器 | Jeveration 借用分布匹配损失，但在冻结 VLM 上实现，不需要教师扩散模型 |
| Soft-Di[M]O [58] | 在 Di[M]O 上引入软嵌入 | Jeveration 使用硬码本+宽头的双分支 |
| Janus-Pro/JanusFlow [11,35] | 统一理解+生成 VLM | 生成仍需多步 AR/流匹配；Jeveration 单步、速度 98×~122× 更快 |
| Show-o Turbo [50] | 一步统一模型 | 单步但使用 consistency distillation；Jeveration 是首个决策范式 |

---

## 4. 核心方法

### 4.1 图像作为并行决策

图像 `c = (c_1, ..., c_N)` 是 image tokenizer 码本上 N 个位置的 Choice。给定条件 `y` 和共享随机状态 `ξ`，模型在所有位置并行预测：

$$
q_\theta(c \mid y) = \mathbb{E}_{\xi \sim p_0}\!\left[\prod_{i=1}^{N} q_{\theta,i}(c_i \mid y, \xi)\right]
$$

**为什么需要共享随机状态 `ξ`**：独立并行预测 `q_\text{ind}(c \mid y) = \prod_i q_i(c_i \mid y)` 最优化反向 KL 时仅匹配各位置边际 `p(c_i \mid y)`，无法捕捉位置间相关性（总相关 gap = `Σ H(c_i|y) − H(c|y)`），导致不同位置预测来自不同图像、拼不连贯。

共享 `ξ` 提供公共随机源：所有位置都依赖同一个 `ξ`，每次采样产出一张不同但内部一致的图像。

**`p_0` 的构造**：`ξ ∼ p_0` = 以概率 `ρ=0.6` mask 各位置，其余位置填入随机码本条目 + 高斯噪声 `N(0, 0.1²I)`，拼接后作为 decision token 初始嵌入。

### 4.2 架构

![Fig 2: Architecture overview](./figures/fig2_arch.png)

> **Fig 2 逐段解读**：
>
> **(左侧三行输入)**——(a) 文本到图像：text token + N 个决策 token（初始化自 `ξ ∼ p_0`，橙色小方块）；(b) 图像到图像：source 图像视觉 token + text instruction + N 个决策 token；(c) 稠密预测：input 图像视觉 token + task 文本 + 432 个空间 query（蓝色小方块，对齐视觉 token 位置，非随机初始化）。
>
> **(中部 Frozen VLM)**——Qwen3.5-4B backbone，含 Gated DeltaNet 层和 Full attention 层；**全程冻结**，只有 Shared LoRA adapters（橙色框，rank-256）参与训练。所有任务共用同一组 LoRA，one forward pass 处理所有任务。
>
> **(右侧 task heads)**——生成任务：Image head（双分支 transformer head）→ N 个 image codes `c_1,...,c_N` → Image decoder（冻结 TA-TiTok decoder）→ 像素图；稠密预测：Dense heads（分割/深度/法线各一）→ Choices（分类）/ Scores（实值回归）。

**Image head 双分支**（Eq. 4）：

$$
q_{\theta,i}(\cdot \mid y, \xi) = \text{softmax}\!\left(f_\text{cb}(u_i) + f_\text{wide}(u_i)\right)
$$

- `f_cb`：Codebook branch，把 hidden state `u_i` 投影到码本空间，以 tokenizer codebook 权重初始化（结构先验）
- `f_wide`：Wide branch，零初始化，提供码本结构以外的额外学习容量
- 两者互补：只用 codebook branch GenEval=0.59，只用 wide branch=0.60，合并=0.64（第一阶段末），最终=0.74

### 4.3 训练：两阶段

**第一阶段——学习图像分布（掩码预测）**

训练参考模型 `φ`，以 masked 语言模型方式学习给定可见 code 预测 masked code：

$$
\mathcal{L}_\text{mask}(\phi) = \mathbb{E}\!\left[\frac{1}{|M|}\sum_{i \in M} -\log p_{\phi,i}(c_i \mid c_{\bar{M}}, y)\right]
$$

其中 `M` 为随机 mask 集合，`c_{\bar{M}}` 是可见 code。这使 `φ` 学会位置间依赖关系，可以在给定部分信息下完成整张图像，作为第二阶段的参考分布。

| 训练配置 | 步数 | LR | Batch |
|---------|------|----|-------|
| Phase 1, generation only | 80k | 2×10⁻⁴ | 256 |
| Phase 1, all tasks (joint) | 12k | 5×10⁻⁵ | 256 |

**第二阶段——学习图像决策（分布匹配 + 置信度矫正）**

θ 从第一阶段 φ 出发，学习从随机状态 `ξ` 生成完整图像。

**分布匹配（Di[M]O 式）**：

从 `(y, ξ)` 预测 ĉ，随机 re-mask 子集 M，让两个掩码模型预测同一可见 code 下的 hidden code：
- `φ`（冻结）给出参考分布 `p_{φ,i}`
- `ψ`（辅助模型，从 φ 出发、在 θ 的样本上持续训练）给出当前分布 `p_{ψ,i}`

$$
\mathcal{L}_\text{DM}(\theta) = \mathbb{E}\!\left[\frac{1}{|M|}\sum_{i \in M} \text{sg}(p_{\psi,i} - p_{\phi,i})^\top \ell_{\theta,i}\right]
$$

其中 sg 截断梯度。当 θ 的生成分布接近真实图像分布时，ψ → φ，梯度归零。这把 θ 推向通过共享 ξ 协调各位置。

**置信度引导矫正（Confidence-guided correction）**：

对每个样本，取置信度最低的 50% 位置集合 R，让冻结 φ 通过 4 轮迭代完成这些位置得到矫正 code `c^ref`；再训练 θ 在同一 `(y, ξ)` 下预测这些矫正结果：

$$
\mathcal{L}_\text{gen} = \mathcal{L}_\text{DM} + \lambda\,\mathcal{L}_\text{corr}, \quad \mathcal{L}_\text{corr} = \mathbb{E}_\text{selected}\!\left[\frac{1}{|R|}\sum_{i \in R} -\log q_{\theta,i}(c_i^\text{ref} \mid y, \xi)\right]
$$

CFG=3，λ=1。矫正 target 为 GenEval 额外贡献 +0.01（0.73→0.74），主要在构图细节上帮助 θ。

| 训练配置 | 步数 | LR | Batch |
|---------|------|----|-------|
| Phase 2, distribution matching | 5k | 5×10⁻⁶ | 64 |
| Phase 2, with correction | 1.7k | 5×10⁻⁶ | 64 |

硬件：4× NVIDIA RTX PRO 6000 GPU，约 4 天。可训练参数约 1B（LoRA + heads）。

---

## 5. 关键实验结果

### 5.1 文本到图像（Table 1）

| 模型 | Unified | Params (B) | Steps | Res | Speedup | GenEval | DPG | HPSv2.1 | Latency (ms) |
|------|---------|-----------|-------|-----|---------|---------|-----|---------|-------------|
| SANA-Sprint 0.6B | × | 0.6 | 1 | 1024 | 78.5× | 0.65 | 78.63 | 28.74 | 121.2 |
| FLUX-1-schnell | × | 12.0 | 1 | 1024 | 27.5× | 0.69 | 85.97 | 29.63 | 345.6 |
| Z-Image-Turbo | × | 6.2 | 8 | 1024 | 4.8× | 0.76 | 84.99 | 29.76 | 1,965 |
| JanusFlow-1.3B | ✓ | 1.3 | 30 | 384 | 21.3× | 0.63 | 80.09 | 22.90 | 445.8 |
| Janus-Pro-1B | ✓ | 1.5 | 576 | 384 | 1.3× | 0.73 | 82.63 | 27.73 | 7,593 |
| Janus-Pro-7B | ✓ | 7.0 | 576 | 384 | 1.0× (基线) | 0.80 | 83.91 | 28.47 | 9,508 |
| Show-o Turbo-512 | ✓ | 1.3 | 4 | 512 | 101.0× | 0.63 | 83.35 | 27.35 | 94.1 |
| MMaDA-8B | ✓ | 8.0 | 15 | 512 | 2.5× | 0.63 | 69.97 | 23.74 | 3,861 |
| **Jeveration** | ✓ | **5.2** | **1** | **512** | **122.2×** | **0.74** | **78.24** | **28.06** | **77.8** |

📌 Jeveration 是 unified 模型里速度最快、GenEval 最高（与 Janus-Pro-1B 并列，速度 98×）；DPG 低于 Janus-Pro 系列（78.24 vs 83.91），说明复杂构图能力仍有差距（DPG 侧重细粒度文本遵循）。

### 5.2 图像到图像（Table 2）

| 模型 | HED F1↑ | Depth δ₁↑ | Colorize F1↑ | Style PSNR↑ |
|------|---------|-----------|-------------|------------|
| **Jeveration** | **0.880** | **0.802** | 0.937 | **15.40** |
| Copy the input | 0.828 | 0.713 | 0.998 | — |
| Decoder w/o source | 0.792 | 0.767 | 0.757 | 14.37 |

codes 携带全局结构（去掉 source → HED 0.792），source 图像补充精细纹理（去掉 codes → HED 0.652）；两者缺一不可，配合最佳。

### 5.3 稠密预测（NYUv2, Table 3）

| 模型 | Seg mIoU↑ | Depth abs↓ | Normal mean°↓ |
|------|---------|-----------|--------------|
| **Jeveration** | **67.7** | 0.267 | 24.2 |
| Dense-only, one task each | 67.8 | **0.246** | **21.2** |
| Dense-only, three tasks | 67.3 | 0.253 | 23.0 |
| DeepLabV3+ R50 | 53.5 | 0.393 | 22.0 |

分割 mIoU 追平 dense-only 专用模型（67.7 vs 67.8），深度和法线因多任务共享容量略有损失；整体大幅超越 DeepLabV3+，且与生成能力共存在同一 checkpoint。

### 5.4 消融

| 变量 | GenEval | HPSv2.1 |
|------|---------|---------|
| w/ random state ξ | **0.73** | **28.27** |
| w/ fixed state | 0.70 | 26.63 |
| w/ correction target | **0.74** | **28.03** |
| w/o correction target | 0.73 | 27.92 |
| Image head (wide+codebook) | **0.64** | **25.42** |
| Image head (wide only) | 0.60 | 25.34 |
| Image head (codebook only) | 0.59 | 25.04 |

随机状态 ξ 对 GenEval 贡献 +0.03，对 HPS 贡献 +1.64，是最核心的设计。

---

## 6. 实现细节

```
backbone:        Qwen3.5-4B (冻结，含 Gated DeltaNet + Full attention 层)
LoRA rank:       256，共享，rank-256
image tokenizer: 冻结 TA-TiTok (N=128 codes, codebook 8192)
dense queries:   432 个空间 query (对应 NYUv2 spatial resolution)
trainable:       ~1B 参数 (LoRA + image head + dense heads)
训练数据:
  - T2I: FLUX-Reason-6M 图像 + Qwen-Image 2M 渲染
  - I2I: 派生条件 + 合成风格对
  - Dense: NYUv2 [38]
optimizer:       AdamW, EMA=0.999, 4× RTX PRO 6000 GPUs
推理:            单次前向, N=128 codes 并行采样, TA-TiTok decoder 还原 512px
```

---

## 7. 争议与权衡

**优势**
- **速度**：单步 77.8 ms，比所有 unified 模型快 98×+，比专用单步模型（SANA-Sprint）也快 1.6×，在 512px 分辨率取得最快
- **统一性**：同一 checkpoint、同一 forward pass 覆盖 T2I / I2I / Dense prediction，joint training 对 T2I 质量几乎无代价
- **轻量**：只训 ~1B 参数（冻结 4B backbone），约 4 天 RTX PRO 6000×4 完成

**弱点**
- **DPG 明显偏低**：GenEval 0.74（统一模型最高），但 DPG 78.24 低于 Janus-Pro/Z-Image。N=128 离散 code 表达能力有限，细粒度文本→图像对应关系难以捕捉
- **分辨率固定 512px**：TA-TiTok 128 code 对应 512px；高分辨率需要更多 code，并行预测全局一致性挑战更大
- **法线预测弱**：密集共享 LoRA 下法线精度低于 dense-only 专用模型（24.2 vs 21.2°）
- **码本上限**：8192-entry codebook 本质上有重建质量上限；离散 code 路线在精细纹理和人脸保真度方面不如连续 latent

---

## 8. 一句话总结

Jeveration 把 System One "一次前向返回所有答案" 的决策范式扩展到图像生成：用共享随机状态 ξ 协调 128 个位置的并行 code 预测，两阶段训练（掩码学习图像分布 + 分布匹配学习决策）让冻结 Qwen3.5-4B + 1B LoRA 以 77.8 ms 生成 512px 图像，比 Janus-Pro-7B 快 122×，同一 checkpoint 兼顾 I2I 和 NYUv2 稠密预测。

---

## Q&A

