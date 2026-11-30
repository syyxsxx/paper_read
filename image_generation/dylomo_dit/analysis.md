# DyLoMo-DiT: Dynamic Looped Mixture-of-Experts Diffusion Transformers —— 循环中间层省参数、MoE 加容量、按噪声分配深度

**论文**: [arXiv:2611.30844v1](https://arxiv.org/abs/2611.30844)（cs.CV，2026-11-23，46 页：正文约 9 页，参考文献到第 12 页，附录第 12–46 页；29 张图、33 张表）
**作者**: Lernie Li, Yuanliu Liu, Pengfei Xiong, Wei Zhang。论文首页、arXiv 页、项目页、HF 模型卡都**没有写单位和通讯作者** `[待补]`。GitHub 和 HF 账号都是个人账号，但文中多次提到 in-house 图文数据和视频数据，背后应该有机构
**链接**: [项目页](https://oneboxcream.github.io/DyLoMo-DiT/) · 代码 [OneBoxCream/DyLoMo-DiT](https://github.com/OneBoxCream/DyLoMo-DiT)（本笔记读的是 [`4cecebb`](https://github.com/OneBoxCream/DyLoMo-DiT/tree/4cecebb9e147a08139247a359461988c448e63ee)，2026-11-28，Apache-2.0）· 权重 [DyLoMo-DiT-ImageNet256](https://huggingface.co/OneCreamBox/DyLoMo-DiT-ImageNet256)、[DyLoMo-DiT-T2I-Preview](https://huggingface.co/OneCreamBox/DyLoMo-DiT-T2I-Preview)（注意 GitHub 用户名是 Box**Cream**，HF 是 Cream**Box**）
⚠️ **发布范围**：代码只有前向推理（模型定义、ImageNet 采样和 50k FID 脚本、T2I 推理、GMAC 计数工具），ImageNet 训练代码在 README 里标为待发布，T2I 的训练代码和训练数据不发布。**权重是 CC BY-NC 4.0，不能商用**。T2I 权重是没有 EMA 的中间 checkpoint，官方说明"不是最终模型"。README 还写明发布的 checkpoint 没有用这个仓库重测 FID 和 GenEval

> 📖 looped Transformer 的基础概念（残差流、weight-tied 循环、teacher forcing 等）在 [MoLT 笔记 §2](../../llm/molt/analysis.md#2-补充知识读这篇之前需要的背景) 里讲过；本篇 §2 只补 DiT、MoE 和计算量统计这几块。

---

## 1. 一句话定位

**DiT 的参数量、计算量和深度是绑在一起的：想加深就得加层，加层就加参数；而且所有噪声水平用同一个深度。DyLoMo-DiT 做三件事把它们拆开：中间一段层在一次前向里重复跑 r 遍（循环，加深度不加参数）；FFN 换成多头稀疏 MoE（加参数容量不加每 token 计算）；r 随噪声水平变化，低噪声（t < 500）跑 3 遍，高噪声跑 1 遍，平均 2 遍。** 在总参数和平均计算量都对齐的前提下，ImageNet 256 上的 FID 比 DiT 低 11–24%，比作者复现的 DiT-MoE 低 36–56%。放大到 15.48B 总参数（每个 image token 激活 1.05B）的文生图模型，GenEval 0.714，作者重测的 FLUX.1-schnell 是 0.673。

| 设置（论文表） | 对照 | DyLoMo-DiT |
|---|---|---|
| ImageNet 256，DiT-XL/2 预算（约 0.68B 参数、118 GMAC），FID-50K，CFG 1.5，400k 步（Table 2） | DiT-XL/2 5.57 | **4.22**（−24%） |
| DiT-L/2 预算 / DiT-B/2 预算 | 7.42 / 21.19 | **6.41**（−14%）/ **18.82**（−11%） |
| DiT-MoE-S / B / L 预算（Table 3） | 30.83 / 16.06 / 7.92 | **19.79 / 7.01 / 3.50**（−36 / −56 / −56%） |
| XL 训到 1.6M 步（Fig 4） | DiT-XL/2 2.67 | **2.18** |
| 文生图 GenEval，1024²（Table 5） | FLUX.1-schnell 0.673 / FLUX.1-dev 0.671（作者重测） | **0.714** |
| 文生图 DPG-Bench / COCO FID-10K（Table A1） | schnell 84.8 / 22.4 | **85.0 / 17.9** |

🔴 **读完全文和代码后，我认为要打六个折扣**：

1. **"Dynamic"只是一条手写的阶跃规则，收益也小。**
   - 规则是 `t < 500 跑 3 遍，否则 1 遍`（代码 [`loop.py:35-58`](https://github.com/OneBoxCream/DyLoMo-DiT/blob/4cecebb9e147a08139247a359461988c448e63ee/dylomo/loop.py#L35-L58)）。它按样本的 timestep 决定，不按 token，不看输入内容，也不是学出来的。
   - 在 DiT 预算下，它比"每步固定 2 遍"只好 3.4% / 4.7% / 4.2%（XL / L / B，Table B4）。这和 seed 之间的差异同量级：DyLoMo-XL 两个 seed 是 4.34 和 4.10；发布的 seed 42 checkpoint（4.34）只比固定 2 遍的单次结果（4.36）低 0.5%。只有在 DiT-MoE-B 预算下（单 seed）差距到 11.7%。
   - **头条的文生图模型根本没有用动态分配**，而是固定 2 遍（附录 A："8+16×2+8 = 48 层"；代码 [`t2i.py:122-123`](https://github.com/OneBoxCream/DyLoMo-DiT/blob/4cecebb9e147a08139247a359461988c448e63ee/dylomo/models/t2i.py#L122-L123) 一旦配置了随 t 变化的 pass 数就直接报错）。
2. **"比 DiT-MoE 低 36–56%"里，大部分来自新配方，不是循环。**
   - 在本文的训练协议（batch 256、400k 步）下，作者复现的 DiT-MoE 比 dense DiT 还差：XL 预算下 7.90 vs 5.57；在相同计算下加 expert 反而越来越差（7.90 → 9.19 → 10.61，Table B3）。作者自己承认这些数字"say nothing about the results in its paper"（App. J）。
   - 摘要用的是作者改过的"16 选 4"配置，B 档 16.06，比原始"8 选 2"配置（12.91）还差。对原始配置，差距是 36% / 46% / 53%（Table J1）。
   - Table 4 逐步拆解（DiT-MoE-B 预算）：换成新配方但不循环，16.06 → 7.93（−51%）；加上每步固定 2 遍的循环，7.94（±0%）；再按噪声分配 pass，7.01（−12%）；之后的 −20%、−6% 来自 3 个 routing head 和更细的 expert。**和循环、动态分配直接相关的只有 12%**。
   - 对更有说服力的基线 ProMoE（作者用原作者的 checkpoint 复现出 FID 2.82，原文 2.79），400k 时的差距只有 −19%（4 头）和 −9%（1 头）（App. J）。
3. **对 DiT 的提升里也混着配方差异。**
   - DyLoMo 用了 RMSNorm、QK-norm、attention 的 sigmoid 门控和 attention sink、2D Fourier RoPE、clamped SwiGLU、sigmoid 路由；DiT 基线保持官方实现。
   - "同配方、不循环"这一行说明：光换配方加 MoE 就比 DiT 低 8% / 6% / 10%（B / L / XL）；在此基础上再加循环和动态分配，B / L / XL 分别再降 3.2% / 8.0% / 15.9%（我算的）。论文没有"DiT + 新配方、dense、不循环"的对照，所以分不清配方和 MoE 各占多少。
4. **文生图的对比不是同口径的。**
   - FLUX 的分数是作者自己重测的，比公开值低：schnell 公开值 0.71（Sana 论文）或 0.69（rCM 论文）。如果按 0.71 算，差距只有 0.004，低于作者自己定的"0.03 以内不解读"的门槛（App. A）。
   - "1.05B vs 12B"把循环层只算了一次，还是拿 DyLoMo 的激活参数比 FLUX 的总参数。按论文自己给的单次前向 GMAC，DyLoMo 是 schnell 的 24%、dev 的 22%，不是"不到十分之一"。
   - 按生成一张图的总计算量算（我的估算：DyLoMo 用 50 步 Euler + APG，假设每步要跑条件和无条件两次前向；schnell 4 步不加 guidance；dev 50 步、guidance 蒸馏后每步一次前向），DyLoMo 约 833 TMAC，**是 schnell（约 139 TMAC）的 6.0 倍**、dev（约 1,860 TMAC）的 0.45 倍。而摘要拿来比的 0.673 恰恰是 schnell。
   - 总参数 15.48B 比 FLUX 的 12B 还多，而摘要把"MoE 仍要存大量参数"当作动机之一。
   - 只训了一个模型，没有消融；训练数据是不公开的 in-house 数据，训练步数、batch、GPU 时都没有披露。GenEval 对训练数据和 text encoder（这里是 7B 的 Qwen2.5-VL）很敏感，无法把 0.714 归功于架构。
5. **统计上偏弱。** 正文说"所有结果都是多 seed 均值"，但附录承认"只有一个 seed 时就是那个值"，大多数行只有一个 seed。同一配置不同 seed 的 FID 差距可以到 3–21%（Table H4）。L 档的 −14% 按不同 seed 配对，可以从 −4.5% 到 −20.4%（我算的）；XL 档最稳，任意配对都在 −21% 到 −27% 之间。
6. **没有任何时延、吞吐、显存或 GPU 时的数字。** 只对齐了"250 个均匀采样步上的平均 GMAC"：XL 在 t < 500 的每一步是 DiT-XL/2 的 1.31 倍，t ≥ 500 是 0.68 倍；细粒度 expert（XL 里每个 token 每层经过 24 个 256→640→256 的小 FFN）和按 pass 数分组执行（[`class_cond.py:191`](https://github.com/OneBoxCream/DyLoMo-DiT/blob/4cecebb9e147a08139247a359461988c448e63ee/dylomo/models/class_cond.py#L191)）在 GPU 上的效率通常低于 dense GEMM。GMAC 相等不等于耗时相等。

📌 **站得住的部分**：

- **预算对齐做得细，基线是认真复现的。** 总参数对齐到约 2% 以内、平均计算对齐到 1% 以内；DiT 基线不加 guidance 的 FID 和 DiT 原论文相差不到 3%（Table H3）；DiT-MoE 的实现与官方代码前向、梯度逐位一致。
- **XL 档的提升很稳。** 任意 seed 配对都在 −21% 到 −27%；不加 CFG（−25%）、换 flow-matching 目标（−15%）、减到 50 / 100 步采样（−29% / −26%）、训练到 1M–2.2M 步（FID 比值 0.80–0.82）方向都一致。
- **"循环换参数"这件事本身有清楚的证据。** 相同计算下，把参数从 796M 一路砍到 245M，FID 从 7.94 变差到 11.20，仍好于两种 DiT-MoE-B（Fig 6a）；dense FFN + 循环用 0.61 倍参数追平 DiT-XL/2（5.60 vs 5.57，Fig B2b）。
- **路由自发按噪声水平分工。** 896 个 expert 里 33% 主要在低噪声用、14% 主要在高噪声用；路由在 t = 550 → 560 处突变，正好对上 timestep embedding 变化最大的位置；交换输入噪声和 timestep 条件的实验里，95.5% 的情况下路由跟着 timestep 条件走（App. F）。
- **权重和推理代码都放出来了**（虽然不能商用），还有 HF 上的在线 demo。

---

## 2. 补充知识

### 2.1 DiT 回顾

- 输入：VAE 把 256×256 图压成 32×32×4 的 latent，切成 2×2 的 patch，得到 256 个 token。
- 每个 block 是 attention + FFN。timestep 和类别标签相加得到条件向量 c，再用 **adaLN-Zero** 生成每个子层的 shift、scale 和 gate：`h ← h + gate(c) ⊙ F(Norm(h)·(1+scale(c)) + shift(c))`。gate 初始化为 0，所以每个 block 一开始是恒等映射。
- 训练目标：预测噪声，同时学习方差（DDPM，1000 步线性 schedule）。
- 标准评测协议：250 步 DDPM 采样、CFG 1.5、生成 5 万张图算 FID-50K。本文所有 ImageNet 对比都按这个协议。

### 2.2 MoE 在 DiT 里怎么用

- **token-choice top-k 路由**：router 给每个 token 对 E 个 expert 打分，选分数最高的 k 个，按分数加权求和。每个 token 只算 k 个 expert，所以"参数量"和"每 token 计算量"解耦了。
- **total vs active 参数**：total 是要存的全部参数，active 是一个 token 实际用到的参数。dense 模型两者相等。
- **shared expert**：所有 token 都过的一个 expert，承载公共知识（DeepSeekMoE 的做法）。
- **负载均衡**：防止所有 token 挤到少数 expert。传统做法加辅助损失（DiT-MoE 系数 0.005）；本文用 DeepSeek-V3 的无辅助损失做法：每个 expert 一个偏置，只在选 top-k 时加上，每步按 expert 的负载过高或过低调小或调大，不参与加权、也不参与梯度。
- **多头 MoE**：先把 token 线性投影后切成 H 段，每段独立路由到自己那组小 expert，再拼回来。同样的计算量下组合数更多。

### 2.3 循环（weight-tied loop）用在 DiT 上

- 和 LLM 里一样：把中间 m 层在一次前向里重复执行 r 遍，参数不变、深度和计算量随 r 增长。
- 本文的两点细节来自 LLM 侧的工作：循环放在网络中间（SMELT），循环段每次写回残差时乘以 1/r（Loop-µP），防止同一组权重的更新在多次访问中叠加得过大。

### 2.4 计算量怎么数

- **GMAC**：一次前向的乘加次数（1 MAC ≈ 2 FLOPs）。DiT 论文里写的"Gflops"其实就是 GMAC，本文沿用。
- **生成一张图的总计算** = 采样步数 ×（用 CFG / APG 时 ×2）× 单次前向 GMAC。比较不同模型的推理成本必须乘上步数和 guidance 次数，只看单次前向会误导（§1 折扣 4）。
- **按噪声分配后的"平均 GMAC"**：本文对 250 个均匀分布的采样步取平均。如果采样器把步数集中在高噪声端（flow matching 常用 shift > 1 的时间表），平均计算量就会变，论文没讨论。

### 2.5 为什么要按噪声水平分配计算

- eDiff-I 的观察：高噪声步主要定全局结构，低噪声步主要补细节，两类步的需求不同。
- 已有做法：eDiff-I、Wan2.2 按噪声区间切换不同的 expert 网络；AdaDiff、DyDiT 等在推理时按步调整计算。
- 本文改变的是**深度**（pass 数），而且训练和推理用同一个规则；它的实验结论是"把多出来的计算放在低噪声端"（3|1）比反过来（1|3）好得多（B 档 18.82 vs 26.14）。

---

## 3. 方法

![Fig 3: 架构](./figures/fig3_arch.png)

> **Fig 3**：(a) 三种层栈，每列宽度表示存储的参数量：DiT 是 N 层 dense FFN；MoE-DiT 是 N 层 MoE FFN（每格一个 expert，深色是被选中的，橙色是 shared expert）；DyLoMo-DiT 层数更少（L < N），中间 m 层（虚线框）共享权重、重复 r 次。(b) 循环段里的一个 block：条件 c = t + y 经 adaLN 给出 shift、scale；attention 带 QK-norm、sigmoid 门控和 attention sink；每个子层的输出乘 gate · 1/r 再加回残差；FFN 换成多头 MoE。(c) 多头稀疏 MoE：输入 x 经 Linear split 切成 H 份（每份 d/H 维），每个 head 的 router 选 top-k，expert 是 d/H → f → d/H 的 SwiGLU；各 head 的结果拼接后经 Linear merge，再加上始终激活的 shared expert。router 用 sigmoid 打分，均衡偏置只参与 top-k 选择。

### 3.1 设计空间（Table 1）

| 自由度 | DiT | DiT-MoE | DyLoMo-DiT |
|---|---|---|---|
| 每个 token 用到的参数可变 | – | ✓ | ✓ |
| 参数固定时加深度 | – | – | ✓ |
| 按噪声水平分配深度 | – | – | ✓ |
| 按噪声水平分配参数（路由随 t 变） | – | ✓ | ✓ |
| 推理时选深度 | – | – | ✓（只在用混合 pass 数训练时） |

DiT 是"1 个 expert + 1 遍"、DiT-MoE 是"1 遍"、looped DiT 是"1 个 expert"的特例。训练目标沿用 DiT，**没有辅助损失、没有循环专用的损失、也没有 pass embedding**。

### 3.2 多头稀疏 expert（Eq 1）

```text
u = W_split · x                      ← d × d 投影，x 已经过 RMSNorm 和 adaLN 调制
u = [u^(1), …, u^(H)]                ← 切成 H 段，每段 d/H 维
s_e^(j) = sigmoid( r_e^(j) · u^(j) ) ← head j 的 router 给 expert e 打分
T^(j) = TopK_k( s^(j) + b^(j) )      ← b 是均衡偏置，只参与选择
w_e^(j) = 4.9 · s_e^(j) / Σ_{e'∈T^(j)} s_e'^(j)       ← 选中的分数 L1 归一化后乘常数 α = 4.9
y = W_merge · concat_j( Σ_{e∈T^(j)} w_e^(j) · E_e^(j)(u^(j)) ) + E_shared(x)
```

- 每个 expert 是 d/H → f → d/H 的 gated FFN，激活用 gpt-oss 的 clamped SwiGLU：`g ← min(g, 7)；u ← clip(u, −7, 7)；out = g · sigmoid(1.702g) · (u + 1)`。
- 首层和末层用 dense FFN，中间所有层的 FFN 都是多头 MoE。XL：H = 4、每头 16 个 expert、选 6 个、f = 640，每个 token 每层激活 24 个 routed expert；14 个 MoE 层共 896 个 expert。
- α = 4.9 是实现里的默认值，作者说"没有调过"。均衡偏置的更新公式和步长论文没有给。
- 代码：[`moe.py:86-91`](https://github.com/OneBoxCream/DyLoMo-DiT/blob/4cecebb9e147a08139247a359461988c448e63ee/dylomo/moe.py#L86-L91)（sigmoid 打分、加偏置选 top-k、L1 归一化、乘 `route_scale`），偏置是 buffer（[`moe.py:73`](https://github.com/OneBoxCream/DyLoMo-DiT/blob/4cecebb9e147a08139247a359461988c448e63ee/dylomo/moe.py#L73)），与论文描述一致。

### 3.3 循环段（Eq 2）

L 个物理层分成前段、中段（m 层）、后段；一次前向依次执行：前段 → 中段重复 r 遍 → 后段。中段的 attention、expert、router、adaLN 调制全部共享。循环段里每个子层按 1/r 写回残差：

$$
h \leftarrow h + \frac{1}{r} \cdot g(c) \odot F\left(\mathrm{adaLN}(h, c)\right), \qquad F \in \lbrace \mathrm{Attention}, \mathrm{MoE\ FFN} \rbrace
$$

- 中段以外的层 r = 1。每一遍都重新路由，同一个 token 不同遍可以选到不同的 expert（实测前两遍平均有 4.61 / 6 个相同，Table F1）。
- 没有 pass embedding，adaLN 调制只依赖 c，所以各遍之间只能靠隐状态本身区分自己是第几遍。
- 循环放在中间优于放在前段、后段或全部层（XL，每头 32 个 expert、固定 2 遍：中段 4.21，前段 4.63，后段 4.70，全部 4.72，Table G4；"全部"那一行参数只有 0.72 倍，不完全可比）。
- 代码：[`loop.py:15-27`](https://github.com/OneBoxCream/DyLoMo-DiT/blob/4cecebb9e147a08139247a359461988c448e63ee/dylomo/loop.py#L15-L27) 生成"(层号, 残差缩放)"的执行序列，中段每层的缩放是 `1.0 / passes`。

### 3.4 按噪声分配 pass 数

```text
r(t) = 3    若 t < 500        （t ∈ {0, …, 999}，t = 0 是干净图）
r(t) = 1    若 t ≥ 500
在 250 个均匀采样步上的平均：(3 + 1) / 2 = 2 遍
```

- **粒度是每个样本的 timestep**。训练时每个样本的 t 决定它跑几遍，同一个 batch 里 pass 数不同的样本分组执行（[`class_cond.py:178-191`](https://github.com/OneBoxCream/DyLoMo-DiT/blob/4cecebb9e147a08139247a359461988c448e63ee/dylomo/models/class_cond.py#L178-L191)）；采样时同一步所有样本共享同一个 t。
- 比较过的候选：每步 2 遍；3|1（主方案）；3|2|1（边界 t = 400、600）；1|3（反过来）；5|1（平均 3 遍）。
- **schedule 是模型的一部分**：用固定规则训练的模型必须用同一规则推理。用 3|1 训练的单头 B 模型如果改成每步 1 遍推理，FID 变成 257；改成每步 2 遍，FID 57.6（App. G）。
- 如果训练时每步从 {1, 2, 3} 里随机抽一个 pass 数（整个 batch 同一个），同一套权重就能在推理时换规则，代价是 FID 从 4.36 变到 4.68（+7%），而且在这种模型上 3|1 反而不如每步 2 遍（Fig G2）。

![Fig G2: 混合 pass 训练的模型在不同推理规则下的 FID](./figures/figG2_schedules.png)

> **Fig G2**：一个训练时随机抽 1–3 遍的 XL 模型，用 6 种推理规则采样的 FID-50K（右列是平均 GMAC）：每步 2 遍 4.68、3|2|1 是 4.74、每步 3 遍 4.77、3|1 是 4.81、反过来的 1|3 是 5.91、每步 1 遍 6.05。蓝色虚线是固定 2 遍训练的模型（4.36），灰色虚线是 DiT-XL/2（5.57）。

### 3.5 预算怎么对齐

- **计算量**：一张图一次前向的 GMAC，包含 router 打分（XL 中占 0.07%），不含打分的非线性和 top-k。按噪声分配时取 250 个均匀采样步的平均：XL 为 (154.8 + 80.8) / 2 = 117.8 GMAC，对 DiT-XL/2 的 118.6。
- **总参数**：存储的全部参数，**包含 adaLN 调制层**。DiT 每层都有一个 d → 6d 的调制层，约占 DiT 参数的 1/3；DyLoMo 物理层少，循环段的调制层也只存一份，省下的这部分给了 expert。不算 adaLN 时，DyLoMo 是同档 DiT 的 1.22–1.30 倍（Table B1）。
- **激活参数**：一个 token 每访问一层用到的参数，循环层只算一次。作者自己也说明：同一个 token 在不同遍选了不同 expert 时，实际用到的参数比这个数多。
- **配置流程**：宽度和"层访问次数"决定计算量；循环决定其中多少次访问是独立的层；剩下的参数预算全部给 expert。

| 配置（Table H1、H2） | 宽度 | 物理层 | 循环段 | 层访问（t<500 / t≥500 / 平均） | expert（H × E，选 k） | 总参数 |
|---|---|---|---|---|---|---|
| DyLoMo-DiT-XL | 1024 | 16 | 第 5–11 层 | 30 / 16 / 23 | 4 × 16（6），f = 640 | 686.6M |
| DyLoMo-DiT-L | 1024 | 12 | 第 4–9 层 | 24 / 12 / 18 | 4 × 17（6），f = 512 | 451.3M |
| DyLoMo-DiT-B | 512 | 12 | 第 4–9 层 | 24 / 12 / 18 | 2 × 17（6），f = 312 | 128.5M |
| DiT-MoE 预算的 S / B / L（单头） | 384 / 768 / 1024 | 16 | 第 6–11 层 | 28 / 16 / 22 | 1 × 16（2） | 199.6M / 796.2M / 2821.8M |
| DiT-XL/2 / L/2 / B/2 | 1152 / 1024 / 768 | 28 / 24 / 12 | — | 28 / 24 / 12 | dense | 675.1M / 458.1M / 130.5M |

### 3.6 文生图模型和 ImageNet 模型的区别

| | ImageNet 模型 | 文生图模型 |
|---|---|---|
| pass 数 | 3 \| 1（按噪声） | **固定 2 遍** |
| 结构 | 16 层（XL） | 宽 1024，32 个物理层，中间 16 层循环，一次前向 8 + 16×2 + 8 = 48 层；4 个 head × 每头 128 个 expert、选 6 个、expert 宽 1280 |
| 条件注入 | adaLN-Zero | text 和 image token 拼成一个序列，条件写进每个 token 的输入，**没有 adaLN**；timestep 写进输入的前 64 个通道 |
| 残差 | 单流 | 4 流残差（oHC，用 SO(4) 旋转混合） |
| VAE / 文本编码器 | sd-vae-ft-ema | Wan2.2 VAE（48 通道、16× 下采样，1024² 对应 4,096 个 token）/ 冻结的 Qwen2.5-VL-7B |
| 目标 / 采样 | DDPM，250 步 | rectified flow（预测 ε − x0），Euler 50 步，APG（guidance 5） |
| 参数 | — | 总 15.48B，每个 image token 激活 1.05B（循环层只算一次） |
| 数据 | ImageNet | in-house 图文对，不公开；多阶段训到短边 1024；训练量未披露 |

附录 I 显示，在 ImageNet 上把 adaLN 换成"输入处相加"并加 oHC 的版本（5.01 / 5.17）不如带 adaLN 的版本（4.21），而且 oHC 和 adaLN 一起用时 9 个 run 里有 7 个后期 FID 上升。也就是说，文生图模型用的这套条件注入和残差结构，在 ImageNet 上并没有被证明更好。

---

## 4. 实验

### 4.1 设置

| | ImageNet 256 | 文生图 |
|---|---|---|
| 数据 | ImageNet-1k 训练集 | in-house 图文对 |
| 训练 | batch 256，400k 步（约 80 epoch），AdamW lr 1e-4 恒定、无 weight decay，EMA 0.9999 | 多阶段，细节未披露 |
| 采样 | EMA 权重，250 步 DDPM，CFG 1.5 | Euler 50 步，APG |
| 评测 | 每 100k 步生成 5 万张，ADM evaluator 算 FID / sFID / IS / Precision / Recall | GenEval（553 prompt × 4 张）、DPG-Bench（1,065 × 4，95% bootstrap 区间）、COCO FID-10K |
| 基线 | DiT（官方定义从头训）、DiT-MoE（作者按官方代码实现，两种配置）、ProMoE（从原作者代码移植） | SDXL、PixArt-α、Sana-1.6B、FLUX.1-dev / schnell，全部按各自默认设置重测 |
| 硬件 / 耗时 | **全文未报告** | **全文未报告** |

### 4.2 DiT 预算下的主对比（Table 2）

![Fig 2: FID 随训练步数](./figures/fig2_fid_curves.png)

> **Fig 2**：FID-50K（对数坐标）随训练步数的变化。上排是 DiT-B/2、L/2、XL/2 与同预算 DyLoMo-DiT 的对比，400k 时分别低 11%、14%、24%；B 档在 100k 时 DyLoMo 还略差，200k 后反超。下排是 DiT-MoE-S、B、L 与同预算 DyLoMo-DiT 的对比，400k 时低 36%、56%、56%，全程都明显更好。

| 模型 | 总参数（M） | 激活（M） | GMAC | FID ↓ | vs. DiT | sFID ↓ | IS ↑ | Prec. ↑ | Rec. ↑ |
|---|---|---|---|---|---|---|---|---|---|
| DiT-B/2 | 130.5 | 130.5 | 23.0 | 21.19 | — | 6.01 | 68.9 | 0.643 | 0.553 |
| 同配方、不循环（18 层） | 130.2 | 114.8 | 23.1 | 19.45 | −8% | 5.63 | 71.0 | 0.669 | 0.555 |
| DyLoMo-DiT-B（12 层，6 层循环） | 128.5 | 75.8 | 23.1 | **18.82** | −11% | 5.56 | 70.9 | 0.684 | 0.551 |
| DiT-L/2 | 458.1 | 458.1 | 80.7 | 7.42 | — | 4.82 | 136.6 | 0.777 | 0.527 |
| 同配方、不循环（18 层） | 456.2 | 423.2 | 80.9 | 6.97 | −6% | 4.48 | 136.8 | 0.786 | 0.531 |
| DyLoMo-DiT-L（12 层，6 层循环） | 451.3 | 278.3 | 80.1 | **6.41** | −14% | 4.50 | 140.5 | 0.799 | 0.526 |
| DiT-XL/2 | 675.1 | 675.1 | 118.6 | 5.57 | — | 4.67 | 158.2 | 0.801 | 0.526 |
| 同配方、不循环（23 层） | 678.4 | 595.8 | 117.7 | 5.02 | −10% | 4.34 | 163.8 | 0.814 | 0.523 |
| DyLoMo-DiT-XL（16 层，7 层循环） | 686.6 | 411.3 | 117.8 | **4.22** | −24% | 4.30 | 174.4 | 0.824 | 0.524 |

- 提升主要体现在 Precision 和 IS 上，**Recall 没有提升**（0.553 → 0.551、0.527 → 0.526、0.526 → 0.524）。
- seed 情况（Table H4）：DiT-XL/2 3 个 seed（5.59 / 5.50 / 5.60），DyLoMo-XL 2 个（4.34 / 4.10）；DiT-L/2 的 3 个 seed（6.88 / 7.85 / 7.51）来自两版代码快照；DiT-B/2 只有 1 个。

![Fig 5: ImageNet 同类别同噪声的样例对](./figures/fig5_imagenet_pairs.jpg)

> **Fig 5**：每行同一个类别和初始噪声（CFG 4.0）。左两列是 DiT-XL/2 预算下的 DyLoMo-DiT-XL 与 DiT-XL/2，右两列是 DiT-MoE-L 预算下的 DyLoMo-DiT 与 DiT-MoE-L；类别依次是水獭、金毛、金刚鹦鹉、北极狐、悬索桥、浓缩咖啡。作者说明这些样例只作定性参考。

### 4.3 DiT-MoE 预算下的对比与拆解（Table 3、4、J1）

| 预算 | DiT-MoE（16 选 4，摘要用的） | DiT-MoE（原始 8 选 2） | DyLoMo-DiT（单头 1 × 16 选 2，3\|1） | vs. 16 选 4 | vs. 原始 |
|---|---|---|---|---|---|
| S（约 199M，16 GMAC） | 30.83 | 30.80 | **19.79** | −36% | −36% |
| B（约 796M，63 GMAC） | 16.06 | 12.91 | **7.01** | −56% | −46% |
| L（约 2.82B，222 GMAC） | 7.92 | 7.50 | **3.50** | −56% | −53% |

**Table 4：在 DiT-MoE-B 预算下一步步加组件**（每行约 780–797M 参数、62.9–63.1 GMAC，单 seed）

| 模型 | 层数 | expert | FID ↓ | 这一步的变化 |
|---|---|---|---|---|
| DiT-MoE-B | 12 | 16（选 4） | 16.06 | — |
| DyLoMo 配方，不循环 | 22 | 1 × 10（选 2） | 7.93 | −51% |
| + 循环，每步固定 2 遍 | 16 | 1 × 16（选 2） | 7.94 | ±0% |
| + 按噪声分配 pass | 16 | 1 × 16（选 2） | 7.01 | −12% |
| + 3 个 routing head | 16 | 3 × 16（选 2） | 5.61 | −20% |
| + 更细的 expert | 16 | 3 × 46（选 6） | 5.28 | −6% |

最终模型比 DiT-MoE-B 低 67%，但其中一半以上来自第一步的配方替换。作者对 DiT-MoE 偏弱的解释是本文协议（batch 256、400k 步）与原论文（batch 1024、最多 7M 步）不同，并引用 ProMoE、DiffMoE 里"MoE 在相同激活参数下常不如 dense"的发现。

### 4.4 循环的两种用法（Fig 6）

![Fig 6: 循环的两种用法](./figures/fig6_loop_role.png)

> **Fig 6**：B 档、单头。(a) 计算固定在 63 GMAC，减少物理层、增加 pass 数：16 层 2 遍（796M）7.94，12 层 3 遍（576M）9.04，10 层 4 遍（465M）10.11，6 层 5 遍（245M）11.20，都好于同参数同计算的两种 DiT-MoE-B（12.91 / 16.06）。(b) 参数固定在 796M，增加 pass 数：每步 1 / 2 / 3 / 4 遍分别是 10.06 / 7.94 / 6.72 / 6.54；按噪声分配的 3|1（平均 2 遍）7.01、5|1（平均 3 遍）6.47，各自接近或追平"多一遍"的效果。

- **省参数**：同样计算下，用更多遍数换更少参数，质量平滑下降。
- **加计算**：参数不变时多跑几遍，质量单调变好，但收益递减（3 遍到 4 遍只降 0.18）。XL 上最多试到 8 遍：每头 16 个 expert 时 1 / 2 / 3 / 4 / 8 遍是 5.94 / 4.36 / 4.29 / 3.96 / 3.85（Fig B4）。

### 4.5 按噪声分配到底带来多少（Table B4、Fig 7）

| 预算 | 不循环 | 每步固定 2 遍 | 按噪声分配（3\|1） | 固定 2 遍 vs 不循环 | 分配 vs 固定 2 遍 |
|---|---|---|---|---|---|
| DiT-XL/2 | 5.02 | 4.36 | 4.22 | −13.1% | −3.4% |
| DiT-L/2 | 6.97 | 6.73 | 6.41 | −3.4% | −4.7% |
| DiT-B/2 | 19.45 | 19.65 | 18.82 | +1.0% | −4.2% |
| DiT-MoE-B | 7.93 | 7.94 | 7.01 | +0.1% | −11.7% |

- 反过来分配（1|3）在 B 档是 26.14，明显变差；3|2|1 与 3|1 相当（18.93 / 6.33 / 4.39）。
- 4 个预算里有 2 个"固定 2 遍"不比"不循环"好，所以作者的论点是：**循环要配上按噪声分配才稳定有用**。但除了 DiT-MoE-B，分配带来的 3–5% 和 seed 差异同量级（§1 折扣 1）。

![Fig 7: 分配后的逐步损失与 expert 使用](./figures/fig7_noise_routing.png)

> **Fig 7**：(a) 按噪声分配的模型相对"每步 2 遍"的逐 timestep 去噪误差变化（%）：t < 500（3 遍）时误差更低，最多约 −0.6%（t 约 150–200）；刚过 500（1 遍）的一两格误差升高约 0.5% 和 0.3%，之后接近 0。(b) 896 个 expert 各自在不同 t 上的使用频率（相对自身平均值），按模式排序：33% 主要在低噪声使用，14% 主要在高噪声使用，53% 两段都用；橙色点线标出路由在 t = 550 → 560 处切换，而不是在 pass 边界 t = 500。

### 4.6 相同计算下加参数（Fig B2）

![Fig B2: 相同计算下加参数](./figures/figB2_params.png)

> **Fig B2**：(a) 计算固定在 118.6 GMAC、总参数增加：DiT-MoE 加 expert 后从 7.90 变差到 9.19、10.61；DyLoMo-DiT-XL 从每头 16 个 expert（4.22）到每头 32 个（4.21）基本不变。(b) XL 档、dense FFN、计算固定：16 层 2 遍（0.61 倍参数）5.60，基本追平 DiT-XL/2 的 5.57；13 层 3 遍（0.49 倍）6.13；11 层 4 遍（0.41 倍）7.63，退回到单遍（7.53）的水平。

- 注意 (a) 里的两个 DyLoMo 点用的 pass 规则不同：16 个 expert 那个是 3|1，32 个 expert 那个是每步固定 2 遍。同样用固定 2 遍时，16 个 expert 是 4.36，所以加 expert 其实有约 3% 的收益。
- 放大 DiT 本身（Table B3）：宽度放大到 1.6 / 2.2 / 3.0 倍参数和计算，FID 是 5.22 / 4.57 / 4.75，都不如 1 倍预算的 DyLoMo-XL（4.22）。正文说"3 倍参数和计算的 DiT 仍高 13%"，但 2.2 倍那个（4.57）只高 8%，而且放大曲线不单调，都是单 seed。

### 4.7 训得更久、换设置

![Fig 4: 训练到 1.6M 步](./figures/fig4_long_training.png)

> **Fig 4**：XL 档 FID-50K（对数坐标）随训练步数，训到 1.6M 步：DyLoMo-DiT-XL 2.18，DiT-XL/2 2.67。灰色星标是 DiT 论文在 7M 步报告的 2.27。400k 之后的点都是单次续训。

| 设置 | B | L | XL | 来源 |
|---|---|---|---|---|
| CFG 1.5（主表） | −11% | −14% | −24% | Table 2 |
| 不加 CFG | −11% | −20% | −25% | Table H3（DyLoMo 单 seed） |
| flow-matching 目标，CFG 1.5 / 不加 | — | −11% / −14% | −15% / −17% | Table K1 |
| 采样 50 / 100 / 250 步 | — | — | −29% / −26% / −22% | Table G3（各取第一个 seed） |
| 训练 400k / 1M / 1.6M / 2.2M 步，FID 比值 | — | — | 0.76 / 0.80 / 0.82 / 0.82 | Table B2、正文（400k 后为单次） |

差距随训练变长略有收窄（比值从 0.76 到 0.82），但一直保持。"1.6M 步的 2.18 低于 DiT 论文 7M 步的 2.27"是跨论文比较；作者自己训的 DiT-XL/2 在 1.6M 步是 2.67。

### 4.8 文生图（Table 5、A1）

![Fig 1: 文生图样例](./figures/fig1_teaser.jpg)

> **Fig 1**：10 张精选的文生图样例（15.48B 总参数、每 image token 激活 1.05B），包括希腊小巷、竹林、老人肖像、机械蝴蝶、发光的鹿、动漫少女、街拍、"TO THE BEACH"路牌、寿司、水墨山水。每张是从 4 个候选（2 个 seed × 2 个 shift 值）里挑出来的。

| 模型 | 参数（B） | 分辨率 | 单次前向 GMAC | GenEval ↑（作者重测） | 公开值 |
|---|---|---|---|---|---|
| DyLoMo-DiT | 15.48 / 1.05 active | 1024² | 8,333 | **0.714** | — |
| FLUX.1-schnell | 12 | 1024² | 34,733 | 0.673 | 0.71（Sana 论文）/ 0.69（rCM 论文） |
| FLUX.1-dev | 12 | 1024² | 37,192 | 0.671 | 0.67 / 0.66 |
| Sana-1.6B | 1.6 | 1024² | 1,483 | 0.632 | 0.66 |
| SDXL | 2.6 | 1024² | 3,381 | 0.551 | 0.55 |
| PixArt-α | 0.6 | 512² | 618 | 0.483 | 0.48 |

| 模型（Table A1，1024²） | DPG-Bench（95% 区间） | 与 DyLoMo 的差（区间） | COCO FID-10K ↓ |
|---|---|---|---|
| DyLoMo-DiT | 85.0 [83.9, 86.0] | — | **17.9** |
| FLUX.1-schnell | 84.8 [83.7, 85.8] | −0.2 [−1.1, 0.7] | 22.4 |
| Sana-1.6B | 83.9 [82.9, 84.9] | −1.0 [−1.9, −0.2] | 27.0 |
| FLUX.1-dev | 83.6 [82.6, 84.7] | −1.3 [−2.2, −0.4] | 28.6 |

- 作者自定的规则是"GenEval 差小于 0.03 不解读"，依据是同一个模型相邻 checkpoint 之间波动最多约 0.03。对重测的 schnell 差 0.041，刚过门槛；对公开值 0.71 只差 0.004。
- DPG-Bench 上与 schnell 的差距区间包含 0，作者也说"不解读"。COCO FID 的优势比较明显（17.9 vs 22.4），但每个模型只生成一次。
- 生成一张图的计算量见 §1 折扣 4：DyLoMo 约是 schnell 的 6 倍、dev 的 0.45 倍（我的估算）。

### 4.9 附录里的其他实验（一句话）

- **视频（App. C、G）**：直接用文生图权重做图生视频续训，图像预训练越久，视频验证 loss 越低；一个 in-house 视频模型训练时随机抽 1–4 遍，同一套权重 1 / 2 / 3 / 4 遍的验证 loss 是 0.2456 / 0.2337 / 0.2301 / 0.2290，收益递减。都没有基线对比。
- **文生图架构的缩放（App. E）**：s / m / l 三档（总参数 2.87B / 15.48B / 34.73B），各训 6,000 步，验证 loss 0.2904 / 0.2828 / 0.2797，作者说只作描述。
- **路由分析（App. F）**：两遍之间平均有 4.61 / 6 个 expert 相同（随机选是 2.25）；路由切换点和 timestep embedding 突变点在 6 个模型里都重合，作者说"只报告巧合，不下因果结论"。

---

## 5. 代码与权重（commit `4cecebb`）

```text
DyLoMo-DiT/
├── dylomo/
│   ├── loop.py              # 循环执行序列和 pass 调度规则（77 行）
│   ├── moe.py               # 多头稀疏 expert + shared expert（176 行）
│   ├── models/class_cond.py # ImageNet 模型（243 行）
│   ├── models/t2i.py        # 文生图模型（195 行）
│   ├── attention.py / layers.py / residual.py / text_encoder.py / vae.py / diffusion.py / flow.py …
├── configs/dylomo_dit_{b,l,xl,t2i}.json
├── sample.py / sample_ddp.py / t2i_sample.py   # 采样与 50k FID 脚本
└── tools/count_gmac.py                          # GMAC 计数
```

| 论文概念 | 代码位置 |
|---|---|
| 循环执行序列（1/r 缩放） | [`loop.py:15-27`](https://github.com/OneBoxCream/DyLoMo-DiT/blob/4cecebb9e147a08139247a359461988c448e63ee/dylomo/loop.py#L15-L27) |
| 按 t 决定 pass 数（thresholds / passes） | [`loop.py:35-58`](https://github.com/OneBoxCream/DyLoMo-DiT/blob/4cecebb9e147a08139247a359461988c448e63ee/dylomo/loop.py#L35-L58) |
| sigmoid 路由 + 均衡偏置只用于选择 + L1 归一化 × 4.9 | [`moe.py:86-91`](https://github.com/OneBoxCream/DyLoMo-DiT/blob/4cecebb9e147a08139247a359461988c448e63ee/dylomo/moe.py#L86-L91) |
| 同一 batch 按 pass 数分组执行 | [`class_cond.py:178-191`](https://github.com/OneBoxCream/DyLoMo-DiT/blob/4cecebb9e147a08139247a359461988c448e63ee/dylomo/models/class_cond.py#L178-L191) |
| 文生图模型禁止按 t 变化的 pass 数 | [`t2i.py:122-123`](https://github.com/OneBoxCream/DyLoMo-DiT/blob/4cecebb9e147a08139247a359461988c448e63ee/dylomo/models/t2i.py#L122-L123) |

- 来源：仓库的 NOTICE 文件说明 clamped SwiGLU、Fourier RoPE、多头 expert 路由、attention sink、per-head gate、多流残差改编自 MAGI-2 preview（Apache-2.0），DDPM 采样部分来自 OpenAI improved / guided-diffusion（MIT）。
- 权重：ImageNet 仓库有 B / L / XL（400k 步）和 XL（1.6M 步），全部是 seed 42，单个 checkpoint 的 FID 是 19.16 / 6.25 / 4.34 / 2.18（HF 卡）；论文表里是两个 seed 的均值。文生图仓库约 31.7 GB（routed expert 存 bf16，其余 fp32），没有 EMA。

---

## 6. 争议与权衡

| 问题 | 我的判断 |
|---|---|
| 循环在 DiT 里有没有用 | 有，而且最清楚的用法是"相同计算下省参数"（Fig 6a、Fig B2b）。"相同参数下多跑几遍"也有效，但收益递减 |
| "Dynamic"值不值得 | 规则简单、零额外参数；在 DiT 预算下的 3–5% 收益和 seed 噪声同量级，只有 DiT-MoE-B 预算下（单 seed）到 12%。"低噪声多算"比"高噪声多算"好得多（1\|3 明显变差），这一点是确定的 |
| 对 DiT-MoE 的大幅领先 | 主要说明在本文协议下 DiT-MoE 训得不好；换配方本身贡献了大部分。和 ProMoE 比只领先 9–19% |
| 文生图结论 | 作为"15B 总参、1B 激活也能做出不错的文生图"的存在性证明可以接受；作为"比 FLUX 好"的证据不成立：分数差在噪声范围内，数据和训练量不透明，单张图推理成本是 schnell 的 6 倍 |
| 部署 | 没有时延数据；细粒度 expert 和按 pass 分组执行对推理框架不友好；t < 500 时单步计算是 DiT 的 1.31 倍，峰值显存和时延要实测 |

## 7. 对我们的启示（基于我对业务的理解，未经实验）

- **可以借的点子**：在我们自己的 DiT 上，"中间若干层循环 + 低噪声多跑一遍"不加参数、改动小，适合做消融；论文的"1/r 残差缩放 + 循环放中段"是现成的起点。"把计算放在低噪声端"和游戏资产需要的细节质量方向一致。
- **不能直接用**：权重 CC BY-NC 4.0，不能商用；没有训练代码；文生图模型的数据不透明。
- **要自己测的**：GMAC 对齐不代表时延对齐，MoE 路由和分组执行的实际速度要在 H100 上实测；如果用 flow matching + shift > 1 的采样表，"平均 2 遍"的计算量也要重算。

---

## 8. 一句话总结

**DyLoMo-DiT 在 DiT 里循环中间一段层来加深度不加参数，用多头稀疏 MoE 把省下的参数换成 expert 容量，并在 t < 500 的低噪声步多跑两遍；在总参数和平均 GMAC 对齐时，ImageNet 256 上比 DiT 低 11–24%（XL 档跨 seed 稳定）、比作者复现的 DiT-MoE 低 36–56%（大半来自新配方，循环加分配只占约 12%）。所谓"动态"是一条手写的阶跃规则，对固定 2 遍只多出 3–5%，而头条的文生图模型其实是固定 2 遍；GenEval 0.714 对作者重测的 FLUX.1-schnell 0.673 的领先在噪声范围内，生成一张图的计算量还是 schnell 的约 6 倍；全文没有时延数据，权重不能商用。**

---

## 9. 在仓库图谱里的位置

| | 关系 |
|---|---|
| **[MoLT](../../llm/molt/analysis.md)** | 同样是 looped Transformer。MoLT 在 LLM 里研究"loop 之间传什么"和"怎么让解码不变慢"，用 KV 代替残差传递信息；本文在 DiT 里研究"循环省下的参数给谁"和"多跑的遍数放在哪个噪声段"，loop 之间仍只靠残差 |
| **[MMoE](../mmoe/analysis.md)** | 都在 DiT 里做 MoE、都拿 DiT-MoE 当基线。MMoE 笔记里 DiT-MoE-XL/2 用 7M 步 × batch 1024 拿到 FID 1.72，远好于 MMoE 的 3.60；本文在 batch 256、400k 步的协议下复现的 DiT-MoE 却比 dense DiT 还差。两篇合起来看，DiT-MoE 的好成绩很依赖长训练和大 batch。另外 MMoE 的收益主要来自 attention-residual，本文主要来自新配方加循环 |
| [DAR](../dar/analysis.md) | 都在改 DiT 的层间信息流：DAR 做跨层路由，本文做层的重复使用 |

⚠️ **仓库缺口**：DiT-MoE、ProMoE、DiffMoE、SMELT、Loop-µP、MoEUT、MAGI-2、eDiff-I、DyDiT、FLUX.1 都还没有笔记。

---

## Q&A

（暂无）

---
