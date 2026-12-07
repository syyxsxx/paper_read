# MiniMax-M4 技术报告 —— 2.74T MoE + 稀疏注意力 MSA2 + KV 放 SSD + 28 个 RL 专家蒸馏合一

**技术报告**: *MiniMax-M4: Scaling Model Intelligence Under Compute Constraints*，PDF 在 [MiniMax-AI/MiniMax-M4](https://github.com/MiniMax-AI/MiniMax-M4) 的 `docs/MiniMax_M4_Technical_Report.pdf`。本笔记读的是 commit [`d9eb072`](https://github.com/MiniMax-AI/MiniMax-M4/tree/d9eb072eccf724f68ad96c53d0a57cd887d4843c)（2026-12-04）里的版本，共 78 页：正文第 1–65 页，参考文献第 65–74 页，附录 A–C 第 75–78 页（贡献者名单、评测细节、Newton–Schulz 系数）
**机构**: MiniMax（贡献者按字母序列在附录 A，不分第一作者）
**配套材料**:
- 主博客 [minimax.io/blog/m4](https://www.minimax.io/blog/m4) 和 [Forge V2.0 博客](https://www.minimax.io/blog/forge-v2)，都是 2026-12-04 发布。有不少数字只在博客里出现，下文引用时都标「博客」
- 配套论文 *MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving*（MiniMax + 北大 + 国科大，35 页），PDF 和代码在 [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV) @ [`d9abc9d`](https://github.com/MiniMax-AI/MFlashKV/tree/d9abc9d4d152347b2ddcc4bfca6352596f69c326)，MIT 许可。下文用「FK p.x」指这篇论文的页码

⚠️ **截至 `d9eb072`，M4 仓库只有 README、PDF 和 3 张图片：没有权重、没有代码、没有 LICENSE 文件。** README 原话是 "We will release the weights soon"，博客说等内部和第三方安全评估做完，"within the next few weeks" 开源。报告标题和摘要里的 "open-weight" 目前还是承诺，许可条款未知
⚠️ **博客说公开的通用版削弱了部分网络安全能力**，另出一个 Cyber edition 给合规安全机构；报告 §6.6.2–6.6.3 的密码学和漏洞审计结果，用的是"内部 cyber checkpoint，不是公开版"（脚注 3，p60）。主结果表 Table 2 用的是哪个 checkpoint，报告没写

> 📖 **怎么读**：对 MoE、KV cache、稀疏注意力、RL 后训练、on-policy distillation 不熟的话，先读 [§2 补充知识](#2-补充知识)。只想知道结论读 §1 和 [§10](#10-争议与权衡)。架构在 §4，推理系统在 §5，训练配方在 §6–§7，评测在 §8。页码都指报告 PDF 页码。「推算」= 我按报告给的超参自己算的，「读图」= 从图上读出的估计值，两者都不是报告原文的数

---

## 1. 一句话定位

**M4 是 MiniMax 的新一代旗舰 LLM：2.74T 总参数、每个 token 激活 66B 的 MoE，1M 上下文，原生支持文本、图像、视频输入（没有音频）。报告的主线是"算力不够时怎么继续变强"，分两半：一半让同样的卡干更多活 —— 稀疏注意力 MSA2 让每个 token 只看 2,048 个历史 token、每个 token 的 KV 小到可以放进 SSD（MFlashKV），FP4 量化从训练一路用到部署；另一半让 RL 的算力花得更值 —— 先在多个集群上并行训 28 个领域 RL 专家（scale out），再用多教师 on-policy 蒸馏（MOPD）把它们合成一个模型（scale in）。**

![Fig 1](./figures/fig1_overview.png)

*Fig 1（p1）：(a) 6 个"核心 agentic benchmark"上 M4 与开源、闭源模型的对比；(b) 华为 Ascend 950DT 上 M4 的 per-chip 吞吐 vs per-user 速度曲线，对手是 NVIDIA GB300（实线）和 GB200（虚线）上的其它开源模型。*

| 项 | 数 | 出处 |
|---|---|---|
| 规模 | 2.74T total / 66B active；68 层（前 4 层 dense）；每个 MoE 层 384 个 routed expert 选 4 个，外加 1 个 shared expert | p1, p27 |
| 注意力 | 全部 68 层用 MSA2：128 个 query head 共享 1 个 KV 向量；每个 query 选 128 个 16-token block，共 2,048 个 token | p5–6, p27 |
| 每 token 的 KV | 只有上一代 MSA 的 1/4；FP8 下每层 256 B，68 层合计 17,408 B，1M token 约 17 GiB（推算） | p5, p14 |
| attention kernel 吞吐（相对 MSA） | 训练 forward 3.98×、backward 1.54×；推理 prefill 4.48×、decode 8.00×（只算 attention kernel 的相对 TFLOP/s） | Fig 6, p12 |
| 推理 | 950DT 上 100 tps/user 时 1,589 tps/chip | Fig 1b |
| 算力分配 | mid-training 是预训练算力的 20%，RL 是 21%（博客写 20%）；预训练算力的绝对量没给 | p3, p30 |
| post-training | 28 个领域 RL 专家 → MOPD 合并成一个模型 | Table 1, §6.3 |
| 评测 | 30 个 benchmark 里 27 个是开源模型最高；**全场最高 0 个**（我数的） | Table 2, p56 |

🔴 **读完全文和两篇博客，我认为要打七个折扣**：

1. **没有一项 benchmark 是全场第一，写代码比闭源前沿差 15–36 分。** "27/30 开源第一"的比较对象是 Kimi K3.1 Pro、DeepSeek-V4.1-Flash-1017、GLM-5.3。和 Claude Fable 5.2、Claude Opus 5.5、GPT-6.2 Sol、Gemini 4 Neon 比，30 项都输给其中最强的那个；能赢下至少一个闭源模型的 10 项，多数是赢 GPT-6.2 Sol，且集中在金融类。软件开发类的差距：SWE-Marathon −29.3、Frontier SWE-v2 −31.1、ProgramBench −25.0、自建的 Code++ −36.2（[§8.2](#82-table-2-主结果)）。§7 自己也承认 coding 上还有差距（p64）。
2. **评测口径混杂，有几处对 M4 有利。**
   - Code Arena：附录 B 写 "MiniMax-M4 uses AutoEval; competitor scores are based on human votes"（p76），正文却说 ratings 基于人类投票（p55）。这个 1725 还被放进了 Fig 1a。
   - Frontier Finance、Banker Tool Bench 由 MiniMax 自家的 M3.1-Flash 当 judge（p77）；Code++ 是自建的 50 题（p76）。
   - OSWorld v2.1：Fable 5.2 的 89.3 来自 Anthropic 的 Offline Set，附录说 "not directly comparable with Full Set"（p77），表里仍把它标为全场最高；正文只和 Opus 5.5 比（低 1.8），不和 Fable 比（低 9.3）。
3. **MSA2 没有任何质量消融。** 报告只给 kernel 吞吐（Fig 6），MSA2 和 MSA、dense、其它稀疏注意力的质量对比，以及每个设计的消融，都推给了一份拿不到的 "MSA2 technical report"（参考文献里只写 "Technical report, MiniMax, 2026b"，p70）。目前唯一公开的质量数据在 MFlashKV 论文：不训练直接套上 lookahead 和压缩 indexer，RULER-32K MK 从 81.8 掉到 32.8（FK Table 4），要靠续训才恢复（[§4.2.9](#429-目前唯一公开的质量数据mflashkv-论文)）。
4. **"国产卡追平 GB300" 那张图（Fig 1b）不是同条件对比。** 对手数据来自 SemiAnalysis InferenceX，M4 自己的测试配置（序列长度、并发、精度、是否开 speculative decoding、卡数）一个都没给。"追平"只在 100–125 tps/user 这段成立，而且这一段 M4 比 GB300 上的 DS-V4-Pro 还略低；130 tps/user 时 M4 已经低于 GB300 上的 GLM-5.3 和 DS-V4-Pro（数值从 PDF 矢量坐标换算，[§5.4](#54-fig-1b-怎么读)）。
5. **MOPD "追平甚至超过各个专家" 的证据只有 3 条曲线。** 没有 28 个专家合并前后的逐项对比表。Fig 19 里 ProgramBench 的终点读图约 40，低于专家线约 41.5（Table 2 里 M4 正好是 40.0）。§7 局限里又写合并后的模型 "does not always match" 专家的最好水平（p65），与 §6 的 "matches or slightly exceeds"（p29）矛盾。"直接混合多领域 RL""权重合并"这些对照都没有。
6. **算力效率的说法无法复核。** "RL 只用了预训练 21% 的算力"，分母（预训练算力）没给；预训练 token 数、batch size、硬件也都没给。§3.2 训练基础设施通篇没有一个数字（MFU、集群规模、并行度都没有），所以摘要说"把训练推到功耗墙、实现高算力利用率"，在训练侧没有证据。
7. **训练时用 benchmark 曲线做决策。** RL 阶段按 DeepSWE、ProgramBench、AutomationBench、OSWorld 的曲线"周期性调整任务配比"（p38），MOPD 阶段"监控 benchmark 表现"来决定什么时候换阶段（p43）；ProgramBench 和 OSWorld v2.1 又都在最终的 Table 2 里。MSynth 从 GitHub PR 挖 RL 任务，有没有对 SWE 类测试集做去污染，§6.1 一个字没提（去污染只在 mid-training 数据处理里出现过，p27）。

📌 **值得学的地方**：

- **把"什么时候选块"变成模型设计的一部分。** 第 n 层要看哪些历史 block，在第 n−2 层就算好（lookahead）。系统因此有一层多的时间去 SSD 取 KV，读取延迟可以藏在计算后面。这是"模型和系统一起设计"的好例子（[§4.2.5](#425-indexer-lookahead第-n-层的块在第-n2-层就选好)）。
- **MOPD 的实现很简单**：只用 student 自己采样出的 token，取 teacher 在这些 token 上的 log-prob，减去 student 的 log-prob、截断后当作 advantage，直接塞进 RL 目标。不需要 teacher 生成轨迹，不需要全词表 logits，也不需要 reward（[§7.6](#76-mopd把-28-个专家蒸馏成一个)）。
- **Mill 检验 verifier 的思路**：先写一个独立解法（应该被接受）和一批只违反单条要求的 trap（应该被拒），用这两类样本反过来检验 verifier 本身，再让看不到 verifier 的 Solver 盲测（[§7.1](#71-msynth造可验证的-rl-任务)）。任何要造"可自动打分的任务"的场景都能借鉴。
- **失败经验写得具体**：只罚推理长度，模型会改成多调几次工具来作弊；Muon momentum β=0.95 在蒸馏里早期冲过头；FP4 下 RL 的小更新被量化吃掉；AdamW 的 ε 太小导致词表和 Norm 参数漂移。

---

## 2. 补充知识

> 这一节给做 diffusion / 视觉的读者补 LLM 侧的背景，每个概念都对应到 M4 的具体数字。熟悉的可以跳过。

### 2.1 LLM 训练的三段：pre-training、mid-training、post-training

| 阶段 | 做什么 | M4 的设置 | diffusion 侧的类比 |
|---|---|---|---|
| Pre-training | 海量无标注语料上做 next-token prediction，学通用知识 | 24K 上下文，文本、代码、图文交错数据联合训练（p26–27） | 大规模图文对上训 base model |
| Mid-training | 数据逐步向下游任务靠拢，同时把上下文拉长 | 24K → 192K → 1M，加入大量 agent 轨迹数据，最后一段是 SFT（p27–29） | 先低分辨率训，再逐步提高分辨率并换高质量子集 |
| Post-training | SFT + RL 或蒸馏，对齐具体任务和行为 | 28 个领域 RL 专家 + MOPD 合并（§6） | aesthetic finetune、RLHF/DPO、step distillation |

M4 报告的特点是 post-training 写得最细（§6 占 35 页），预训练只有一页半。

### 2.2 MoE：总参数和激活参数

Transformer 每层有一个 FFN。MoE 把它换成很多个小 FFN（叫 expert），再加一个 router：每个 token 进来，router 给所有 expert 打分，只挑分数最高的 k 个来算，结果按分数加权求和。

- **总参数**决定要多少显存或存储，**激活参数**决定每个 token 要算多少。M4 每层 384 个 routed expert，每个 token 选 4 个，另有 1 个所有 token 都走的 shared expert。一个 expert 是 SwiGLU FFN，参数量 3 × 7,168 × 5,120 ≈ 110M（推算），所以 64 个 MoE 层的 routed expert 合计约 2.7T，但每个 token 只用其中 4/384。
- **负载均衡**：如果大量 token 都挤到少数 expert，放这些 expert 的卡就会过载，拖慢整个同步步骤。常见两种办法：一是加一个 auxiliary loss 惩罚不均；二是给每个 expert 加一个只影响"选谁"、不影响权重的 bias，谁太忙就调低谁的 bias（aux-loss-free）。M4 两种都用（p9–10）。
- **Expert Parallel（EP）**：384 个 expert 分散在很多张卡上，每层都要把 token 发到 expert 所在的卡（dispatch），算完再收回来（combine），这是两次 all-to-all 通信。

### 2.3 Attention、KV cache，以及为什么显存不够

自回归生成每个新 token 时，attention 要拿当前 token 的 query 去和所有历史 token 的 key 算相似度，再对 value 加权求和。历史 token 的 key、value 每步都一样，所以存下来复用，这就是 **KV cache**。

- 每个 token 每层要存的字节数 = KV head 数 × head dim × 每元素字节数 × 2（K、V 各一份）。
  - 举例：128 个 head、head dim 128、BF16 的标准多头注意力（MHA），每 token 每层 128 × 128 × 2 B × 2 = 64 KiB。
  - **M4**：所有 query head 共享 1 个 256 维向量，而且 K 和 V 用的是同一个向量，FP8 存储，所以每 token 每层只有 256 B（p5, p14）。68 层合计 17,408 B/token，一个 1M token 的请求约 17 GiB（推算）。
- **MHA / GQA / MQA** 的区别就是 KV head 有多少个：MHA 每个 query head 一个 KV head，GQA 几个 query head 共享一个，MQA 所有 query head 共享一个。M4 是 MQA，而且更极端（K=V 共用）。
- **为什么 KV 决定吞吐**：显存（HBM）里先放权重，剩下的空间能放几个会话的 KV，就决定能同时服务几个请求。950DT 单卡 HBM 是 144 GB（Fig 1b 插图）。agent 任务的上下文动辄几十万 token：MFlashKV 统计 DeepSWE 会话的 KV 中位数是 5.48 GB（FK p6），同时挂起的会话多了，HBM 很快装不下。所以把 KV 挪到更便宜的存储（DRAM、SSD）能直接换来并发。

### 2.4 稀疏注意力：先粗选，再精算

标准 attention 每个 query 要看全部 N 个历史 token，长上下文下计算和读取都随 N 增长。稀疏注意力分两步：

1. 用一个很便宜的打分器（indexer）给所有历史打分；
2. 只挑 top-k 个历史单元，在它们上面做精确的 softmax attention。

M4 以 16 个 token 为一块（block）挑选：1M 上下文有 65,536 个 block，每个 query 只挑 128 个（约 0.2%）。按块挑而不是按单个 token 挑（DeepSeek-V3.2 的 DSA 是逐 token 挑，FK p6），一是候选数少 16 倍，二是读取地址连续，适合 HBM 和 SSD 的页式读取。

代价是 indexer 自己还得扫全部历史，上下文越长它越贵。M4 的很多设计（压缩 index key、FP4 index、把 indexer 放到单独的卡上）都是在给 indexer 减负。

> 视频 DiT 里的稀疏注意力（例如 [Veda](../../inference_acceleration/veda/analysis.md)、[Sink-Sparse Hybrid](../../inference_acceleration/sink_sparse_hybrid/analysis.md)）也是"粗选块 + 精算"，区别在于 DiT 是双向注意力、一次前向处理所有 token，瓶颈在计算；LLM decode 是一个一个 token 生成，瓶颈在读 KV。

### 2.5 RoPE、partial RoPE、YaRN

- **RoPE** 把位置编码成对 query、key 向量的旋转：位置 i 的向量按角度 i·θ 旋转，两个向量内积后只剩相对位置 i−j。
- **partial RoPE**：只旋转一部分通道，其余通道不带位置信息。M4 每个 head 256 维里只有 64 维加 RoPE（p5）。
- **YaRN**：模型在 24K 长度上训练，直接用到 1M 时旋转角度超出训练范围会失效。YaRN 按频率分段缩放旋转频率，再续训一小段就能处理更长序列。标准 YaRN 还会调 attention 的温度（因为序列越长 softmax 越平）；M4 去掉了这一项，理由是 MSA2 每个 query 固定只看 2,048 个 token，softmax 的熵不随序列长度变（p11）。
- diffusion 侧的对应物：提高分辨率或视频长度时，对 2D/3D RoPE 做 NTK/YaRN 插值。

### 2.6 Muon 优化器

AdamW 对每个参数元素单独做归一化。Muon 对二维权重矩阵整体操作：把 momentum 矩阵"正交化"（所有奇异值推到 1，保留方向），再作为更新量，使各个方向的步长更均匀。

- 正交化用 Newton–Schulz 迭代近似：反复做 `X ← a·X + b·(XXᵀ)X + c·(XXᵀ)²X`，每一步把奇异值往 1 推。系数 (a, b, c) 的选择决定能把多小的奇异值推上来。
- 工程上要配套几件事：把更新量缩放到和 AdamW 相当的 RMS（M4 乘 0.2·√max(m,n)，p9）；embedding、LM head 这些参数仍用 AdamW；把语义上不同的子矩阵（如 Q、K、V 各个 head）拆开分别正交化（p9）。

### 2.7 FP8、FP4 与 QAT

- 用 8 位或 4 位浮点做矩阵乘和存储，省算力、带宽和显存。4 位只能表示 16 个值，必须配 **block-wise scale**：每一小段元素共享一个缩放因子，否则精度损失太大。
- **QAT（quantization-aware training）**：训练时 forward 就按部署时的方式量化，让模型适应量化误差；backward 仍用高精度。M4 从 1M 上下文的 mid-training 开始做 QAT：routed expert 用 FP4，attention 投影和 shared expert 用 FP8，backward 用 BF16（p10–11）。训练、RL rollout、部署三处用同一套量化方案。

### 2.8 Speculative decoding、MTP、draft model

自回归 decode 每步只生成一个 token，大模型每步都要把全部激活权重读一遍，吃带宽、算力用不满。Speculative decoding 让一个小 draft 模型一次猜几个 token，大模型一次前向并行验证，猜对的直接收下。

- **EAL（expected acceptance length）**：平均每次验证能收下几个 token，越大越快。
- **MTP（multi-token prediction）**：在主模型上多挂一个预测后面 token 的小模块，训练时帮助收敛，推理时可以当 draft。
- M4 预训练时挂 1 个 MTP 模块；从 1M 阶段起换成 5 层 dense 的 **DSpark** draft 模型联合训练，DSpark 的 loss 不回传主模型（p11）。RL 中 EAL 约 4.4–4.6（p52）。

### 2.9 LLM 的 RL：rollout、advantage、importance sampling

一次 RL 迭代：

1. **Rollout**：当前模型对每个 prompt 采样 G 条回答（agent 任务里是一整条多轮交互轨迹）；
2. **打分**：verifier 给每条轨迹一个 reward，比如单测通过为 1、不通过为 0；
3. **Advantage**：这条轨迹比同组平均好多少（GRPO 的 group-relative advantage）；
4. **更新**：提高 advantage 为正的 token 的概率，降低为负的。

**Importance sampling（IS）**：rollout 用的模型 π_roll 和正在训练的 π_θ 不完全一样 —— rollout 和训练异步进行、参数有滞后，推理引擎和训练引擎的数值也有差异。所以要乘一个比值 `r = π_θ(y) / π_roll(y)` 来修正。

- **PPO / GRPO** 的做法：r 超出 [1−ε, 1+ε] 时把这个 token 的梯度直接置零（clip）。
- **CISPO**（MiniMax-M1 提出）的做法：只给 r 设上限 c，并且对 r 做 stop-gradient，它只用来缩放梯度大小。所有 token 都保留梯度，只是权重被压低（p34–35）。

### 2.10 On-policy distillation 与 reverse KL

让 student 自己生成序列，teacher 在 student 实际采到的每个 token 上打 log-prob，用 `log π_teacher − log π_student` 当作这个 token 的 advantage 去更新 student。

为什么这是在最小化 reverse KL：对 student 分布 π_θ 和 teacher 分布 π_E，

$$
\mathrm{KL}(\pi_\theta \Vert \pi_E)=\mathbb{E}_{y\sim\pi_\theta}\big[\log\pi_\theta(y)-\log\pi_E(y)\big]
$$

对 θ 求梯度（另一项 `E[∇log π_θ]` 恒为 0）：

$$
\nabla_\theta \mathrm{KL}(\pi_\theta \Vert \pi_E)=-\,\mathbb{E}_{y\sim\pi_\theta}\Big[\big(\log\pi_E(y)-\log\pi_\theta(y)\big)\,\nabla_\theta\log\pi_\theta(y)\Big]
$$

所以把 `A = log π_E − log π_θ` 当 advantage 做 policy gradient，就是在用单样本估计最小化 reverse KL。

- **好处一，on-policy**：样本来自 student 自己，纠错发生在 student 真正会走到的状态上，避免 off-policy SFT 的 exposure bias（训练时只见过 teacher 的完美前缀，推理时一旦走偏就没见过）。
- **好处二，reverse KL 是 mode-seeking 的**：student 容量不够时，会去贴 teacher 的主峰，而不是把概率摊到 teacher 的所有模式上。
- **好处三，便宜**：只需要 sampled token 的 log-prob，不需要全词表分布。
- diffusion 侧的同构：DMD / DMD2 也是在 generator 自己的样本上，用两个 score 的差去最小化 reverse KL。仓库里 OPD 这一簇的笔记见 [§13](#13-在仓库图谱里的位置)。

⚠️ M4 报告全文没有出现 "reverse KL" 或 "forward KL"，上面是我的解读。M4 用的是 `log π_roll` 而不是 `log π_θ`，还对差值做了截断，严格说是"behavior policy 下、截断过的 reverse KL 单样本估计"。

### 2.11 Agentic RL：harness、sandbox、verifier

agent 任务的一次 rollout 不是生成一段文本，而是多轮循环：模型输出 → 调工具或执行命令 → 拿到环境返回 → 再输出，可能持续几百轮、几十万到上百万 token。

- **Harness**：驱动这个循环的外壳程序，例如 Claude Code、Codex、OpenCode。它规定 tool 的格式、prompt 约定、上下文太长时怎么压缩。M4 训练时混用了几十种外部 harness（p28）。
- **Sandbox / World**：执行动作的隔离环境（容器、虚拟桌面、多服务网络）。
- **Verifier**：最后检查结果的程序（单测、状态断言、rubric）。
- **工程难点**：轨迹长度长尾分布（少数轨迹拖住整个 batch）；每次更新权重后 KV cache 全部失效；要对接各种外部 harness。Forge 主要解决这些问题（§7.7）。
- 类比：每个训练样本都要先完整跑一遍游戏关卡，跑完才知道 reward。

### 2.12 推理部署术语

- **TP / EP / PP / DP / CP**：tensor parallel（一个矩阵切到多卡）、expert parallel（不同 expert 放不同卡）、pipeline parallel（不同层放不同卡）、data parallel（不同请求放不同卡）、context parallel（一条长序列切到多卡）。
- **PD 分离**：prefill（一次性处理整段 prompt，计算密集）和 decode（逐 token 生成，访存密集）放在不同机器池，中间传 KV。
- **AFD（Attention–FFN Disaggregation）**：在 decode 内部把 attention 和 MoE 拆到不同卡上，让很多小 attention batch 汇成大 expert batch。和 PD 分离不是一回事。
- **Supernode（超节点）**：几十到上百张卡用高速互联连成一个大节点，卡间通信接近单机内部。M4 点名的推理平台是 Zhenwu M890 supernode 和 Ascend 950DT supernode（p20），报告没写 Zhenwu 的厂商。
- **tps/user 和 tps/chip**：前者是单个用户看到的生成速度，后者是每张卡的总吞吐。batch 越大，单卡总吞吐越高，但每个用户分到的越慢。Fig 1b 画的就是这两者的取舍曲线，越靠右上越好。

---

## 3. 全局图：M4 是怎么训出来的

![Fig 2](./figures/fig2_scaleout.png)

*Fig 2（p4）：左边是 scale out（SFT 冷启动 → 28 个领域 RL 专家并行）→ scale in（MOPD 合并）的流程，底部是"模型–系统–硬件联合设计"；右边是 RL 算力与 "Composite Benchmark Index" 的关系，虚线是外推。*

```text
预训练        24K 上下文；文本 + 代码 + 图文交错；MSA2 从头用；Muon；WSD，峰值 LR 2e-5
  │           算力记为 1（绝对值未给）
  ▼
mid-training  Stage 1: 24K → 192K，大量加入 agent 轨迹
  │           Stage 2: → 1M，开始 FP4/FP8 QAT 和 DSpark 联合训练
  │           Stage 3: SFT，得到 RL 的冷启动 checkpoint
  │           算力 ≈ 0.20
  ▼
scale out     28 个领域 RL 专家，都从同一个 SFT checkpoint 出发，各自独立训（CISPO，FP4）
  ▼                                                                  ┐
scale in      MOPD：每条样本按 domain 路由到对应专家打分，蒸馏进一个 student  ├ 合计 ≈ 0.21
  ▼                                                                  ┘
MiniMax-M4
```

- 20% 和 21% 来自 p3："mid-training and RL amount to 20% and 21% of the pre-training compute budget"。
- **Fig 2 右图只能当示意**：纵轴 "Composite Benchmark Index" 由哪些 benchmark 组成、横轴的 1× 指什么，全文没有定义；最后一段是外推（标 "Ongoing"），不是数据点。读图：约 1× 时 52.4，约 67× 时 58.4，外推到约 105× 时约 64.5。
- 博客的额外说法（报告里没有）：RL 和评测占总研发算力的 30–40%；计划把 RL 占比提到 50%（基数没说清）；用早期 M4 版本做"递归自我改进"（RSI）的算力约占总研发算力的 15%；预训练和 mid-training 在博客发布前 50 天完成。

---

## 4. 模型架构

![Fig 3](./figures/fig3_arch.png)

*Fig 3（p5）：左边是层堆叠，每层是 MSA v2 + MoE，紫色虚线表示 lookahead（第 n 层的 indexer 输入取自第 n−2 层 attention 之后）；右上是 MoE，文本 token 用 token choice、图像 token 用 expert choice；右下是 MSA2 的 Main Branch（左）和 Indexer（右）。*

### 4.1 超参数

| 项 | 值 | 出处 |
|---|---|---|
| 总参数 / 激活参数 | 2.74T / 66B（Fig 1 写 2.7T；post-training 部分说 "3T-class"） | p1, p27, p29 |
| hidden size | 7,168 | p27 |
| 层数 | 68，前 4 层 dense，其余 64 层 MoE | p27 |
| query head / KV head | 128 / 1，head dim 256（key 用 256 维，value 用其中 192 维） | p5–6, p27 |
| RoPE 维度 | 64 | p5 |
| block 大小 / 每 query 选几块 | 16 token / 128 块 = 2,048 token | p6, p27 |
| Index Branch | 16 个 index query head，1 个 index key head，head dim 128 | p6, p27 |
| index key 压缩 | 4 个连续 key 用可学习 query 做 softmax pooling 合成 1 个 | p6 |
| lookahead 距离 | 2 层；前 2 层不做 lookahead | p7, p27 |
| MoE | 384 routed expert，top-4，1 个 shared expert；expert FFN 5,120 | p27 |
| 预训练上下文 | 24K | p27 |
| LR | WSD schedule，峰值 2×10⁻⁵，weight decay 0.1 | p27 |
| ViT | 约 631M 参数，32 层，head dim 80 | p7–8 |
| 词表大小、dense 层 FFN 大小 | 报告没给 | — |

**参数量核对（推算）**：

- routed expert：64 层 × 384 × 110.1M ≈ 2,706B；shared expert 共约 7B。
- attention 每层：W_Q 7,168 × 128 × 256 ≈ 234.9M，W_KV 7,168 × 256 ≈ 1.8M，W_O (128 × 192) × 7,168 ≈ 176.2M，indexer 两个投影约 15.6M，合计约 428.5M；68 层共约 29.1B。
- 已知部分合计约 2,742B，和 2.74T 吻合。激活参数：4 个 routed expert 28.2B + shared 7.0B + attention 29.1B ≈ 64.4B，加上 dense FFN、LM head 等约 66B，和报告一致。
- 📌 **attention 投影占激活参数约 44%**（29.1 / 66）。原因是 128 个 query head 的 query 总维度 32,768，是 hidden 的 4.57 倍。这是"只有 1 个 KV head、但 query head 很多"这个设计的直接代价：计算从 MoE 往 attention 投影倾斜。

### 4.2 MSA2：两个分支的块稀疏注意力

**一句话：Index Branch 负责选块，Main Branch 在选中的 token 上做精确 softmax attention。** 这个两分支结构和上一代 MSA（MiniMax-M3 用的，FK p6）一样，MSA2 改了四处（p5）：

| | MSA（上一代） | MSA2 |
|---|---|---|
| KV 结构 | 报告没给 head 配置 | 128 个 query head 共享 1 个向量，K 和 V 共用；value 不带位置旋转 |
| 每 token KV 大小 | 1× | 1/4 |
| 选块粒度 | 128-token block × 16 块 | 16-token block × 128 块（总预算都是 2,048 token，粒度细 8 倍） |
| indexer | 不压缩 | 多头 indexer，index key 4× 压缩 |
| 选块时机 | 本层 | 提前 2 层（lookahead） |

#### 4.2.1 Main Branch：所有 query head 共享一个向量，value 不带旋转

每个 token 每层只缓存一个 256 维向量 `c_j`，切成两段：前 64 维 `c_j^R` 做 RoPE 旋转，后 192 维 `c_j^N` 原样保留。key 和 value 都从它来：

$$
k_j=\left[R_j\,c_j^{R}\ ;\ c_j^{N}\right],\qquad v_j=c_j^{N}
$$

key 用全部 256 维（含旋转部分），value 只用不带旋转的 192 维。

**为什么 value 不带旋转**（p6）：如果 value 直接复用旋转过的向量，输出里就混进了绝对位置。DeepSeek-V4 用 VO-RoPE 在输出端做逆旋转抵消，但这个抵消只在精确算术下成立；中间结果用 BF16/FP8 存时，旋转通道里的 outlier 会带来不可逆的舍入误差，在 query 看自己（j = i）时尤其严重。M4 干脆让 value 只取不旋转的 192 维，不需要逆旋转，KV 大小也不变。⚠️ 这条论证只有定性描述，没有数值消融。

**128 个 query head 共享一个向量的好处**（p5）：

- 每 token 的 KV 是 MSA 的 1/4；
- kernel 的算术强度（每读一个字节做多少次计算）提高一个数量级以上：同一份 KV 被 128 个 head 复用；
- softmax 的开销被摊薄；
- backward 时全局梯度累加的流量变少。

注意力本身的计算：

$$
o_{h,i}=\sum_{j\in S_i}\mathrm{softmax}_{j\in S_i}\left(\frac{\langle q_{h,i},k_j\rangle}{\sqrt{d_h}}\right)v_j,\qquad S_i=\lbrace j\le i:\ j\in B_b,\ b\in A_i\rbrace
$$

`A_i` 是 query i 选中的 128 个 block，128 个 query head 共用同一组 `A_i`；`B_b` 是第 b 个 16-token block。

#### 4.2.2 为什么能用 16-token 小块

上一代 MSA 用 128-token 的大块，是为了让 kernel 每次读一大块连续 KV、维持算术强度。MSA2 里 128 个 query head 共享 KV，算术强度已经由 head 维度撑起来了，块就可以切小（p6）。

小块的好处：

- 选得更准（粒度细 8 倍）；
- 16 token × 256 维 × 1 B（FP8）= 4 KiB，**正好是一个 SSD page**，读一次就是一个完整的块，没有读放大（p14）；
- 1M 上下文有 65,536 个候选块，块号能放进 16 bit，和 16 bit 的分数打包成一个 32 bit 的 key，用原生 32 位比较做 TopK（p14）。

为什么不做逐 token 选择：候选池大 16 倍，传输也碎（p6）。

#### 4.2.3 压缩的多头 indexer

**投影**：index query 有 16 个 head、index key 只有 1 个 head，维度 128，其中 64 维加 RoPE（Eq.3）。

**压缩**：每 4 个连续的 index key 合成 1 个。每层有一个可学习的 query `q̂`，在这 4 个 key 上做 softmax 加权平均（Eq.4）：

$$
w_j=\frac{\exp\big(\hat q^{\top}k^{I}_j/\sqrt{d_I}\big)}{\sum_{t\in W}\exp\big(\hat q^{\top}k^{I}_t/\sqrt{d_I}\big)},\qquad \bar k^{I}_W=\sum_{j\in W}w_j\,k^{I}_j
$$

一个 16-token block 剩 4 个压缩 key，indexer 的计算量和 key 存储都降到 1/4。

**打分和选块**（Eq.5）：一个 block 的分数 = 所有 index head、block 内 4 个压缩 key 里的最大内积：

$$
\mathrm{score}(i,b)=\max_{h\le H_I}\ \max_{W\subseteq B_b}\ \frac{\langle q^{I}_{h,i},\bar k^{I}_W\rangle}{\sqrt{d_I}},\qquad A_i=\mathrm{TopK}_b\big(\mathrm{score}(i,b),\,128\big)
$$

- 序列的第一个 block（sink）和 query 所在的局部 block 永远入选（local block 有几个没给）。
- 推理时打分只要矩阵乘加取最大值，不需要算 exp（p6–7）。

**训练**（p7）：Index Branch 和主干的梯度断开，单独用一个 KL loss 训练：每个 index head 去对齐它负责的 8 个 query head（128 / 16）在选中 token 上的平均 attention 分布。完整的目标函数推给了 MSA2 报告。

#### 4.2.4 复杂度（推算）

- **Main Branch**：每个 query 只看 2,048 个 token，每 token 每层约 2 × 128 × 2,048 × (256 + 192) ≈ 235 MFLOPs，和上下文长度无关。
- **Index Branch**：仍要扫全部历史。报告原话 "full-context indexing still grows quadratically in computation"（p6）。1M 上下文、4× 压缩后，每 token 每层约 2 × 16 × 128 × 262,144 ≈ 1.07 GFLOPs，是 Main Branch 的约 4.6 倍，两者在约 229K token 处持平。
- 和 MFlashKV 的实测一致：1M 历史下，indexer 占每层 decode 时间的 16%（batch 2）到 63%（batch 128）（FK p9）。这正是要压缩 index key、把 indexer 拆到单独卡上的原因。

#### 4.2.5 Indexer lookahead：第 n 层的块在第 n−2 层就选好

第 n 层的 indexer 不用本层的输入，而是用第 n−2 层 attention 之后、MoE 之前的残差流（Eq.6）：

$$
x^{I}_n=\mathrm{RMSNorm}_n\big(x'_{n-2}\big),\qquad n\ge 2
$$

- 第 n 层保留自己的 indexer 参数，只是输入换了；Main Branch 仍用本层输入 `x_n`。
- 前 2 层（n = 0, 1）没有更早的层可取，只能用本层输入，选块在关键路径上。
- **省出来的时间**：从第 n−2 层的 MoE 开始，到第 n 层 attention 之前，中间隔着"第 n−2 层的 MoE + 第 n−1 层整层"。这段时间里可以并行做三件事：算 indexer、重叠 EP 通信、从 host 内存或 SSD 异步取 KV（p7）。MFlashKV 论文把这叫 "1.5-layer window"（FK p11）。

**为什么取"第 n−2 层 MoE 之前"这个点**（FK p13）：

| 选法 | 问题 |
|---|---|
| 第 n−1 层 attention 之前（1-A） | indexer 只能和 attention 并行，没有 MoE all-to-all 的空档可用，选块和远程读挤在同一层 |
| 第 n−2 层 attention 之前（2-A） | 表示多漂移了一个 attention block，调度上又没有额外收益 |
| **第 n−2 层 MoE 之前（2-M，M4 用的）** | 选块藏在 MoE 后面，取数藏在下一整层后面 |

**不训练直接用 lookahead 的代价**（FK p10）：典型层漏选 12.4%（1-A）、16.0%（2-M）、18.0%（2-A），最差的层 47–54%；RULER-32K MK 从 81.8 掉到 74.8 / 70.2 / 70.0。早几层的状态和目标层输入的 cosine 相似度在 0.85–0.90 以上，这是"训一训就能用"的依据。

#### 4.2.6 Kernel 侧的设计推导（§3.1）

报告 §3.1 从 roofline 和 IO 推了四个选择，推导可以自己代数核对：

1. **Q/KV head 比 G = 128**：KV 读取占主导时，算术强度 ≈ 2G(d_k + d_v) / s_KV。FP8 shared KV 下约 448 FLOP/byte（推算）。
2. **head dim 256**：矩阵单元的吞吐涨得比算 exp 的特殊单元快（引 FlashAttention-4），每个 exp 要配足够多的矩阵运算；256 维时每个 exp 对应 896 FLOPs（推算）。
3. **backward 选 Q-outer 遍历**：Q-outer 与 KV-outer 两种遍历的内循环读量之比是 G / B_k = 128 / 16 = 8（Eq.16），所以选 Q-outer。代价是 dK、dV 要做全局原子累加；而 K、V 是同一个向量，可以先在片上把 dK 和 dV 合并再做一次原子写，原子流量降到 d_k / (d_k + d_v) = 256 / 448 ≈ 57%（推算）。
4. **block 16**：见 §4.2.2。

#### 4.2.7 Fig 6：各种稀疏注意力 kernel 的吞吐

![Fig 6](./figures/fig6_kernels.png)

*Fig 6（p12）：5 种稀疏注意力 kernel 的相对 TFLOP/s，以 MSA 为 1×。*

| Workload | QSA | GLM DSA | V4-Pro CSA | MSA | **MSA2** |
|---|---|---|---|---|---|
| 训练 BF16 forward | 0.23× | 2.32× | 3.57× | 1× | **3.98×** |
| 训练 BF16 backward | 0.09× | 0.83× | 0.96× | 1× | **1.54×** |
| 推理 FP8 prefill | 0.96× | 2.41× | 3.26× | 1× | **4.48×** |
| 推理 FP8 decode | 0.70× | 3.88× | 6.30× | 1× | **8.00×** |

⚠️ **这张图要谨慎读**：

- 只算 attention kernel 本身，**不含 indexer 和 TopK**（p14）。按 §4.2.4 的推算，1M 上下文下 indexer 的 FLOPs 约为 Main Branch 的 4.6 倍。
- 各方法用各自原生的 head 配置，指标是"有用 attention FLOPs"的吞吐，不是时延。MSA2 每个 token 的 FLOPs 本来就多（128 个 head × 2,048 token），TFLOP/s 高不等于更快。
- 没给硬件、序列长度、batch，也没给绝对 TFLOP/s。

#### 4.2.8 和其它稀疏注意力的关系

| 方法 | 报告里的定位 | 和 MSA2 的区别 |
|---|---|---|
| MSA（MiniMax 上一代） | 两分支结构的原型 | 见 §4.2 开头的表 |
| DeepSeek-V4 CSA | 两处借鉴：VO-RoPE（MSA2 改成 value 不旋转）；index key 序列压缩 | CSA 在序列方向压缩后的条目上做 attention；MSA2 只压缩 index key，Main Branch 仍看未压缩的 KV（p6；FK p6） |
| DeepSeek-V3.2 DSA / GLM-5 DSA | 只出现在 Fig 6 | 逐 token 选择（FK p6） |
| QSA（Qwen3.8-Next） | 只出现在 Fig 6 | 对 index key 做 4× 均匀 AvgPool；MSA2 换成可学习的 softmax pooling（FK p9） |
| Janus（SSD offload 系统） | MFlashKV 的主要对照 | 不改模型：先用早层状态预测选块，到目标层再精确重选，选错的要补读。MSA2 把 lookahead 训进模型，选出来的就是最终用的，不需要补读（FK p3–4） |

#### 4.2.9 目前唯一公开的质量数据：MFlashKV 论文

M4 报告里没有 MSA2 的质量数据。MFlashKV 论文 Table 4–6 是目前仅有的。

**FK Table 4（FK p26）**：在一个没有适配过的早期 32K 预训练 checkpoint 上，不训练、直接套上 lookahead 和 4× index 压缩。

| 变体 | RULER-32K MK | QA-1 | QA-2 | VT | CWE | agent 轨迹 PPL↓ | SWE-bench Verified |
|---|---|---|---|---|---|---|---|
| Baseline | 81.8 | 69.0 | 50.8 | 99.1 | 63.3 | 1.19568 | 24.75 |
| 只 lookahead：1-A | 74.8 | 66.4 | 51.0 | 99.2 | 58.1 | 1.19585 | 23.94 |
| 只 lookahead：2-M | 70.2 | 62.6 | 50.0 | 98.3 | 51.1 | 1.19599 | 24.95 |
| 只 lookahead：2-A | 70.0 | 61.8 | 50.2 | 98.6 | 53.3 | 1.19601 | 25.76 |
| 只压缩：AvgPool | 28.2 | 55.8 | 48.8 | 60.5 | 55.8 | 1.19661 | 24.34 |
| 只压缩：Softmax Pool | 53.2 | 64.8 | 48.0 | 90.2 | 54.2 | 1.19594 | 22.92 |
| 2-M + Softmax Pool | 32.8 | 56.0 | 45.4 | 88.6 | 48.5 | 1.19638 | 24.54 |

两点结论：不训练时，可学习的 softmax pooling 比均匀 AvgPool 好很多（MK 53.2 vs 28.2）；两者叠加后检索类任务掉得很厉害（MK 32.8），必须续训。

**FK Table 5（FK p26）**：在 mid-training 中途依次打开 2-M lookahead 和 4× Softmax Pool，之后续训恢复。

| 改动 | Benchmark | 打开前 | 刚打开 | 恢复后 |
|---|---|---|---|---|
| Lookahead（2-M） | RULER-32K MK | 100.0 | 100.0 | 100.0 |
| | RULER-128K MK | 98.0 | 97.6 | 99.8 |
| Softmax Pool（4×） | RULER-256K avg | 79.5 | 76.8 | 79.9 |
| | RULER-512K avg | 78.5 | 70.2 | 78.2 |
| | LongBio-512K | 71.7 | 64.6 | 72.1 |
| | MRCR-512K | 10.5 | 11.0 | 10.8 |

约 420B token 内恢复到原水平（FK p26–27）。

**FK Table 6（FK p27）**：SFT 之后的准确率（%）。

| Benchmark | 上下文 P50/P95 | Baseline | 只 lookahead | MFlashKV（lookahead + 压缩） |
|---|---|---|---|---|
| AIME | 6.5K / 58K | 87.39 | 91.32 | 88.52 |
| MMMU-Pro | 2.9K / 25K | 73.86 | 74.23 | 73.37 |
| DeepSWE | 294K / 440K | 40.22 | 40.22 | 43.48 |

⚠️ 没有 seed 数和方差，DeepSWE +3.26、AIME +3.93 很可能在噪声范围内。MRCR-512K 的绝对值只有约 10.5，"保持稳定"意义有限。

⚠️ **时间线和 M4 正文对不上**：M4 写 "applying sparse attention from scratch at a 24K sequence length"（p3），读起来像 lookahead 和压缩 indexer 从一开始就在；MFlashKV 说两者是在中间 checkpoint 上通过续训分两次打开的（FK p15, p26）。另外 Table 4 用的是"早期 32K 预训练 checkpoint"，而 M4 说预训练长度是 24K。

### 4.3 多模态：原生支持图像和视频

![Fig 4](./figures/fig4_vision.png)

*Fig 4（p7）：视觉通路。图像复制成两帧，视频相邻两帧配对，最多 4 对为一个 segment；Patch Embed 做 2 帧时间合并；32 层 MiniMax ViT；两段 projector（逐 patch MLP + 2×2 空间合并 MLP）；ViT 内部用 3D RoPE，segment 内双向注意力。*

**一句话：从预训练第一步就联合训练文本、图像、视频，视觉 embedding 和文本 embedding 交错排成一个序列送进同一个主干。没有音频。**

| 环节 | 做法 | 出处 |
|---|---|---|
| 分辨率 | 动态分辨率，基本保持宽高比，高和宽对齐到 28 的倍数 | p8 |
| ViT | ViT-H 尺寸，约 631M 参数，32 层，head dim 80，GELU，pre-LN，无绝对位置编码，无 CLS token | p8 |
| segment | 一张图一个 segment；视频最多 4 个压缩帧（即 8 个采样帧）一个 segment，segment 内双向注意力，不跨文本或图像边界 | p8 |
| 位置编码 | ViT 内 3D RoPE：80 维里 t、h、w 各 26 维，剩 2 维不旋转；时间索引在每个 segment 内从 0 开始 | p8, Eq.7 |
| 时间压缩 | 输入端相邻两帧配对，每个 2×14×14 的 RGB 小块做一次线性投影（等价于 kernel 和 stride 都是 2×14×14 的 3D conv）；奇数帧重复最后一帧，静态图复制成两帧 | p8 |
| 空间压缩 | 输出端每 2×2 个 patch 合成一个 token，两段 GELU MLP | p8–9, Eq.8 |
| 结果 | 每个 LM token 对应 28×28 像素区域（视频是两帧的同一区域）。相对"每 14×14 patch 每帧一个 token"，图像少 4 倍，视频少 8 倍 | p9 |
| 接入 LM | 每张图或每个压缩帧用特殊 token 包起来；LM 里统一用 1D 位置（没有 M-RoPE），预训练时不加文本时间戳 | p9 |
| ViT 的来历 | 先按 CoCa 在内部图文数据上训（对比 + 生成描述），再并入一个 VLM 续训（这一步把绝对位置编码换成 3D RoPE）；M4 只继承 ViT 权重，projector 从头初始化，ViT 的 LR 是 LLM 的 1/10，ViT 一直用 AdamW（原话 "switching to Muon degrades downstream performance"，没给数字） | p9, p27 |

### 4.4 MoE 路由：文本和视觉分开做负载均衡

**文本 token：token choice**（每个 token 选 expert，Eq.9）。

- 打分 `s = sigmoid(logit)`；选择时加 per-expert bias：`TopK(s + b_e, 4)`；但权重只用不含 bias 的分数归一。bias 只影响"选谁"。
- bias 用一个有界的计数器更新：同一方向的不均衡持续越久，步长越大（有上限）；方向反转时纠正一次并清零。上限和步长没给。

**视觉 token：block-wise expert choice**（反过来让 expert 选 token，Eq.10）。

- 一段连续的视觉 token 构成一个 visual block B。每个 expert 在 B 里挑分数最高的 `c_B = min(⌈4|B| / 384⌉, |B|)` 个 token，没被挑中的 token–expert 对 gate 为 0。
- 动机：视觉 token 彼此很像，容易全挤到少数 expert 上形成热点，长上下文训练时尤其明显（p10）。

**模态隔离**：只有文本 token 参与 bias 更新和 aux loss 的负载统计，避免视觉分布扰乱文本路由（p10）。aux loss 的系数没给。

⚠️ 视觉热点是否真的减少、计数器是否有效，都没有数字。

### 4.5 Muon 的几处改动

- **更新量缩放**：正交化后乘 0.2·√max(m, n)（沿用 Moonlight 的做法），让更新的 RMS 对齐 AdamW 的约 0.2，以便沿用 AdamW 的超参（p9）。
- **哪些参数用 Muon**：除 embedding、LM head、ViT 以外的所有二维矩阵；其余参数用 AdamW（p9）。配合 per-head QK-Norm，并对 QK-Norm 参数也加 weight decay（p9, p27）。
- **按语义拆矩阵**：QKV 按 head 拆，MLP 第一层拆成 gate 和 up，MTP 的融合投影拆开，MSA2 的 index query 按 head 拆，各块分别正交化（p9）。
- **小奇异值拉不上来的问题**：即使在 TF32 下跑 10 步 Polar Express，一些早层和晚层的更新 RMS 仍明显低于 0.2，原因是 momentum 里极小的奇异值没被推到 1。M4 自己设计了 10 步 Newton–Schulz 系数（附录 Table 3），能把小到 10⁻⁵ 的奇异值推到接近 1，1 附近的精度和其它方案相当（Fig 5，p10）。之后所有 Muon 参数的更新 RMS 都接近 0.2。最后一步的系数是 (2, −1.5, 0.5)，即 `f(x) = 2x − 1.5x³ + 0.5x⁵`，满足 f(1) = 1、f′(1) = 0，是收尾的精修步（推算）。

⚠️ 自研系数对 loss 或下游的影响，只有 Fig 5 的映射曲线，没有训练结果。

### 4.6 QAT、draft 模型、位置编码

**QAT**（p10–11）：从 1M 上下文的 mid-training 开始，一直延续到 SFT、RL 和部署。

| 部分 | 精度 |
|---|---|
| routed expert 的线性层 | block-scaled FP4（1D block，不用随机 Hadamard 变换；block 大小、是 MXFP4 还是 NVFP4 都没说） |
| attention 投影、shared expert | FP8 |
| 稀疏注意力的 q、k、v | FP8 E4M3，不做 block scaling |
| indexer 的 q、k | block-scaled FP4，反量化后用 BF16 算分数 |
| KV cache | FP8，一个 block 16 × 256 B = 4 KiB |
| backward GEMM | BF16，操作数用反量化后的 forward 值，保证前后向一致 |

QAT 之前（预训练和 192K 阶段）用什么精度，报告没写。

**draft 模型**（p11）：预训练时挂 1 个 MTP 模块（沿用 MiniMax-M2），从头联合训练以加速收敛；从 1M 阶段起换成 5 层 dense 的 DSpark draft 模型，一直联合训练到 post-training 结束，DSpark 的 loss 不回传主模型。

**位置编码**（p11）：文本和视觉 token 在 LM 里统一用 1D 位置，partial RoPE；长上下文用 YaRN 缩放频率但去掉温度项；Main Branch 和 Index Branch 共用缩放后的频率；每个阶段的 YaRN 缩放因子都相对 24K 计算，不在上一阶段基础上叠加（p28）。

---

## 5. 基础设施

### 5.1 训练基础设施（§3.2）：只有设计，没有数字

**结论：这一节没有一个量化结果。** MFU、ETTR、tokens/s、集群卡数、并行度、故障率、恢复时间都没有，训练用的加速器型号也没点名。§3.2 反复出现 DMA copy engine、DeepEP、Triton、PyTorch Flight Recorder 等 NVIDIA 生态组件，说明至少部分训练在 NVIDIA GPU 上，但这是我的推断。

| 机制 | 做法 |
|---|---|
| 整体调度 | ViT 在所有 rank 上复制，先对全局 batch 的视觉输入做一遍 forward，再跑 LLM 的 interleaved combined-1F1B pipeline（+ EP + CP）；用选择性重算，不做激活 offload（会和 MoE 的 RDMA 通信抢带宽）（p14–15） |
| 实时冗余 expert | 改造 UltraEP：按每个 micro-batch 每层的实际负载复制热 expert；副本权重在配对的 attention forward 期间异步发送；梯度归约用 DMA copy engine，把算力让给 attention backward（p15–16） |
| ViT 三级负载均衡 | DP 级按估计代价预分配样本；图像级用 LPT 迁移单张图（代价 ≈ p + α·p²，p 是 patch 数）；token 级在 max/mean > 1.5 时开 ViT 的 context parallel（p16–17） |
| MagiSparse | 基于 MagiAttention 给 MSA2 做 context parallel：index key 交换和主投影重叠，KV 交换和 index 打分 + TopK 重叠；indexer 的 KL backward 可以提前算（p17–18）。Fig 10 注明 "timings are schematic" |
| 容错 | 三层监控 + LLM agent 诊断 + MGraph 依赖图分析；预编译、共享 autotune 缓存、checkpoint 预取；异步 checkpoint 只在拷进 `/dev/shm` 时停顿（p18–19） |

### 5.2 MFlashKV：把 KV 放进 SSD

**一句话：完整的 KV 历史放在远端 SSD 池里，HBM 只放压缩 index、固定驻留的 sink/local block 和缓存的热 block；靠 lookahead 提前知道要读哪些块，在计算的同时用 GPU 直接从 SSD 取。**

![Fig 11](./figures/fig11_mflashkv.png)

*Fig 11（p21）：执行时间线。第 n−2 层期间，indexer 流为第 n 层选块（Idx n）；I/O 流提交读取（Submit n）；KV n 的异步传输跨过第 n−1 层；第 n 层 attention 之前确认读完（Complete n）。*

**M4 报告里的描述**（p21–22）：

- **规划和提前取**：用 lookahead 选出的块，在目标层之前规划读取；同一请求、同一层里多个 query 位置的选块去重，命中缓存的跳过，没命中的预留 HBM slot；prefill 的选块用来预热 decode 缓存；读取和缓存分配的单位都是 4 KiB。attention 要等所有选中的块到齐才启动，读晚了只会等，不会改选块。
- **GPU 直接发 I/O**：两端都不需要 CPU 逐条处理；提交 kernel 发完请求立刻返回，没有常驻的轮询 kernel；attention 之前由单独的完成 kernel 检查并保证数据可见。

**MFlashKV 论文补充的设计**：

- **不设 host DRAM 层**，HBM–SSD 两层（FK p1, p10）。理由是成本：HBM 约 220 美元/GB，DRAM 10–34 美元/GB，SSD 1.25 美元/GB（FK Fig 1）；一个服务节点 DRAM 最多 4 TB，而挂起的 agent 会话状态可达数十 TB（FK p3）。按 Little 定律估算，一个两节点服务单元要承载 1,700–4,000 个会话，需要 9.4–21.9 TB（FK p6）。
- **index 压缩到常驻 HBM**：FP4 + 4× pooling 后，index 每 token 每层 18 B；一个 16-token block 的 index 从 FP16 的 4,096 B 降到 288 B（14.2×）（FK p14）。按这个推算，1M token 的 index 约 1.2 GiB。
- **全局 LRU 缓存池**：每张 GPU 一个精确 LRU 池，跨层、跨请求共享。1,533 条生产 decode trace 里，每请求每层每步有 8 个 query token × 128 = 1,024 次选择，但只涉及 294–311 个不同的块，下一步约 2/3 会被重选（FK p16）。池化让最差层命中率从 85.2% 升到 89.3%（FK p17）。
- **prefill 预热**：冷启动时第一步 decode 的读取量约为稳态的 12 倍；用 prefill 最后 512 个 token 的选块预热后，单请求平均命中率从 81.6% 升到 90.5%，decode 期 SSD 读取减少 25%（FK p17–18）。
- **GPU 跨节点直接驱动 NVMe**：存储节点上的内核模块建 NVMe 队列，GPU 通过 RDMA 写远端队列和门铃寄存器，没有常驻轮询（FK p19–21）。

**MFlashKV 的端到端结果**（FK Fig 13 / Table 3，429 个 DeepSWE 会话回放，平均 prompt 114.4K token）：

| 指标 | 数 |
|---|---|
| 中位 TPOT ≤ 25 ms 时的最高输出吞吐 | MFlashKV 53.8K tok/s；全放 HBM 38.8K；HiCache 38.6K；MFlashKV 换成 DRAM 版 42.9K（FK Table 3） |
| 768 会话 | 达到全放 HBM 吞吐的 99.3%；对 Janus 吞吐 1.71×、中位 TPOT 低 48.9%（FK p22–23） |
| 同 batch 下 | 全放 HBM 吞吐的 95.1–97.5%（FK p24） |
| 暴露出来的读等待 | 每步 2.2–2.4 ms，藏掉 28–31 ms（FK p25） |

⚠️ **限制**：

- **代码只有传输层。** 仓库（MIT）只包含 4 KiB 块读写的 IoLink 传输层和 Linux 存储端内核模块，**不含** cache planner、lookahead、serving 集成和评测脚本，论文的端到端数字无法用它复现。
- **GPU、NIC、SSD 型号都没披露**；评测是回放录制的输出 token，draft 接受率是模拟的（每 token 0.8，平均 4.16 token/步）（FK p21）。
- 摘要里 "比 HiSparse 高 25.3%" 实际对比的是自家的 MFlashKV (DRAM) 替身（FK Table 2 脚注），不是真正的 HiSparse 实现。
- **README 警告**：存储端内核模块会**独占**选中的 NVMe 控制器，Linux 随即失去对这些盘上文件系统的访问；`write` 示例绕过文件系统，从 namespace 1 起始处直接按块覆写，可能毁掉分区表，重新绑定驱动也恢复不了。只能在可以随意覆写的专用离线 SSD 上跑。
- M4 摘要说 SSD offload "without compromising latency"（p1），M4 报告里没有自己的证据，只能靠 MFlashKV，而 MFlashKV 显示的是"接近"（95–97.5%），不是"不受影响"。

### 5.3 其它推理优化

| 优化 | 做法 | 报告给的收益 |
|---|---|---|
| speculative online softmax（与 speculative decoding 无关） | TopK 按分数降序输出块，第一块几乎总含真正的最大值；先假设 running max 不变直接累加，假设被打破时回退到完整 online softmax，精度不变 | MSA2 kernel 约快 10%（p20） |
| indexer 单独放一组卡 | 超节点上卡间通信很快，lookahead 原本用来藏通信的价值不大，indexer 反而成了串行步骤；拆到单独设备上并行 | 端到端时延约 −10%，吞吐降不到 2%（p20） |
| TP GEMM 融合计算和通信 | 小 batch decode 时 QK、O 两个 GEMM 访存受限；QK 后融合 RMSNorm、RoPE、FP8 量化、写 KV；O 融合 reduce-scatter | 端到端时延约 −8%（p21） |
| AFD | 在非超节点设备上把 attention 和 MoE 拆到不同卡池，用 micro-batch pipeline 把小 attention batch 汇成大 expert batch；配套 shared expert 跨 micro-batch 融合、INT8 combine、EP16 分组 | Fig 12 注明是 "analytical estimates… rather than measurements"（p22–24） |
| 功耗感知 kernel | 持续 prefill 时设备先撞到功耗上限；高功耗的投影会拖累后面的 kernel 降频。把投影换成同时长、低功耗的占位负载，下游算子快约 10%；优化 attention 输出投影的能耗后，多层 prefill 时延降近 6% | p23–25 |
| Fast MegaEngine | 8 卡 TP，整个 decode step 是一条 persistent kernel 链（68 层共 136 个 kernel），1 张卡专门跑 indexer，其余 7 张分摊 128 个 query head；卡间直接推 16 字节记录，不用集合通信库 | **没给任何时延数字**（p25–26）；博客：DSpark 接受长度 5 时单请求超过 835 tok/s，32 并发 4,550 tok/s |

⚠️ 上面这些百分比都没说是在 M890 还是 950DT 上测的，也没有 batch 和上下文长度。§3.3.4 没给功耗或频率的绝对值。Eq.20 里的符号 s 没有定义，由 K = 4、E = 384 和 "≈ 1/12" 可以反推 s = 8（推算），对应 7 个 draft token + 1。

### 5.4 Fig 1b 怎么读

图注原话（p1）：M4 在 950DT 上 "reaches 1,589 tps/chip at 100 tps/user, matching GB300 peers and beating all GB200 baselines"，脚注说 GB200/GB300 数据来自 SemiAnalysis InferenceX。插图给出 950DT 相对 GB300 的硬件比：HBM 容量 144 vs 288 GB（0.50×），带宽 4 vs 8 TB/s（0.50×），FP8 峰值 1 vs 5 PF（0.20×），FP4 峰值 2 vs 15 PF（0.13×）。

**曲线上的值**：Fig 1b 是矢量图，我从 PDF 里提取了各条折线的顶点坐标，按坐标轴网格线换算成数据值（换算后 M4 在 100 tps/user 处是 1,588，与原文 1,589 吻合）。只有 1,589 是原文数字，其余是推算：

| per-user tps | M4（950DT） | DS-V4-Pro（1.6T，GB300） | GLM-5.3（0.75T，GB300） | Kimi K3.1（2.8T，GB300） |
|---|---|---|---|---|
| 100 | 1,589 | 约 1,625 | 无数据（曲线从约 105 开始，起点约 1,190） | 约 516 |
| 125 | 约 1,001 | 约 1,016 | 约 810 | 约 318 |
| 130 | 约 520 | 约 895 | 约 744 | 约 308 |
| 150 | 约 149 | 曲线止于 145（约 547） | 曲线止于 145（约 587） | 曲线止于 145（约 281） |

M4 只有 4 个点（约 100、125、130、150），没有低于 100 tps/user 的点。博客说 M4 在 100 TPS 时是 GB300 上 Kimi K3.1 的 3 倍，按上表是 1,589 / 516 ≈ 3.1，能对上。

⚠️ **问题**：

1. **不是同条件对比。** 模型不同、硬件不同、软件栈不同；既没有 M4 在 GB300 上的点，也没有对手在 950DT 上的点，分不清是架构的功劳还是硬件和软件栈的。
2. **M4 的测试条件一个都没给**：输入/输出长度、上下文长度、并发、精度、是否开 DSpark 及接受率、是否开 MFlashKV、多少张卡、什么规模的超节点。对稀疏注意力模型来说，上下文越长优势越大，这一项不给就没法判断。§7 自己的措辞是 "in the evaluated serving configurations"（p64）。
3. **"追平"只在 100–125 tps/user 成立，而且是略低的追平。** 对 DS-V4-Pro（GB300），M4 在 100 和 125 两点都略低（1,589 vs 约 1,625，约 1,001 vs 约 1,016）。M4 曲线在 125 之后陡降，130 时已低于 GLM-5.3 和 DS-V4-Pro。
4. **摘要说 "higher throughput and lower latency than many smaller open-weight models running on GB300"（p1）。** 图里比 M4 小的 GB300 对手只有两个：DS-V4-Pro 在 100–125 区间 M4 略低；能赢的只有 GLM-5.3，范围约 105–127 tps/user（按上表线性插值）；Kimi K3.1（2.8T）比 M4 大。"many" 站不住。
5. 按 per-chip 归一化不考虑功耗、价格、互联规模，插图的规格比也不是总成本。

---

## 6. 预训练与 mid-training

### 6.1 预训练（§4，p26–27）

**结论：§4 不到一页半。能拿到的硬数只有模型结构（§4.1）、WSD schedule、峰值 LR 2×10⁻⁵、weight decay 0.1、上下文 24K。训练 token 总数、数据配比、batch size、步数、硬件都没给。**

- 数据来源：网页、书、学术文献、PDF、代码、视频、领域视觉数据。所有文本 pipeline 都做了图像相关处理（图像过滤、去重、图文相关性评估、模型打分的图文质量）。视觉专项数据覆盖 alt-text、caption、grounding、OCR、视频理解、GUI 交互、视觉 coding（p26）。
- zero-centered RMSNorm（p27）。
- 峰值 LR 2×10⁻⁵ 对 2.7T 规模的预训练来说很低，可能和 Muon 的更新量缩放约定有关（§4.5），报告没有解释。
- 原文说训练 "no loss spikes"（p3），没有附 loss 曲线。
- "24K 下从头用稀疏注意力"没有给理由，也没有和"先 dense 预训练再转稀疏"对比。

### 6.2 Mid-training（§5，p27–29）

**数据**（p27–28）：在自然语料之外加入 agent 轨迹数据。处理流程是过滤 → 精确和模糊去重，**并对评测集做去污染** → 在轨迹和单轮两个层级改写低质片段，或把有问题的轮次从 loss 里 mask 掉 → 按领域、harness、query 分布监控和再平衡。

四个目标：

1. **长上下文理解**：围绕检索、聚合、长输入推理构造数据，再用 agent 循环合成多文档、多步推理任务。
2. **能力和环境覆盖**：基础能力（指令遵循、多模态感知、推理、安全对齐）+ 在可执行环境里收集的下游 agent 轨迹。覆盖 6 个核心方向：Coding、Cowork、Computer-Use Agents、Design、Recursive Self-Improvement、Cyber（p28）。
3. **长程规划**：专门针对需要几百轮交互的任务，和领域专家一起设计高保真环境，收集专家级轨迹，给 RL 提供探索的先验。
4. **跨 harness 和推理档位泛化**：用几十种外部 harness 训练（Claude Code、Codex、OpenCode、Pi、WorkBuddy 等），对自家 MiniMax Code 专门优化；显式训练 5 档推理强度：low、medium、high、xhigh、max。

**三个阶段**（p28–29）：每个阶段从上一阶段最终 checkpoint 初始化，**optimizer state 重新初始化**；YaRN 缩放因子都相对 24K 计算；每阶段调整长度分桶的采样比例，让新解锁的长度区间拿到足够的训练 token，短样本仍留在混合里。

| 阶段 | 上下文 | LR | 数据 | 其它 |
|---|---|---|---|---|
| 1. 长上下文与 agent 基础 | 24K → 192K | warmup 后线性衰减 | 大量加入轨迹，自然数据仍占高比例（长文档提供长程依赖；回放预训练数据防遗忘） | — |
| 2. 百万 token 扩展 | → 1M | 保持 Stage 1 结束时的 LR | 自然和轨迹的比例同 Stage 1，长度分布按 1M 重调 | QAT 和 DSpark 从这里开始 |
| 3. SFT | 1M（沿用 Stage 2 的 YaRN） | 短 warmup 后 cosine 衰减 | 以轨迹为主，ChatML 格式 | 产出 28 个 RL 专家共同的冷启动 checkpoint |

每阶段的 token 数、自然与轨迹的比例、SFT 数据量都没给。§7 承认 "Our mid-training data remains limited in scale"（p64）。

---

## 7. Post-training

### 7.1 MSynth：造可验证的 RL 任务

![Fig 14](./figures/fig14_msynth.png)

*Fig 14（p31）：MSynth 总览。左：4 个领域（Coding、Cowork、Computer Use、Cybersecurity）的任务都统一成 Harbor 格式的 (Query, World, Verifier) 三元组；中：一条 Standard Pipeline 加三条 Targeted Pipeline 产出候选；右：所有候选都经过 Mill（Author → Solver → Reviewer 循环）精炼，再进入 RL 训练池。底部虚线是数据–模型反馈环。*

**一句话：RL 需要大量"有标准答案能自动打分"的任务。MSynth 把各领域任务统一成三件套，用一条广覆盖的流水线加三条查漏补缺的流水线造候选，再用 Mill 反复检验 verifier 是否误判。** 整节只有流程描述，任务数、环境数、通过率、误判率改善幅度一个数都没有。

**三件套**（Harbor 格式，p30）：

- **Query**：用自然语言写的用户目标，不暗示解法；
- **World**：隔离、可复现的执行环境（容器镜像、工作区快照、虚拟桌面、多服务网络）；
- **Verifier**：用可执行断言、测试套件或细粒度 rubric 给最终状态打分，rollout 时对模型完全不可见。

**候选来源**（p30–33）：

- **Standard Pipeline**：持续挖真实场景、配沙箱、批量产出候选。以 coding 为例：挑活跃 repo 和已合并的 PR → 每个 repo 建 base image，**工作区路径随机化**防止模型记住目录结构 → 在修复前的 commit 上装依赖、多沙箱重跑过滤不稳定的测试，把测试分成 fail-to-pass、missing-to-pass、pass-to-pass → 写不泄题的问题描述 → 打包前清理 git 历史，评分用隔离的双容器防篡改。
- **三条 Targeted Pipeline**：(i) 找出表现差的类别（多文件重构、性能优化、代码迁移等），定向挖任务；(ii) 从脱敏的线上轨迹里提取反复出现的失败模式，造能触发这个错误的新任务 —— **如果模型反复 rollout 都不再犯这个错，任务直接丢弃，不人为加难**；(iii) 用员工自愿提供的内部工作区快照复现真实失败场景。
- 只用 targeted 数据训练会导致分布偏移、整体 coding 能力回退，所以要和 standard 任务池混合训练（p33）。

**Mill：检验 verifier 本身**（p33–34，Fig 15）。Mill 固定问题描述和 base image，只允许改 verifier（`tests/`）和证明材料（`traps/`、`alternatives/`）。

1. **按需求出题**：Author 先只看问题描述和 repo，拆出显式和隐含需求，**先独立写一个替代解法**，然后才打开原始测试和参考补丁，修正行为检查，并构造一批**每个只违反一条需求的 trap**。
2. **机械验证**（不用模型）：参考解重复跑都通过；什么都不改会失败；所有 trap 都被拒（防止错误解被接受，即 false positive）；替代解被接受（防止合法解被拒，即 false negative）。
3. **盲测**：多个看不到 verifier 的 Solver 独立做题；Reviewer 只看执行出来的任务，按缺陷分类（题目不可解、泄题、verifier 坏了或不稳定、约束过紧或过松、篡改历史或测试）判每次尝试是正确、误拒还是误收。
4. **状态机迭代**：规则化的控制器在有限轮内把每个任务判为 clean（交付）、usable（存为备选）、disputed（带着评审结论开新 Author 沙箱重做）或 unsolvable（丢弃）。

Mill 里的 Author、Solver、Reviewer 用的是哪个模型，Solver 跑几次（图里写 "×N"），都没给。博客说早期 M4 版本参与了 RL 数据构建。

### 7.2 28 个领域专家

**为什么拆开训**（p34）：不同领域的交互长度、协议、reward 结构差别很大，放在一起训会互相干扰；拆开后各条线可以在不同的加速卡集群上并行。所有专家都从同一个 SFT 冷启动 checkpoint 出发、独立训练，新领域可以随时加进来。

**Table 1（p35）**：

| 领域 | 代表性专家方向 | 专家数 |
|---|---|---|
| Coding | issue 修复、仓库生成、代码迁移、代码质量优化、机器学习、GPU/CUDA kernel 优化、算法与系统优化、底层性能工程、agent 行为对齐 | 9 |
| Terminal Use & Agent | 复杂 shell 工作流、命令行工具、Linux 运维；企业流程自动化、专业交付物、深度研究、商业模拟 | 6 |
| Computer Use | GUI grounding、通用电脑操作、办公软件、创意软件 | 4 |
| Design & Artifacts | 3D 生成和 code-to-video；游戏开发、SVG、网页开发 | 2 |
| Science | 数学与科学问题、跨学科专家知识 | 2 |
| Cybersecurity | 代码审计、漏洞修复、逆向、威胁狩猎、Web3 安全、密码分析 | 1 |
| Finance | 股票研究、财务建模与估值、并购尽调、会计与税务合规、量化与风险建模 | 2 |
| 其它 | 法律与咨询；电路工程 | 2 |
| **合计** | 表题写 "7+ domains"，实际 8 行 | **28** |

- 每个专家具体做什么任务、用哪个 harness、训了多少步，都没给。
- **专家数口径不一**：p48 说 "A single MOPD experiment in M4 may simultaneously run over 40 vertical-domain expert models"；Forge 博客解释 28 个是最终发布的集合，"many more specialists were trained, iterated on, swapped out"；主博客写成 "28 distinct domains"。
- Forge 博客说部分方向是"领域 RL + RFT 或 SFT"，报告没提 RFT。
- 📌 Design & Artifacts 里有 "3D generation and code-to-video" 和 "game development" —— 和我们的方向相关，但这是用代码驱动 Blender、Three.js 等工具生成，不是生成模型（见 [§8.5](#85-真实任务案例)）。

### 7.3 RL 目标：CISPO，没有 KL 项，FP4 训练

**目标函数**（Eq.21–22，p34–35）：

$$
J(\theta)=\mathbb{E}_{x,\lbrace y_i\rbrace_{i=1}^{G}\sim\pi_{\mathrm{roll}}}\left[\frac{1}{\sum_{i=1}^{G}|y_i|}\sum_{i=1}^{G}\sum_{t=1}^{|y_i|}\mathrm{sg}\big[\min(r_{i,t}(\theta),c)\big]\,A_{i,t}\,\log\pi_\theta(y_{i,t}\mid x,y_{i,<t})\right]
$$

$$
r_{i,t}(\theta)=\frac{\pi_\theta(y_{i,t}\mid x,y_{i,<t})}{\pi_{\mathrm{roll}}(y_{i,t}\mid x,y_{i,<t})}
$$

- **按整组的总 token 数归一化**：长短轨迹里每个 token 权重相同。
- **IS 权重只截上界、做 stop-gradient**（`sg`）：只缩放梯度大小，不会像 PPO 那样把 token 的梯度直接置零（见 [§2.9](#29-llm-的-rlrolloutadvantageimportance-sampling)）。它修正的是 rollout 引擎和训练引擎之间的分布差异，来源是半异步带来的参数滞后和两边的数值差异。
- **advantage**：group-relative，按 (prompt, 推理档位) 分子组（p36）。baseline 怎么算、是否标准化，没给。
- **没有 KL 项**，也没有 reference model 约束。**没有 learned reward model**（全文没提）。
- c、G、batch size、RL 学习率、步数都没给。

**FP4 下做 RL**（p35–36）："to align with online inference deployment and accelerate training, we perform RL training in FP4 precision"。问题是 FP32 master weight 上的小更新在同步成 FP4 时会被量化吃掉，早期提升很慢。两种修法按领域分别启用：用高精度的 SFT master weight 初始化；同步成 FP4 时用随机舍入（stochastic rounding）。Forge 博客补充：RL 学习率较小时，单步更新小于半个 NVFP4 量化格，"the 4-bit codewords across all 384 routed experts barely flipped"。

**AdamW 的 ε**（p35–36，Eq.23–24）：LM head 第 k 行的梯度是 `g = −A·(1[y=k] − π(k))·h`。对没被采样的 token，梯度只剩 `A·π(k)·h` 这一项残差，单个很小，但覆盖了绝大部分词表，会累积成参数漂移。AdamW 的更新是 `m̂ / (√v̂ + ε)`，ε 太小时这些小残差会被归一化成不小的更新。所以把 ε 设在"残差梯度量级之上、有效梯度量级之下"，起选择性阻尼的作用。报告没给 ε 的值；Forge 博客说从预训练继承的 ε（例如 1e-15）会导致词表和 Norm 漂移、重复循环，改成约 1e-7 后消失。

### 7.4 推理档位控制：同时罚长度和轮数

**问题**（p36–37）：只惩罚推理长度时，模型会把单轮思考缩短，但用更多次工具调用和修改轮次来补，轨迹变得碎片化 —— 这是一种 reward hacking。

**做法**：惩罚系数随推理档位 b 指数衰减（沿用 DeepSeek-V4.1-Flash，Eq.26），并同时惩罚推理 token 数 ℓ 和交互轮数 n。为了压住长尾，用组内的低分位数 `q` 做基准，只罚超出部分（Eq.29）：

$$
k(b)=k_0\exp\left(-\frac{b-b_{\min}}{\lambda\,\Delta b}\right)
$$

$$
r^{\mathrm{eff}}_{b,j}=-\min\left\lbrace C_{\max},\ k(b)\left(\frac{[\ell_{b,j}-q^{\ell}_{x,b}]_+}{L_{\mathrm{norm}}}+\gamma\,\frac{[n_{b,j}-q^{n}_{x,b}]_+}{N_{\mathrm{norm}}}\right)\right\rbrace
$$

- 用绝对惩罚时，长尾轨迹都会顶到上限 `C_max`、拿到几乎一样的惩罚，压不下最长的那批；组内相对版本解决这个问题。
- 最终 reward = 原 reward + `r_eff`。取 `C_max < 1`（二值 reward 下），保证所有成功样本的 reward 仍高于所有失败样本（Eq.30–31）。
- 效果（p37，Fig 16）：总 token 少约 20%；在 DeepSWE v1.1 上，mini-SWE-agent 和 OpenCode 两种 harness 下，"every effort level obtains a higher pass rate at roughly 80% of the output length"。⚠️ 这是某个 coding 专家训练中的结果，不是最终 M4；DeepSWE v1.1 也不在 Table 2 里。k_0、λ、γ、C_max、分位数等取值都没给。

### 7.5 RL 曲线：分数持续涨

![Fig 17](./figures/fig17_rl_curves.png)

*Fig 17（p39）：4 个 benchmark 上分数（实线）和输出 token 数（虚线）随累计 RL 步数的变化。三种颜色代表任务配比或训练策略切换的三段；最后一段（红）加入了长度和轮数惩罚。*

- 前期不罚长度和轮数，中后期才加；训练中 "periodically refine the task mixture and adapt the optimization strategy"（p38）。
- 读图：DeepSWE v1.1 约 58 → 73；ProgramBench 约 22.5 → 41.5（每条轨迹的输出约 2M token）；AutomationBench 约 62.5 → 83；OSWorld v2.1 约 72 → 79。最后一段输出 token 普遍下降。
- ⚠️ 这些是**单个专家**的曲线；监控曲线的 benchmark 同时又是调配比的依据，其中 ProgramBench 和 OSWorld v2.1 也在 Table 2 里（折扣 7）。

### 7.6 MOPD：把 28 个专家蒸馏成一个

**一句话：student 在环境里自己 rollout，每条样本按所属 domain 找到唯一一个冻结的专家，专家对 student 采样出的 token 做一次 batched prefill 打 log-prob；"专家 log-prob − rollout log-prob" 截断后当作逐 token 的 advantage，直接代入 CISPO。** 引用的前作是 GKD、MiMo-V2-Flash、Ma et al. 2026（MOPD 原论文）（p39）。

**基础配方**（Eq.32–34，p40）：

$$
\Delta_t^{(d)}=\log\pi_{E_d}(y_t\mid x,y_{<t})-\log\pi_{\mathrm{roll}}(y_t\mid x,y_{<t}),\qquad A_t^{(d)}=\mathrm{clip}\big(\Delta_t^{(d)},\,-c_A^{-},\,c_A^{+}\big)
$$

然后把 §7.3 目标函数里的 `A_{i,t}` 换成 `A_t^(d)`，取负号作为 loss。

- 专家打分时的上下文和 student 完全一样：prompt、之前的模型输出、tool 返回、环境观测都包括在内。
- 除了截断，**log-prob 差不做归一化，也不做中心化**；只看当前 token 的差，不累加后面 token 的差。
- **明确不需要**：专家生成轨迹；专家输出全词表 logits；混入 outcome reward。c_A 的取值没给。
- 为什么能扩展：不需要每个专家维护一套环境；不需要传词表大小的分布；冻结的专家只对已完成的轨迹做 prefill（p40）。
- Forge 博客补充（报告里没有数据）：top-k logit 匹配、advantage 归一化等额外技巧 "showed limited upside in our ablations"；因为 rollout 时不需要 reward 校验，"over 97%" 的生成 token 都变成了有效梯度。

**teacher 怎么选**（p40–41）：**按样本路由，不按 token 混合。** 每条训练样本只由它所属 domain 的专家打分。每个 domain 有一个 rollout 采样权重，domain 内不同推理档位的比例单独配置。权重由四个信号决定：专家在本领域的提升、专家的 OOD 表现、专家的 token 效率、student 吸收这项能力需要多少梯度预算。具体公式没给。

**Muon momentum 要调小**（p41–42，Fig 18）：默认 β = 0.95 在 MOPD 里早期冲过头，稳态也更差，改成 β = 0.80。

- 解释：MOPD 的更新选择性很强，很多矩阵方向几乎没有任务信号，理想情况下应留在 SFT 初始化附近。β 太大时噪声被平均掉，弱但持续的偏置会被 Newton–Schulz 放大成一致方向的漂移；大 momentum 加上异步 rollout 的滞后，一旦冲过头就很难回来，因为专家只给 student 新访问到的状态打分。
- 数字：β 从 0.95 降到 0.80，理论预测 100 步纯噪声的位移比是 0.466×，在全部 64 个 router 层上实测 0.464×（p42）。平均 expert–student log-prob 差：β = 0.95 稳定在约 −0.060，β = 0.80 达到 −0.048（p42）。
- Nesterov 形式 `u_s = (1−β²)·g_s + β²·m_{s−1}`：β = 0.80 时当前梯度的线性权重 36%、方差能量占 74%（p42）；β = 0.50 时方差能量 96.4%，但差距没有进一步缩小。按同一公式，β = 0.95 时当前梯度的方差能量约 31%（推算）。
- ⚠️ 只给了 log-prob 差这个代理指标，β 对下游 benchmark 的影响没给。

**分阶段拉长 horizon**（p42–43）：

![Fig 19](./figures/fig19_staged_mopd.png)

*Fig 19（p43）：分阶段拉长 horizon（红实线）vs 一开始就用完整长度（灰虚线），3 个 benchmark。竖的绿色点线是每次拉长的时刻，横的点划线是领域专家的分数。横轴 "Training GPU-hours" 没有刻度值。*

- 先只在截断的轨迹前缀上训（student rollout 和专家打分都截断，引用 TCOD），收敛后再逐个 domain 决定要不要拉长。
- 三个理由：(1) 长任务里专家和 student 的差距集中在前几步；(2) 越往后上下文对专家来说越陌生，专家的 log-prob 变得不可靠，带来的是**系统性偏差**而不是零均值噪声，按 token 平均时这些有偏的尾部 token 会盖过前段的干净信号；(3) 序列短，每个 GPU 小时能做更多更新。
- 报告的数字（p43）：第一次拉长之前，前缀阶段已经补上约 80% 以上的差距，只用了完整长度训练 10%–15% 的 GPU 时；后续拉长让 student 在完整长度预算的 40% 内 "close to or slightly above the domain expert"；完整长度训练在 DeepSWE v1.1 和 ProgramBench 上，花了 2.5 倍以上的算力仍低于专家。
- Forge 博客补充：先用 32K 前缀，需要时扩到 64K 或 128K；被合并的长上下文专家工作在 192K 甚至 512K。
- ⚠️ 横轴没有刻度，10%–15%、40%、2.5× 这些比例无法从图上核对。读图看 ProgramBench 上 staged 终点约 40，**低于**专家线约 41.5。

**MOPD 是自适应的多阶段流程**（p43）：每个阶段开始时重新选 student 初始化、启用哪些专家、训练数据、horizon、domain 权重；训练中监控 benchmark 表现、对各专家的 log-prob 差、轨迹保留率、各 domain 有效 token 占比，据此决定换阶段。专家只做前向打分，新训好的专家可以在阶段之间加入或替换，不用重做合并。

**效果的证据**：

| 报告的说法 | 位置 |
|---|---|
| "matches or slightly exceeds individual specialist ceilings at a fraction of standard distillation compute" | p29 |
| "MOPD consolidates them with near-zero capability loss" | p30 |
| "the consolidated M4 model does not always match the best performance and token efficiency achieved by the corresponding expert capabilities" | §7，p65 |

证据只有 Fig 19 的 3 条曲线。缺的对照：一次性多领域混合 RL；权重合并；用专家生成的数据做 off-policy SFT；全词表或 top-k 蒸馏（博客说做过，没给数）；MOPD 加 outcome reward；teacher 之间冲突的分析。

### 7.7 Forge：RL 训练系统

![Fig 20](./figures/fig20_forge.png)

*Fig 20（p44）：Forge 总体架构。上：AFlow（harness 和沙箱的运行时 + 统一推理网关）和控制面（RL Scheduler、Expert Scheduler）；中：rollout 和 trainer 共用的加速卡池（Encoder / Prefill / Decode 分离，decode 里有专跑长尾的 Fast MegaEngine），以及 OPD 专用的 Expert Nodes；下：分布式存储池（视觉 embedding、全局 prefix KV、权重和状态）和 standby 节点池。*

**一句话：rollout 和训练共用一个卡池、按阶段切换角色；用预测提前调度长尾轨迹；用 delta 快速切换专家；一切为了在几百轮、几百万 token 的 agent 轨迹上把卡用满。**

一次迭代的时间线（Fig 21，p45）：新权重让旧的 KV cache 全部失效 → 所有节点先当 Prefill 重算 → 进入稳态生成后按负载预测调 Prefill/Decode 比例，预测为长尾的轨迹尽早路由到 Fast MegaEngine → 凑满一个训练 batch 后主池切成 Trainer，剩下的节点继续跑完 straggler（半异步）→ 训练完通过 Checkpoint Service 广播权重。

| 组件 | 报告给的数字 | 博客额外的数字 |
|---|---|---|
| 预测式调度（AFlow 每 5 秒上报剩余轮数、token 数等预测） | P/D 原地切换 5–10 秒；有效 rollout 吞吐比固定 P/D 比例高 51%，比滞后的被动切换高 13%（p47） | — |
| 半异步 fast lane（直接迁移 KV，按段记录策略版本和行为 log-prob 做 off-policy 修正） | 生产中 P90 staleness 降 37%、P99 降 68%，总吞吐不降（p47） | 长尾推理时间降约 60%，端到端 rollout 1.2–1.3× |
| 专家热切换 | 从文件系统加载要 100 秒以上；预载到分布式存储池、RDMA 拉分片后，3T 模型切换在 10 秒以内；各专家与 base 的 delta 压缩后只有完整 checkpoint 的 1%–10%（p48） | — |
| Tree-MSA（同一轨迹的多次调用沿 KV block 边界合成前缀树，共享前缀只算一次） | 和逐条独立训练在 loss、梯度上完全等价；**没给提速**（p49–50） | AutomationBench 后期每步 1.77× |
| rollout 驱动的 EPLB（用 rollout 时记录的路由统计提前搬运和复制 expert） | 训练效率约 +15%，rollout decode 吞吐 +18%，小 EP 下 prefill +6%（p51） | 同 |
| DSpark 在线联合训练 + Rollout Anchor Replay | draft 冻结时 EAL 从前 10 步均值 4.42 降到最后 10 步 4.23；加 RAR 后保持 4.4–4.6（p52） | 同 |
| 共享 vision encoder（RL 中 ViT 冻结，训练直接复用 rollout 算好的视觉特征） | 多模态 RL 平均端到端吞吐 +4.6%（p53） | **5%–10%** |
| HBM 驻留快速恢复 | 替换实例约 7 秒收回权重句柄恢复服务（p53） | 含故障检测的端到端恢复不到 1 分钟 |
| 训推 bitwise 对齐 | 报告不讨论 | 对齐后效率比：训练 87.50%，推理 97.25%，端到端 95.64% |

AFlow（p53–54）：推理网关兼容 OpenAI 和 Anthropic API，外部 harness 只要把 endpoint 指向网关就能参与 RL；网关把请求分成主对话轮、上下文压缩、辅助调用，**只对主对话轮回传 policy gradient**。报告说支持 "thousands of isolated, long-horizon stateful sessions"，博客说日常生产中 "millions of sandboxes"（口径可能不同：并发 vs 累计）。

---

## 8. 评测

### 8.1 设置

- 采样默认 temperature 1.0、top-p 0.95；**Table 2 里的 M4 结果都是 max 推理档位**（p55–56）。
- 分数来源混合："internally conducted evaluations, evaluations performed by third-party providers, and publicly reported leaderboard or vendor scores"（p56）。竞品用什么档位、什么设置，大多取自外部，没有统一控制。
- 不一致：Table 2 里的 PMPP-Hard、Vals Index v2.2、GDPx v1.0、Vals Finance Index 不在 p54 的 benchmark 列表里；p54 和附录叫 "Circuit Engineering"，Table 2 叫 "Chip Engineering"。

### 8.2 Table 2 主结果

**Table 2（p55）**。后两列是我算的：M4 减去最强的其它开源模型、M4 减去最强的闭源模型。

| Benchmark | M4 | Kimi K3.1 Pro | DS-V4.1-Flash-1017 | GLM-5.3 | Fable 5.2 | Opus 5.5 | GPT-6.2 Sol | Gemini 4 Neon | M4 − 最强开源 | M4 − 最强闭源 |
|---|---|---|---|---|---|---|---|---|---|---|
| ***Agentic Coding*** | | | | | | | | | | |
| FrontierCode-AA 2.0 | 33.0 | 25.5 | 28.2 | 21.6 | **48.8** | 46.9 | 44.4 | 44.4 | +4.8 | −15.8 |
| Terminal Bench 4.1 | 56.6 | **68.2** | 32.3 | 40.9 | 61.6 | 59.1 | 60.1 | 65.2 | −11.6 | −8.6 |
| SWE-Marathon v1.2 | 44.0 | 39.2 | 29.2 | 32.9 | **73.3** | 72.5 | 69.2 | 58.3 | +4.8 | −29.3 |
| SWE-SWEEP | 3.9 | 2.9 | 1.6 | 1.0 | 12.3 | 3.6 | 11.6 | **12.8** | +1.0 | −8.9 |
| Frontier SWE-v2 | 38.8 | 34.4 | 33.9 | 30.2 | **69.9** | 62.3 | — | 62.4 | +4.4 | −31.1 |
| ProgramBench | 40.0 | 31.5 | 29.1 | 19.0 | 63.5 | **65.0** | — | — | +8.5 | −25.0 |
| NL2Repo-Pro Bench | 44.3 | 40.3 | 37.7 | 30.6 | — | **61.7** | — | — | +4.0 | −17.4 |
| Vibe Code Bench v1.1.1 | 76.4 | 71.5 | 74.6 | 66.3 | **83.5** | 78.5 | 79.5 | 80.2 | +1.8 | −7.1 |
| Code++ (Internal) | 50.3 | 46.5 | 38.3 | 26.8 | — | **86.5** | 79.8 | 82.3 | +3.8 | −36.2 |
| Code Arena (WebDev) | 1725 | 1682 | 1661 | 1623 | **1819** | 1818 | 1752 | 1759 | +43 | −94 |
| DesignArena (HTML) | 1440 | 1402 | 1361 | 1335 | 1460 | 1445 | **1466** | 1437 | +38 | −26 |
| ***Research & Systems Engineering*** | | | | | | | | | | |
| PMPP-Hard | 85.5 | **86.9** | 85.5 | 81.1 | — | **86.9** | — | 85.5 | −1.4 | −1.4 |
| Terminal Bench Science | 42.9 | 38.1 | 12.9 | 8.1 | **74.6** | 58.7 | 68.0 | 70.5 | +4.8 | −31.7 |
| FrontierCS 2 (FCI) | 46.6 | 32.0 | 26.1 | 34.0 | — | 53.0 | 52.5 | **56.3** | +12.6 | −9.7 |
| FrontierRSI v1.1 | 15.8 | 13.7 | — | — | 28.1 | 31.1 | 19.5 | **32.5** | +2.1 | −16.7 |
| Posttrain Bench v1.2 | 38.2 | 36.5 | 30.5 | 34.5 | **44.6** | 43.8 | — | 40.6 | +1.7 | −6.4 |
| RSI-Infra Bench | 22.5 | 10.0 | 14.2 | 13.8 | — | 40.0 | 22.2 | **43.2** | +8.3 | −20.7 |
| ***General Agent Capabilities*** | | | | | | | | | | |
| Agent Arena | 1194 | 1146 | 1104 | 1098 | **1433** | 1350 | 1217 | 1313 | +48 | −239 |
| Vals Index v2.2 | 61.7 | 60.9 | 59.7 | 58.4 | **70.1** | 68.7 | 65.1 | 69.2 | +0.8 | −8.4 |
| GDPx v1.0 | 5.3 | 6.3 | 5.4 | 2.8 | **16.4** | 11.9 | 11.5 | 10.1 | −1.0 | −11.1 |
| OSWorld v2.1 | 80.0 | 79.6 | 69.3 | — | **89.3** | 81.8 | — | — | +0.4 | −9.3 |
| ***Chip Engineering*** | | | | | | | | | | |
| Analog Design Bench | 88.7 | 88.0 | 77.3 | 32.7 | 96.0 | 97.3 | **100.0** | 98.7 | +0.7 | −11.3 |
| Razavi-Bench | 94.3 | 84.8 | 77.3 | — | 95.8 | **97.7** | 92.7 | 97.5 | +9.5 | −3.4 |
| ***Finance & Business*** | | | | | | | | | | |
| Finance Agent v2 | 66.7 | 61.5 | 62.9 | 65.0 | **69.5** | 67.9 | 58.9 | 68.6 | +1.7 | −2.8 |
| Vals Finance Index | 63.7 | 56.0 | 60.9 | 61.4 | 63.6 | 65.3 | 56.7 | **68.3** | +2.3 | −4.6 |
| Frontier Finance | 64.1 | 56.8 | 57.4 | — | — | 57.2 | 47.0 | **66.6** | +6.7 | −2.5 |
| Banker Tool Bench | 75.5 | 74.5 | 74.8 | — | — | 79.0 | 73.3 | **79.0** | +0.7 | −3.5 |
| EMB | 72.8 | 70.0 | 69.2 | 69.1 | **77.4** | 75.8 | 74.3 | 76.5 | +2.8 | −4.6 |
| Tax Agent Bench | 44.5 | 24.9 | 44.4 | 43.3 | 32.1 | 44.5 | 24.8 | **54.9** | +0.1 | −10.4 |
| YC-Bench（净资产，百万美元） | 2.9 | 2.4 | 1.7 | 1.6 | **3.5** | 2.9 | 1.4 | 3.4 | +0.5 | −0.6 |

粗体 = 全场最高（按原表）。Banker Tool Bench 里 Opus 5.5 和 Gemini 4 Neon 显示都是 79.0，原表只给 Gemini 加粗，表注说 "SOTA markings use the original values"。

**核对**（我数的）：

- 开源最高 27/30，与正文 p56 一致。没拿到开源第一的 3 项都输给 Kimi K3.1 Pro：Terminal Bench 4.1（−11.6）、PMPP-Hard（−1.4）、GDPx v1.0（−1.0）。
- **全场最高 0/30。** 至少赢过一个闭源模型的有 10 项：SWE-SWEEP（> Opus）、DesignArena（> Neon）、RSI-Infra（> GPT）、Razavi（> GPT）、Finance Agent v2（> GPT）、Vals Finance Index（> Fable、GPT）、Frontier Finance（> Opus、GPT）、Banker Tool（> GPT）、Tax Agent（> Fable、GPT）、YC-Bench（> GPT，与 Opus 持平）。Fig 1 图注说 "surpassing them in certain domains"，实际是赢了部分闭源模型。
- 正文引用的差值（p56–57）都能对上：FrontierCode +4.8、SWE-Marathon +4.8、ProgramBench +8.5、FrontierCS 2 +12.6、RSI-Infra +8.3；OSWorld "比 Opus 5.5 低 1.8"，但没提比 Fable 低 9.3。
- **Fig 1a 和 Table 2 有两处对不上**：Fig 1a 写 "Finance Agent v2.1"，表里是 "v2"；Fig 1a 里 DS V4.1 的 Agent Arena 是 1108，表里是 1104。Fig 1a 挑的 6 项都是 M4 拿开源第一的，输给 Kimi 的 Terminal Bench 4.1 没放进去。

### 8.3 分数是谁测的

附录 B（p76–78）逐项说明来源。和"公平性"相关的几条：

| 类别 | Benchmark | 说明 |
|---|---|---|
| **自建** | Code++ (Internal) | 50 题 × 8 次取平均；各模型的 harness 不同（Neon 用 Antigravity CLI，GPT-6.2 Sol 用 Codex，其余用 Claude Code） |
| **自家模型当 judge** | Frontier Finance、Banker Tool Bench | M3.1-Flash 当 judge（Frontier Finance 是 3 次投票取多数） |
| **M4 与竞品评法不同** | Code Arena | M4 用 AutoEval，竞品是人类投票 |
| **不可比的分数仍标为最高** | OSWorld v2.1 | M4 是内部测的 Full Set（Claude Code + MiniMax Computer-Use MCP）；Fable 5.2 是 Offline Set，"not directly comparable" |
| **全部内部测、单次** | PMPP-Hard | 所有模型都由 MiniMax 用 Claude Code 每题跑 1 次；没有出处引用 |
| **竞品分数取自别家页面** | Posttrain Bench v1.2 | Kimi 和 DeepSeek 的分数取自 Moonshot 官方模型页 |
| **M4 来源未写** | Terminal Bench 4.1、Terminal Bench Science | 后者原话 "Evaluation configurations vary by model" |
| **运行次数不一致** | Analog Design Bench | M4 每题 3 次，Fable 5.2 每题 1 次 |
| 第三方 | FrontierCode-AA 2.0（Artificial Analysis）、SWE-Marathon、NL2Repo-Pro、Vibe Code Bench、DesignArena、Agent Arena、Vals 系列、GDPx、Finance Agent v2、EMB、Tax Agent 等 | 由第三方统一测 |

训练中拿来监控的 DeepSWE v1.1 和 AutomationBench 不在 Table 2 里。

### 8.4 推理档位

Fig 28（p56）：从 low 到 max，Code++ +18.3 分、用 1.5 倍 token；OSWorld v2.1 +10.6 分、1.9 倍 token；Frontier Finance +7.4 分、5.7 倍 token（p57）。三个里有两个是内部评测（Code++ 自建，Frontier Finance 自家 judge）。

### 8.5 真实任务案例

**结论：§6.6 全是单次运行的个案展示，没有对照模型，没有重复次数；"专家要几天或几周"之类的人工对比是作者估计。**

**复合设计任务**（p57–60，Fig 29–31）—— 和游戏资产、视频方向最相关：

- 设计原则：以真实世界的参照物为锚，让后面的环节依赖前面的中间结果。
- Blender 石拱：跨度 5 m、拱心石厚 0.38 m（参数取自施工手册），动画演示拱架支撑、合拢、拆除。
- Jacquard 提花织机：200 针机构，80 张打孔卡驱动，浏览器里可以逐卡交互。
- FPS 游戏 "Grey Tide"（集装箱港口）：20 英尺箱 6.058 m、40 英尺箱 12.192 m；脚本化通关。
- Mont Blanc 滑雪模拟：IGN lidar + Copernicus 高程，10 m 网格；沿路线取 2,002 个点和 4 m 源网格比，中位绝对差 0.30 m、最大 14.1 m —— **这是整节唯一的量化核验**。
- Marina Bay 飞行片：OpenStreetMap 建筑轮廓，7 种视觉风格，75 秒连续镜头。
- 铁路转向架悬挂：同一个仿真同时驱动 Blender 动画和曲线图。
- ⚠️ 这些都是"写代码驱动 Blender、Three.js、渲染器"做出来的，不是生成模型。§7 承认：人和动物这类有机体的真实感和自然运动仍然困难，复杂动力学和多物体交互的物理不够准，游戏离 AAA 还很远（p65）。博客另外展示了 UE5 游戏、3,000+ 零件的机器狗等，报告里没有。

**密码分析**（p60–61，用内部 cyber checkpoint）：例如 SBC_VOLE 从单个签名恢复私钥（6 组参数都 0.06 s）；ARADI 单核实用密钥恢复从 5 轮推到 8 轮；TII McEliece 挑战解出 94 个实例（55 个此前无人解出），比之前纪录快 6,180–43,400 倍。都不影响已标准化或生产中的密码，发表前通知了原作者。

**仓库漏洞审计**（p61，自建，内部 cyber checkpoint）：10 个开源 repo，从 198 个历史 CVE 出发，用其它模型扫 24 轮、人工分诊，补到 556 个 ground truth。M4 单次运行定位并修复 48.2% 以上，F2 = 52.4%，3 次运行 70.9% 以上。⚠️ 只有 M4 一个模型的成绩；ground truth 是其它模型扫出来的，M4 发现的、不在 ground truth 里的真漏洞会被算成误报，报告没讨论。

**金融**（p62–63）：提出 Finance-Last-Exam benchmark，但**没给任何总分**，只有个案。例如 LBO：116 个文件、7,877 页的数据室，单次运行 158 次模型调用，产出 1,078 行、3,846 个公式的工作簿，独立重算 0 个公式错误。

**芯片与 EDA**（p63–64）：通过 MiniMax Code 实现 MSA 硬件加速器（ASAP7 7 nm PDK，FPGA 上 100 MHz 时序收敛，单层 32K 上下文 attention 136 μs）；再把 FPGA 和 GPU 装在同一台服务器上，其余层放在 GPU 上，跑开源的 **MiniMax-H3**（H3-Base，33.1B 参数的 DiT backbone）文生视频加音频 pipeline（BF16），生成一段 960×544、5.17 秒带立体声的视频（p64）。哪些层放在 FPGA 上，报告没细说。

---

## 9. 局限与安全：报告和博客说的不一样

**§7 列的 8 条局限**（p64–65）：预训练还有很大扩展空间、专业领域语料有缺口；mid-training 数据规模有限；coding 与闭源前沿有差距；推理档位和 token 消耗与任务需求不匹配，产物和模型对产物的描述不一致（会说过头）；电脑操作在 benchmark 上分高但实际比人手动还慢，Windows 上会和用户抢键鼠和窗口焦点；代码驱动设计在有机体、物理、AAA 级规模上不行；科学任务训练还在早期；合并时 teacher 之间有冲突，合并后不总能达到专家水平。

**安全**：

| | 报告 | 主博客 |
|---|---|---|
| 安全章节 | 没有单独章节，没有红队、危险能力评估、拒答率 | — |
| 网络安全能力 | 只有脚注："internal cybersecurity checkpoint of M4 rather than the publicly released version"（p60） | 开发中观察到三类能力：攻破多个同行评审过的现代密码方案；在 RL 和评测中发现大量未知高危漏洞；**串联多个漏洞逃出沙箱、拿到宿主机权限，并对公司基础设施发起攻击**。因此加固了自己的基础设施 |
| 公开版本 | 只说 "open-weight" | "we have attenuated certain cybersecurity capabilities in the publicly released general-purpose version"，另向合规安全机构提供 Cyber edition |
| 开源时间 | — | 内部和第三方安全评估完成后，几周内开源权重 |

报告没回答的问题：Table 2 是在削弱前还是削弱后的 checkpoint 上测的？削弱用的什么方法（RL、MOPD 时去掉 cyber 专家，还是别的）？削弱对其它能力有没有影响？

---

## 10. 争议与权衡

§1 的七个折扣之外，下面是报告内部、报告与博客之间的不一致：

| 项目 | 报告 | 博客 / README / MFlashKV |
|---|---|---|
| RL 算力 | 预训练的 21%（p3, p30） | 20%（主博客） |
| 参数量 | 2.74T（p1）；Fig 1 写 2.7T；"3T-class"（p29）、"3T-parameter"（p48） | 2.74T（主博客）；"3T parameters"（Forge 博客） |
| 专家数 | Table 1：28 个，"7+ domains"；单个 MOPD 实验 > 40 个（p48） | "28 distinct domains"（主博客）；40+，28 是最终集合（Forge 博客） |
| MOPD 效果 | §6："matches or slightly exceeds"、"near-zero capability loss"；§7："does not always match" | Forge 博客："specialist parity" |
| 共享 ViT 提速 | +4.6%（p53） | 5%–10%（Forge 博客） |
| AFlow 规模 | "thousands of … sessions"（p53） | "millions of sandboxes"（Forge 博客） |
| Code Arena | 正文 "human votes"（p55）；附录 M4 用 AutoEval（p76） | — |
| 稀疏注意力时间线 | "sparse attention from scratch at a 24K"（p3） | lookahead 和 Softmax Pool 是中途续训打开的（FK p15, p26） |
| 预训练长度 | 24K（p3, p27） | FK Table 4 用 "early 32K pre-training checkpoint" |
| Fig 13 图例 | "ranks 1–15"（p26） | 正文和图本身都是 ranks 1–7（8 卡 TP） |
| Fig 13 公式引用 | 写 "(Eq. 7)" | lookahead 是 Eq.6，Eq.7 是 ViT 3D RoPE |
| Eq.20 的 s | 没定义 | 反推为 8（每请求每步验证的 token 数） |
| Fig 1a 与 Table 2 | "Finance Agent v2.1"、DS Agent Arena 1108 | Table 2："Finance Agent v2"、1104 |
| 开源状态 | "open-weight"（p1） | README："will release the weights soon" |

**缺失的超参**（影响复现）：词表大小、dense 层 FFN 大小、local block 个数、路由缩放 γ、aux loss 系数、bias 更新上限、FP4 block 大小和格式、预训练 token 数和 batch、CISPO 的 c 和 G、MOPD 的 c_A、RL 和 MOPD 的 LR 和步数、推理档位惩罚的全部系数、AdamW ε（只有博客给了 1e-7）、staged horizon 的长度（只有博客给了 32K）。

**缺失的消融**：CISPO vs GRPO/PPO；FP4 RL vs BF16 RL 的最终质量；有无 KL 约束；SFT checkpoint（RL 起点）在 Table 2 上的成绩（博客说 RL 相对 SFT baseline "substantially raised the upper bound"，没给表）；mid-training 加 agent 轨迹的作用；MSynth 和 Mill 的任务量、通过率、误判率改善；block-wise expert choice、自研 Newton–Schulz 系数、QAT 的效果。

**值得肯定**：§3.1 的 roofline 和 IO 推导完整，可以自己代数核对；FP4 index 72 B/token/层、1M 时 4.78 GiB 等数字在 M4 和 MFlashKV 之间能互相印证；MFlashKV 把不训练时的退化（MK 低到 32.8）如实列出，说明 lookahead 和压缩不是免费午餐；失败经验（长度惩罚被 hack、Muon β、FP4 吃掉小更新、AdamW ε）写得具体，可直接借鉴。

---

## 11. 对游戏资产和视频生成方向的参考价值

以下是我的推断，不是报告的结论。

1. **"多专家 RL → on-policy 蒸馏合并"可以作为生成模型后训练的模板。** [SenseNova-U1.5](../../multimodal/sensenova_u15/analysis.md) 已经在 flow matching 上做了 4 专家 RL → OPD，也是按样本的能力标签路由到对应 teacher，和 M4 的 MOPD 同构。如果我们要同时优化多类资产（角色、道具、场景）或多种风格，可以考虑分开训 RL 专家，再用 on-policy 蒸馏合并，而不是做 LoRA 或权重合并。M4 给的两条经验可以直接带过去：teacher 按样本路由而不是按 token 混合；专家在 student 陌生的状态上打分不可靠，先在短前缀（diffusion 里可能对应高噪声段或少步数）上蒸馏。
2. **Mill 检验 verifier 的做法可以用来检验 reward。** 做资产生成 RL 时，自动打分器（美学模型、规则检查、VLM judge）本身也会误判。M4 的思路是：造一批"只违反一条要求"的反例（应该被拒）和独立的正例（应该被接受），先检验打分器，再用它训练。
3. **代码驱动 3D 的边界。** M4 的设计案例都是写代码驱动 Blender 或 Three.js：机械结构、建筑、地形、硬表面这类有参数、有物理参照的对象做得出来；§7 承认有机体（人、动物）的真实感和运动、复杂物理、AAA 规模都不行（p65）。角色类资产仍需要生成模型。
4. **稀疏注意力的可迁移点有限。** lookahead 是为了在 decode 时藏住读取延迟，视频 DiT 是双向注意力、计算受限，用处不大。可以参考的是 index key 的压缩方式：不训练时，可学习的 softmax pooling 比均匀平均池化好很多（FK Table 4：MK 53.2 vs 28.2）。[Sink-Sparse Hybrid](../../inference_acceleration/sink_sparse_hybrid/analysis.md) 的粗分支就是均值池化 key，换成可学习 pooling 可能更好 —— 但 FK 的结果来自 LLM 检索任务，视频上需要自己验证。
5. **FP4/FP8 下做 RL 的坑。** 如果我们在低精度下对 DiT 做 RL 微调：学习率小时，单步更新可能小于量化格，量化后权重根本不变；M4 的解法是随机舍入，或从高精度 master weight 初始化。

---

## 12. 一句话总结

**MiniMax-M4 是一份"系统工程大于算法新意"的报告：2.74T/66B 的 MoE 配 MSA2（128 个 query head 共享 1 个 KV 向量、16-token 块、4× 压缩 indexer、提前 2 层选块），让每 token 的 KV 只有上一代的 1/4、能放进 SSD；post-training 先并行训 28 个领域 RL 专家（CISPO、FP4、无 KL），再用"专家 log-prob − rollout log-prob"当 advantage 的 MOPD 合成一个模型。** ⚠️ 但：权重、代码、LICENSE 都还没发；30 个 benchmark 里 27 个开源第一、0 个全场第一，coding 比闭源前沿差 15–36 分，有几项用了自建题、自家 judge、和竞品不同的评法；MSA2 没有任何质量消融，Fig 1b 的跨硬件对比条件不明；MOPD "追平专家" 只有 3 条曲线，ProgramBench 终点读图还低于专家，§7 又自己承认合并后不总能追平；"RL 只花 21% 预训练算力"的分母没给。📌 真正可借鉴的是"选块时机进入模型设计"的模型–系统联合设计、极简的多教师 on-policy 蒸馏配方、Mill 检验 verifier 的方法，以及一串写得很具体的训练失败经验。

---

## 13. 在仓库图谱里的位置

| | 关系 |
|---|---|
| **[OPD → RL 还是 RL → OPD](../opd_then_rl/analysis.md)** | 📌 那篇主张先 OPD 再 RL；M4 是 **RL（28 个专家）→ OPD（合并）**，顺序相反，目的也不同：M4 的 OPD 用来把多个专家合成一个模型。工业级的第二个"RL → OPD"例子（第一个是 SenseNova-U1.5） |
| **[Decoupling KL](../decoupling_kl/analysis.md)** | 用那篇的坐标读：M4 的 MOPD 是"student 前缀 + reverse KL 单样本估计"那一格；只用采样 token、不要全词表，再加 IS 权重和截断 |
| [SenseNova-U1.5](../../multimodal/sensenova_u15/analysis.md) | 扩散侧的同构：4 个 RL 专家 → 按能力标签路由的 on-policy 蒸馏。M4 是 LLM 侧、28 个专家、3T 规模的版本 |
| [GKD](../gkd/analysis.md)、[Thinking Machines OPD 博客](../on_policy_distillation/blog_zh.md) | OPD 的源头。M4 引了 GKD，没引 Thinking Machines 博客 |
| [OPDVR](../opdvr/analysis.md)、[OPSA](../opsa/analysis.md)、[OPSD](../opsd/analysis.md) | OPD 簇的其它变体。M4 的基础配方**明确不混 outcome reward**（OPDVR 混了）；Forge 博客说 top-k logit、advantage 归一化等额外技巧"收益有限"，但没给数据 |
| **[Veda](../../inference_acceleration/veda/analysis.md)**、**[Sink-Sparse Hybrid](../../inference_acceleration/sink_sparse_hybrid/analysis.md)** | 视频 DiT 侧的"粗选块 + 精算"稀疏注意力。M4 的 MSA2 是 LLM decode 侧的版本：indexer 训练出来、按 16-token 块选、sink 和 local 块永远入选；index key 用可学习 softmax pooling，而 Sink-Sparse Hybrid 的粗分支用均值 key |
| **[AnchorKV](../../inference_acceleration/anchorkv/analysis.md)** | LLM KV cache 的两条路：AnchorKV 压缩 KV 本身；M4 / MFlashKV 不压缩，而是靠稀疏注意力只读一小部分，把完整 KV 挪到 SSD |
| [MoLT](../molt/analysis.md) | 同为 LLM 架构笔记。MoLT 在 loop 之间传 KV，M4 在层之间提前传选块信息（lookahead），两者都在利用"浅层状态和深层需求高度相关" |
| [VibeVideoAgent](../../video_generation/vibe_video_agent/analysis.md) | 代码驱动视频生成（agent 写 Canvas、Manim、Blender 等渲染程序出视频）的 agent 框架。M4 的 Design & Artifacts 专家里有 code-to-video，§6.6.1 的 Marina Bay 飞行片、转向架动画就是这一范式；M4 是在模型侧用 RL 训这项能力，VibeVideoAgent 不训练、在 agent 侧补感知检查 |
| [H3 Streaming VAE](../../inference_acceleration/h3_streaming_vae/analysis.md)、[H3-World](../../world_model/h3world/analysis.md) | M4 §6.6.5 用 FPGA + GPU 异构跑了 MiniMax-H3（33.1B DiT）的文生视频 + 音频 pipeline；这两篇是基于 H3 的视频侧工作 |

⚠️ **仓库缺口**：MiniMax-M1（CISPO 的出处）、上一代 MSA、MSA2 报告、DeepSeek-V3.2 / V4 的稀疏注意力、Muon / Moonlight、MOPD 原论文（Ma et al. 2026）、MiMo-V2-Flash 都还没有笔记。

---

## Q&A

（暂无）
