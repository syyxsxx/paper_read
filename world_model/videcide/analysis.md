# ViDecide: Teaching Video Diffusion Models to Reason and Plan Step by Step

**论文**: ViDecide: Teaching Video Diffusion Models to Reason and Plan Step by Step  
**作者**: Kaiwen Zhang\*, Yiming Gao\*, Zeqi Xiao, Xintao Wang, Pengfei Wan, Kun Gai, Xingang Pan  
**机构**: S-Lab, Nanyang Technological University; KlingAI Research; CUHK  
**时间**: 2026-11-19  
**链接**: [arXiv:2611.26389](https://arxiv.org/abs/2611.26389) · [项目页](https://kevin-thu.github.io/ViDecide/) · [GitHub](https://github.com/Kevin-thu/ViDecide)

---

## 1. 一句话定位

把视频扩散模型从"生成定长剪辑"改造成"逐步做因果决策"：每次推理只生成当前状态转移片段（K 帧），用视觉 EOS 帧自适应决定何时停止，配合决策聚焦训练计划和事后矫正微调（CFT），将多步视觉推理/规划的平均严格成功率从 23.3% 提升至 83.8%。

![Fig 1: Teaser](./figures/fig1_teaser.png)

> **Fig 1 逐段解读**：
>
> **(左侧 Blocks World — RoboTwin-Plan)**：Seedance 2.5 在积木操作任务上幻觉性地同时抬起两块积木（橙色违规框）；ViDecide（Ours）逐步移动、最终达到目标状态（绿色 EOS 框✓）。
>
> **(左侧 Snake — VBVR-MultiStep)**：VBVR-Pro-RLVR 让蛇在未吃食物时身体分叉（橙色违规框 ✗）；ViDecide 正确地逐步成长、到达目标后停止（绿色 EOS 框✓）。
>
> **(右侧 Strict success rate 折线图)**：x 轴为四个逐步叠加的设计（Standard SFT → +Causal Gen. → +Decision-focused → +CFT），y 轴为四个 benchmark 的严格成功率。ViDecide 通过三个核心设计从 0.8% 单调提升到 90.8%（Sokoban），平均从 23.3% → 83.8%。

---

## 2. 要解决的问题

现有视频扩散模型在多步推理/规划任务中的失败模式：

| 失败原因 | 现象 |
|---------|------|
| **并行生成定长剪辑** | 忽略状态间因果顺序；固定长度无法适应推理步数 |
| **训练侧重低噪声** | 低噪声时 `x_t` 已可见外观 → 模型学重建而非推理；高噪声时目标被遮蔽 → 恰恰是需要推理的关键点 |
| **奖励作用于整个视频** | 只有少数错误步骤，但奖励罚整段 → 信号稀疏且嘈杂；无法精确纠正哪一步出错 |

这三个问题导致即使用大规模 RL（VBVR-Pro-RLVR）调优后，Snake 任务严格成功率仍接近 0%。

---

## 3. 与前作的关系

| 工作 | 路线 | ViDecide 的区别 |
|------|------|----------------|
| Self-Forcing / CausVid [63] | 因果视频 AR（帧级自回归）| 侧重生成质量；ViDecide 聚焦规则遵从的多步规划 |
| VideoRLVR [64], VBVR-Pro [53] | RL 视频推理 | 视频级奖励；ViDecide 把奖励降到决策级，用 CFT 替代 policy gradient |
| S2PD [21] | 串行→并行扩散，状态一致性 | 仍是固定长度；ViDecide 自适应终止 |
| HDR [38] | 层级扩散（关键帧→细节） | 也是固定长度生成范式 |
| OpenCoF [6] | 视频推理 chain-of-thought | 结构化推理链但非决策中心 |
| DiffusionNFT [62] | 决策级分支 RL | 标量奖励 + policy gradient；CFT 用成功续集替代 → 无需梯度估计 |

---

## 4. 核心方法

![Fig 2: Method overview](./figures/fig2_method.png)

> **Fig 2 逐段解读**：
>
> **(a) Causal generation with adaptive termination**：左侧"All steps decided at once"是传统并行生成（长度 T 预先固定，所有帧同时去噪）；右侧是 ViDecide 的因果方式：模型逐步生成片段 `X_i`，每步以前一帧为条件，直到生成视觉 EOS 帧（红边框 "EOS: stop"）自动停止。
>
> **(b) Decision-focused training schedule**：训练时 `t > 0.7` 的高噪声阶段原本只占 20%，通过偏移系数 `s=10` 把概率分配给高噪区域（20%→93%）。左列 `x_t`：低 t 时目标已可见（模型学重建）；高 t 时目标被遮蔽（模型必须从规则+历史推断下一步），这才是决策发生的地方。
>
> **(c) Corrective Fine-tuning (CFT)**：(1) 从当前模型采样失败轨迹 `τ⁻`，找到分叉步 d；(2) 从相同历史 `h_d` 重采样成功续集 `τ⁺`；(3) 在分叉处的噪声 `ε_d⁻` 上，用 flow-matching 训练模型预测成功决策 `X_d⁺`。效果：Before CFT 失败决策（push to corner）；After CFT 成功决策（step down，最终 Solved ✓）。

### 4.1 因果生成 + 视觉 EOS

模型以自回归方式生成视频：

$$
p_\theta(\mathbf{o}_{1:T}, \mathbf{e} \mid \mathbf{o}_0, c) = \prod_{i=1}^{N} p_\theta(\mathbf{X}_i \mid \mathbf{X}_{<i}, \mathbf{o}_0, c)
$$

其中 `X_i` 是第 i 步生成的 K 帧片段（游戏任务 K=1；机器人任务 K=8），`e` 是视觉 EOS 帧。每步基于已有帧（clean causal context）生成，完全遵循时序依赖。

**视觉 EOS**：在专家视频末尾拼接 4 帧重复最终状态（红色边框），作为训练 target。推理时，当生成帧的边框红色像素 ≥70% 时停止。无需单独终止预测器——终止信号直接从视觉内容中涌现。

### 4.2 决策聚焦训练计划

标准 flow-matching 噪声时间步 `t ~ p(t)` 在低 t 区域（重建）集中大量训练。ViDecide 引入偏移分布 `p_DF(t)`，用变换：

$$
t = \frac{s \cdot t'}{1 + (s-1) t'}, \quad t' \sim p(t), \quad s > 1
$$

等价地：`logit t = logit t' + log s`，更大的 `s` 把质量向 t=1 偏移。训练损失：

$$
\mathcal{L}_\text{DF} = \mathbb{E}_{i,t_i,\epsilon_i}\!\left[\left\|v_\theta(\tilde{\mathbf{X}}_i, t_i; \mathbf{h}_i) - (\epsilon_i - \mathbf{X}_i)\right\|_2^2\right]
$$

其中 `h_i = (X_{<i}, o_0, c)` 是因果上下文。各步独立采样 `t_i ~ p_DF(t)`，同一视频的不同步可以有不同噪声级别。

消融结果（s=1 是无偏移的原始分布，s=5 是 Wan2.2 默认）：

| shift s | FlowFree | Sokoban | VBVR-MultiStep | RoboTwin-Plan |
|---------|----------|---------|----------------|---------------|
| s=1 | 46.8 | 68.4 | 44.0 | 2.6 |
| s=5 | 73.5 | 79.6 | 70.3 | 33.3 |
| **s=10** | **77.9** | **83.0** | **74.8** | **73.9** |

### 4.3 矫正微调（CFT）

CFT 解决 RL 的核心难题：视频级稀疏奖励下，很难把错误精确归因到某一步决策。

**流程**：

1. **收集失败轨迹**：用当前模型采样 `τ ∼ p_θ(·|o_0, c)`，取 `R(τ)=0`（失败）的轨迹 `τ⁻`
2. **找发散点 d**：`τ⁺` 与 `τ⁻` 分离的第一步（rule verifier 检测第一个违规步）
3. **重采样成功续集**：从发散前的相同历史 `h_d` 出发，重采样直到找到 `R(τ)=1` 的成功续集 `τ⁺`；`τ⁺` 在发散步 d 给出成功决策 `X_d⁺`
4. **噪声配对训练**：复用产生失败的初始噪声 `ε_d⁻`，训练模型在同一噪声下预测成功决策：

$$
\mathcal{L}_\text{corr} = \mathbb{E}_{t \sim q(t)}\!\left[\left\|v_\theta(\tilde{\mathbf{X}}_d^+, t; \mathbf{h}_d) - (\epsilon_d^- - \mathbf{X}_d^+)\right\|_2^2\right]
$$

其中 `q(t)` 额外加权 t=1（`X_d^+` 在分叉处从原始噪声生成 → 必须大幅修改分布）。

5. **后缀保留**：对 d 之后的帧 `X_i^+`（i>d），用决策聚焦损失保持整段轨迹能力：

$$
\mathcal{L}_\text{suffix} = \mathbb{E}_{i > d, t_i, \epsilon_i}\!\left[\left\|v_\theta(\tilde{\mathbf{X}}_i^+, t_i; \mathbf{h}_i^+) - (\epsilon_i - \mathbf{X}_i^+)\right\|_2^2\right]
$$

6. **总 CFT 损失**：`L_CFT = L_corr + L_suffix + λ·L_DF^exp`（混入少量专家视频防止遗忘）

**CFT vs 其他 RL 后训练（Table 5，Wan2.2-5B，FlowFree/Sokoban 均值）**：

| 方法 | FlowFree | FlowFree-Hard | Sokoban | Sokoban-Hard |
|------|---------|---------------|---------|--------------|
| SFT（起始点） | 77.9 | 44.8 | 83.0 | 50.0 |
| + Sample-level Flow-GRPO | 72.9 | 47.0 | 80.6 | 45.4 |
| + Sample-level DiffusionNFT | 79.5 | 43.0 | 80.5 | 45.6 |
| + Sample-level RFT | 83.2 | 50.2 | 90.1 | 61.6 |
| + Decision-level Flow-GRPO | 73.0 | 45.8 | 81.0 | 47.0 |
| + Decision-level DiffusionNFT | 73.8 | 43.2 | 80.5 | 46.0 |
| + Decision-level RFT | 80.1 | 52.0 | 89.8 | 73.8 |
| **+ CFT（ours）** | **84.4** | **52.0** | **90.8** | **78.2** |

📌 CFT 在 Hard 集上优势最大（Sokoban-Hard 78.2 vs 其余最优 73.8），因为 hard puzzles 的 self-generated failures 比专家修正更契合模型当前分布。

---

## 5. 关键实验结果

### 5.1 生成范式对比（Table 1，严格成功率 SSR %）

![Fig 3: Qualitative comparison](./figures/fig3_qualitative.png)

> **Fig 3 逐段解读**：每个任务展示 Bidirectional（固定长度双向）/ Chunk-wise（固定长块）/ Frame-wise（帧级因果，K=1，ViDecide）三行对比。
>
> - **VideoRLVR: Sokoban**：Bidirectional "extra box appears"（幻觉出新箱子）；Chunk-wise "agent duplicates"（agent 复制）；Frame-wise 正确推动箱子到目标 ✓
> - **VideoRLVR: FlowFree**：Bidirectional "color starts off its endpoint"；Chunk-wise "leaves a color unfinished"；Frame-wise 正确连接所有颜色 ✓
> - **VBVR-MultiStep: Tower of Hanoi**：Bidirectional "two disks merge"；Chunk-wise "disk vanishes"；Frame-wise 正确叠放 ✓
> - **RoboTwin-Plan: Color Sorting**：Bidirectional "block duplicates"+"arm dissolves"；Chunk-wise 机械臂穿透；Frame-wise 正确抓放 ✓

| 方法 | FlowFree | Sokoban | VBVR-MultiStep | RoboTwin-Plan | DiT-B FlowFree | DiT-B Sokoban |
|------|---------|---------|----------------|---------------|----------------|---------------|
| Bidirectional | 1.1 | 50.8 | 22.3 | 42.6 | 0.0 | 8.8 |
| HDR [38] | 11.6 | 45.9 | 24.0 | 63.9 | 0.4 | 10.3 |
| S2PD [21] | 68.1 | 75.7 | 64.5 | 62.9 | 41.2 | 56.4 |
| **Ours (K=8)** | 28.5 | 75.0 | 57.8 | **73.9** | 5.8 | 18.3 |
| **Ours (K=1)** | **77.9** | **83.0** | **74.8** | 70.1 | **58.6** | **73.8** |

📌 K=1 在抽象游戏（逐步离散决策）上更优；K=8 在机器人任务（单次操作对应多帧连续运动）上更优。S2PD 是最强固定长度 baseline，ViDecide 大幅超越。

### 5.2 分布外泛化（Table 7）

| 任务 | 方法 | 4盒(训练内) | 5盒(更大) | 9×9(更大) |
|------|------|-----------|----------|---------|
| Sokoban | Bidirectional | 0.0 | 2.0 | — |
| Sokoban | Ours (K=1) | 51.0 | 37.0 | — |
| Sokoban | + CFT | **74.0** | **54.0** | — |
| FlowFree | Ours (K=1) | 32.0 | — | 4.0 |
| FlowFree | + CFT | **38.0** | — | **14.0** |

模型在训练数据内最多 3 盒 Sokoban 和 8×8 FlowFree，CFT 在更大、未见的问题规模上显著优于无 CFT 的 SFT 模型。

### 5.3 多轮 CFT（Table 6）

| 设置 | FlowFree-Test | FlowFree-Hard | Sokoban-Test | Sokoban-Hard |
|------|--------------|---------------|-------------|-------------|
| CFT round 1 | 84.4 | 52.0 | 90.8 | 78.2 |
| + same data, round 1 | 84.5 | 53.0 | 90.7 | 76.4 |
| **+ round 2** | **86.2** | **57.6** | **92.4** | **80.2** |

在第一轮 CFT 失败样本上运行第二轮，在 Hard 集上持续提升（+5.6 FlowFree-Hard，+2.0 Sokoban-Hard）。同等步数更新第一轮数据几乎无增益——新收益来自新失败，而非更长训练。

---

## 6. 实现细节

```
backbone:        Wan2.2-5B（主要实验）+ DiT-B 从零训练（验证）
输入分辨率:      384×384 @16fps（Wan2.2-5B）/ 256×256（DiT-B）
段长 K:          K=1（游戏）/ K=8（机器人）
训练数据:        VideoRLVR 9500训/1000测（Maze/FlowFree/Sokoban），VBVR-MultiStep 5000训/100测，RoboTwin-Plan 10K训/700测
shift s:         s=10（所有任务）/ Wan2.2 默认 s=5（作为对照）
optimizer:       AdamW + cosine LR（peak 1e-5，10 epochs on VideoRLVR/RoboTwin, 5 epochs on VBVR）
CFT:             每轮收集失败 → 重采样成功续集 → 在失败噪声上训练；可迭代多轮
推理终止:        EOS 帧检测（红色边框像素 ≥70%），最大视频长 20s
NFE:             5 个去噪步骤
```

---

## 7. 争议与权衡

**优势**
- **决策精度**：把推理失败从"视频级幻觉"降到"决策级误差"，显著提升 SSR，且对未见规模有泛化
- **无 policy gradient**：CFT 完全基于流匹配回归，稳定收敛；Flow-GRPO/DiffusionNFT 在这些任务上帮助有限甚至负增益
- **轻量 post-training**：从 SFT 出发，CFT 只需少量失败/成功对，无需大规模 reward 模型
- **通用骨干**：DiT-B 从零验证表明这套框架不依赖 Wan2.2-5B 的预训练先验

**弱点/局限**
- **每任务单独训练**：目前每个 benchmark 是独立专家模型，不是通用推理视频模型
- **需要 rule verifier**：CFT 依赖明确的规则验证器确定失败/成功，不直接适用于奖励难以定义的开放任务
- **RoboTwin-Plan 较弱**（78.0% vs Sokoban 90.8%）：物理操作任务包含更多视觉细节，自动生成的修正样本有轻微视觉缺陷，降低了成功率
- **K=1 在机器人上弱于 K=8**：单帧决策忽略了操作的连续运动，说明最优的 K 是任务相关的

---

## 8. 一句话总结

ViDecide 把视频扩散模型从"生成定长剪辑"重新建模为"逐决策的因果生成"：视觉 EOS 实现自适应终止，决策聚焦训练计划（s=10 偏移）把训练集中到推理必须发生的高噪声时间步，CFT 把稀疏视频奖励转化为对失败决策的精确噪声级矫正；三个设计在四个 benchmark 上把平均严格成功率从 23.3% → 83.8%，并泛化到训练外的更大问题规模。

---

## Q&A

