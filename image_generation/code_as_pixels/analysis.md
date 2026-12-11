# Code as Pixels：像素空间代码编辑 × 冻结扩散模型

**arXiv**: [2612.17346](https://arxiv.org/abs/2612.17346)  
**作者**: Hongyang Du\*, Yunfei Xie\*, Cheng Wan, Xiaoyan Cong, Shihang Gui, Shitian Zhao, Vitor Guizilini, Chen Wei, Junjie Ye†, Yue Wang†  
**机构**: USC Physical Superintelligence Lab, Brown University, Rice University, Cornell University, Toyota Research Institute  
**时间**: 2026-12-10  
**关键词**: 无训练图像编辑、像素空间代码控制、扩散模型控制

---

## 1. 一句话定位

Code as Pixels（CaP）是一个**无需微调的训练-free 框架**：VLM coding agent 在像素空间用 Python 精确编辑图像，提取改动区域为 mask，再让**冻结的扩散模型只对 mask 内区域**做流匹配去噪——代码负责精确结构控制，扩散模型负责自然外观合成。在 14 个 benchmark 上达到开源 SOTA，单轮图像编辑超过 Nano-Banana-3 和 GPT-Image-2，10 轮多轮编辑成功率 96% vs 独立模型的 0%。

---

## 2. 核心主张与动机

### 2.1 现有方法的两个根本缺陷

**纯代码合成**（SVG/HTML/Python 渲染）：
- ✅ 精确控制文字、坐标、计数
- ❌ 缺乏自然图像先验，输出「平整贴上感」

**Prompt-level agent（re-prompt + resample）**：
- ✅ 视觉质量好（来自扩散模型）
- ❌ 每次重采样都对整张图去噪 → 文字/计数/布局仍靠文字描述，准确性差

**潜空间编辑方法（SDEdit / FlowEdit 等）**：
- ✅ 能做局部编辑
- ❌ 编辑在纠缠的 latent 空间，未编辑区域每次都要经过 encode-decode → **多轮编辑时背景累计漂移**

### 2.2 CaP 的核心洞察

**精确控制属于像素空间，而不是 latent 空间。**

把任务拆成两层：
1. **结构层（代码）**：写 Python 脚本精确操控像素（polygon mask、文字覆盖、颜色替换、物理状态变换）→ 产生 `I_edit`
2. **外观层（冻结扩散模型）**：只对 `I_in` 和 `I_edit` 的像素差异 mask 区域做去噪，未改区域**直接复制，永不经过 encode-decode 循环**

这样：
- 未编辑像素**完全不变**（零漂移），多轮编辑天然无累积误差
- 编辑区域享有扩散模型的自然照明/纹理先验
- 文字/计数/坐标/状态变化由代码执行，扩散模型只负责外观

---

## 3. 方法详解

### 3.1 像素空间代码编辑与 Mask 提取

给定输入图像 $I_\text{in}$ 和指令，VLM coding agent（GPT-6.2 Sol medium）写出 Python 脚本：

```python
# 示例：用大理石纹替换女性
def edit_image(img):
    w, h = img.size
    rgb = np.asarray(img, float)
    m = polygon_mask(pts, h, w)
    stone = shade_marble(rgb, m)
    return composite(rgb, stone, m)
```

脚本运行产生编辑草稿 $I_\text{edit}$，对 $|I_\text{in} - I_\text{edit}|$ 阈值化并膨胀，得到**羽化像素 mask** $m \in \{0,1\}^{H \times W}$。

**关键**：mask 来自像素差异，无需外部分割模型；未编辑区域 mask=0，对冻结模型完全不可见。

### 3.2 统一 Masked 流渲染

**流匹配中间预览**（Fig. 3）：设冻结流匹配模型速度网络 $v_\theta(x, \sigma, c)$，在噪声 schedule $[1 \to 0]$ 的中间步 $k$ 暂停，对当前 latent 做一步干净估计：

$$\hat{x}_0^{(k)} = x^{(k)} - \sigma_k v_\theta, \quad \hat{\epsilon}^{(k)} = x^{(k)} + (1 - \sigma_k) v_\theta$$

**统一编辑速度**：同一公式覆盖 SDEdit 到 FlowEdit 的连续谱：

$$v_\lambda = (1 - \lambda) v_\text{tar} + \lambda (v_\text{tar} - v_\text{src} + \epsilon - x_0^\text{src})$$

| $\lambda$ | 等价方法 | 效果 |
|-----------|---------|------|
| $\lambda = 0$ | SDEdit | 只跟 target velocity，允许大结构改变，来源保真度低 |
| $\lambda = 1$ | FlowEdit | 减去源漂移，保留精细纹理，限制结构变化幅度 |
| $\lambda \in (0,1)$ | CaP 自适应 | 每张图单独选择，平衡两者 |

**Masked 去噪**（Eq. 3-4）：每步去噪中，mask 外区域直接用 source latent 填充：

$$x_{\sigma_k} = m \odot \bigl((1-\beta)x_{\sigma_k}^\text{src} + \beta x_{\sigma_k}^\text{edit}\bigr) + (1-m) \odot x_{\sigma_k}^\text{src}$$

$\beta \in [0,1]$ 控制编辑区的 source 锚定强度；$\sigma = 0$ 时 decode $D(x_0)$ 并用羽化 mask 合成最终输出，**未编辑像素与 $I_\text{in}$ 完全一致**。

### 3.3 三任务统一（Closed-Loop Control）

相同的 pixel-code loop 覆盖三个任务，只差输入设置：

| 任务 | $I_\text{in}$ 设置 | $\lambda$ 设置 |
|------|-------------------|---------------|
| **文生图（T2I）** | 在第 $k$ 步暂停，解码 $I_\text{in} = D(\hat{x}_0^{(k)})$ | $\lambda = 0$ |
| **单轮编辑** | $I_\text{in}$ = 源图像，重新采样 $\epsilon$ | Agent 自适应 $\lambda \in [0,1]$ |
| **多轮编辑** | 上一轮输出作为下一轮 $I_\text{in}$ | 每轮自适应 |

**迭代视觉精化**（≤3 轮）：每次去噪后 agent 对比输出与 $I_\text{in}$ + 指令，选择四种动作之一：
1. **Early stopping**：输出已满足，保留最优帧
2. **Hyperparameter adjustment**：调整 $(\sigma_k, \lambda, \beta)$、guidance scale 等
3. **Program revision**：重写 Python 脚本，修正坐标/计数/几何
4. **Post-render refinement**：在最终渲染输出上再跑一遍局部 Python 编辑

---

## 4. 实验结果

### 4.1 文生图（T2I，Fig. 5）

四个冻结骨干（FLUX.1-dev、Qwen-Image、LongCat-Image、MiniMax-H3-Image）在 7 个 benchmark 上对比：

- Qwen-Image 平均从 **69.9 → 79.9**（+10），超越 Nano-Banana-Pro (76.4)、接近 GPT-Image-2 (81.3)
- 提升最大的子维度：计数（GenEval 2）、空间布局（WISE）、文字渲染（CVTG-2K）
- **仅靠中间步编辑**，无需重训任何权重

### 4.2 图像编辑（Table 1，20 模型 GEditBench v2）

| 模型 | Elo | Win% | Rank |
|------|-----|------|------|
| **CaP (MiniMax-H3, TTS)** | **1134.1** | **67.9** | **1** |
| Nano-Banana-3 | 1133.6 | 67.9 | 2 |
| Nano-Banana-2 | 1089.8 | 62.1 | 4 |
| GPT-Image-2 | 1085.4 | 64.8 | 3 |
| CaP (MiniMax-H3, 单次) | 1109.6 | 56.4 | 5 |
| LongCat-Image-Edit | 1017.9 | 52.1 | 11 |

RISEBench++ 上单次运行已达 42.0%（vs Nano-Banana-3 40.6%，GPT-Image-2 31.9%）；K=3 轮交叉家族验证后 **42.5%**，超越所有对比模型。

### 4.3 多轮编辑（Fig. 8）

| Benchmark | CaP | MT-Forcing | Nano-Banana-2 | Nano-Banana-3 | MiniMax-H3（独立） |
|-----------|-----|-----------|----------------|----------------|------------------|
| LME-Bench (10 轮) | **96%** | 83% | 92% | 86% | **0%** |
| MSE-Bench (5 轮) | **96%** | 90% | 89% | 88% | 34% |
| EdiVal-Bench (3 轮) | **40.0%** | 38.6% | 37.9% | 42.1% | 37.1% |

独立 MiniMax-H3 在 10 轮 LME-Bench 成功率 **0%**，CaP 包裹后 **96%**，根本原因是 latent encode-decode 累积漂移被彻底消除。

### 4.4 消融分析（Table 2，Qwen-Image）

| 配置 | $Q_{SC}$ | $Q_{PQ}$ | $Q_O$ | Hum. |
|------|---------|---------|-------|------|
| Code only | 6.38 | 6.68 | 6.06 | 3.31 |
| Fixed FlowEdit (λ=1) | 7.03 | 6.67 | 6.67 | 5.52 |
| Masked SDEdit (λ=0, σ=0.64) | 7.03 | 6.71 | 6.70 | 5.81 |
| **Adaptive CaP（mask, σ_k, λ）** | **7.22** | **6.91** | **6.89** | **6.37** |

代码 alone Human 分数仅 3.31（贴上感），加上 Diffusion 后达到 6.37，两者互补不可缺。

---

## 5. 与 Code2Video / VibeVideoAgent 的关系

| 维度 | CaP（本文）| SenseNova Code2Video | VibeVideoAgent |
|------|-----------|----------------------|----------------|
| **目标** | 图像生成/编辑 | 视频创作 | 代码驱动视频验证 |
| **扩散模型角色** | 核心渲染器（frozen）| 不涉及（optional工具） | 不直接涉及 |
| **代码作用** | 精确 pixel-level 结构控制 | 完整视频程序（全部渲染） | 验证闭环（感知原语） |
| **训练需求** | 无（全 frozen） | 需要 fine-tune（Qwen3.8-27B） | 无（VLM+本地工具） |
| **主要创新** | 像素差异 mask + unified velocity | 代码范式本身 | 感知上下文解耦 |

**CaP 的关键贡献**：它**不替换**扩散模型，而是用代码为 frozen 扩散模型提供精确的结构 prior——类似 ControlNet 的作用，但无需任何训练，完全在推理时完成。

---

## 6. Test-Time Scaling 特性

代码执行本质上是**可验证的**（agent 可以直接 inspect 编辑结果），因此 CaP 天然支持 test-time scaling：

- **Scaling compute**：同一冻结 MiniMax-H3，单次运行已超 Nano-Banana-3（1134.1 Elo），K=3 再 +24.5 Elo
- **Scaling coding ability**：GPT-6.2 Sol（medium）→ Claude Fable 5.2（extra high），GEditBench v2 几乎不变，但 source preservation 更优
- **缩放律**：感知和推理（VLM/agent 侧）vs 视觉保真度（扩散骨干侧）可以独立 scale，解耦两条升级路径

---

## 7. 局限与开放问题

**作者自述局限**：
1. **延迟**：每轮去噪后要查询 VLM 做 visual critique，多轮会增加 latency（early stopping 可缓解，平均 1.8 轮）
2. **视觉 Grounding 依赖**：复杂场景中 agent 的目标定位精度限制编辑准确性
3. **仅支持静态 2D 图像**：不支持视频和 3D 场景

**开放问题**：
- 蒸馏：把多轮轨迹（指令+Python+mask+超参）蒸馏进 VLM，实现单 pass 推理
- 扩展到视频（天然接口：每帧像素编辑 + 时序一致性 mask）
- 和条件生成方法（ControlNet、T2I-Adapter）的互补使用

---

## 8. 关键问题 Q&A

**Q: 中间步 $k$ 怎么选择？选错了会怎样？**  
A: 对 T2I，$k$ 决定了「暂停解码」时的噪声水平 $\sigma_k$——$k$ 越大（噪声更高），draft 质量越低但结构更灵活；$k$ 越小，draft 更清晰但难以覆盖大范围改动。Agent 在 closed-loop 中可以调整 $\sigma_k$（hyperparameter adjustment 动作），因此不完全依赖初始选择。对编辑任务 $k$ 相当于 SDEdit 的 noise level，agent 会根据编辑幅度自动调整。

**Q: 为什么 $v_\lambda$ 公式覆盖了 SDEdit 和 FlowEdit 两种极端？**  
A: FlowEdit 的核心思想是在 flow 路径上减去 source 漂移（$v_\text{src} - (\epsilon - x_0^\text{src})$）来保留 source 细节；SDEdit 则直接跟 target velocity，大范围改变但源信息少。CaP 的 $v_\lambda$ 把减法项乘以 $\lambda$，$\lambda=0$ → SDEdit，$\lambda=1$ → FlowEdit，$\lambda$ 由 agent 根据每张图的编辑类型选：结构性大改 → 小 $\lambda$，细节级微调 → 大 $\lambda$。

**Q: mask 是如何避免边缘接缝的？**  
A: 两个机制：① mask 是像素差异阈值化后**膨胀+羽化**的，边缘有渐变过渡带；② 合成时在 $\sigma=0$（完全去噪）后用羽化 mask 在像素空间合成输出（$I_\text{out} = m \odot D(x_0) + (1-m) \odot I_\text{in}$），羽化带自然混合两侧，防止硬边。

**Q: 多轮编辑为什么完全没有漂移？**  
A: 漂移来源于每轮把完整图像 encode → decode，VAE 在 latent 空间引入微小误差，10 轮后累积产生背景变色/模糊。CaP 只 encode/decode mask 内区域，mask 外直接复制 $I_\text{in}$（原始像素），所以 mask 外**严格不变**，零漂移。唯一不确定性在 mask 内区域（已明确被编辑）。

**Q: 编码能力（Coding LLM）的强弱对结果影响大吗？**  
A: 相对有限。论文实验（Appendix G.2）对比 GPT-6.2 Sol（medium）vs Claude Fable 5.2（extra high）：GEditBench v2 几乎不变，区别主要在 source preservation（更强的 coding agent 能更准确地控制 $\lambda$ 和局部操作）。**视觉 backbone 的强度影响更大**：FLUX.1-dev → MiniMax-H3 的提升远超换 LLM。
