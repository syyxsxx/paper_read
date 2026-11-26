# Agentic LongLive: Asynchronous Agentic Memory for Long Video Generation

**论文**: Agentic LongLive: Asynchronous Agentic Memory for Long Video Generation  
**作者**: Shaoteng Liu, Shuai Yang, Wei Huang, Luozhou Wang, Song Han, Yukang Chen  
**机构**: NVIDIA · MIT · CUHK  
**时间**: 2026-11-25（arXiv 提交）  
**链接**: [arXiv:2611.34907](https://arxiv.org/abs/2611.34907) · [项目页](https://nvlabs.github.io/LongLive/Agentic-LongLive/) · [GitHub](https://github.com/NVlabs/LongLive/tree/main/Agentic-LongLive)  
**基础生成器**: LongLive-2.0（Wan2.2-TI2V-5B + AR + 4步）/ LongLive-H3（MiniMax-H3 DMD）/ FastH3-Omni（MiniMax-H3 8步）

---

## 1. 一句话定位

实时 AR 视频生成器缺乏跨镜头记忆：人物容貌、服装、场景在长故事里会漂移。Agentic LongLive 给生成器接上一个**异步记忆 Agent**：Agent 在专用 GPU 上提前一镜次运行，只读已知 prompt、不读生成视频（开环），把文本状态 + 合成图像预填进生成器的 Attention Sink，让视频从不等待记忆——主角一致性从 2 分钟延伸到 **14+ 分钟**，生成速度仍保持实时（B200 上 34.3–34.7 FPS > 24 FPS 目标）。

![Fig 1: Teaser](./figures/fig1_teaser.png)

> **Fig 1 逐段解读**：
>
> **(左侧时序图)**——40 镜次故事（组装显卡）的 shot 11–15 窗口（视频时间 1:20–1:52）。四行从上到下：
> - **VIDEO**：实时流式播放，"stall 0.00 s"（从不等待），shot 14 正在渲染（played+denoising），shot 15 pending
> - **PROMPTS**：p11"Lifts the heatsink"→p12"Screws it down"→…→p15 hidden（未到）
> - **AGENT**（独立 GPU）：每镜完成 plan→draw→check→redraw 循环；shot 14 时 Agent 读 p14 并准备 p15 的记忆，p15 到来时立即可用
> - **MEMORY**：记录失败/修正过程（wrong view angle→board v8→fin stack too early→camera too high 等多次 redraw）
>
> **(右侧条形图)**——Consistent length（2 min vs 14+ min）和 Speed（LongLive-2.0：34.1→34.3 FPS；LongLive-H3：38.4→34.7 FPS），加了 Agent 后速度几乎无损，一致性提升 7× 以上。

---

## 2. 要解决的问题

实时 AR 视频生成器（LongLive 系列）的记忆局限于 KV cache：
- **Sink**：前几帧（固定）+ 少量 sink 位置
- **短窗口**：最近几个 chunk，更早内容被遗忘

这导致在长故事中：
- 人物外貌随时间漂移（蓝衬衫→白衬衫，双胞胎效应）
- 换场后角色身份消失
- 重访同一地点时场景不一致

现有离线 Agent 系统（如 StoryEngine）需要提前读全部剧本、逐镜规划、可重生成失败镜次，但实时场景有四个硬约束：
- **C1**：未来不可知（prompt 随镜次揭示）
- **C2**：无长度限制（GPU 显存不能随时间增长）
- **C3**：记忆构建必须完全隐藏在生成后台（视频不能等待）
- **C4**：已播放镜次不可修改

---

## 3. 核心架构

![Fig 2: System overview](./figures/fig2_system.png)

> **Fig 2 逐段解读**（LongLive-2.0 on 6 H100s）：
>
> **(顶部 AGENT 行，4 GPU)**：收到 p_{i-1} 后立即 plan → 生成 entities → 合成 G（全局图）和 M_i v0（镜次记忆图） → route（VLM 选场景路由）→ prefill（VAE 编码为 Sink K/V） → v2 版本在 M_i 生成后覆盖 v1（若通过 check）
>
> **(中部 AR DIFFUSION 行，2 GPU)**：DiT 1→8 步去噪 + VAE 解码，始终使用"最新已预填"的 Sink K/V（v2 若来得及则用，否则保持 v0）
>
> **(底部 DISPLAY 行)**：shot i-1 播放中，shot i 解码推流。等待时间 "wait 0.00 s"——5 of 6 GPU busy "now"，生成器从不空转等 Agent

### 3.1 异步记忆流 (Asynchronous Memory)

关键设计：**Agent 比生成器超前一镜次运行**。

```
shot i-1 生成中
  └── Agent: 收到 p_{i-1} → plan + draw G/M_i v0 → check → redraw → v1/v2
              (同步提交 v0；有时间则 redraw 更好版本，仅当通过 check 时替换)
shot i 开始时
  └── DiT 在 p_i 到来时立即切换到最新可用的 Sink K/V（v0/v1/v2 中最新完成版）
```

**开环（Open Loop）**：Agent 只读 prompts，不读生成视频 → 视频错误不写回记忆，错误不累积。

**数据流单向**：Agent ranks → prefill worker → DiT；DiT 不向 Agent 反馈。

### 3.2 双层记忆（Two-Layer Memory）

![Fig 3: Two-layer memory](./figures/fig3_memory.png)

> **Fig 3 逐段解读**（i=8，故事从阳光野餐转为雨天散步）：
>
> **(a) 实体记忆库（Entity Memory Bank)**：每个实体（角色 Leo、Mochi；道具 blanket、umbrella；场景 places）各有一系列图像，标注是哪个 prompt 引入/修改（@p1/@p4/@p6/@p8）。Agent 在每个 prompt 后更新相关实体。
>
> **(b) 记忆图像（Memory Images)**：从实体库合成两张图：
> - **G（全局图）**：只含主角 + 长期关键道具，纯白背景（前景），永久存为全局 Sink；Leo 变装后（黑 T 恤）G 随之更新
> - **M_i（镜次记忆）**：当前场景 + 该场景的活跃实体（此处 i=8 包含 Mochi + umbrella + street）；按场景滚动
>
> **(c) Sink 注入（Sink Injection)**：KV 窗口布局：
> - shot i：[G, M_{i-2}, M_{i-1}, p_i, recent chunks]
> - shot i+1 same place：保留 M_i，注入新 M_i
> - shot i+1 revisit：注入该地点最新 M（M_loc）
> - shot i+1 new place：只留 G，M 全部丢弃

**Layer 1 — 实体记忆（文本 + 图像）**：
- 每个人/物/场景有文本状态（"Leo: black T-shirt, shaved since shot 34"）+ 图像序列
- 只在 prompt 改变时更新图像（C4：final C1 决策）
- 实体卡片（Entity Cards）：每当 prompt 中出现已知实体名，Agent 把该实体的文本描述 + 状态追加在 prompt 后面（whole-word 字符串匹配）

**Layer 2 — 记忆图像（G 和 M）**：
- G（global image）：主角 + 关键道具，正面工作室背景，最多 ≤3 个实体
- M_i（shot memory）：当前场景 + 场景内所有活跃实体，最多 ≤4 个实体
- **合成而非重绘**：从实体库的图像拼合，保持视觉一致；不从文本描述重新生成
- 通过冻结 VAE 编码为 Sink K/V 注入，不引入新参数

### 3.3 场景路由（Scene Routing）

每个新 prompt 到来时，VLM 读已绘制的场景 + 名称描述，从三种选项中选：
- **same place**：保持当前 M，继续；
- **revisit**：召回该地点最新 M（M_loc）；
- **new place**：只留 G，M 两个位置都丢弃

这是唯一在关键路径（critical path）上的 Agent 模型调用；其他 plan/draw/check 操作都可以隐藏在上一镜的生成时间内。

---

## 4. 学习什么时候记忆（RL 规划器）

### 4.1 问题

记忆槽有限（G ≤3，M ≤4）且下一个 prompt 未知（C1）。Agent 必须决策：在有限槽位里放哪些实体最有价值？

### 4.2 LoRA 规划器

用 Qwen3-8B + LoRA（仅 LLM 训练，图像/视频/VAE/judge 模型全冻结）训练规划策略。

**状态和动作**：
- 输入：实体库文本 + 最近 4 个 prompt + 槽位预算
- 输出（JSON）：实体文本状态更新 + 绘制 prompt（G 成员 ≤3，M 成员 ≤4）+ Sink 标题

**后见奖励（Hindsight Reward）**，Eq. (2)：

$$
r = 0.35 \cdot r_\text{text} + 0.30 \cdot r_\text{img} + 0.15 \cdot r_\text{prec} + 0.05 \cdot r_\text{ret} - r_\text{pen}
$$

| 子奖励 | 内容 |
|--------|------|
| `r_text` | LLM judge 检查后续镜次所需的持久状态是否正确记住（文本） |
| `r_img` | VLM 检查下一镜活跃实体是否在 G/M 中可辨认 |
| `r_prec` | 奖励精确保留的事实 |
| `r_ret` | 奖励被召回的事实 |
| `r_pen` | 惩罚：槽位过大、错误事实、过长输出 |

**图像项权重来自视频结果**：在真实视频（非 RL 循环）上回归 → 实体出现在 G 和最新 M 的贡献大致相同，缺席 M 成员每人小扣分 → 记忆槽的价值由对下游视频质量的贡献决定。

**训练**：56 个生成故事在线训练，rejection-sampling fine-tuning 热启动，GRPO 每镜次为一个 decision 进行优化（附录 D）。

---

## 5. 关键实验结果

### 5.1 主结果（Table 1，LongStory-Online，857 镜次）

| 方法 | State | Identity | Same prot. | Location | Revisit | Imaging | Artifacts↓ |
|------|-------|----------|-----------|---------|---------|---------|------------|
| *Wan2.1 实时模型* | | | | | | | |
| Causal-Forcing | 27.6 | 59.8 | 20.8 | 60.4 | 11.7 | 0.715 | 7.1 |
| Self-Forcing | 33.1 | 50.3 | 12.0 | 10.6 | 4.0 | 0.594 | 83.4 |
| CausVid | 23.3 | 41.2 | 17.5 | 33.1 | 7.4 | 0.713 | 19.0 |
| Rolling Forcing | 30.4 | 58.3 | 25.3 | 33.1 | 17.7 | 0.748 | 13.5 |
| LongLive-2.0（内置记忆） | 38.2 | 44.1 | 18.1 | 68.8 | 15.0 | 0.667 | 6.4 |
| **Ours（完整系统）** | **64.5** | **89.0** | **46.8** | **98.0** | **55.4** | 0.729 | **6.0** |
| *MiniMax-H3 few-step* | | | | | | | |
| RAVEN（独立镜次） | 36.1 | 61.0 | 24.5 | 84.9 | 26.5 | 0.700 | 0.5 |
| + KV 跨镜 | 38.7 | 91.2 | 47.8 | 25.9 | 15.9 | 0.698 | 9.4 |
| **Ours（RAVEN + Agent）** | **63.3** | **98.0** | **70.1** | **89.1** | **47.4** | **0.753** | **3.0** |
| LongLive-H3（独立） | 35.0 | 58.2 | 20.9 | 85.6 | 24.8 | 0.676 | 0.9 |
| + KV 跨镜 | 29.7 | 76.0 | 29.3 | 20.3 | 11.0 | 0.676 | 11.6 |
| **Ours（LongLive-H3 + Agent）** | **61.1** | **96.8** | **62.6** | **87.5** | **42.9** | **0.740** | **5.0** |

📌 核心结论：
- **State +26.3pp**（38.2→64.5）：记忆状态精度大幅提升
- **Identity +44.9pp**（44.1→89.0）：主角身份一致性提升最显著
- **Revisit +40.4pp**（15.0→55.4）：重访一致性翻 3.7 倍
- **Imaging 质量**：0.667→0.729，提升且保持稳定（不随故事长度衰减）
- **Artifacts 不恶化**：6.4→6.0，记忆引用不引入额外伪影

### 5.2 速度（Table 2）

| 方法 | FPS | Wait (s) | Overhead | GPUs (DiT/aux/agent) |
|------|-----|----------|---------|----------------------|
| LongLive-2.0 release（H100） | 16.0 | 0.00 | — | 1/1/0 |
| + 同步 Agent | 10.0 | 9.40 | +60.4% | 1/2/3 |
| **Ours（async）** | **15.9** | **0.00** | **+0.9%** | 1/2/3 |
| LongLive-2.0 faster kernels（8×B200） | 34.1 | 0.00 | — | 1/1/0 |
| **Ours（faster kernels）** | **34.3** | **0.00** | **−0.7%** | 1/2/3 |
| LongLive-H3（4+1+3×B200） | 34.7 | 0.00 | +10.4% | 4/1/3 |

📌 同步 Agent（先等 Agent 完成再生成）等待 9.4 秒/镜次，实时性完全破坏（+60.4% 时间）。**异步 Agent 仅 +0.9% 时间开销，视频从不等待**。

### 5.3 定性对比

![Fig 5: Qualitative comparison](./figures/fig5_qualitative.png)

> **Fig 5 逐段解读**（48 镜次家庭参观，10.5 秒/镜，主角穿白衬衫→换成黑 T 恤→剃须，以后 prompt 不再重申这些变化）：
>
> 四行从上到下：**Rolling Forcing**（实时 Wan，无记忆）/ **LongLive-2.0（内置记忆）** / **Ours（完整系统）** / **Our memory（G 或 M 图像）**
>
> - shot 9（厨房）：Rolling Forcing 仍是白衬衫+还在阳台；LongLive-2.0 换成蓝衬衫（失忆白→蓝漂移）；Ours 保持白衬衫（来自 G）
> - shot 23（餐厅检查污渍）：Rolling Forcing 灰衬衫还在阳台；LongLive-2.0 也跑偏；Ours 污渍保留（stain kept）
> - shot 28（洗衣间）：LongLive-2.0 "black shirt lost"，换成白色；Ours 黑 T 恤正确
> - shot 37（游戏室）：Rolling Forcing 白衬衫又回来；LongLive-2.0 "a different man"（完全失去身份）；Ours 保持黑 T 恤+已剃须
> - shot 46（健身房）：Rolling Forcing/LongLive-2.0 外观混乱；Ours 保持黑 T 恤+已剃须

### 5.4 消融（Table 3，记忆设计）

| 设计 | State | Identity | Location | Revisit |
|------|-------|----------|---------|---------|
| LongLive-2.0 内置 | 38.2 | 44.1 | 68.8 | 15.0 |
| 图像记忆 + 35B 规划器 | 47.0 | 62.7 | 96.4 | 41.1 |
| — 仅静态身份图 | 38.8 | 49.8 | 86.8 | 19.5 |
| — 仅 G | 40.1 | 46.1 | 84.2 | 18.4 |
| — G + 最新 M | 45.6 | 57.9 | 96.0 | 41.0 |
| + 卡片（无图像） | 59.1 | 86.5 | 64.8 | 19.9 |
| + 图像 + 卡片 | 63.4 | 85.3 | 96.0 | 45.1 |
| RL 规划器（代替 35B） | 50.6 | 69.7 | 97.1 | 45.4 |
| **完整系统（RL + 命名实体卡）** | **64.5** | **89.0** | **98.0** | **55.4** |

关键发现：
- G 和 M 缺一不可：仅 G 场景识别差（84.2），仅静态图身份差（49.8）
- 实体卡（文本状态）和图像互补：卡片提升身份（86.5）但降低位置（64.8）；图像补位置；组合最优
- RL 规划器（8B）配合视频校准奖励，超越冻结的 35B 规划器（89.0 vs 69.7 identity）

---

## 6. LongStory-Online 基准

论文同时发布了新的评测基准 **LongStory-Online**：
- **25 个故事，857 镜次**，约 150 分钟视频
- 9 个手写故事（211 镜次）+ 16 个 LLM 设计的 Hard 故事（646 镜次）
- **在线协议**：每镜只看到自己的 prompt，不看后续，每镜生成一次；禁止回看和 best-of-N
- **评测指标**：VLM judge（Gemini 3.8 Flash）对比 4 帧视频和标注：State/Identity/Same protagonist/Location/Revisit + VBench 成像质量

相比 StoryEngine/StoryMem（离线，可看全脚本），实时协议对内置记忆的 LongLive-2.0 只达到 93% 的 StoryEngine 状态精度，但速度是后者的 1/47（每秒视频时间）。

---

## 7. 实现细节

```
生成器:
  LongLive-2.0 = Wan2.2-TI2V-5B, BF16, 4步, 10.5s/shot
  RAVEN / LongLive-H3 = MiniMax-H3 DMD (~0.7s chunks)
  FastH3-Omni = MiniMax-H3 8步蒸馏, 整镜次生成

规划器:
  RL trained: Qwen3-8B + LoRA (训练)
  Deployed 对比: Qwen3.6-35B-A3B (冻结, baseline)

图像绘制:
  FLUX.2-klein-4B (LongStory-Online)
  Gemini 3 Pro Image (网站 demo, 离线变体)

场景路由 / 检查:
  Qwen3.6-35B-A3B (VLM)

硬件:
  LongLive-2.0 完整系统: 6× H100 (DiT 1, aux 2, agent 3)
  LongLive-2.0 + faster kernels: 6× B200 (1/2/3)
  LongLive-H3: 8× B200 (4/1/3)
  FastH3-Omni: 8× B200 generator + 3× B200 agent (第二节点)

RL 训练:
  56 个生成故事在线训练
  Rejection-sampling fine-tuning 热启动 → GRPO 优化
  每镜次为一个 decision
```

---

## 8. 争议与权衡

**优势**
- **真正实时 + 无限长**：视频从不等待，GPU 显存恒定（C2/C3 同时满足），第一个在实时 video generator 上实现 LLM + 图像记忆
- **开环防错误传播**：Agent 不读生成视频，视频错误不写回记忆
- **RL 以视频质量为校准目标**：图像奖励通过真实视频结果回归，而非纯文本 judge

**局限/弱点**
- **需要额外 GPU**：LongLive-2.0 需要 3 块额外 GPU 给 Agent（1→6 总共），LongLive-H3 需要 4+1+3=8 块 B200——非消费端
- **LongLive-H3 有一个 C3 例外**：H3 文本放在序列头部，需在 prompt 到来后才能开始编码记忆图像，处于关键路径上（每镜次约 0.5–1.2s 延迟）；B200 更快内核将 shot 时长压到 5.5s，Agent 在 5.8s 完成，仅比 shot 晚 0.3s（但理论上零 stall）
- **FastH3-Omni 整镜次生成**（非 chunk）：整 8s 一次性完成，记忆图像以"时间前置帧"注入（无法像 AR 那样 chunk-by-chunk 更新）
- **改写 1×35B 规划器**：所有基准都对 RL 8B 以外提供一个并行 35B 规划器流（3 个种子），RL 只用 8B —— 本质上是以 8B RL 替换 35B 冻结，计算成本相当

---

## 9. 一句话总结

Agentic LongLive 把记忆 Agent 和实时 AR 视频生成器彻底解耦：Agent 在独立 GPU 上提前一镜次运行（异步），只读已知 prompt（开环），为每个人/物/场景维护文本状态 + 视觉图像，合成全局 G 和镜次 M 两张记忆图，通过辅助 GPU 预填进 Attention Sink；用 Qwen3-8B + GRPO + 视频校准奖励训练规划策略决定记忆什么；结果：在 LongStory-Online 基准上主角一致性从 44→89、State +26、Revisit +40，同时保持实时速度（B200 上 34.3–34.7 FPS，0.00s stall）。
