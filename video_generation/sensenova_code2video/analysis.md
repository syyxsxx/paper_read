# SenseNova 6.8 Code2Video：代码驱动视频创作的开源先行者

**发布形式**: GitHub 模型发布（无 arXiv 论文）  
**仓库**: [OpenSenseNova/SenseNova-6.8-Code2Video](https://github.com/OpenSenseNova/SenseNova-6.8-Code2Video)  
**模型权重**: [sensenova/SenseNova-6.8-Code2Video](https://huggingface.co/sensenova/SenseNova-6.8-Code2Video)  
**发布者**: SenseNova（商汤科技旗下 AI 实验室）  
**时间**: 2026-12  
**主要贡献者**: Tiankuo Yao, Penghao Wu, Lewei Lu 等

---

## 1. 一句话定位

SenseNova 6.8 Code2Video 是**首个开源的代码驱动视频创作模型**：从 Qwen3.8-27B 微调而来，不生成视频帧，而是生成可执行渲染代码（HTML/Canvas、Remotion、Manim、FFmpeg、Blender Python 等），由代码渲染出视频——这是与扩散模型完全不同的技术路线（"Vibe Video 范式"）。

---

## 2. 核心主张与动机

### 2.1 Vibe Video 范式：为什么用代码？

传统视频生成（Wan、CogVideoX、Cosmos 等）是像素级扩散：给模型一段文字，它逐帧猜每个像素应该是什么颜色。这在自然视频（人脸、风景）上效果极好，但有根本性缺陷：

| 问题 | 扩散模型 | 代码驱动 |
|------|---------|---------|
| **修改精确性** | 重新采样，改一处动全局 | 每个元素有名字，只改一行代码 |
| **内容精确性** | 文字常乱码，数据会幻觉 | 文本排版精确，公式/数据来自源头 |
| **时序控制** | 时间线难以精确指定 | 每帧是时间 $t$ 的纯函数 |
| **物理正确性** | 从外观猜测物理 | 从方程计算物理 |
| **渲染成本** | 高端 GPU 大量 FLOP | 普通硬件即可渲染 |

**代码的额外优势**：生成的代码可作为视频扩散模型的「预可视化」（previs）输入，同时产生带精确标注的训练数据（深度图、相机位姿、多视角渲染）。

### 2.2 适用范围

代码驱动视频适合：**运动图形、解说视频、风格化 2D/3D 场景、程序化音频、音乐可视化、数据可视化动画**。  
**不适合**：写实影像（真人、自然景物）——无法用代码写出光影/细节。

---

## 3. 模型与系统架构

### 3.1 基础模型

| 属性 | 值 |
|------|----|
| 基础模型 | Qwen3.8-27B（27B 参数） |
| 上下文窗口 | 512K tokens（524,288） |
| 推理解析器 | qwen3 reasoning + qwen3_coder tool-call |
| 张量并行 | TP=4（建议 4 张 GPU） |
| 最长会话 | >2,000 轮、>10 小时 |

模型在**生产轨迹**（包含完整消息流、工具调用记录、渲染评审图像）上微调，训练数据来自 Hugging Face 的同名数据集。

### 3.2 推荐 Harness：Claude Code

作者测试后选择 Claude Code 作为推荐 Agentic Harness，关键配置：

```json
{
  "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "524288",
  "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE": "80",
  "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "65536"
}
```

原因：Claude Code 对未知模型按 200K 处理，需显式设置上下文；自动压缩功能使模型能在数千轮中保持上下文连贯性。

### 3.3 工具链依赖

- **运行时**：Node.js 18+、Python 3、ffmpeg/ffprobe、字体
- **浏览器渲染**：Playwright + Chromium（HTML/Canvas 类任务）
- **技能包**：`skills/code-video`（Skill 系统，8 个工艺指南，安装后 Agent 重启生效）

---

## 4. 生产工作流（code-video Skill）

### 4.1 生产阶段

Agent 按以下流程执行（与 VibeVideoAgent 的分阶段协议思路一致）：

```
阶段 0  plan_production    → 把需求分解为生产节拍 beats，risk-first 排序
阶段 1  Minimal preview    → 渲染最小预览，验证最高风险决策
阶段 2  Rough-cut assembly → 拼装粗剪，验证剪辑点/字幕/A-V 同步
阶段 3  Targeted repair    → 针对性修复 → 重渲染 → 重对比
阶段 4  Verified delivery  → 探测信号级指标（哈希、响度、回放）
```

### 4.2 八个工艺指南

技能包内置 8 类视频场景专属指引：

1. **解说视频**（explainers）：画外音+图形动画
2. **风格化视觉**（stylized looks）：赛博朋克、水彩、胶片颗粒等
3. **仿真场景**（simulations）：物理/化学/生物过程的程序化动画
4. **角色动画**（characters）：2D/3D 风格化角色
5. **3D 场景**（3D scenes）：Blender Python 生成的三维环境
6. **运动图形**（motion graphics）：Logo 演绎、节拍同步动画
7. **声音与旁白**（sound & narration）：程序化音效、TTS 旁白集成
8. **音乐同步**（music sync）：视觉元素按节拍/音符驱动

### 4.3 Prompt 增强

用 Claude Opus 5.5 或其他强模型把粗略请求扩写成 `dense_prompt.md`，可进一步提升美学质量（作者注明这是推荐但非必须的步骤）。

---

## 5. 展示案例（Showcase Films）

九部由 SenseNova 6.8 Code2Video 生成的完整影片（均为纯代码渲染）：

| 片名 | 类型 |
|------|------|
| Can a Forest Hide a Landslide? | 科学解说 |
| Fourier Light Painting | 数学可视化 |
| Signal Noise Shape | 抽象运动图形 |
| Paper and Ink Bookshop | 风格化场景 |
| Clock Clock | 创意运动图形 |
| Golden Spiral Sunflower | 自然规律可视化 |
| Paper Sea | 程序化粒子艺术 |
| A to Z | 字母动画 |
| Robot and the Night Lamp | 角色叙事短片 |

**「Departures」三轮迭代示例**（见 fig2）：
- V1：初版复古机场离港板
- V2：重新风格化（Vaporwave 色调）
- V3：加入飞机和旅行者，完整叙事场景

这个例子展示了代码驱动的核心优势：每次修改只需改几行代码，不用重新采样整个视频。

---

## 6. 与扩散模型路线对比

| 维度 | 扩散模型（Wan/CogVideoX等） | Code2Video |
|------|-----------------------------|------------|
| 核心技术 | 像素级扩散去噪 | 代码生成+程序渲染 |
| 适用内容 | 写实影像、自然场景 | 运动图形、解说、程序艺术 |
| 修改方式 | 重新推断（非精确） | 编辑代码（精确、局部） |
| 推理成本 | 高（H100级 GPU） | 低（CPU/普通 GPU 渲染） |
| 物理正确 | 近似（从像素学习） | 精确（从方程计算） |
| 文字/数据 | 易幻觉、难排版 | 精确（代码直接插值） |
| 生成速度 | 秒级（短视频）到分钟级 | 分钟~小时（长轨迹生成） |
| 可编辑性 | 低 | 高（命名元素直接修改） |

**关键洞察**：这两条路线并非竞争，而是互补——Code2Video 生成的代码渲染输出可作为扩散模型的高质量条件输入（带精确标注的 previs 数据）。

---

## 7. 与 VibeVideoAgent 的关系

[VibeVideoAgent](../vibe_video_agent/analysis.md)（KlingAI，2026-11）定义了「Vibe Video 范式」的**感知验证闭环**，解决代码驱动视频生成中「盲目执行」的问题。SenseNova 6.8 Code2Video 是这一范式的**专用基础模型**：

| 层次 | 组件 |
|------|------|
| **范式层** | Vibe Video（代码驱动视频创作） |
| **感知层** | VibeVideoAgent（七原语验证闭环） |
| **生成层** | SenseNova 6.8 Code2Video（生成渲染代码） |
| **执行层** | 渲染引擎（浏览器/Manim/FFmpeg/Blender） |
| **Harness 层** | Claude Code（上下文管理、工具集成） |

SenseNova 的技能包（`skills/code-video`）和 VibeVideoAgent 的七原语设计高度对应，均遵循「分阶段验证、解耦感知上下文」的思路。

---

## 8. 局限与开放问题

**已知局限**（作者自述）：
- **范围限制**：只能生成「可以写成代码」的视频——运动图形、解说、风格化场景、程序化音频；**无法生成写实影像**
- **成本**：长轨迹生成需大量上下文和多轮迭代（单次生产任务可能超 10 小时）
- **质量差距**：「与最强的闭源模型相比，视觉打磨和长时可靠性明显落后」
- **无系统评测**：仅有定性示例，「尚未建立系统性 benchmark，这是一个重要的开放问题」
- **Prompt 增强基础**：模型自身的 prompt 增强能力有限，推荐用外部强模型预处理

**开放问题**：
- 代码驱动视频的自动评测指标（不能用 FID/FVD，视频内容由代码决定）
- 长时任务的可靠性（2000 轮以上是否能保持代码一致性）
- 写实内容的混合路线（代码生成 layout → 扩散模型填充细节）
- 多模态工具调用链的可验证性（工具输出如何进入验证闭环）

---

## 9. 关键问题 Q&A

**Q: 这个模型和传统视频生成模型的本质区别是什么？**  
A: 传统扩散模型（Wan、CogVideoX、Cosmos）是像素空间的生成模型，输出是视频帧。SenseNova Code2Video 的输出是**可执行程序**——渲染引擎（浏览器、Manim、Blender）才是实际的「视频生成器」。模型的能力体现在能否写出正确的、可修改的渲染代码，而非像素级的视觉生成能力。

**Q: 为什么选 Qwen3.8-27B 而非更大的模型？**  
A: 未明确说明。推测原因：①27B 参数在 4 卡 TP=4 下可高效服务；②代码生成任务对模型「规模」的需求低于视觉任务——关键是代码推理和工具调用能力；③Qwen3 系列原生支持 reasoning 和 tool-call 解析（`qwen3_coder` parser）；④长上下文（512K）对多轮生产迭代至关重要。

**Q: 「轨迹数据」（trajectories）是什么，如何用于训练？**  
A: 生产轨迹包含：完整消息流（用户请求+模型输出）、所有工具调用记录、渲染时产生的评审图像。这构成了一个「代码生成+执行+修复」的完整 Agent 轨迹数据集——比单纯的代码补全数据更接近实际生产场景。类似于 SWE-bench 训练集，但领域是视频创作。

**Q: 代码生成的视频如何做版权/可重复性？**  
A: 代码驱动路线天然具备可重现性——给定代码，渲染结果确定性一致。版权方面，代码中使用的素材（字体、音频）需符合各自 License；代码本身的著作权归用户（生成内容通常不归模型方）。这是相对扩散模型「像素输出」版权模糊性的一个优势。

**Q: 与 SDM（Seoul Drive Model）的关系？**  
A: 两者都属于「用代码/程序中介控制生成」的范式。SDM 是 LLM server agent 生成仿真程序（Python API 调用），Code2Video 是 Coding Agent 生成渲染程序（HTML/Blender 等）；前者输出是仿真状态序列（再由扩散模型渲染为视频），后者输出直接是可执行渲染代码（无扩散模型）。
