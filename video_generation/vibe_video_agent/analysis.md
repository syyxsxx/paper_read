# VibeVideoAgent: 闭合代码驱动视频生成的感知循环

**arXiv**: [2611.34237](https://arxiv.org/abs/2611.34237)  
**作者**: Xuanyu Zheng*, Luoyuan Zhang*, Yancheng Long*, Haoyang Xu*, Muxi Diao, Yuzhe Chen, Kaiyu Jiang, Bin Wen†, Tingting Gao  
**机构**: KlingAI Research  
**时间**: 2026-11-25

---

## 1. 一句话定位

VibeVideoAgent 是一个**无需训练的感知闭环框架**，让代码驱动视频生成（Vibe Video 范式）中的 Coding Agent 能在生产全程检查自己的草稿——通过把媒体感知剥离到独立的短命上下文中，既避免了原始帧/音频污染长期编码上下文，又实现了多粒度、多模态的可溯源验证。

---

## 2. 核心问题与动机

**Vibe Video 范式**：LLM/VLM Coding Agent 编写渲染程序（HTML/Canvas、React/Remotion、Cairo、Manim、FFmpeg、Blender Python），产出可播放视频和可编辑源项目，天然支持精确排版、数据可视化、音画同步和多镜头场景。

**三个根本缺陷**（Fig 1a）：

| 缺陷 | 具体表现 |
|------|---------|
| 盲目执行 | 代码退出码 0 ≠ 视觉正确；遮挡文字、偏框摄像机、音视频偏移均无运行时报错 |
| 原始媒体污染编码上下文 | 每次渲染把帧+音频追加到 C_t → O(K·Δt·(f_τ_v + τ_a)) token 增长 |
| 末尾一次性批评 | 只在完整高清渲染后 Review → 早期设计错误演化为全项目重写 |

---

## 3. 方法详解

### 3.1 解耦感知循环（Decoupled Perceptual Loop）

核心思路：**原始媒体永不进入编码上下文 C_t**（Fig 1b）。

```
Coding Context C_t:
  Text + Source code + Compact Findings f_t   ← flat, 增长受控

每次感知查询 →
  短命、无状态上下文（短生命周期）
    ├── Stateless VLM worker Φ（Gemini 3.8 Flash）
    └── Local signal probes Ψ（ffprobe/ffmpeg，零 API 调用）
  → 返回结构化 Finding f_t = (id, verdict, summary, V)
     V = {(m_i, [a_i,b_i], μ_i, b_i^box, text_i)}
     b_i^box ∈ [0,1]^4，μ_i ∈ {visual, audio, text}
```

**Verdict 确定性规则**：
- 若 V=∅ 或 M_req ⊄ μ(V) → v_final = **uncertain**（模态未覆盖）
- 否则 → v_final = v̂（投票结果）

### 3.2 统一多时钟 Media 规约（Multi-Clock Media Specification）

每个媒体资产由七元组 σ 表示（Fig 2a）：

```
σ = (path, [s,e], t_offset, μ, f_req, crop, S_src)
```

| 字段 | 含义 |
|------|------|
| path | 文件路径 |
| [s,e] | 片段在源时钟上的起止（s=e=0 → 静图） |
| t_offset | 在胶片时间线上的偏移 |
| μ | 模态集合 {visual, audio, text} |
| f_req | 要求采样率 |
| crop | 裁剪矩形 |
| S_src | SHA-256 源代码哈希（不可变快照） |

**三个时钟**：
- **源时钟** t ∈ [0,D]：原始素材时钟
- **片段时钟** τ ∈ [0,e-s]：感知模型看到的帧序列（从 0 开始，防止时间戳幻觉）
- **胶片时间线** t_film：完整项目时间轴（t_offset + a_i ↔ 片段时钟 a_i）

**Crop-before-scale**：先原生像素裁剪（保留分辨率），再缩放到 ≤1280px（控制 token）。带 SHA-256 的有界哈希摘录 σ 作为每次原语调用的输入。

### 3.3 七个感知/验证原语（Seven Primitives）

原语分四大功能组（Fig 2b）：

#### I. 粗到细探索（Coarse-to-Fine Exploration）
| 原语 | 采样率 | 功能 |
|------|--------|------|
| `describe_media` | 1fps | 全局索引，回答"我的素材/草稿里有什么" |
| `locate_event` | 8fps | 精确定位，细化 top-2 时间段 |
| `inspect_segment` | 4fps，≤6帧 | 诊断式检查特定片段 |
| `transcribe_speech` | 仅音频 | 语音转录 |

#### II. 有据验证（Sourced Verification）
- `check_requirement`：每次调用一条引用 claim r + quote；evidence 必须覆盖 M_req，否则 → uncertain
- 链路：claim+quote → post-validator → pass/fail/uncertain

#### III. 双时钟对比（Dual-Clock Comparison）
- `compare_media`：参考 vs 草稿（或修订 vs 旧版）各跑独立时钟；同哈希 → unchanged（不重新判断）；evidence 双侧都需要

#### IV. 确定性探测（Deterministic Probing）
- `probe_media`：本地 ffprobe/ffmpeg；解码质量、响度（LUFS）、静音、冻结帧、循环缝合（-xerror），**零模型调用**

### 3.4 分阶段生产协议（Staged Protocol）

五个阶段通过可审计 Finding 账本串联（Fig 2c）：

```
阶段 0 plan_production
  plan_production → 把需求分解为生产节拍 beats
  risk-first 排序 r_first，设 p_min

阶段 1 Minimal preview (stage=preview)
  渲染 p_min → 尽早 check r_first
  "最冒险决策先验证"

阶段 2 Rough-cut assembly (stage=assembly)
  拼装粗剪 → 验证剪辑点、字幕、A-V 同步

阶段 3 Targeted repair (stage=revision)
  patch → re-render → re-compare
  fail → 定位修复 / uncertain → 细化窗口/fps/crop/μ

阶段 4 Verified delivery (stage=final)
  probe_media（哈希、响度、回放验证）
```

Finding 账本字段：finding_id | requirement_id | verdict | modality μ | span [a_i,b_i] | box | SHA-256(M) | source_files_hashes → 完整可溯源链

---

## 4. 实验结果

**VibeVideoBench**：239 个代码驱动视频生成任务，覆盖 2D/3D/数据可视化/音频场景。

### 4.1 L3 整体音视觉质量提升（Table 1）

| 模型 | 无 Agent 基线 | +VibeVideoAgent | 提升 |
|------|-------------|-----------------|------|
| Claude Opus 5.5 | 4.03 | **4.43** | +0.40 |
| GPT-6 Astra | 4.03 | 4.27 | +0.24 |
| Claude Sonnet 5.5 | 3.97 | 4.10 | +0.13 |

**L2 规则合规率**（Opus 5.5）：98.87% → **99.35%**，+0.48pp。

**最大收益子维度**：音视频同步（AQ）提升最显著（Opus +0.56）。

### 4.2 独立性验证

- 感知模型（Gemini 3.8 Flash）同时是评测 Judge 之一 → 存在潜在偏差
- 引入独立 Argon Judge 后结论一致，排除自我评分偏差

---

## 5. 消融研究（Table 3）

各组件独立贡献验证：

| 移除组件 | L3 下降 | 结论 |
|---------|---------|------|
| 移除多时钟 σ 规约 | 显著 | 时钟统一是跨版本对比的基础 |
| 移除 Verdict 确定性规则 | 明显 | 模态未覆盖时 uncertain 保护必要 |
| 移除分阶段协议 | 明显 | 早期 preview 验证可避免末尾大重写 |
| 移除 probe_media（零模型探测） | 轻微 | 信号级检测补充感知模型盲区 |

**轨迹审计**发现：代码编辑粒度（细粒度 patch vs 大块重写）调节 L2/L3 的权衡——分阶段协议引导 Agent 做针对性修复而非全项目重写。

---

## 6. 与现有方法对比

| 维度 | 传统做法 | VibeVideoAgent |
|------|---------|----------------|
| 媒体进入编码上下文 | 是（帧+音频） | 否（只有 Finding） |
| 感知时机 | 末尾批评 | 全程分阶段 |
| 多时钟对齐 | 无 | 三时钟 σ 统一 |
| 确定性探测 | 无 | ffprobe/ffmpeg 本地零 API |
| 适配不同渲染引擎 | 需定制 | 七原语引擎无关 |
| 可溯源性 | 无 | SHA-256 哈希账本 |

**与同期工作关系**：
- [ViDecide](../../world_model/videcide/analysis.md)（2611.26389）和 [Agentic LongLive](../agentic_longlive/analysis.md)（2611.34907）均在同一天前后发布，聚焦视频生成的决策/记忆，VibeVideoAgent 聚焦**验证闭环**，属正交方向
- 通过 MCP 暴露给 Claude Code 和 Codex CLI，是少数直接集成到 AI 编码工具链的视频感知系统

---

## 7. 局限与展望

**优势**
- 无需训练：直接在现有 VLM（Gemini 3.8 Flash）和本地工具上运行
- 引擎无关：同一套七原语覆盖 HTML/Canvas、Remotion、Cairo、Manim、FFmpeg、Blender
- 上下文受控：Finding 大小 |f_t| ≪ |ε(M_t,σ_t)|，不随视频时长线性膨胀

**局限**
- **感知模型单一**：固定使用 Gemini 3.8 Flash，未探索不同感知模型的影响
- **Sonnet 5.5 收益较小**（+0.13）：可能与 Sonnet 本身 Coding 能力的天花板有关
- **评测 Judge 重叠**：Gemini 3.8 Flash 既是感知 worker 又是评测 Judge，尽管 Argon Judge 验证了独立性，潜在分布相关性仍存在
- **仅代码驱动场景**：对直接生成视频的扩散模型（如 Wan、CogVideoX）不适用

**未来方向**
- 感知模型插件化（替换 Φ）
- 更细粒度的帧级时序验证原语
- 跨镜头身份一致性检测专用原语

---

## 8. 关键问题 Q&A

**Q: 为什么把感知放到短命上下文，而不是直接传帧给 Coding Agent？**  
A: 生产视频涉及多阶段草稿（参考素材、设计静图、粗剪片段、完整输出），每次渲染把帧追加到 C_t 会让上下文以 O(K·Δt·(f_τ_v+τ_a)) 增长，增加注意力开销、降低长程编码能力，且视频帧对代码改写没有直接作用——关键是"哪里有问题、怎么修"，Finding 比原始帧信息密度高得多。

**Q: 三时钟设计解决了什么问题？**  
A: 生产媒体存在时钟不对齐问题：参考素材从秒 0 开始，胶片时间线上的片段从 t_offset 开始，感知模型看到的帧从 τ=0 开始（re-zeroed）。三时钟 σ 把它们统一映射，让 `compare_media` 能在"参考时钟"和"草稿时钟"上独立运行，对比结果可确定性追溯到源文件的具体时间段。

**Q: `probe_media` 为什么不用 VLM？**  
A: 解码质量、响度（LUFS）、静音检测、冻结帧、循环缝合（-xerror）是信号级指标，VLM 感知不到 -50dB 以下的细微噪声或帧级 SSIM 变化，而 ffprobe/ffmpeg 是确定性工具，零 API 调用、零幻觉风险，计量结果直接作为 Verdict 依据。

**Q: 分阶段协议如何避免全项目重写？**  
A: plan_production 在写代码前把需求拆成 beats，按风险排序（risk-first r_first），先渲染最小 preview 验证最高风险决策。在草稿早期发现问题时，改动范围仅限于少量代码行；而传统做法在最终渲染后才批评，彼时布局/时序/音频结构已固化，任何修复都可能牵动全局。

**Q: 结果对感知模型的选择敏感吗？**  
A: 本文固定使用 Gemini 3.8 Flash，未做跨感知模型对比。但框架将感知 worker Φ 设计为可替换接口，理论上任何支持视频帧+音频的 VLM 均可接入，敏感性是值得后续研究的开放问题。
