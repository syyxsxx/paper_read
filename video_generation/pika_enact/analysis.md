# Pika Enact: 实时交互式流式视频生成系统

**类型**: 研究预览博客（非 arXiv 论文）  
**作者**: Pika Labs  
**时间**: 2026-11-18  
**链接**: [blog](https://pika.art/blog/pika-enact)  
**基础模型**: Pika H3 Flex（2026-10-29 发布）  
**状态**: Research Preview，企业合作 enterprise@pika.art

---

## 1. 一句话定位

Pika Enact 是基于 Pika H3 Flex 的**实时交互流式视频生成**环境：亚秒级分块生成音视频，通过滑动 KV 缓存保持场景上下文无界延伸，支持用户实时拖拽演员/镜头、口述导演指令，以及虚拟摄像机控制——目标是把 AI 视频生成变成一个真实的"片场导演"体验。

---

## 2. 三大交互模式

### 2.1 Live Staging（实时布景/演员拖拽）

用户用鼠标拖拽演员或道具，场景持续播放，模型实时更新：

**核心价值**：
- **精准放置**：鼠标光标可以把角色放到 prompt 只能模糊描述的确切位置
- **环境一致性**：姿态、光影、阴影随着拖拽自适应更新，无抠图边缘、无空洞、无合成感
- **物理反应**：被拖拽的角色会调整重心、改变姿态（模拟真实重量感）

**速度**：单台服务器上生成速度是播放速度的 **1.8×**；低延迟模式下，H100 上（含解码）响应时间 **< 0.4 秒**。

**数据引擎（合成数据 pipeline）**：
真实素材无法提供带帧级光标轨迹的「拖拽前-后」配对片段。Pika 构建了**物理驱动合成 pipeline**：
1. 从未修改的原始视频出发
2. 沿拖拽路径为目标主体生成 3D 替身动画（带模拟重量和动量）
3. 用视频生成模型渲染光真实目标片段，同时记录鼠标位置和按键状态
4. 配对中只有被拖拽的主体变化，背景保持完全一致

覆盖场景：提举、多步携带、从照片插入角色到实时场景。

**架构**：
Pika H3 Flex 通过**三路轻量零初始化模块**接受帧对齐的控制信号：
- 24 fps 鼠标状态流（位置 + 按键）
- 空间抓取热力图（spatial grab heatmap）
- 未修改原始视频（保持背景不变）

---

### 2.2 Live Actor Direction（实时演员导演）

用户打字或语音输入导演指令（如"往她那边靠近一点"），AI 演员用自己的声音演绎，视频持续生成：

**导演流程**：
1. 给出 notes → 演员演绎（rehearsal 预演）
2. 喊 "Action" → 从第一帧重生成，制作一条干净的完整表演
3. 预演台词被逐字记录，"Action" 把整段对话重写成一次不中断的表演

**速度**：画面+声音同步生成，速度为播放速度的 **1.75×**。

**每个 AI 演员**：是一个具有独立性格和场景记忆的 AI Agent。没有排队指令时，场景持续以细微的呼吸和眨眼维持（防止静止）。

**系统架构（双层 Agent）**：
```
剧本语言模型（规划层）
  ├── 输入：导演 notes + 开场帧 + session 记忆
  ├── 工具调用 → 结构化 beats（动作/台词/情绪/注视方向/光线）
  └── "Real-Time Director"：静默插入周期性 hold beats，保持光线和布景

实时视频模型（执行层）
  ├── 少步因果音视频扩散模型
  ├── 滑动 KV 缓存 + 自强制 DMD
  ├── 注视（gaze）信号对抗视觉漂移，锚定开场状态
  └── 注意到开场锚定帧 + 最近历史上下文
```

**训练数据**：蒸馏时，实时模型从 Pika H3 Flex 自身学习：生成来自自身输出的音视频 chunk，以完整 teacher 模型对这些 chunk 的判断作为训练 target（典型的自强制 DMD）。

---

### 2.3 Live Camera Control（实时摄像机控制）

用户用鼠标驾驶虚拟摄像机：推镜头、拉远、平移、环绕主体——音视频从零生成：

**输入**：
- **外观锚定图**（appearance image）：确定演员和布景的外观
- **轻量 3D 运动代理**（如无纹理 Blender 视图）：提供摄像机路径

**速度**：
- 8× NVIDIA B300 节点，640×480 @24fps
- 初始帧生成：**0.51 秒**
- 稳定状态：每 0.708 秒 chunk 耗时 0.473 秒 → **1.50× 实时速度**

**数据引擎**：
自动化 Blender-to-Video pipeline：
- 记录多角度摄像机轨迹 + 无纹理 3D 运动参考流 + 目标 RGB 帧 + 可控 3D 环境中的空间音频
- 光流检验 + 跨帧身份一致性验证，过滤穿帮和身份不一致样本

**架构（两阶段离线训练）**：
```
阶段 1：完整参考 teacher
  └── 看完整序列，提供高质量监督

阶段 2：因果 student（从 teacher 蒸馏）
  ├── 自强制 DMD（在自身 rollout 上蒸馏）
  ├── 输入：实时 3D 摄像机运动 + 外观参考 + 自身历史
  ├── 生成 ~0.71 秒音视频 chunk
  └── 注意开场锚定帧 + 同步相对位置的滑动历史窗口
```

**推理速度优化**：
- 静态外观前缀跨 chunk 缓存（不重复计算）
- 固定内存布局 + 路由元数据复用
- 流式视频解码器（latent 边生成边解码）

---

## 3. 共享底层架构

三种模式共用同一套架构设计原则：

### 3.1 Pika H3 Flex 骨干

Pika H3 Flex 是一个原生支持流式生成的因果音视频扩散模型（2026-10-29 发布的 deep dive 文档）。技术细节（参数量、具体层数等）未公开。

### 3.2 自强制 DMD 蒸馏（Self-Forcing Distribution Matching Distillation）

三个模式都使用这一核心蒸馏技术：

```
原始采样步数：20 步
蒸馏后步数：  少步（few-step，具体数字未披露）

流程：
  少步 student → 从自身过去输出生成 chunk（on-policy）
                ↓
  teacher（Pika H3 Flex 完整版）评判这些 chunk 质量
                ↓
  student 以 teacher 的判断为 target 更新
  + trainable critic（判别器/critic 网络）
  + 对 cursor 信号加强强调（Live Staging 专用）
```

**作用**：
1. 把 20 步去噪压缩到少步（速度 ×N 倍）
2. 防止自回归漂移（autoregressive drift）：student 在自身历史上训练，不会因 teacher 分布与 student 分布偏差而跑偏

### 3.3 滑动 KV 缓存

所有模式都用滑动缓存实现**无界 session**（constant cost）：

```
缓存内容：
  ├── prompt（全程固定）
  ├── source video / 外观参考（全程固定）
  ├── 第一个 chunk（开场锚定，全程固定）
  └── 最近 4 个 chunk（滑动窗口）

位置编码：re-based positional embeddings（重新 base，支持无界延伸）
```

### 3.4 Chunk 大小

| 模式 | 标准 chunk | 低延迟 chunk |
|------|-----------|-------------|
| Live Staging | 0.7 秒 | 0.17 秒 |
| Live Actor Direction | — | — |
| Live Camera Control | 0.71 秒 | — |

---

## 4. 对比与定位

### 4.1 与学术界的关系

| 技术点 | 对应学术工作 |
|--------|------------|
| 自强制（Self-Forcing） | Self-Forcing (Berkeley, CVPR 2025) |
| DMD 蒸馏 | DMD/DMD2，APEX 等 |
| 滑动 KV 缓存 | 多个因果视频生成工作（AlayaWorld、PixVerse R2 等）标准配置 |
| Blender 合成数据 | 视频扩散领域常见做法 |
| 因果块级 AR | CausVid/APEX/ViDecide 等 |

ViDecide（arXiv:2611.26389，刚发布）和 Pika Enact 有高度相关的理念：都把视频生成变成逐步决策 + 因果生成。区别在于 ViDecide 是规则游戏/机器人规划（需要正确性），Pika Enact 是创意内容（需要流畅感知）。

### 4.2 与 Pika 自家产品线关系

```
Pika H3 Flex（2026-10-29）
  ↓ 蒸馏（self-forcing DMD）
Pika Enact（2026-11-18，Research Preview）
  ├── Live Staging     ← 物理拖拽
  ├── Live Actor Direction  ← AI 演员 Agent
  └── Live Camera Control  ← 3D 摄像机
```

### 4.3 与仓库其他工作对比

| 工作 | 核心技术 | 速度 | 交互模式 |
|------|---------|------|---------|
| **Pika Enact** | H3 Flex + Self-Forcing DMD + 滑动 KV | 1.5–1.8× 实时 | 鼠标拖拽+语音导演+3D 摄像机 |
| [PixVerse R2](../pixverse_r2/analysis.md) | Omni Causal AR + DMD + Error Bank | 未量化 | 键鼠输入控制 |
| [SolarWM](../../world_model/solarwm/analysis.md) | TF→AnyFlow→DMD 三阶段 | 未量化 | 长时 rollout |
| [APEX](../apex/analysis.md) | 条件偏移代替独立 fake-score | 单步少步 | 非交互 |

---

## 5. 关键技术数字

| 指标 | 数值 | 备注 |
|------|------|------|
| Live Staging 生成速度 | 1.8× 播放速度 | 单台服务器 |
| Live Staging 低延迟响应 | < 0.4 秒 | H100，含解码 |
| Live Staging chunk 大小 | 0.17 s / 0.7 s | 低延迟 / 标准 |
| Live Actor Direction 速度 | 1.75× 播放速度 | 音视频同步 |
| Live Camera Control 速度 | 1.50× 播放速度 | 8× B300，640×480 @24fps |
| Live Camera Control 初始延迟 | 0.51 秒 | 首帧渲染 |
| Live Camera Control 稳定延迟 | 0.473 s / 0.708 s chunk | 稳态 |
| 滑动缓存容量 | prompt + source + 第 1 chunk + 最近 4 chunks | 常量开销 |

---

## 6. 争议与限制

**优势**
- **全链路实时**：三个模式都达到高于播放速度，这在 2026 年对 640p+ 音视频扩散模型是相当强的工程成就
- **物理合成数据 pipeline**：解决了真实素材无法覆盖"帧级拖拽轨迹"的核心数据问题
- **架构可组合**：同一个 Pika H3 Flex 底座服务三种不同交互范式，共享 KV 缓存和蒸馏机制

**局限/待验证**
- **非开源，非论文**：所有技术细节来自博客，无法复现或独立验证；关键超参（蒸馏步数、KV 缓存具体实现、H3 Flex 参数量）均未披露
- **仅 Research Preview**：非消费端产品，企业合作才能试用；性能数字是内部测试
- **分辨率偏低**：Camera Control 在 640×480 测速，非高清场景
- **8× B300 节点成本高**：Camera Control 的 1.5× 实时需要 8 张 B300（B300 是 2026 年最新 GPU），远超消费级

---

## 7. 一句话总结

Pika Enact 把 Pika H3 Flex 包装成实时"片场"：用自强制 DMD 蒸馏把扩散去噪从 20 步压缩到少步、用滑动 KV 缓存把 session 延伸到无界、用物理/Blender 合成数据 pipeline 覆盖真实素材无法提供的交互配对，实现鼠标拖拽演员（1.8× 实时）、口述导演 AI 演员（1.75×）、3D 摄像机控制（1.50×）三种实时交互模式——是当前工业界在因果流式视频生成上延迟/质量 Pareto 最前沿的公开展示之一。
