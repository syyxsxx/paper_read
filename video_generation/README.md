# Video Generation

视频生成方向的论文阅读笔记,主线是 **few-step 因果自回归视频扩散**(few-step causal AR video diffusion)的演进。

## 论文谱系图

```
                Wan2.x bidirectional diffusion (Alibaba)
                            │ (base model, 50-step bidirectional)
                            │
        ┌───────────────────┼─────────────────────────────┬──────────────────────────┐
        ▼                   ▼                             ▼                          ▼
   CausVid (2024)      Self-Forcing (2025)        LongLive 2.0 (2026)         Helios (2026)
   CVPR 2025           NeurIPS 2025               NVIDIA                      ByteDance + PKU
   MIT + Adobe         Adobe + UT Austin
   │                   │                          │                            │
   ODE Init            ODE Init                   AR Training (teacher forcing) Unified History Injection
   ↓                   ↓                          ↓ (long video, multi-shot)    ↓ (Guidance Attention)
   AR Initial          DMD/SiD/GAN                AR Model                     MTMP + PyUPC (token压缩)
   ↓                   ↓                          ↓                            ↓
   DMD                 AR Model                   DMD-LoRA (旁路)              AHD (3-step)
   ↓                                              ↓
   AR Model            (Rolling KV)              Few-step
   
   ❌ short-only       ✅ long extrapolation     ✅ long native               ✅ long native
   ❌ DF train-gap     ✅ self-rollout           ✅ teacher forcing + recycle  ✅ pure teacher forcing
   ❌ data-needed      ✅ data-free              ❌ data-needed               ❌ data-needed
                                                  ✅ NVFP4 infra               ✅ no causal mask
                                                  ✅ multi-shot sink            ✅ 19.5 FPS @14B/H100
```

## 主线脉络

三篇论文都在做同一件事:**把 Wan 这种慢双向扩散模型改造成快因果 AR 视频生成器**。但解法不一样:

1. **CausVid**:开山之作。建立"ODE Init + DMD"两阶段范式,把 50 步双向蒸馏成 4 步因果。**问题**:DF 训练方式有 train-test gap,长视频靠分段重启实现。
2. **Self-Forcing**:针对 CausVid 的 train-test gap,把训练改成"模型自己 rollout + KV cache 累积",梯度嵌入 rollout 中。同时加 Rolling KV Cache 解决长视频外推。**特点**:data-free。
3. **LongLive 2.0**:跳出 Self-Forcing 的算法巧思,从基础设施切入。用 NVFP4 + Balanced SP 把长视频直接微调做到工程可行,绕过 ODE Init,直接 teacher-forcing。Multi-Shot Sink 支持多镜头交互。

## 关键技术词汇

| 术语 | 含义 |
|------|------|
| **ODE Init** | 用教师 50-step trajectory 的 4 个关键点蒸馏因果学生模型 |
| **DMD** | Distribution Matching Distillation,通过 real_score - fake_score 估计 KL 梯度 |
| **DF (Diffusion Forcing)** | 训练时每帧/块独立采 noise level,context 是真实数据加噪 |
| **TF (Teacher Forcing)** | 训练时 noisy target 看 clean history(可以是 GT 或自己输出) |
| **Self-Forcing** | TF 的特殊形式:clean history 来自模型自己的 rollout(经 KV cache) |
| **Block-Causal Attention** | 块内全连接、块间因果的 attention 模式 |
| **KV Cache Rollout** | 推理时每块生成完写入 KV cache,后续块直接读取 |
| **Rolling KV Cache** | 固定大小 cache + FIFO 驱逐,支持无限长视频 |
| **Attention Sink** | 永远保留头部 N 帧不被驱逐,防止滚动后注意力分布崩溃 |
| **Multi-Shot Sink** | LongLive 2.0:全局 sink + 镜头 sink 双层,支持多场景切换 |

## 论文列表

| 简称 | 标题 | 任务 | 发表 | 链接 | 状态 |
|------|------|------|------|------|------|
| [longlive2](./longlive2/analysis.md) | LongLive-2.0: An NVFP4 Parallel Infrastructure for Long Video Generation | 长 T2V 多镜头 | NVIDIA, 2026 | [github](https://github.com/NVlabs/LongLive) | ✅ |
| [sana_streaming](./sana_streaming/analysis.md) | SANA-Streaming: Real-time Streaming Video Editing with Hybrid Diffusion Transformer | 实时长 V2V 编辑 | NVIDIA+MIT 等, 2026 | [project](https://nvlabs.github.io/Sana/Streaming) | ✅ |
| [helios](./helios/analysis.md) | Helios: Real Real-Time Long Video Generation Model | 实时长 T2V/I2V/V2V | ByteDance+PKU, 2026 | [project](https://pku-yuangroup.github.io/Helios-Page) | ✅ |
| [seedance2](./seedance2/analysis.md) | Seedance 2.0: Advancing Video Generation for World Complexity | 多模态 T2V/I2V/R2V | ByteDance Seed, 2026 | [project](https://seed.bytedance.com/seedance2_0) | ✅ |
| [bernini](./bernini/analysis.md) | Bernini: A Scalable Unified Framework for Video Generation and Editing | V2V/RV2V/S2V/T2V 统一 | ByteDance, 2026-05 | [project](https://bernini-ai.github.io) | ✅ |
| [lingbot_video](./lingbot_video/analysis.md) | Scaling Mixture-of-Experts Video Pretraining for Embodied Intelligence | T2V/TI2V/T2I + 具身 | Ant Group, 2026 | [github](https://github.com/robbyant/lingbot-video) | ✅ |
| [genception](./genception/analysis.md) | Video Generation Models are General-Purpose Vision Learners | 通用视觉感知(深度/法线/分割/姿态/关键点) | Google DeepMind, 2026-07 | [project](https://genception.github.io) | ✅ |
| [kandinsky6](./kandinsky6/analysis.md) | Kandinsky 6.0 Video: Foundation Models for Synchronized Video and Audio Generation | 同步音视频生成（T2AV/I2AV，Full-HD） | Kandinsky Lab, 2026-10 | — | ✅ |
| [joyai_echo](./joyai_echo/analysis.md) | JoyAI-Echo: Pushing the Frontier of Long Audio-Visual Generation | 长音视频多镜头生成 | 京东 Joy Future Academy, 2026-06 | [github](https://github.com/jd-opensource/JoyAI-Echo) | ✅ |
| [wan_dancer](./wan_dancer/analysis.md) | Wan-Dancer: A Hierarchical Framework for Minute-scale Coherent Music-to-Dance Generation | 分钟级音乐驱动舞蹈 T2V | Tongyi Lab, Alibaba, 2026 | [github](https://github.com/alibaba/Wan-Dancer) | ✅ |
| [wan_alpha](./wan_alpha/analysis.md) | Video Generation with Stable Transparency via Shiftable RGB-A Distribution Learner | RGB-A 透明视频生成 | 天津大学 + 腾讯, 2026 | — | ✅ |
| [raven](./raven/analysis.md) | RAVEN: Real-time Autoregressive Video Extrapolation with Consistency-model GRPO | 短 T2V AR 蒸馏 + RL | Imperial College London, 2026 | [project](https://yanzuo.lu/raven) | ✅ |
| [mllm_dit_fusion](./mllm_dit_fusion/analysis.md) | Beyond Text Conditioning: A Systematic Study of MLLM-DiT Fusion for Video Generation | MLLM-DiT 混合架构设计空间扫描(T2V) | 中科院+Microsoft Research 等, 2026-08 | [arXiv](https://arxiv.org/abs/2608.14043) | ✅ |
| [reworld](./reworld/analysis.md) | ReWorld: An Interactive World Model with Long-Horizon Memory | 交互式世界模型(相机可控流式 T2V + 长程空间记忆) | HKUST(GZ)+Alibaba ATH, 2026-08 | [project](https://zhifeichen097.github.io/ReWorld/) | ✅ |
| [rvm](./rvm/analysis.md) | Scaling Reinforcement Learning for Diffusion Models via Velocity Matching | 扩散 RL 后训练(T2I/T2V/I2V 通用) | Georgia Tech+NVIDIA, 2026-08 | [project](https://jaemoo-choi.github.io/RVM/) | ✅ |
| [pdd](./pdd/analysis.md) | Parallel Decoding Distillation for Fast Image and Video Generation | few-step 轨迹蒸馏(T2I/T2V/音视频) | NVIDIA+Weizmann, 2026-07 | [project](https://research.nvidia.com/labs/genair/pdd) | ✅ |
| [minwm](./minwm/analysis.md) | minWM: A Full-Stack Open-Source Framework for Real-Time Interactive Video World Models | 相机可控实时世界模型(工程配方) | 生数科技+清华+人大等, 2026-05 | [github](https://github.com/shengshu-ai/minWM) | ✅ |
| [dreamx_creator](./dreamx_creator/analysis.md) | DreamX-Creator 1.0: Democratizing Native Audio-Video Generation at 2K Resolution | 原生联合音视频生成(7B 开源技术报告) | DreamX Team, 阿里巴巴, 2026-08 | [arXiv](https://arxiv.org/abs/2608.31106) | ✅ |
| [opsd_v](./opsd_v/analysis.md) | OPSD-V: On-Policy Self-Distillation for Post-Training Few-Step Autoregressive Video Generators | few-step 因果 AR 视频后训练(真实长视频作 teacher 上下文) | 美团+港科大+港城大, 2026-07 | [project](https://meigen-ai.github.io/OPSD-V) | ✅ |
| [mask_forcing](./mask_forcing/analysis.md) | Mask Forcing: Improving Autoregressive Video Diffusion Distillation via Dual-Noise Masking Rollout | AR 视频蒸馏 rollout 扰动 | HKUST+LIGHTSPEED+UCSD, 2026-09 | [project](https://alicezrzhao.github.io/mask_forcing/) | ✅ |
| [forgewm](./forgewm/analysis.md) | ForgeWM: Progressive Causal Training for Few-Step Action-Conditioned Video World Models | few-step 因果动作条件世界模型(四阶段渐进) | 港中文+腾讯 PCG+复旦+上海 AI Lab, 2026-08 | [code](https://github.com/asdfo123/ForgeWM) | ✅ |
| [dmd_few_step_ar](./dmd_few_step_ar/analysis.md) | **横向对照**：五篇「给 DMD few-step 因果 AR 打补丁」的工作 | 跨篇综合(ForgeWM / Mask Forcing / OPSD-V / ABot-World-0 / SolarWM) | 本仓库整理, 2026-09 | — | ✅ |
| [vdn](./vdn/analysis.md) | Video DeltaNet: A Video-Native Hybrid Attention for Livestream Video Generation | 视频扩散混合 attention 加速(局部 Softmax + 帧级 delta 线性) | UC Berkeley+Impossible+UT Austin, 2026-09 | [github](https://github.com/OpenVDN/vdn-minimax-h3) | ✅ |
| [videogen_agent](./videogen_agent/analysis.md) | VideoGen-Agent: Reinforcing Video Generation Agents | 多任务 Agentic GRPO 训练 VLM agent 编排外部工具做视频生成(6 类任务) | Princeton+Stanford+UC Davis+CUHK MMLab, 2026-09 | [project](https://andyca111.github.io/VideoGen_Agent) | ✅ |
| [recency_forcing](./recency_forcing/analysis.md) | Recency Forcing: Bridging the Long-Horizon Gap in Autoregressive Video Generation | 长视频 AR:给 attention 的 history 段加随 denoising timestep 变化的衰减 bias,零推理开销 | Qualcomm AI Research, 2026-09 | [arXiv](https://arxiv.org/abs/2609.19729) | ✅ |
| [vidu_s2](./vidu_s2/analysis.md) | Vidu S2: Real-Time Interactive, Editable, and Spatial Video Generation | 实时数字人生成(720p) + 实时流式视频编辑(4 类任务) + VR 空间视频 | 清华+生数科技, 2026-09 | [demo](https://vidu.com/vidu-stream) | ✅ |
| [avatar_forever](./avatar_forever/analysis.md) | Avatar-Forever: Decoupled Parallel Training for High-Quality Real-Time Infinite Avatars | 音频驱动实时数字人:全参 DMD 管少步、RRT LoRA 管长时,部署时权重相加;ForeverCache 推理缓存(近似) | PolyU + ByteDance + AMD, 2026-08 | [project](https://leeruibin.github.io/avatarforever-project-page/) | ✅ |
| [virdm](./virdm/analysis.md) | ViRDM: Taming Representation Distribution Matching for Few-Step Causal Video Generation | 少步因果视频:用冻结 V-JEPA+SigLIP2 表示空间的 MMD 替换 DMD 的 teacher+critic,只训 generator | Northeastern + Adobe Research, 2026-09 | [project](https://neu-vi.github.io/ViRDM/) | ✅ |
| [dart](./dart/analysis.md) | DART: Distillation-Aware Reparameterization for Training-Free LoRA Reuse in Few-Step Video Diffusion Models | 蒸馏后 LoRA 复用:bridge 坐标搬运 + 目标调度下逐通道响应校准(闭式岭回归),免训练 | 电子科大+清华+哈工大+腾讯, 2026-09 | [arXiv](https://arxiv.org/abs/2609.20051) | ✅ |
| [ar_video_memory](./ar_video_memory/analysis.md) | The Past Frames the Future: Memory for Autoregressive Video Generation — A Survey | 综述:自回归视频生成中的记忆(载体/功能/操作/学习/评测五视角,417 篇参考文献) | HKUST+CityUHK+FDU 等 16 家机构, 2026-09 | [github](https://github.com/HaroldChen19/Awesome-AR-Video-Memory) | ✅ |
| [casa](./casa/analysis.md) | Exploring Data-Free LoRA Transferability for Video Diffusion Models | 蒸馏后 LoRA 复用:奇异子空间路由分析 + 簇级谱仲裁(免数据免训练) | 港科大(广州)+南大+哈工大(深圳), ICML 2026 | [github](https://github.com/Noahwangyuchen/CASA) | ✅ |
| [dymd](./dymd/analysis.md) | DyMD: Preserving Interaction Dynamics through Distribution Matching Distillation in Few-Step Video World Models | 机器人操作 I2V 的 DMD 蒸馏(PF-Wan 14B→4 步双向 1.3B):按 rollout 与配对真实视频的 V-JEPA 运动一致性混合 base schedule 与 teacher-velocity turning prior 采 re-noise timestep + 按预测拟合难度给 critic FM loss 加权 | 北航+京东 JD Future Academy, 2026-09 | [arXiv](https://arxiv.org/abs/2609.31349) | ✅ |
| [duomatching](./duomatching/analysis.md) | DuoMatching: Joint-Marginal Distribution Matching for Few-Step Video Generation | few-step 视频 DMD 提质：joint DMD（视频 teacher）+ marginal DMD（图像 teacher/帧），LatentBridge 桥接 VAE 空间，LVS 分配时序监督预算 | MMLab CUHK+ByteDance+HKUST, 2026-10 | [project](https://johnzhan2023.github.io/DuoMatching/) | ✅ |
| [flashforward](./flashforward/analysis.md) | In-Flight KV Cache with Clean Anchors for Faster Autoregressive Video Diffusion (FlashForward) | 少步因果 AR 视频的多卡低延迟调度:复用每次去噪前向的同 stage KV(无纯建 cache 前向),4 个 stage 分到 4 卡形成 wavefront;planner 先生成稀疏 clean anchor 弥补带噪历史 | Meta + NTU S-Lab, 2026-09 | [project](https://yikai-wang.github.io/FlashForward) | ✅ |
| [longlive_plug](./longlive_plug/analysis.md) | LongLive-Plug: Once-for-All Distillation for Video Generation | 蒸馏能力复用:base 上把单次前向 CFG、4 步 DMD2、长上下文纠错各蒸成一个 LoRA,免训练挂到同一 base 的下游模型(54 个,3 个有定量);CFG LoRA 权重当引导旋钮 | NVIDIA, 2026-09 | [project](https://nvlabs.github.io/LongLive/LongLive-Plug/) | ✅ |
| [omnixref](./omnixref/analysis.md) | OmniXRef: A Unified Framework for Multimodal Multi-Reference Video Editing | 多参考视频编辑:文本/图/视频参考统一成"任务定义 + 指令 + 参考"的 reference bank,冻结 Qwen3-VL-8B + 单流 DiT;Mix-Patchify 粗 patch 参考 + R²-RoPE 预留槽位 | Brown + Adobe Research, 2026-10 | [project](https://oliver-cong02.github.io/OmniXRef.github.io/) | ✅ |
| [ptd](./ptd/analysis.md) | PTD: Parametric Trajectory Distillation for Few-Step Video Generation | 少步视频蒸馏(只用轨迹监督):学生每步输出平均速度 + 多项式曲率,在自己的曲线上两点查询 teacher,一个速度最小二乘;推理丢掉曲率头。MiniMax-H3 33B(每跳 LoRA)与 Wan2.1-14B 4 步 | NVIDIA+EPFL+Stanford, 2026-10 | [project](https://alan-lanfeng.github.io/PTD) | ✅ |
| [rediverse](./rediverse/analysis.md) | ReDiverse: Restoring Diversity in Distilled Image and Video Generators by Probing Activations | 少步学生多样性修复(不重蒸):探针发现第 1 步某个中间 block 的激活 PR 坍缩,在该处用 200 步 LoRA 回归 teacher 激活(FT)或沿 teacher PCA 方向加扰动(TF)。SDXL/SD3/Wan2.1-14B/MiniMax-H3 | UIUC+fal+JHU, 2026-11 | [github](https://github.com/H-furkan/rediverse) | ✅ |
| [apex](./apex/analysis.md) | Few-Step Streaming Video Generation via Condition Shifting | few-step 流式音视频蒸馏(I2V avatar) | 清华+生数科技+西湖大学, 2026-11 | [arXiv](https://arxiv.org/abs/2611.14033) | ✅ |
| [pixvid](./pixvid/analysis.md) | Back to Pixels: Lifting Latent Video Diffusion into Pixel Space | pixel 空间视频生成(lift latent → pixel, 逐帧 token, 2× 分辨率同 token 预算, 34 ms 延迟) | Roblox+UC Merced+UPenn+UT Austin, 2026-11 | [project](https://chenshuo20.github.io/PixVid/) | ✅ |
| [pika_enact](./pika_enact/analysis.md) | Pika Enact: Creating Scenes that Respond to You（研究博客） | 实时交互流式视频生成（鼠标拖拽+语音导演+3D 摄像机控制） | Pika Labs, 2026-11 | [blog](https://pika.art/blog/pika-enact) | ✅ |
| [agentic_longlive](./agentic_longlive/analysis.md) | Agentic LongLive: Asynchronous Agentic Memory for Long Video Generation | 实时 AR 视频异步记忆 Agent（跨镜次身份/状态/位置一致性） | NVIDIA+MIT+CUHK, 2026-11 | [arXiv](https://arxiv.org/abs/2611.34907) | ✅ |
| [vibe_video_agent](./vibe_video_agent/analysis.md) | VibeVideoAgent: Closing the Perceptual Loop for Code-Driven Video Generation | 代码驱动视频生成感知闭环框架（无需训练；七原语 MCP 感知；多时钟 Media 规约；分阶段协议） | KlingAI Research, 2026-11 | [arXiv](https://arxiv.org/abs/2611.34237) | ✅ |
| [genrender_survey](./genrender_survey/analysis.md) | Video Models as Generative Renderers: Foundations, Interfaces, Systems, and Beyond | 视频模型作为生成式渲染器综述（规约阶梯 T0-T3b；8 内容因子；340+ 工作；72 代表系统；评测体系与六大开放方向） | CUHK/HKUST 等多机构, 2026-12 | [arXiv](https://arxiv.org/abs/2612.02428) | ✅ |
| [seoul_drive_model](./seoul_drive_model/analysis.md) | Seoul Drive Model: Turning Real-World Streets into Programmable Driving Worlds | 可编程驾驶世界模型（城市级交通仿真×街景视频生成；LLM server-client agent 架构；Consensus Cache 多视角外观一致性；首尔真实道路网+C-ITS 信号数据） | KAIST AI+NAVER AI Lab+SNU AIIS, 2026-12 | [arXiv](https://arxiv.org/abs/2612.11222) | ✅ |
| [proxyeditor](./proxyeditor/analysis.md) | ProxyEditor: Learning Task-Agnostic Video Editing via Edit-Local Executable 3D Proxies | 代码驱动视频编辑（LLM agent 只为编辑差异写 Three.js 灰模代理，0.28 美元/条；INT8 MiniMax-H3 + LoRA 前 5 步照代理渲染；只训 5.3k 时序编辑，零样本迁移到推理/参考/空间） | 北京大学（单作者）, 2026-12 | [arXiv](https://arxiv.org/abs/2612.10888) | ✅ |
| [sensenova_code2video](./sensenova_code2video/analysis.md) | SenseNova 6.8 Code2Video: 首个开源代码驱动视频创作模型 | 代码驱动视频创作（Vibe Video 范式）；不生成像素而生成可执行渲染代码；从 Qwen3.8-27B 微调（27B/512K）；8 类工艺指南（运动图形/解说/仿真/3D/音乐同步等）；与 VibeVideoAgent 七原语验证体系配套；代码渲染精确文字/数据/物理/时序，扩散模型不可及；以 Claude Code 为推荐 Harness（2000轮/10h+），在写实影像外补全代码驱动路线 | SenseNova, 2026-12 | [GitHub](https://github.com/OpenSenseNova/SenseNova-6.8-Code2Video) | ✅ |
| self_forcing | Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion | 长 T2V | NeurIPS 2025 (Adobe) | [github](https://github.com/guandeh17/Self-Forcing) | ⏳ |
| causvid | From Slow Bidirectional to Fast Autoregressive Video Diffusion Models | 短 T2V | CVPR 2025 (MIT/Adobe) | [github](https://github.com/tianweiy/CausVid) | ⏳ |

## 阅读建议顺序

按时间顺序读最舒服:
1. **CausVid** 先建立基本框架(双向→因果、ODE Init、DMD)
2. **Self-Forcing** 看 CausVid 的痛点(train-test gap)是怎么解的
3. **LongLive 2.0** 看怎么用工程基础设施反推算法精简
4. **SANA-Streaming** 看 V2V 编辑(任务转向)+ Hybrid 架构 + Cycle-Reverse 训练正则

## 关键对照表(三篇横向对比)

| 维度 | CausVid | Self-Forcing | LongLive 2.0 |
|------|---------|--------------|--------------|
| 训练范式 | DF | Self-rollout | Teacher Forcing |
| 是否需要 ODE Init | ✅ | ✅ | ❌ |
| 是否 data-free | ❌ (LMDB latents) | ✅ (prompt only) | ❌ (long videos) |
| Train-test gap | ⚠️ 存在 | ✅ 消除 | ⚠️ 用 error recycling 缓解 |
| 长视频策略 | 分段重启 | Rolling KV cache | 原生长训练 + Multi-Shot Sink |
| 推理步数 | 4 步 | 4 步 | 4 步(可降到 2 步) |
| Few-step 实现 | 主训练管线 | 主训练管线 | LoRA 旁路 |
| 精度 | BF16 | BF16 | **NVFP4 (W4A4)** |
| 多镜头支持 | ❌ | ❌ | ✅ |
