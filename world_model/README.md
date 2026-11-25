# World Model 方向

世界模型方向的论文阅读笔记。目前分成两条互不相交的支线：

- **视频世界模型**：长时生成、几何一致性、物理可控（EVOKE）
- **世界-动作模型（World-Action Model）**：把未来视觉预测当作机器人策略的辅助目标（WorldDiT）

## 论文谱系

```
支线 A：交互式视频世界模型
├── GameNGen (Google, 2024) — 扩散模型首次实时交互游戏
├── DIAMOND (2024) — world model + RL 交互
├── Self-Forcing (Berkeley, 2025) — SFD 蒸馏原型，10s 内
├── Alaya-EVOKE (USTC+Alaya, 2026-08)
│   ├── World State Bank: Pi3X 点云几何持久化
│   ├── Sparse Teacher: O(N) 跨 chunk 评分
│   └── Self-Forced DMD: 90s 全窗口蒸馏
└── H3-World (Tencent+NUS+HKPolyU, 2026-09)
    ├── 动作→自然语言句子（9×16=135 组合）
    ├── per-latent 独立文本绑定（37 句/clip，独立编码）
    └── Single-Egress Directed Mask：Ak 只和 Vk 双向互见

支线 B：世界-动作模型（机器人策略 + 未来视觉预测）
├── 大 VLM 当动作骨干（主流范式，3B–10B）
│   ├── OpenVLA / OpenVLA OFT / π0 / π0.5 / GR00T N1
│   └── ACoT VLA / MMaDA VLA / VLANeXt（LIBERO 96–98.5）
└── 不用大 VLM（sub-billion）
    ├── Diffusion Policy (2023) / Octo (2024) / DiT Policy (2024)
    ├── DreamVLA (2025) — 独立 dream 分支做视觉预测
    └── WorldDiT (Bagel Labs, 2026-07) ← 支线 B 首篇
        ├── 单个共享 DiT 同时出 action velocity 和 RGB patch velocity
        ├── action-safe attention：动作 query 读不到 noised RGB target
        └── 推理时整条视觉路径被摘除（训练有监督、部署无开销）
```

## 论文列表

| 论文 | 简称 | 支线 | 发表 | 一句话 |
|------|------|------|------|--------|
| [Spatial Memory Intelligence: Endowing World Models with Understanding-Driven Long-Term Memory](./smi/analysis.md) | smi | A 交互式视频世界模型（记忆管理） | CUHK(SZ)+Alibaba+南大+Lovart AI+Didi, 2026-10 | 首个用 MLLM（Qwen3.5-4B）作空间记忆管理器：四原子操作（聚类+稀疏化+动作感知检索+可靠性过滤），83.68% 记忆稀疏化，Camera-Constrained Consistency +26%，×1.38 延迟；几何/语义检索均存在结构性局限，MLLM 推理弥补两者 |
| [Alaya-EVOKE: From Linear-Scaling Supervision to Endless World](./evoke/analysis.md) | evoke | A 视频世界模型 | USTC+Alaya Lab, 2026-08 | WSB + Sparse Teacher + SFD，首个 90s 几何一致交互视频生成 |
| [WorldDiT: A Unified Diffusion Architecture for World and Action Modeling](./worlddit/analysis.md) | worlddit | B 世界-动作模型 | Bagel Labs, 2026-07 | 399M 参数共享 DiT 同时回归 7 步动作与未来归一化 RGB patch，推理时摘掉视觉路径，LIBERO 均值 94.9% 落在 sub-billion Pareto 前沿；但报告值含 60% 非 held-out episode 且无消融 |
| [Agentic Game Development as a Verifiable Trajectory Data Engine for Scaling World Models](./awomo/analysis.md) | awomo | C 可验证游戏数据引擎 | NUS+InfRec+Berkeley+HKUST, 2026-08 | 把游戏开发轨迹(intent+edit+engine check+repair+acceptance)包装成 RLHEV 递归数据飞轮，替代 CLIP 等模糊奖励；UnitySceneBench Full RLHEV Primary 0.681 vs Engine-only 0.55，Unity→held-out Unity 0.25→0.75，embodied +48.43% D4RL |
| [ABot-World-0: Infinite Interactive World Rollout on a Single Desktop GPU](./abot_world_0/analysis.md) | abot_world_0 | A 交互式视频世界模型 | AMAP CV Lab, 阿里巴巴, 2026-07 | h3world 训练数据的来源。8 维键盘 multi-hot 打包×4 加性注入 + 负时间 RoPE 身份记忆 + Teacher Forcing→ODE Distillation→LongForcing 三阶段蒸馏 + LightVAE/FP8/SageAttention2/Fast-RoPE/有界 KV cache 全栈优化，单张 RTX 5090 跑 1280×704 最高 16 FPS、1.2s 首帧延迟；Table 2 保留 OOM 行证明「少步采样≠实时交互」。⚠️ 但 WorldRoamBench 是自家做的且七项无一第一、数据基建零消融无规模数字、24h 宣称只有关键帧图 |
| [GameWAM: A World Action Model for Video Games](./gamewam/analysis.md) | gamewam | D 世界-动作模型(游戏) | 复旦+LIGHTSPEED+清华 SIGS, 2026-09 | 并行 Video DiT + Action DiT 联合 flow matching,predict-long/execute-short(P=16/E=8),原生 22 维键鼠不做离散化 + per-step router 切 gameplay/GUI,三级记忆;MCU Avg Mini 50.7/All 46.6 与 ViZDoom 四图第一。真正的贡献是发现并诊断 LASI:采样噪声的低频分量被迭代生成路径放大近 7 倍后盖印到输出动作上(donor swap 94.8% / zeroing 99.25% / 闭环置换检验 p=0.001)。⚠️ 但零视频预测指标、主结果建立在未量化的 LASI 缓解上、训练片段跨度比评测上限短约 15× 致长期记忆很可能从未被训到 |
| [SolarWM: Open Data and Scalable Training for Long-Horizon Video World Models](./solarwm/analysis.md) | solarwm | A 交互式视频世界模型(开源基建) | 港中深+SLAI+NUS+NVIDIA 等, 2026-09 | 1.43M clip/25.85 TB 多源数据引擎(先全量处理后选择、rejected 带原因发布、三命名空间分离)+ 双向(fused-PRoPE)→TF-AnyFlow→DMD 三阶段在四个骨干(Wan2.2-5B/14B、LTX-2.5-22B、MiniMax-H3-33B)上实例化;只训 5s 出小时级 rollout,不用 attention sink。数据工程规范是仓库同类里最严谨的。⚠️ 但全文零量化零消融却两次宣称 SOTA,因果结果只有 5B 一个模型 |
| [H3-World: Turning Language Understanding into World Control](./h3world/analysis.md) | h3world | A 交互式视频世界模型 | Tencent+NUS+HKPolyU, 2026-09 | 把键鼠动作翻成「角色子句+相机子句」文本，逐 latent 绑定单出口路由（Ak 只和 Vk 互见），33B MiniMax-H3 上只训 0.199% LoRA（65.6M）；但全文仅一组光流数字、路由无消融、52 个未见组合只定性测了 1 个 |
| [Programmable World Model](./pwm/analysis.md) | pwm | A 交互式视频世界模型 | Alaya Lab, 2026-09 | 把世界状态维护与视觉渲染彻底解耦：确定性引擎执行可编程规则维护 OBB+属性+关系，State Compiler 投影为 Identity/Semantic/Direction 三张控制图，LingBot-World-v1 冻结主干+ControlNet 渲染；CombatStateBench Count Acc. 94%/State Acc. 98%，超 baseline 53-90pp |
| [Matrix-Game 3.5: Enhancing Real-Time Streaming Interactive World Models with Patch Memory](./matrix_game_35/analysis.md) | matrix_game_35 | A 交互式视频世界模型 | Riemann Dynamics, 2026(无 arXiv) | 把记忆粒度从「帧」降到「patch」：历史 latent patch 经深度+位姿反投影到 3D、目标相机视锥 z-buffer 查询、散射成对齐画布；相机几何用 Warped PRoPE 折进单次 softmax(零新增参数)。位姿精度大赢(旋转误差 4.50→1.63),但零消融 |
| [AlayaWorld: Interactive Long-Horizon World Modeling](./alayaworld/analysis.md) | alayaworld | A 交互式视频世界模型 | Alaya Lab(盛大), 2026-07 | 把视觉上下文做成预算固定的四路 prefix(sink+6帧时序+最多10帧空间记忆+最近帧),每 chunk 计算量恒定、horizon 原则上无界;空间记忆沿用 GEN3C(forward splatting + coverage mask 当 attention key bias);error bank 回放模型自己的残差抗漂移;DMD+self-forcing+++consistency 三项合一,30步→4步。iWorld-Bench 8 项赢 7 项,但零消融 |
| [AI for Games in the Foundation Model Era](./ai_for_games/analysis.md) | ai_for_games | E 综述 | NUS+NTU, 2026-09 | 六角色框架（Play/Model/Design/Build/Runtime/Test）+ 三递归问题（Boundary/Transfer/Evidence）系统梳理 400+ 篇游戏 AI 文献；关键发现：基础模型扩展接口但不消除游戏专属结构，证据在有界 Play 最强（ARC-AGI-3 GPT-6 Astra 62.71%），在持久世界状态和跨 session 运行时最弱；Artifact Reuse ≠ Capability Transfer，三独立测试（Compatibility/Use/Benefit）缺一不可 |
| [WorldCrafter: Consistent Video World Model with Implicit 3D-aware Memory](./worldcrafter/analysis.md) | worldcrafter | A 交互式视频世界模型 | Tencent IEG ARC Lab+北大, 2026-09 | LagerNVS 初始化 Memory Encoder（无深度/warping）+ Pose-guided Readout + max-coverage FoV 贪心检索，4 阶段训练 + 双模型 pyramid 蒸馏；重访 LPIPS 0.186（-fast）全榜第一，相机控制三指标全胜，内存处理 21.7× 快于深度方法；代价是每 chunk 全量重编码历史（非增量） |
| [PixVerse R2: Scaling Real-Time Omni World Models（技术博客）](./pixverse_r2/analysis.md) | pixverse_r2 | A 交互式视频世界模型 | PixVerse Research, 2026-08 | 实时音视频世界模型的工业博客:持续预训练的 Omni Causal AR(四类控制、变长 chunk、Hybrid TF/DF + 有界相对 RoPE、Sink/Rolling/Object KV 三路记忆、Error Bank)+ 同一因果骨干兼任 ODE 初始化与 DDMD teacher;零规格、零对比、零消融 |
| [HappyWorld-Bench](./happyworld_bench/analysis.md) | happyworld_bench | F 评测基准(视频/空间/具身) | Alibaba Token Hub+BIGAI+清华+南大+北大, 2026-09 | W1–W6 能力分级统一视频/空间/具身三赛道(1,138/300/254 case)+Arena Elo;同单位的 HappyOyster 视频赛道第一且未披露,其领先全来自清单类指标;空间 W4 空操作可得 57.14;105 个汇总分复算全对 |
| [Training Object Permanence in World Models](./wrop/analysis.md) | wrop | F 评测基准(物体恒存,附合成训练数据) | CMU+USC+JHU+Oxford+Stanford 等 16 校, 2026-09 | 150 个手写 Blender 生成器×6 个认知范式(遮挡/容器/阻挡/下落/碰撞)的 V2V 续写基准+150 万训练样本+14 模型人评 Elo;微调 Cosmos3-Nano 得 PWM-WROP,续写类第一。但考题种子=训练同槽位种子末 5 位、300 题仅 176 个场景,且无底座对照 |
| [FrameMorrow: Future-Guided Frame Selection with Prospective Tokens for Long-Horizon Video Generation](./framemorrow/analysis.md) | framemorrow | A 交互式视频世界模型（选帧插件） | NUS+哈工大（深圳）, 2026-09 | 16M 参数前瞻选帧器：因果 Transformer 自回归预测 M=4 个 Prospective Token，以 DINOv2 视觉对应作未来监督（Spearman ρ=0.42 接近 oracle 0.51），plug-and-play 覆盖 11 种骨干（含闭源 Seedance 2.0/Kling O3）；Causal Forcing Avg Rank 4.83→1.33，一致性偏好 62.7% vs native 16.7%；K=4 帧预算极小、训练数据 10K 视频、代理指标与生成效用差距 ρ=0.09 |
| [SolarRenderer: Few-Step Generative Reference Rendering](./solarrenderer/analysis.md) | solarrenderer | G 生成式渲染(引擎结构→视频) | NUS+LIGHTSPEED+港中深+SLAI+港科大(广州), 2026-10 | 冻结 MiniMax-H3 33B,结构视频走原生 reference 通路并拿目标帧的 RoPE 位置,不标类型、只用两句固定描述,一个 control LoRA 跟随灰盒/语义图/深度/身体网格,泛化到骨架、线稿、点云等 11 种未见表示;structure-guided DMD 只后训练 4 步加速 LoRA(160 次 generator 更新),比自己的 50 步快 12.3×。但证据几乎全靠 Gemini 裁判:对同 backbone 的 LynnReal-Omni 泛化集打平、未见表示上低 6 分,自动指标多处相反,流式版本无结果 |
| [Code World Model: Coding Agent as World Brain](./cwm/analysis.md) | cwm | G 代码驱动世界模型 | Westlake AGI Lab+NTU, 2026-08 | Coding Agent（GPT-5.6 Sol）写可执行代码维护持久世界状态，轻量确定性编译器压成 1/16 分辨率 Proxy Video，MiniMax-H3（rank-128 LoRA，596M 参数）在 5.6h GTA V 数据上做视觉渲染；5 个多风格 Prompt 定性验证 Proxy 时空跟随+rich visual detail；局限：训练规模小、Agent 无法从零构建复杂开放世界 |
| [ATAS: Any Time, Any Space — A World-State-Centric Framework for Agentic Video Generation](./atas/analysis.md) | atas | H 智能体长视频生成框架 | 浙大+Monash+BAIR/UC Berkeley+Adelaide, 2026-10 | 编译剧本为显式(scene,anchor,camera,time,event)分镜请求，场景记忆（静态点云注册坐标系）+ 事件记忆（动态点云按 scene+event+time 检索）双级持久状态；三重门控（film review + 注册 + 状态检查）解耦视频交付与状态入库；4 后端全赢 Wan 3.0 Avg 0.734 vs ReCA 0.648，空间重访 PSNR_C 15.968 > ViewCrafter 15.255，人类评分 6/6 指标第一 |
| [VibeGame: Prompt-to-Game Development with AI-Native Engine and Self-Evolving Adversarial Agent Team](./vibegame/analysis.md) | vibegame | I Prompt-to-Game 开发框架 | PRLab 南京大学+S-Lab NTU+Liblib.ai, 2026-08 | AI-native Phaser 引擎（全文本结构化项目+帧同步运行时+源码内嵌）+ 8 角色对抗 Agent 团队（Claude Opus/Sonnet/Haiku+GPT-5.x，实现与评审彻底分离）+ 无训练自演化（skeleton/module/contract 三层复用）；支持 IP 迁移/玩法迁移/规则迁移，仅 qualitative 评估 |
| [ViDecide: Teaching Video Diffusion Models to Reason and Plan Step by Step](./videcide/analysis.md) | videcide | J 视频扩散模型多步规划 | S-Lab NTU+KlingAI Research+CUHK, 2026-11 | 因果生成+视觉 EOS 自适应终止，决策聚焦训练（高噪 s=10），CFT 把稀疏视频奖励转化为对失败噪声的精确矫正；平均严格成功率 23.3%→83.8%，分布外更大棋盘/更长路径泛化，优于 Flow-GRPO/DiffusionNFT 等 RL 后训练 |

## 核心问题

**支线 A（视频世界模型）**

1. **生成时长**：现有方法 ≤10s，EVOKE 突破到 90s
2. **几何一致性**：相机运动后场景重访时不抖动/重影
3. **交互可控**：per-chunk 文本 prompt 动态切换（Evocation）
4. **监督代价线性增长**：teacher 全序列评分显存爆炸 → Sparse Teacher 解决

**支线 B（世界-动作模型）**

1. **规模与架构的贡献无法分离**：几十亿参数的策略里，强控制来自动作设计还是预训练骨干？
2. **视觉预测目标该多重**：WorldDiT 把 RGB 损失权重压到 0.001（动作是 0.1），目标削到 1/3 patch 且逐 patch 白化 —— 到底还剩多少"世界建模"
3. **训练有、推理无**：辅助目标怎么设计才能在部署时无损摘除（答案：action-safe attention）
4. **评测协议**：LIBERO 上跨论文的 episode 数、渲染后端、是否 per-suite 微调都不统一，排名不可直接比

## 交叉引用

- **[ReWorld](../video_generation/reworld/analysis.md)**（video_generation 方向）也是交互式世界模型，与支线 A 同源
- **[DreamX-Creator 1.0](../video_generation/dreamx_creator/analysis.md)** 与 H3-World 同以 MiniMax-H3 为参照系：前者把它当最强开源对照（多数音频指标打不过），后者把它当改造底座
- **[MMOE](../image_generation/mmoe/analysis.md)** 的 attention-residual 跨深度复用，与 WorldDiT 的 register token / block-causal 设计属于同一层面的 DiT 内部改造
