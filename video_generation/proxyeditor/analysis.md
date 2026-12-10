# ProxyEditor: Learning Task-Agnostic Video Editing via Edit-Local Executable 3D Proxies

**论文**: [arXiv:2612.10888v1](https://arxiv.org/abs/2612.10888)（cs.CV，2026-12-07，14 页：正文 10 页 + 参考文献 4 页，无附录）
**作者**: Yuanhong Zheng（北京大学），**单作者**
**代码**: [Yuanhong-Zheng/proxyeditor](https://github.com/Yuanhong-Zheng/proxyeditor)。截至 commit `361b9f9`（2026-12-09）只有项目主页（页面构建脚本、演示视频、`benchmark.json`），**没有方法代码、没有权重、没有 LICENSE 文件**。README 的 Release Plan 里，LoRA 权重、Stage 1 编译器、Stage 2 推理代码三项都还没勾
⚠️ 底座是开源的 INT8 MiniMax-H3，其权重受 MiniMax H3 Community License 约束（见 [H3 Streaming VAE 笔记](../../inference_acceleration/h3_streaming_vae/analysis.md)），基于它训出的 LoRA 大概率也受这份许可约束 [待确认]

> 📖 **怎么读**：对"代码驱动视频生成""LLM 当评委的编辑基准""flow matching 的 shift 调度"不熟的话，先看 [§2 补充知识](#2-补充知识)。只想知道结论看 §1 和 [§7](#7-争议与权衡)。

---

## 1. 一句话定位

**ProxyEditor 把视频编辑拆成两步：先让一个多模态编程 agent 根据源视频和编辑指令，写一段只描述"要改的那部分"的 Three.js 3D 程序，渲染成一段灰模代理视频（proxy）；再让一个加了 LoRA 的 MiniMax-H3 视频模型，同时看源视频和这段代理视频，渲染出真实的编辑结果。** 规划（时序、轨迹、接触、几何）交给 3D 代码，视频模型只学"照着代理渲染"这一件事。所以作者只用 5,352 条时序类编辑数据训练，就声称能零样本迁移到因果推理、参考图、空间这三类没训练过的编辑任务。

![Fig 1](./figures/fig1_overview.png)

*Fig 1：(a) 两个零样本例子（绳子打两个结、把雕塑变成参考图里的立方体），ProxyEditor 都拿到 5/5，H3-Proprietary 和 Wan 3.0 基本没改动或改错；(b) 四个赛道上和闭源编辑器的对比（注意纵轴不从 0 开始）；(c) 代理生成成本从 5.65 美元/条降到 0.28 美元/条。*

| 设置 | 数字 | 出处 |
|---|---|---|
| OmniEdit-Bench Overall（0–5，Gemini-3.1-Pro 打分） | H3-Open (INT8) 2.62 → **ProxyEditor 3.34**；H3-Proprietary 3.06，Wan 3.0 3.02，Seedance 2.5 2.56 | Table 1 |
| 分赛道（H3-Open → ProxyEditor） | Temporal 1.30 → 2.51；Reasoning 1.98 → 2.88；Reference 2.77 → 3.47；Spatial 3.76 → 4.03 | Table 1 |
| 同数据对照：不用代理、只用文本训 LoRA | Overall 3.03（ProxyEditor 3.34） | Table 3 |
| 代理生成成本 | 全场景重建 5.65 美元 / 2.68M token → 本文编译器 0.28 美元 / 68.5k token（20.2×） | Table 2 |
| 代理验证通过率 | 首次 58.7%，最多修补 4 轮后 92.9% | Fig 5 |
| 训练 | rank-32 LoRA，1 epoch，batch 24，5,352 条时序编辑（ProxyTemp-5K） | §4.1 |

🔴 **我认为要打六个折扣**：

1. **"零样本"指的是渲染器没见过这类任务，不是整个系统没见过。** 推理类编辑的"推理"是 Stage 1 的前沿 LLM 编程 agent 做的（按 Table 2 的定价推断是 Kimi K3.1 Pro），渲染器只负责把 agent 画好的 3D 结果渲染成真实画面。所以和 Wan 3.0、Seedance 这些单模型编辑器比，ProxyEditor 是"前沿 LLM 规划 + 视频模型渲染"的系统，多用了一个 LLM 和每条约 5 次 API 调用。论文把它写成"开源模型超过闭源编辑器"，不完全是同类比较。
2. **Overall 列和分赛道分数对不上，而且偏差都朝"对手更低"的方向。** 按论文给的赛道题数（240/200/50/200）加权，ProxyEditor、H3-Open、Wan 3.0、No-Proxy LoRA 的 Overall 都能还原；但 H3-Proprietary 报告 3.06，加权得 3.11；H3+Proxy（免训练）报告 2.77，加权得 2.86；Grok、Runway、KlingV3、Wan2.7、JoyAI 也都低了 0.1–0.28。论文只说 Overall 是 "accuracy-gated aggregation"，没给公式（[§6](#6-数字核对)）。若按加权平均，ProxyEditor 对 H3-Proprietary 的领先从 +0.28 缩到约 +0.24，"LoRA 比免训练代理高 0.57"缩到约 0.48（推算）。
3. **在自己的消融里，ProxyEditor 不是 Overall 最高的变体。** 全场景代理 3.37、全程代理条件 3.38，都高于默认的 3.34。论文选默认配置的理由是成本（全场景贵 20 倍）和保真度指标；这两个理由都成立，但"edit-local 不损失质量"主要靠 Reasoning 赛道的 +0.55 撑着，而这个赛道只有 50 题。
4. **没有方差，评测噪声不小。** 主表和消融都是单次运行，没有置信区间。Fig 4 里 ProxyEditor 的 Reference 分数在相邻 checkpoint 间会从 3.39 掉到 3.21 再回到 3.39（读图），波动约 0.18，和"比 No-Proxy LoRA 高 0.43""比 H3-Proprietary 高 0.10"是同一量级。
5. **关键实现没写**：
   - 代理视频怎么接进 H3：是通道拼接、序列拼接，还是走 H3 原生的参考视频通路，论文没说；
   - ProxyTemp-5K 的目标视频从哪来：时序编辑的真值视频（比如"把举手推迟几秒"）怎么得到，没写；18 个类别也只举了 4 个例子；
   - 训练硬件、训练时长、推理耗时、CFG 强度都没给。

   代码和权重也还没放，目前无法复现。
6. **训练和测试时的代理来源不同。** 离线造 ProxyTemp-5K 时，agent 能看到源视频和**真值目标的关键帧**；测试时只能看源视频和指令。训练用的代理更准，测试代理的错误渲染器没见过；这种差异有多大影响，论文没有分析。

📌 **值得学的地方**：

- **"只建模要改的部分"这个思路**：源视频已经提供了外观、光照、身份，3D 代理只需要描述变化的几何和时序。这让代理生成成本降了 20 倍，也让 agent 的注意力集中在编辑本身。
- **编译器的工程设计可以直接借鉴**：先输出 JSON 计划再写代码；预置关节骨骼、时间线等可复用模块；渲染前自动审查（背景必须是中性色、不能出现静态场景）；用"源帧 vs 代理帧"的成对图检查；出错只做精确的 diff 修补，最多 4 轮。修补把通过率从 58.7% 提到 92.9%，每条只多 0.063 美元。
- **前 5 步给代理、后 15 步撤掉**（Eq.3）：代理只在高噪声阶段决定结构和运动，低噪声阶段只看源视频补细节。这让保真度三项都显著提高（Table 4，p < 0.003），代价是 Overall 低 0.04（不显著）。
- **样本效率的证据最扎实**：同样数据下，1,008 条就超过不用代理训满 5,352 条的结果（Fig 4）。

---

## 2. 补充知识

### 2.1 指令视频编辑的三条路线

| 路线 | 做法 | 例子 | 本文的批评 |
|---|---|---|---|
| 免训练 | 改预训练模型的注意力或采样过程 | TokenFlow、FlowEdit | 只能改外观和局部属性，做不了轨迹、接触、因果变化 |
| 大规模监督微调 | 在几百万条"源视频 + 指令 + 目标视频"上训练统一编辑模型 | VACE、Kiwi-Edit、JoyAI-Video-Edit；数据集 InsViE-1M、Señorita-2M、OpenVE-3M、Ditto-1M | 规划和像素生成纠缠在同一组权重里，容易记住训练域的捷径，换任务就不行 |
| 3D / 物理引导 | 从源视频提取点云、网格、刚体场景，再操作 | Shape-for-Motion、VideoPhysEdit | 依赖从已有帧里抽的几何或固定物理模板，做不了开放式的时序编排和因果推理 |

ProxyEditor 属于第三类的变体，但 3D 内容不从视频里抽，而是由 agent 根据指令现写。

### 2.2 代码驱动视频生成（code-to-video）

让 LLM 写渲染程序（Three.js、Blender 脚本），先出一段灰模或低保真视频，再让视频模型把它"渲染"成真实画面。相关工作有 [VibeVideoAgent](../vibe_video_agent/analysis.md)、WorldDraft、Code Video Model（Liang et al. 2026）。这些工作多数是从零生成整个场景，WorldDraft 还指出全场景草稿成本高、外观会泄漏到结果里。ProxyEditor 的区别是做**编辑**：源视频已经有了，代理只画差异。综述见 [生成式渲染器综述](../genrender_survey/analysis.md)。

### 2.3 Rectified flow 和 shift 调度

H3 是 rectified flow 模型：`z_σ = (1−σ)·z_0 + σ·ε`，网络预测速度 `v = ε − z_0`。推理时 σ 从 1 走到 0。shift 调度把均匀的 `u ∈ [0,1]` 映射成：

$$
\sigma(u)=\frac{s\,u}{1+(s-1)\,u},\qquad s=12
$$

s 越大，越多的步数落在高噪声区（全局结构和运动在这里形成）。20 步 Euler 时，第 5 步结束对应 `u = 0.75`，`σ = 12×0.75 / (1+11×0.75) ≈ 0.973`（我验算过，和论文的 `σ_cut ≈ 0.973` 一致）。也就是说，**前 5 步只把噪声从 1 降到 0.973**，但这正是结构定型的阶段。

### 2.4 OmniEdit-Bench 和 LLM 评委

OmniEdit-Bench（Miao et al. 2026）是一个视频编辑基准，本文用其中 690 个视觉任务：

| 赛道 | 题数 | 内容 |
|---|---|---|
| Spatial | 240 | 插入、删除、移动、换姿势 |
| Temporal | 200 | 延迟、变速、倒序、渐变 |
| Reasoning | 50 | 需要因果或物理推理（打结、撞倒保龄球瓶） |
| Reference | 200 | 按参考图改形状、风格 |

评分由 Gemini-3.1-Pro 按 0–5 分打，分 Accuracy、Preservation、Realism、Consistency 四个维度，Overall 是"准确性把关的综合分"。基准论文报告这个评委和人类的 Spearman ρ = 0.934。本文另用 GPT-6.2-Sol 复评，Pearson r = 0.996，但没说是在什么粒度上算的相关。

⚠️ 一个细节：所有 H3 变体都用了 H3 官方的 Gemini-3.1-Pro prompt 增强器（§4.1），而评委也是 Gemini-3.1-Pro。

---

## 3. 方法

![Fig 2](./figures/fig2_method.png)

*Fig 2：Stage 1 编辑局部代理编译器（计划 → 编译与审查 → 渲染代理 → 成对验证，失败则精确 diff 修补，最多 4 轮）；Stage 2 结构流渲染器（INT8 MiniMax-H3 + LoRA，前 5 步同时看源视频和代理，后 15 步只看源视频）。*

### 3.1 分解

传统编辑器直接学 `p(V_tgt | V_src, c, R)`。ProxyEditor 引入一个由 Three.js 程序 Π 确定性渲染出的代理视频 `P = R(Π)`，把编辑分成两步（Eq.1）：

$$
p_{\theta,\Delta\theta}(V_{\mathrm{tgt}}\mid V_{\mathrm{src}},c,R)=\int p_{\theta+\Delta\theta}(V_{\mathrm{tgt}}\mid V_{\mathrm{src}},P,\tilde c,R)\;p_{\mathrm{agent}}(P\mid V_{\mathrm{src}},c,R)\,dP
$$

- `p_agent`：Stage 1，编程 agent 写出代理；
- `p_{θ+Δθ}`：Stage 2，加了 LoRA（Δθ）的视频模型；
- `c̃`：原指令再加一句简短的结构渲染提示。

推理时不做积分，只取一个通过验证的代理 `P*`。

### 3.2 Stage 1：编辑局部代理编译器

**核心原则**（§3.2）：代理只画"结构差异 ΔS"，放在均匀的中性背景上，内容只有：
- 被编辑的物体和角色；
- 直接接触的道具或遮挡物；
- 运动轨迹和形变；
- 指令需要的最少颜色线索。

其余一切保留在源视频里。四类任务都用这一种接口表达：时序编辑靠关键帧轨迹和事件时刻；因果编辑靠显式的接触几何；参考编辑靠目标形状、比例和粗略颜色；空间编辑靠插入、删除、移动和关节姿势。

**四步流水线**：

1. **带坐标的规划**：在源视频关键帧上画归一化的屏幕坐标尺（`[0,1]`），连同指令一起给 agent。agent 先输出一份经 schema 校验的 JSON 计划：活跃角色、接触锚点、遮挡范围、事件时刻（Fig 2 示例：`actors: ["girl","desk"]`，`omit: ["bg","crowd"]`，`events: f60·f120·f239`）。
2. **模块化编译和范围审查**：agent 基于预置的 3D 运行库写一段简短的 Three.js 脚本。运行库包括关节骨骼（IK rig）、带接触的角色时间线、放样曲面、景深光学。每个被编辑的网格都带范围标签。渲染前自动检查语法、时长、格式、背景是否干净、有没有多画静态场景。
3. **事件帧成对验证**：在计划的关键时刻抽取"源帧 + 代理帧"的成对网格图，外加最多 3 个接触或形变区域的放大图，交给多模态审查模型检查空间对齐、动作时序、物理接触和指令符合度。
4. **精确 diff 修补**：验证不通过时，只用 search-and-replace 补丁改出错的参数或几何，不重写，最多 4 轮（Fig 2 示例：把 `anchor('leftShoulder')` 改成 `anchor('mouth').add(off)`，265 个 token）。

**成本**（Table 2，按 Kimi K3.1 Pro 定价：输入 2 美元 / 百万 token，输出 10 美元 / 百万 token）：

| 代理生成方式 | API 请求数 | token | 美元/条 | 节省 |
|---|---|---|---|---|
| 不受约束的全场景 agent | 58.0 | 2.68M | 5.65 | 1.0× |
| + 只画编辑局部 | 27.3 | 0.80M | 1.77 | 3.2× |
| + 编译器（本文） | 4.98 | 68.5k | 0.280 | 20.2× |

换成 Claude Opus 5.5 做 agent，在 10 个样例上是 0.292 美元/条（默认 0.243 美元/条）。注意这里只算了代理生成的 API 费用，**视频生成本身的 GPU 成本和耗时都没报告**。

![Fig 5](./figures/fig5_repair.png)

*Fig 5：修补轮数上限 R 与验证通过率、每条成本的关系。R=0 时 58.7%（0.217 美元），R=2 已到 88.4%，默认 R=4 为 92.9%（0.280 美元），7.1% 最终仍失败。*

⚠️ "验证通过"是审查模型自己判定的，不等于代理真的正确；论文也没说那 7.1% 失败的样例在评测时怎么处理。

### 3.3 Stage 2：结构流渲染器

- **底座**：开源的 INT8 MiniMax-H3，一个音视频联合的 rectified-flow Transformer（33.1B 参数的 DiT，见 [MiniMax-M4 笔记](../../llm/minimax_m4/analysis.md) §8.5 的引用）。视频 shift `s = 12.0`，音频 shift `s_a = 3.0`，另有 `α_aug = 0.999` 的"锚点加噪"增强，用来防止模型直接照抄身份（论文没进一步解释这个增强的具体形式）。
- **LoRA**：rank 32、α 32，挂在所有注意力和 MLP 投影上；BF16 计算、FP32 存 adapter 权重；AdamW，lr 1e-4，weight decay 0.01，梯度裁剪 1.0；**1 个 epoch，有效 batch 24**，按 5,352 条算约 223 步（推算）。
- **训练目标**：底座原生的 shifted flow matching，"classifier-free-guided"，覆盖视频和音频 latent（§3.3）。
- **推理**：960×544，24 fps，20 步 shifted Euler。

**条件调度**（Eq.3），沿用 Code Video Model 的"早期步注入代理"：

- `σ > σ_cut`（前 5 步）：条件是 `[V_src, P, c̃, R]`；
- `σ ≤ σ_cut`（后 15 步）：条件是 `[V_src, c̃, R]`，撤掉代理；
- `σ_cut = σ_5 ≈ 0.973`，训练和推理一致。

作者的解释：代理在高噪声阶段定下布局和运动；如果一直加，低噪声阶段会被粗糙的灰模绑住，伤害真实感和对源视频的保留。

⚠️ **代理和源视频怎么接进 H3，论文没写**：通道拼接、序列拼接、还是走 H3 的参考视频接口，都没说。同样在 H3 上做"结构视频 → 真实视频"的 [SolarRenderer](../../world_model/solarrenderer/analysis.md) 写得很清楚：走 H3 原生的参考视频通路，结构帧和目标帧共用 RoPE 位置。本文没引用 SolarRenderer。

**为什么只训时序也能迁移**（§3.3）：渲染器不需要知道代理是怎么来的。无论代理来自时序推迟、因果推理还是参考物体替换，到了渲染器面前都是同一种东西："中性背景上移动的 3D 几何 + 接触 + 粗略颜色"。所以 `p(V_tgt | V_src, P, c̃, R)` 在不同任务间基本不变，单一任务的监督就够了。相反，不用代理的 LoRA 要学 `p(V_tgt | V_src, c, R)`，只见过时序数据就会过拟合到"时序文本 → 运动"的狭窄对应。

这个论证在直觉上成立，但它假设所有任务的代理"看起来都差不多"。Fig 3 里参考风格任务的代理是一整幅带漩涡线条的星空场景，已经不是"局部几何差异"了，这类代理和训练分布差多远，论文没有量化。

### 3.4 数据：ProxyTemp-5K

| 项 | 内容 |
|---|---|
| 规模 | 5,352 条成对时序编辑；共尝试 5,929 条，保留率约 90.3%（推算） |
| 类别 | 18 个细分时序类别，论文只举了"延迟、变速、倒序、渐变"4 个 |
| 与测试集的关系 | 与 OmniEdit-Bench 不相交，不含 Spatial、Reasoning、Reference |
| 代理 | 用同一个编译器生成，0.336 美元/条；离线造数据时 agent **能看到真值目标关键帧** |
| 目标视频来源 | **论文没写** |

---

## 4. 实验设置

| 项 | 内容 |
|---|---|
| 基准 | OmniEdit-Bench 的 690 个视觉任务（去掉了 100 个音频编辑任务） |
| 评委 | Gemini-3.1-Pro，0–5 分；GPT-6.2-Sol 复核排名 |
| 闭源对照（8 个） | Grok Imagine、Runway Aleph、Seedance 2.0、KlingV3-Omni、Wan2.7-Edit、Seedance 2.5、Wan 3.0、MiniMax-H3 (Proprietary) |
| 开源对照（3 个） | VideoCoF、Kiwi-Edit、JoyAI-Video-Edit 1.1，作者按同一协议复现，只在各自支持的赛道上评 |
| 同底座对照 | 未适配的 H3-Open (INT8)；只用文本训的 No-Proxy LoRA；免训练加代理；全场景代理；全程代理条件 |
| prompt | 所有 H3 变体都用官方的 Gemini-3.1-Pro prompt 增强器 |
| 没报告的 | 随机种子、重复次数、置信区间、训练硬件和时长、推理耗时、CFG 强度 |

---

## 5. 结果

### 5.1 主表（Table 1）

| 方法 | Overall | Spatial | Temporal | Reasoning | Reference |
|---|---|---|---|---|---|
| **闭源编辑器** | | | | | |
| Grok Imagine | 1.22 | 2.59 | 0.75 | 0.90 | 0.66 |
| Runway Aleph | 1.33 | 2.71 | 0.83 | 1.02 | 0.76 |
| Seedance 2.0 | 1.87 | 2.85 | 1.26 | 1.49 | – |
| KlingV3-Omni | 1.89 | 2.98 | 0.93 | 1.15 | 2.50 |
| Wan2.7-Edit | 2.12 | 3.49 | 1.45 | 1.23 | 2.32 |
| Seedance 2.5 | 2.56 | 3.72 | 1.31 | 1.60 | 2.63 |
| Wan 3.0 | 3.02 | **4.09** | 2.09 | 1.67 | 3.00 |
| H3-Proprietary | 3.06 | 3.94 | 2.00 | 2.50 | 3.37 |
| **开源编辑器** | | | | | |
| VideoCoF | 0.91 | 1.28 | 0.58 | 0.45 | – |
| Kiwi-Edit | 1.45 | 2.15 | 0.82 | 0.66 | 1.39 |
| JoyAI-Video-Edit 1.1 | 2.03 | 3.02 | 0.85 | 1.36 | 2.57 |
| **开源底座（MiniMax-H3 INT8）** | | | | | |
| H3-Open (INT8) | 2.62 | 3.76 | 1.30 | 1.98 | 2.77 |
| **ProxyEditor** | **3.34** | 4.03 | **2.51** | **2.88** | **3.47** |

- 对 H3-Proprietary 和 Seedance 2.5，四个赛道全赢；对 Wan 3.0 赢三个，Spatial 低 0.06。
- 优势最大的是 Temporal 和 Reasoning：对 Wan 3.0 的 Reasoning 高 1.21，对 Seedance 2.5 的 Temporal 高 1.20。
- 📌 项目主页（commit `361b9f9`）后来把 KlingV3-Omni（1.89）换成了 KlingV4-Omni（Overall 2.39，Spatial 3.44，Temporal 1.06，Reasoning 1.46，Reference 2.71），论文 v1 里还是 V3。

![Fig 3](./figures/fig3_qualitative.png)

*Fig 3：四个定性例子（推迟举手、渐渐长大、参考梵高风格、撞倒保龄球瓶），每格右下角是 Gemini 评分。*

读图：第三行（参考风格）里，Wan 3.0 的结果肉眼看已有明显的梵高式笔触，评分却只有 0.63。单个样例的分数受评委影响很大，看这类对比图要谨慎。

### 5.2 消融（Table 3、Table 4）

| 组 | 变体 | Overall | Spatial | Temporal | Reasoning | Reference | 美元/条 |
|---|---|---|---|---|---|---|---|
| (a) 2×2 | H3-Open（不训练、不加代理） | 2.62 | 3.76 | 1.30 | 1.98 | 2.77 | 0 |
| | H3-Open + 代理（免训练） | 2.77 | 3.66 | 1.92 | 1.98 | 3.07 | 0.28 |
| | No-Proxy LoRA（只用文本训） | 3.03 | 3.95 | 2.12 | 2.18 | 3.04 | 0 |
| | **ProxyEditor（LoRA + 代理）** | 3.34 | 4.03 | 2.51 | 2.88 | 3.47 | 0.28 |
| (b) 代理范围 | 全场景代理 | **3.37** | 4.07 | 2.60 | 2.33 | 3.58 | 5.65 |
| | 编辑局部代理（本文） | 3.34 | 4.03 | 2.51 | **2.88** | 3.47 | 0.28 |

- **免训练直接加代理几乎没用**：Overall 只 +0.15，Spatial 反而降 0.10，Reasoning 不变。说明未适配的 H3 读不懂灰模。
- **代理和 LoRA 有协同**：单加代理 +0.15，单加 LoRA +0.41，两者都加 +0.72。
- **全场景 vs 编辑局部**：全场景在 Overall、Spatial、Temporal、Reference 上都略高，只有 Reasoning（50 题）低 0.55。论文据此说"编辑局部在成本低 20 倍的情况下质量持平"。

**条件调度**（Table 4，两者共用同样的代理、数据和底座）：

| 调度 | Overall | Accuracy | Preservation | Realism | Consistency |
|---|---|---|---|---|---|
| 全程（20/20 步） | **3.38** | **3.74** | 3.96 | 3.61 | 4.01 |
| 前 5 步（本文） | 3.34 | 3.65 | **4.15** | **3.76** | **4.16** |

Overall 差异不显著（p = 0.50），三项保真度指标显著提高（p < 0.003），但 Accuracy 下降 0.09。论文没说用的是什么检验。

### 5.3 样本效率（Fig 4）

![Fig 4](./figures/fig4_scaling.png)

*Fig 4：0 到 5.3k 训练样本下 ProxyEditor 和 No-Proxy LoRA 在三个赛道上的分数，0 表示未适配的 H3-Open，橙色虚线是 H3-Proprietary。*

- 只用 1,008 条，ProxyEditor 的 Overall 就到 3.23，超过 No-Proxy LoRA 训满 5,352 条的 3.03，论文称"样本效率高 5.3 倍以上"（5,352 / 1,008 ≈ 5.31）。
- ProxyEditor 的 Temporal 在 1k 之后基本持平（读图约 2.46 → 2.51）。
- No-Proxy LoRA 在 1k–4k 时 Reasoning 比未适配的底座还低 0.19–0.46，最后才回到 +0.20。
- **波动**（读图）：ProxyEditor 的 Reference 在 2k、3k、4k 是 3.39、3.21、3.39；No-Proxy LoRA 的 Reference 从 4k 的 3.17 掉到 5.3k 的 3.04。单 checkpoint 的分数有约 ±0.2 的起伏。

⚠️ 这里比的是"带代理的模型 + 测试时也给代理" vs "不带代理的模型"。1k 条就能超过，有一部分功劳在测试时那段代理本身包含的信息，不全是训练样本效率。

---

## 6. 数字核对

**论文里的百分比**（按表中两位小数推算，与论文差 0.1–0.4 个百分点，应是论文用了未四舍五入的值，不算错误）：

| 论文 | 按表推算 |
|---|---|
| 比 H3-Open：Overall +27.2%、Temporal +93.2%、Reasoning +45.8%、Reference +25.1%、Spatial +7.2% | +27.5%、+93.1%、+45.5%、+25.3%、+7.2% |
| 比 H3-Proprietary +9.0%、Wan 3.0 +10.5%、Seedance 2.5 +30.3% | +9.2%、+10.6%、+30.5% |
| 比 No-Proxy LoRA：Overall +10.2%、Reasoning +32.0%、Reference +14.3%、Temporal +18.6% | +10.2%、+32.1%、+14.1%、+18.4% |
| 成本 20.2×、token 39.1× | 5.65 / 0.28 = 20.2；2.68M / 68.5k = 39.1 ✓ |
| `σ_cut ≈ 0.973` | `σ(0.75)` = 0.973 ✓ |
| 修补 +34.2 个百分点、+0.063 美元 | 92.9 − 58.7 = 34.2；0.280 − 0.217 = 0.063 ✓ |

🔴 **Overall 列与分赛道分数的关系不一致**。如果 Overall 是 690 题的平均（即四个赛道按题数加权），则：

| 方法 | 报告 Overall | 按题数加权（推算） | 差 |
|---|---|---|---|
| ProxyEditor | 3.34 | 3.344 | 0 |
| H3-Open | 2.62 | 2.631 | −0.01 |
| Wan 3.0 | 3.02 | 3.019 | 0 |
| Seedance 2.5 | 2.56 | 2.552 | +0.01 |
| No-Proxy LoRA | 3.03 | 3.028 | 0 |
| 全场景代理 | 3.37 | 3.376 | 0 |
| **H3-Proprietary** | **3.06** | **3.108** | **−0.05** |
| **H3 + 代理（免训练）** | **2.77** | **2.863** | **−0.09** |
| **JoyAI-Video-Edit 1.1** | **2.03** | **2.140** | **−0.11** |
| **KlingV3-Omni** | **1.89** | **2.114** | **−0.22** |
| **Wan2.7-Edit** | **2.12** | **2.396** | **−0.28** |
| **Runway Aleph** | **1.33** | **1.477** | **−0.15** |
| **Grok Imagine** | **1.22** | **1.375** | **−0.16** |
| Seedance 2.0（缺 Reference） | 1.87 | 按可用赛道 2.062；缺项记 0 为 1.464 | 两种口径都对不上 |
| VideoCoF（缺 Reference） | 0.91 | 按可用赛道 0.910 | 0 |

- 本文的方法和几个对照能还原，另外 8 行报告值都**低于**加权平均。
- 同样缺 Reference 赛道，VideoCoF 按可用赛道平均，Seedance 2.0 两种口径都对不上。
- 可能的解释：Overall 是逐题的"准确性把关"分数再平均，和赛道分数用的不是同一套聚合；或者部分闭源模型有生成失败的样例，在 Overall 里按 0 计、在赛道分里被剔除。论文没给公式 [待确认]。但 H3 + 代理（免训练）是作者自己的模型，也偏低 0.09，用"API 失败"解释不了。

**其它小出入**：
- §4.3 正文说 1k 时 Reasoning 比 H3-Open 高 0.53（即 2.51），同一段后面又说 1k 时是 2.50；
- No-Proxy LoRA 最终 Reasoning "+0.21"，表中 2.18 − 1.98 = 0.20；
- No-Proxy LoRA 的 Reference "+0.26"，表中 3.04 − 2.77 = 0.27。

都是 0.01 级的四舍五入问题。

---

## 7. 争议与权衡

**比较是否公平**：

| 维度 | ProxyEditor | 单模型编辑器 |
|---|---|---|
| 测试时额外的模型 | 前沿 LLM 编程 agent + 多模态审查模型 + Gemini prompt 增强器 | 只有自己（闭源产品内部可能也有改写，不可知） |
| 每条额外成本 | 约 5 次 API 调用，0.28 美元 + H3 推理 | 无 |
| 推理延迟 | 没报告 | 产品级 |

把这一点写进结论更准确：**一个开源视频模型 + 一个前沿 LLM 规划器，在时序和推理类编辑上超过了闭源单模型编辑器。** 这仍然是有价值的结论，但和摘要里"开源模型超过闭源编辑器"不是一回事。

**"零样本"的含义**：渲染器没在推理、参考、空间三类数据上训练过，这是真的；但三类任务的"理解"都由 agent 完成。更强的对照应该是"同一个 LLM 把编辑计划写成详细文本 prompt，再交给 No-Proxy LoRA"，以区分"3D 代理这种表示"和"多了一个 LLM 规划器"各自的贡献。现有的 Gemini prompt 增强器只做了一部分这种控制。

**统计**：Reasoning 只有 50 题，所有"Reasoning 提升"类结论（+0.90、比全场景高 0.55、比 No-Proxy 高 0.70）的不确定性都很大。全文的显著性检验只有 Table 4 的两个 p 值和评委相关性的 p 值，主表和其余消融都没有。

**适用边界**：结论里作者自己说，纯外观类编辑（换颜色、换材质）3D 几何帮不上忙，以后应该分流；Spatial 赛道只提升 7.2%，就是这个问题的体现。Stage 1 依赖云端 LLM，作者也把"把 Stage 1 蒸馏到本地低延迟执行"列为未来工作。

**可复现性**：单作者、无代码、无权重、数据来源不明、注入方式不明。目前只能复现"思路"，复现不了数字。

---

## 8. 对游戏资产和视频生成方向的参考价值

以下是我的推断：

1. **游戏场景天然有 3D 代理。** ProxyEditor 要花 0.28 美元让 agent 现写一个 Three.js 场景；游戏里引擎本身就能导出角色骨骼、碰撞体、灰模这类结构视频，Stage 1 可以直接省掉。这条路就是 [SolarRenderer](../../world_model/solarrenderer/analysis.md) 在做的"引擎结构视频 → 真实画面"，本文补充了两点：
   - 编辑场景下，只需要把**变化的部分**画成代理，不变的部分交给源视频；
   - 代理只在前几步注入，对保真度有显著好处。
2. **"前 K 步给结构条件，之后撤掉"可以直接试。** 在任何结构控制的生成里（深度、骨骼、灰模控制），这都是一个零成本的超参数，按 Table 4 能明显改善保真度。
3. **编译器的工程模式适合造训练数据。** "JSON 计划 → 用预置模块写代码 → 自动审查 → 成对图验证 → diff 修补"这一套，0.336 美元一条，可用来批量造"源 + 代理 + 目标"三元组。但本文没写目标视频从哪来，自己用时要先解决这个问题。
4. **底座选择**：和 SolarRenderer、[OmniXRef](../omnixref/analysis.md)、[H3-World](../../world_model/h3world/analysis.md) 一样建在 MiniMax-H3 上、只训 LoRA。H3 正在成为这类"轻量适配"工作的共同底座，注意它的社区许可证约束。

---

## 9. 一句话总结

**ProxyEditor 让前沿 LLM 编程 agent 只为"要改的部分"写一段 Three.js 灰模（约 5 次调用、0.28 美元，比全场景重建便宜 20 倍），再用一个只在 5,352 条时序编辑上训过的 H3 LoRA，在前 5 个去噪步照着灰模、之后只看源视频，渲染出编辑结果；OmniEdit-Bench Overall 从 2.62 提到 3.34，超过 H3-Proprietary、Wan 3.0、Seedance 2.5，同数据下比纯文本 LoRA 高 0.31。** ⚠️ 但"零样本"的推理能力来自 LLM 规划器而不是视频模型；Overall 列对 8 个对照低于分赛道加权平均、偏差全朝有利方向；默认配置在自己的消融里不是最高分；全文单次运行无方差，Reasoning 只有 50 题；代理怎么接进 H3、训练数据的目标视频从哪来都没写，代码和权重也未发布。📌 真正可借鉴的是"只画编辑差异"的代理设计、计划 → 编译 → 验证 → diff 修补的编译器流程，以及"结构条件只在高噪声步注入"这个简单有效的调度。

---

## 10. 在仓库图谱里的位置

| | 关系 |
|---|---|
| **[SolarRenderer](../../world_model/solarrenderer/analysis.md)** | 📌 **最接近的工作，本文没有引用**。两篇都在 MiniMax-H3 上训一个 LoRA，把"灰模 / 结构视频"渲染成真实视频。SolarRenderer 做生成（结构来自游戏引擎或 coding agent），写明了走 H3 的参考视频通路、结构帧与目标帧共用 RoPE 位置；ProxyEditor 做编辑，额外以源视频为条件，结构只画编辑差异、只在前 5 步注入，但没写注入方式 |
| **[OmniXRef](../omnixref/analysis.md)** | 同在 MiniMax-H3 上做视频编辑的另一种路线：OmniXRef 用约 1000 万条编辑数据在 Ref2VA checkpoint 上直接微调，靠 reference bank 区分参考类型；ProxyEditor 只用 5,352 条，把规划外包给 3D 代码。两篇都用 LLM 当评委（Gemini 3.8 Flash / Gemini-3.1-Pro） |
| [VibeVideoAgent](../vibe_video_agent/analysis.md) | 代码驱动视频生成的 agent 侧工作（感知闭环）；ProxyEditor 的成对帧验证 + diff 修补是同一类"让 agent 检查自己渲染结果"的做法，用在编辑上 |
| [生成式渲染器综述](../genrender_survey/analysis.md) | 综述覆盖了 WorldDraft、ProxyGenBench 等本文引用的"代理引导生成"工作，可以从那里看这条谱系的全貌 |
| [H3-World](../../world_model/h3world/analysis.md)、[H3 Streaming VAE](../../inference_acceleration/h3_streaming_vae/analysis.md) | 同一个 MiniMax-H3 底座上的其它适配工作 |
| [Vidu S3 代码解读](../../../Code/video_generation/vidu_s3/analysis.md) | 实时视频编辑系统里"源视频怎么进模型"的一个具体实现：源视频 token 与目标帧共用时空 RoPE 位置，再叠一次整头的段旋转来区分。可以对照想象 ProxyEditor 没写的注入方式 |

⚠️ **仓库缺口**：OmniEdit-Bench、WorldDraft、Code Video Model（Liang et al. 2026，本文条件调度的来源）、Shape-for-Motion、VideoPhysEdit、VACE、Kiwi-Edit 都还没有笔记。

---

## Q&A

（暂无）
