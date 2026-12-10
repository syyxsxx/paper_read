# Seoul Drive Model：将真实街道变为可编程驾驶世界

**arXiv**: [2612.11222](https://arxiv.org/abs/2612.11222)  
**作者**: Hyunwook Choi*, Jungho Lee*, Hyunsung Kim, Dahyun Chung, Geon Yeong Park, Seungryong Kim, Jin-Hwa Kim†, Dongyoon Han†, Sangdoo Yun†  
**机构**: KAIST AI, NAVER AI Lab, SNU AIIS  
**时间**: 2026-12-07  
**项目主页**: https://seoul-drive-model.github.io

---

## 1. 一句话定位

Seoul Drive Model（SDM）是一个**可编程驾驶世界模型**：通过将首尔城市规模的交通仿真与视频生成耦合，让用户以自然语言提出"假设"请求（如「调度救护车」「制造隧道口事故」），LLM server agent 将其编译为可执行仿真程序，周边车辆由 LLM client agent 自主响应，最终由视频生成器从任意车辆、任意时刻渲染出真实街道上的结果。

---

## 2. 核心主张与动机

**现有方法的根本缺口**：  
现有城市级世界模型（如 Seoul World Model、CityRAG）通过条件化街景图像做到了「让城市看起来真实」，但街道图像是静态的——信号变化、车流规律、司机的互动行为从未出现在街景里。这类模型只模拟了城市**长什么样**，而不是**交通如何运转**。

**SDM 的核心洞察**：  
一个完整的驾驶世界模型需要两层基础：
1. **交通如何运转**（Grounding Traffic）：用真实的车道图、信号数据、交通流量测量来驱动仿真
2. **街道长什么样**（Grounding Streets）：用街景图像锚定真实外观

这两者缺一不可。SDM 将城市级交通仿真与街景条件化视频生成耦合，实现了二者的统一。

---

## 3. 系统架构

SDM 由三个主要模块组成（Fig. 2）：

### 3.1 交互式可编程驾驶仿真

**世界状态** $s_t = (\mathcal{G}, \sigma_t, \mathcal{X}_t)$：
- $\mathcal{G}$：车道级静态地图（来自 C-ITS 的首尔车道图）
- $\sigma_t$：信号状态（来自首尔协作智能交通系统）
- $\mathcal{X}_t$：所有交通参与者状态（3D box、速度、车道、文字描述，如"黑色轿车"）

**双角色 LLM Agent**：
- **Server Agent**（服务器控制中心）：接收自然语言 what-if 请求 $\ell$，编写可执行仿真程序 $P_\ell$，通过组合/新建仿真 API 实现；每次运行后阅读文字报告（错误、接触记录、车辆时间线）进行**自我反馈**，若请求事件未发生则修订程序。
- **Client Agent**（个体车辆）：每辆车独立感知局部状态 $o_t^i = \mathcal{V}(s_t, p_t^i)$（下一信号灯、相对速度/位置/灯光等），按 $a_t^i = \pi(o_t^i, c_t^i, h_t^i)$ 选择动作（yield/变道/鸣笛），**无需知晓 server 的原始请求**，通过驾驶行为和非视觉线索（喇叭、警报声）自主响应。

**Server-Client 解耦的核心优势**：
- Server 只需控制关键车辆，不用显式编程所有车辆的反应
- Client 的真实感行为来自局部感知，不受剧本约束

**仿真步骤**：LLM client agent 选择高层动作，底层由交通模拟器执行驾驶力学和交规。世界推进公式：$s_{t+\Delta t} = \mathcal{F}(s_t, \{a_t^i\}_{i \in \mathcal{A}_t}, u_t)$

### 3.2 状态-街景条件化视频生成

**双路条件**（缺一不可）：
- **状态条件** $A_q$：将仿真状态 $\{s_\tau, p_\tau^i\}$ 渲染到查询车辆摄像头视角，以 OmniDreams 格式（BEV 地图 + 3D box）表示，逐帧像素对齐；$A_q$ 对任意时刻任意车辆都存在，无需已有先验帧
- **街景参考** $R_q$：用查询路径点 $p_{t:t+T}^i$ 检索街景图像，经深度图 warp 得到对齐参考 $W_q$（mask 掉动态目标只留静态街道）；未对齐的原始图作为上下文参考

**视频生成器** $G_\theta$（扩散 Transformer）：
$$V_q = G_\theta\bigl(A_q, W_q \mid R_q, H_q\bigr)$$
- 对齐输入 $(A_q, W_q)$：经 VAE 编码后与噪声 latent 沿通道维度拼接
- 上下文输入 $(R_q, H_q)$：作为 clean latent 加入序列（Temporal RoPE 区分位置）
- $H_q$：先前生成视频的末尾帧（可选，不依赖则可从任意时刻起生成）

**关键设计**：这些条件不指定每个参与者的外观，也不固定天气/光照——由 Consensus Cache 补充这两项。

### 3.3 Consensus Cache

**问题**：同一模拟世界从不同车辆、不同时刻独立生成的视频，可能让同一辆车的颜色不一致、街景在不同参考图下天气各异。

**解决方案**：Consensus Cache $\mathcal{C} = (\{E_j\}, K)$
- $E_j$：每辆车 $j$ 的外观锚点（colored 3D point cloud，颜色来自首次可见该车时的帧，经 SAM3 分割 + 单目深度 lift 到 3D）
- $K$：场景帧（全局视觉锚点），起始街景图像，或先前生成视频的最后帧

**Object warp**：在每一渲染帧 $\tau$ 中，仿真提供车 $j$ 的 3D box 位姿 $b_\tau^j$ 和查询车摄像头位姿 $p_\tau^i$；点 $x \in E_j$ 映射到摄像头：$x \mapsto (p_\tau^i)^{-1} b_\tau^j x$，拼到 warp 后的街景 $W_q$ 上，提供每辆车的外观。

**Cache-conditioned training**：训练时，$K$ 取自同一录制的前一帧（非序列内帧），强迫生成器把 $K$ 视为场景的另一视角而非历史帧，防止直接复制。

**含 Cache 的生成器**：
$$V_q = G_\theta\bigl(A_q, \widetilde{W}_q \mid R_q, H_q, K\bigr)$$

其中 $\widetilde{W}_q$ 是叠加了 object warp 的参考视频。

---

## 4. 评测体系

### 4.1 两个基准

**nuScenes-Ref-Bench**（视频生成质量）：
- nuScenes 验证集 30 个场景，每个 221 帧前置摄像头视频（22s）
- $A_q$ 由录制摄像头位姿、HD map、12Hz 3D box 渲染
- $K$ 为测试视频前 10s 的一帧（来自同一天，不含测试时段的交通/光照）
- 指标：FID、FVD（质量）；PSNR、SSIM、LPIPS（保真度）；RotErr、TransErr（摄像头控制）；LET-APL/AP/APH（3D box 对齐）；F1（车道检测）；Category Accuracy、x-error、ReID-pair、ReID-vsGT（一致性）

**Seoul-Request-Bench**（全系统场景执行）：
- 首尔真实 30 个地点（路口、路分、直道），每处 8 个场景，共 240 个场景
- 覆盖三维度：D1 事件发生性、D2 因果连贯性、D3 物理合理性
- 由 LLM 生成 Yes/No 问题，VLM judge 评测

### 4.2 主要结论

**nuScenes-Ref-Bench**（Tab. 1）：
- SDM 在视觉质量（FID/FVD）和保真度（PSNR 20.90）上超越所有基线
- 车道对齐（F1 0.683）和车辆 ReID 一致性（0.728/0.630）最优
- 状态条件模型（MagicDrive-V2、OmniDreams 等）可控性强但缺真实外观
- 街景参考模型（Seoul World Model、Lyra 2.0 等）外观真实但 3D box 对齐弱

**Seoul-Request-Bench**（Tab. 3）：
- SDM D1/D2/D3 分别 0.781/0.762/0.633，全面超越 Cosmos3-Nano、Wan2.2、LTX-2.5、CogVideoX
- I2V 基线在需先仿真后渲染的复合场景中明显失败

### 4.3 消融分析（Tab. 2）

**生成器条件消融**：
- 移除抽象状态 $A_q$：LET-APL 从 0.144 降至 0.017（box 对齐完全丧失）
- 移除 warp 街景 $W_q$：PSNR 下降最多（20.90→19.46）
- 移除参考图 $R_q$：FID 上升最多（19.38→24.51）

**Consensus Cache 消融**：
- 移除 cache：FID 23.68→31.10，PSNR 降 2.97dB
- 移除场景帧 $K$：天气/路面发生漂移
- 移除 object warp：车辆颜色一致性下降（ReID-pair 0.421→0.448）

**Server-Client 架构消融**（Tab. 4）：
- Centralized LLM（单 LLM 控制所有车）：D1↓0.656 vs SDM 0.781
- 无 self-feedback：D1↓0.647
- Rule-based：D1 仅 0.425

---

## 5. 训练数据

- 29,222 段驾驶视频（首尔街景数据集 + nuScenes + Argoverse 2 + Waymo）
- 每段 77 帧，10fps，1280×720
- caption 由 Gemma-4-31B 生成，配对 HD map 和 3D box（OmniDreams 格式）
- 首尔数据集来自 Seoul World Model，使用插值模型构造驾驶视频序列
- Server agent：Claude Opus [3]，Client agents：Gemma-4-31B [60]
- 生成器从 Cosmos3-Nano 初始化，训练 20K 步，16 × NVIDIA H100 GPU

---

## 6. 与现有方法对比

| 维度 | 状态条件模型（OmniDreams等） | 街景参考模型（Seoul WM等） | SDM |
|------|-----------------------------|---------------------------|-----|
| 外观真实性 | 弱（缺街景锚定） | 强 | 强 |
| 交通可控性 | 强（HD map/3D box 驱动） | 弱（无仿真） | 强（城市级仿真） |
| What-if 请求 | 无/有限 | 无 | 自然语言→可执行程序 |
| 多视角一致性 | 无内在机制 | 无 | Consensus Cache |
| 任意时刻起生成 | 需先验帧 | 需先验帧 | 无需（$A_q$ 覆盖全时刻） |

---

## 7. 对比 GenRenderer 框架的位置

按 GenRenderer Survey（T0-T3b 规约阶梯）：
- SDM 属于 **T3b**（流式外部结构规约）：结构（$A_q$ = 仿真状态）由外部仿真器实时产出并流入视频生成器
- Consensus Cache 对应 GenRenderer 中的「视觉记忆」机制（object/scene appearance storage）
- Server-Client LLM 架构对应 GenRenderer 中「世界引擎」持有物理/行为所有权、渲染器持有外观所有权的分工

---

## 8. 局限与开放问题

**当前局限**：
- 首尔单城市：交通数据、地图、街景均限于首尔，泛化到其他城市需重新数据收集
- 行人交互简化：行人在仿真中有 state 但行为规则简单，不及车辆
- 生成分辨率/速度：推理用 35 步扩散，非实时；还不支持车载实时部署
- 视频起点限制：虽然比其他方法自由，但极远未来（无任何历史帧）的生成质量仍低于有 $H_q$ 的情况

**开放问题**：
- Consensus Cache 中物体外观的长期更新（如车辆外观跨场景演化）
- LLM server agent 对更复杂物理（流体、形变）的程序编写能力
- 多城市统一模型的可行性（城市间街景分布差异巨大）

---

## 9. 关键问题 Q&A

**Q: Consensus Cache 和视频内存机制（如 sliding window KV cache）有何本质区别？**  
A: 视频内存（rolling KV cache）依赖时序连续性，只能保持一条时间线内的一致性；Consensus Cache 以 3D 空间为索引（车的 3D box 坐标系、场景帧的 geo-位置），独立于生成顺序，任意两条独立生成的视频看到的同一辆车颜色相同——这是一种「空间锚定记忆」而非「时序滚动记忆」。

**Q: 为什么 warp 后的街景 $W_q$ 要 mask 掉动态目标？**  
A: 街景图像是特定历史时刻拍摄的，其中的车辆/行人位置与仿真当前时刻不对应；保留它们会给生成器传递错误的位置线索，干扰 $A_q$ 中正确的仿真状态。mask 掉动态目标后 $W_q$ 只提供静态街道外观，动态目标的外观由 Consensus Cache 的 object warp 补充。

**Q: Server-Client 架构中，client agent 如何「感知」救护车警报声？**  
A: 警报（siren）作为仿真事件注入，通过 $c_t^i$（非视觉线索输入）传递给每辆车的 client agent LLM，agent 据此在驾驶行为策略 $\pi$ 中选择 yield/变道等响应，完全由 LLM 自主决策，server 不显式编程这些反应。

**Q: SDM 能否用于自动驾驶数据增强？**  
A: 有潜力，但当前 LET-APH（高精度 3D box 对齐）仍落后于纯状态条件模型（如 OmniDreams 的 0.303 vs SDM 的 0.244），用于高精度感知训练的数据质量还有差距；语义层面的场景多样性（what-if 场景）是 SDM 的优势。
