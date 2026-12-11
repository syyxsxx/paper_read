# Image Generation

图像生成方向的论文阅读笔记，涵盖扩散模型架构、训练加速、后训练等主题。

## 文章列表

| 简称 | 标题 | 类型 | 来源 | 链接 | 状态 |
|------|------|------|------|------|------|
| [dar](./dar/analysis.md) | Rethinking Cross-Layer Information Routing in Diffusion Transformers | 论文 | 南京大学+阿里巴巴, 2026 | [arXiv](https://arxiv.org/abs/2605.20708) | ✅ |
| [qwen_image_rl](./qwen_image_rl/analysis.md) | Qwen-Image-2.0-RL Technical Report | 技术报告 | Qwen Team（阿里巴巴）, 2026-06 | — | ✅ |
| [joyai_image](./joyai_image/analysis.md) | JoyAI-Image: Awakening Spatial Intelligence in Unified Multimodal Foundation Models | 技术报告 | 京东 AI Research, 2026 | [github](https://github.com/jd-opensource/JoyAI-Image) | ✅ |
| [mmoe](./mmoe/analysis.md) | MMOE: Modernizing Diffusion Transformers with Efficient Expert Design | 论文 | NTU+中国电信 TeleAI, 2026-07 | [arXiv](https://arxiv.org/abs/2607.24665) | ✅ |
| [diffusion_opsd](./diffusion_opsd/analysis.md) | On-Policy Self-Distillation in Diffusion Models | RL 奖励对齐(T2I) | ByteDance Seed+NUS+UCSD, 2026-08 | [github](https://github.com/worldbench/DiffusionOPSD) | ✅ |
| [d_opsd](./d_opsd/analysis.md) | D-OPSD: On-Policy Self-Distillation for Continuously Tuning Step-Distilled Diffusion Models | Few-step 模型持续微调 | HKUST+Alibaba Z-Image+UCSD+CUHK, 2026-05 | [github](https://github.com/vvvvvjdy/D-OPSD) | ✅ |
| [self_opd](./self_opd/analysis.md) | Self-OPD: On-Policy Distillation for Flow Matching Models without Teacher | 无 teacher 的 OPD 多目标对齐(T2I) | 清华+浙大+阿里, 2026-08 | [github](https://github.com/Shiy-Zhang/Self-OPD) | ✅ |
| [flow_grpo](./flow_grpo/analysis.md) | Flow-GRPO: Training Flow Matching Models via Online RL | 扩散 online RL 的源头(T2I) | NeurIPS 2025, 港中文+清华+快手等 | [github](https://github.com/yifan123/flow_grpo) | ✅ |
| [flow_opd](./flow_opd/analysis.md) | Flow-OPD: On-Policy Distillation for Flow Matching Models | 多 teacher OPD 多目标对齐(T2I) | USTC+UCLA+CUHK+小红书, 2026-05 | [github](https://github.com/CostaliyA/Flow-OPD) | ✅ |
| [danceopd](./danceopd/analysis.md) | DanceOPD: On-Policy Generative Field Distillation | 多能力组合的 OPD(T2I+编辑+写实+CFG) | ByteDance Seed+NUS+UMD+HKUST, 2026-06 | [github](https://github.com/worldbench/DanceOPD) | ✅ |
| [diffusion_nft](./diffusion_nft/analysis.md) | DiffusionNFT: Online Diffusion Reinforcement with Forward Process | 扩散 online RL 范式(前向过程) | ICLR 2026, 清华+NVIDIA+Stanford | [arXiv](https://arxiv.org/abs/2509.16117) | ✅ |
| [diffusion_dpo](./diffusion_dpo/analysis.md) | Diffusion Model Alignment Using Direct Preference Optimization | Offline 偏好对齐(T2I) | Salesforce+Stanford, CVPR 2024 | [arXiv](https://arxiv.org/abs/2311.12908) | ✅ |
| [llada_image](./llada_image/analysis.md) | LLaDA-Image: Building Strong Image Generators with Fully Open Training Recipes | 统一 T2I + 编辑全开放食谱 | Inclusion AI, 2026-09 | [github](https://github.com/inclusionAI/LLaDA-Image) | ✅ |
| [diffusibility](./diffusibility/analysis.md) | On the Diffusibility of High-Dimensional Latents | RAE 高维重建 latent 的有效维度塌缩 + x0-prediction(T2I) | Cornell+Adobe+VT+UW+UMD, 2026-09 | [project](https://cfeng16.github.io/on_the_diffusibility/) | ✅ |
| [rwtd](./rwtd/analysis.md) | Aligning One-Step Generative Models with Reward-Weighted Transport Distillation | 一步生成器黑盒 reward 对齐(T2I) | ByteDance Seed+UC Berkeley, 2026-09 | [github](https://github.com/austin-k-wang/Reward-Weighted-Transport-Distillation) | ✅ |
| [fewsteprl](./fewsteprl/analysis.md) | FewStepRL: Fine-tuning Few-step Diffusion Models with Reinforcement Learning | 论文 | 腾讯混元+西湖大学, 2026-11 | [project](https://edapinenut.github.io/fewsteprl.page/) | ✅ |
| [jeveration](./jeveration/analysis.md) | Jeveration: System One Models Now Generate | 单步并行图像生成（System One 决策范式） | NUS, 2026-11 | [arXiv](https://arxiv.org/abs/2611.24738) | ✅ |
| [dylomo_dit](./dylomo_dit/analysis.md) | DyLoMo-DiT: Dynamic Looped Mixture-of-Experts Diffusion Transformers | 论文 | 作者单位未写, 2026-11 | [github](https://github.com/OneBoxCream/DyLoMo-DiT) | ✅ |
| [looped_dit](./looped_dit/analysis.md) | Looped Diffusion Transformer | 论文 | SenseNova/NTU/CUHK/清华, 2026-09 | [arXiv](https://arxiv.org/abs/2609.40305) | ✅ |
| [code_as_pixels](./code_as_pixels/analysis.md) | Code as Pixels: Language Model Programs for Better Image Diffusion | 论文 | USC/Brown/Rice/Cornell/TRI, 2026-12 | [arXiv](https://arxiv.org/abs/2612.17346) | ✅ |
