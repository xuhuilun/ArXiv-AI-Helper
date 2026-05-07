# Sora — 视频生成扩散 Transformer

> 用 Diffusion Transformer 在时空潜在空间生成高保真长视频。视频生成的"GPT-3 时刻"。

**作者**：OpenAI
**年份**：2024
**机构**：OpenAI

## 核心思想

用 Diffusion Transformer（DiT）在视频的时空潜在表示上做扩散去噪，直接生成高保真长视频。关键设计包括：将视频表示为时空 Patch 序列（类似 TimeSformer），在压缩的潜在空间中做扩散（类似 Stable Diffusion），用联合训练处理多种宽高比和时长。

## 改进

此前视频生成要么是逐帧生成再拼接（不连贯），要么使用 3D U-Net（表达能力受限）。Sora 用 Transformer 替代 U-Net 做扩散骨干，结合更大规模的训练，展示了前所未有的视频生成质量——长时序一致性、物理世界理解、多镜头切换。

## 为什么重要

它是视频生成领域的"GPT-3 时刻"——展示了规模化带来的质变。将 Diffusion Model 和 Transformer 两种核心技术结合，成为视频生成的研究方向锚点。虽然公开细节有限，但它已启发了一轮开源视频生成的浪潮（如 Open-Sora）。
