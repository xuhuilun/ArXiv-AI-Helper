# TimeSformer — 时间-空间 Transformer

> 把 ViT 从图像扩展到视频，用分离时空注意力将计算量从 (NT)² 降到 T² + N²。

**作者**：Bertasius et al.
**年份**：2021
**会议**：ICML
**机构**：Facebook AI Research

## 核心思想

把 ViT 的思想从图像扩展到视频。但难点在于视频增加了一个时间维度，计算量从 `N²`（N 个空间 patch）变成 `(N×T)²`（N 个空间 patch × T 帧），无法承受。TimeSformer 用**分离注意力（Divided Space-Time Attention）**：先在所有帧的同一空间位置之间做时间注意力，再在每一帧内部做空间注意力。计算量从 `(NT)²` 降到 `T² + N²`。

## 改进

3D 卷积的计算量大且长距离建模能力受限。Transformer 的全局注意力天然适合长距离依赖，但全时空联合注意力算不过来。分离注意力是实际可行的折中——保留了 Transformer 的强大建模能力，同时将计算降低到可管理水平。

## 为什么重要

它是视频 Transformer 的里程碑工作，证明了纯 Transformer 架构在视频理解任务上可以媲美甚至超越经过精细调校的 ConvNet，也影响了后续视频自监督学习的工作。
