# Faster R-CNN — 端到端目标检测

> 用 Region Proposal Network 替代外部提议算法，实现完全端到端的目标检测。

**作者**：Ren et al.
**年份**：2015
**会议**：NeurIPS
**机构**：Microsoft Research

## 核心思想

此前目标检测的瓶颈在"区域提议"这一步（需要额外的算法如 Selective Search）。Faster R-CNN 提出 **Region Proposal Network (RPN)**——一个与检测网络共享特征的小网络，直接从卷积特征图上预测候选区域的位置和得分。整个系统变成：CNN 骨干 → RPN 生成提议 → RoI Pooling 提取固定尺寸特征 → 分类 + 回归。

## 改进

Fast R-CNN 已把分类和回归端到端化，但仍依赖外部提议算法（耗时且无法用 GPU 加速）。Faster R-CNN 把最后一个非神经网络的组件也替换了，实现了**完全端到端**的目标检测。

## 为什么重要

RPN 的思想——用网络学习"哪里值得看"——影响了后续大量工作。Region-based 检测框架（包括后来的 Mask R-CNN）成为经典目标检测范式。
