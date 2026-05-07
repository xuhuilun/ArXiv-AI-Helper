# ViT — 视觉 Transformer

> 把图像切成 Patch，像处理单词一样用纯 Transformer 做分类。打破 CNN 在视觉领域 8 年架构垄断。

**作者**：Dosovitskiy et al.
**年份**：2020
**会议**：ICLR
**机构**：Google

## 核心思想

把一幅图像切分为 16×16 的 Patch，每个 Patch 展开为一个向量（类似 NLP 中的 token），输入到**纯 Transformer**（没有卷积）中进行分类。论文标题"An Image is Worth 16x16 Words"精准概括了核心思想——把图像当成"单词"序列处理。

## 改进

此前 CV 领域多年被 CNN 架构主导，不少人尝试将自注意力加入 CNN 但从未完全替代卷积。ViT 的大胆之处在于：**完全不用卷积**，只用 Transformer。它的发现是：当在足够大的数据集（如 JFT-300M）上预训练时，Transformer 也能学到类似卷积的局部特征，而且能建立全局注意力。

## 为什么重要

它证明了 Transformer 在视觉领域的通用性，打破了 CNN 在视觉领域长达 8 年（自 AlexNet 以来）的架构垄断。此后 Swin Transformer、DETR（检测）、MaskFormer（分割）等工作将 Transformer 推广到几乎所有视觉任务。
