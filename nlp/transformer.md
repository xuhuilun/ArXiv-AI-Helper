# Transformer — 注意力就是你所需要的全部

> 彻底抛弃 RNN 的循环结构，完全基于 Self-Attention 来建模序列，实现并行化和全局依赖。

**作者**：Vaswani et al.
**年份**：2017
**会议**：NeurIPS

## 核心思想

彻底抛弃 RNN/LSTM 的循环结构，完全基于 Self-Attention 机制来建模序列。三个关键设计：

- **Self-Attention**：序列中每个位置都与其他所有位置计算关联权重，并行处理
- **Multi-Head Attention**：多组注意力并行，捕捉不同子空间的关系模式
- **Positional Encoding**：用正弦/余弦函数注入位置信息，弥补去掉 RNN 后丢失的序列顺序

## 改进

RNN 有三个致命缺陷——无法并行训练（时间步依赖）、长距离依赖衰减、梯度消失。Transformer 的 Self-Attention 直接建立任意两个位置之间的全局连接，且完全可并行化。

## 为什么重要

它是过去十年最重要的架构创新。不仅统一了 NLP，随后席卷了 CV（ViT）、Video（TimeSformer）、语音、多模态等几乎所有领域。GPT、BERT 都是 Transformer 的变体。
