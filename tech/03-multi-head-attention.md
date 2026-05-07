# Multi-Head Attention — 多头注意力

## 技术概述

Multi-Head Attention (MHA) 是将多组独立的 Scaled Dot-Product Attention 并行执行，让模型从不同的"表示子空间"同时捕捉不同类型的关系。一句话：**与其用一组大注意力，不如用多组小注意力并行，再拼起来**。

## 核心原理

### 直觉理解

阅读一段文字时，你同时关注多个维度：
- 一个"头"关注**语法**关系（主语-谓语-宾语）
- 一个"头"关注**指代**关系（"它"指谁？）
- 一个"头"关注**语义**关系（同义、反义）

单头注意力只能混合所有这些信号，而多头注意力让每个头专注于一种关系模式，然后再综合——"分而治之"。

### 运作方式

1. 将 Q、K、V 分别通过 h 个不同的线性投影降维到 d_k（通常 d_k = d_model / h）
2. 每个头独立计算 Scaled Dot-Product Attention
3. 将所有头的输出拼接起来
4. 通过一个线性投影（W_O）映射回原始维度

## 关键公式/算法

```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) × W_O

其中 head_i = Attention(Q × W_i^Q, K × W_i^K, V × W_i^V)
```

**符号说明**：
- `h`：头的数量（Transformer 原论文 h=8）
- `d_model`：模型总维度（原论文 512）
- `d_k = d_model / h`：每个头的维度（原论文 64）
- `W_i^Q, W_i^K`：形状 (d_model, d_k) — 第 i 个头的 Q、K 投影矩阵
- `W_i^V`：形状 (d_model, d_v) — 第 i 个头的 V 投影矩阵（d_v 通常 = d_k）
- `Concat`：沿最后一维拼接 h 个 (N, d_v) 得到 (N, h×d_v) = (N, d_model)
- `W_O`：形状 (d_model, d_model) — 输出投影矩阵，融合多头信息

### 计算复杂度

- 每个头的计算量是原来的 1/h（因为维度降为 1/h）
- h 个头总计算量与单头全维度注意力**相同**
- 但实际实现中可以并行执行所有头，不增加时间复杂度
- 参数量：4 × d_model²（Q、K、V、O 各一个 d_model × d_model 矩阵）

## 变体：MQA 和 GQA

随着 LLM 推理优化需求的增加，出现了两个重要变体：

| 变体 | 全称 | 做法 | KV 缓存节省 |
|------|------|------|------------|
| **MHA** | Multi-Head Attention | 每个头有独立的 Q、K、V | 无节省（基线） |
| **MQA** | Multi-Query Attention | 所有头共享同一组 K、V | 节省 h 倍 |
| **GQA** | Grouped Query Attention | 每 g 个头共享一组 K、V | 节省 h/g 倍 |

**MQA** (2019)：K 和 V 只保留一份，所有 Q 头共享——大幅降低 KV 缓存但可能损失质量。

**GQA** (2023)：折中方案——将 h 个头分成若干组，组内共享 K、V。例如 LLaMA 2 70B 用 8 组（h=64，g=8）。在质量和效率之间取得了良好平衡。

## 与当前论文的关联

- **Transformer (2017)**：首次提出 MHA，使用 h=8 个头
- **BERT**：使用 h=12（BERT-base）或 h=16（BERT-large）
- **GPT 系列**：GPT-1/2/3 使用 MHA
- **LLaMA / LLaMA 2**：LLaMA 2 使用 GQA（Grouped Query Attention）提升推理效率
- **GPT-4**：据推测使用 MHA 或 GQA 的变体

## 简单示例

```python
import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=512, h=8):
        super().__init__()
        self.h = h
        self.d_k = d_model // h  # 64
        
        # 将所有头的投影合并为一个高效矩阵乘法
        self.W_Q = nn.Linear(d_model, d_model)  # 等同于 h 个小 W_i^Q 拼接
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)
    
    def forward(self, Q, K, V):
        N = Q.shape[1]  # 序列长度
        
        # (batch, N, d_model) → (batch, h, N, d_k)
        Q = self.W_Q(Q).view(-1, N, self.h, self.d_k).transpose(1, 2)
        K = self.W_K(K).view(-1, N, self.h, self.d_k).transpose(1, 2)
        V = self.W_V(V).view(-1, N, self.h, self.d_k).transpose(1, 2)
        
        # 每个头独立计算注意力（并行，广播在 batch 和 head 维度）
        scores = Q @ K.transpose(-2, -1) / (self.d_k ** 0.5)
        attn = scores.softmax(dim=-1)
        
        # (batch, h, N, d_k) → (batch, N, d_model)
        out = (attn @ V).transpose(1, 2).contiguous().view(-1, N, d_model)
        return self.W_O(out)
```

## 延伸阅读

1. [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Section 3.2.2
2. [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) — GQA 论文
3. [Fast Transformer Decoding: One Write-Head Is All You Need](https://arxiv.org/abs/1911.02150) — MQA 论文

## 用一句话记住它

**多组小注意力并行，每组关注不同的关系模式；"分而治之"之后再通过线性投影"合"起来。**
