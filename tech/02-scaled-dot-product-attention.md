# Scaled Dot-Product Attention — 缩放点积注意力

## 技术概述

Scaled Dot-Product Attention 是 Transformer 的核心计算单元。它让序列中每个位置都能直接访问所有其他位置的信息，并通过"缩放"操作稳定训练。一句话：**用查询和键的相似度对值做加权平均，再除以 √d_k 防止梯度消失**。

## 核心原理

### 直觉理解

想象你在图书馆查找资料：
- 你有一个**查询（Query）**：你想了解什么？
- 每本书有一个**键（Key）**：这本书讲什么？
- 每本书有**值（Value）**：这本书的实际内容

Attention 的过程就是：用你的查询和每本书的键做匹配，算出每本书的相关性分数，然后用这些分数对所有书的内容做加权平均——相关性高的书贡献更多内容。

### 为什么需要"缩放"？

点积 `Q·K^T` 的方差随向量维度 `d_k` 线性增长。当 `d_k` 很大时（如 64 或 128），点积值会变得很大，导致 softmax 输出趋近于 one-hot（梯度接近 0）。除以 `√d_k` 将方差控制为 1，让 softmax 保持在平滑区域。

## 关键公式/算法

```
Attention(Q, K, V) = softmax(QK^T / √d_k) × V
```

逐步拆解：

| 步骤 | 操作 | 输出形状 | 含义 |
|------|------|----------|------|
| 1 | `S = Q × K^T` | (N, N) | 计算每对位置的点积相似度 |
| 2 | `S_scaled = S / √d_k` | (N, N) | 缩放，将方差控制在 1 |
| 3 | `A = softmax(S_scaled)` | (N, N) | 将相似度转为归一化权重（每行和为1） |
| 4 | `O = A × V` | (N, d_v) | 用权重对值向量加权求和 |

**符号说明**：
- `Q`：Query 矩阵，形状 (N, d_k) — N 个位置的查询向量，每个 d_k 维
- `K`：Key 矩阵，形状 (N, d_k) — N 个位置的键向量
- `V`：Value 矩阵，形状 (N, d_v) — N 个位置的值向量（d_v 可以和 d_k 不同）
- `√d_k`：缩放因子 — d_k 是 Key 向量的维度
- `softmax`：沿最后一维（每行）归一化

### 计算复杂度

- 时间：O(N² × d) — 主要来自 QK^T 的矩阵乘法
- 空间：O(N²) — 存储注意力矩阵
- 这是长序列（N 很大时）的核心瓶颈，驱动了后续稀疏注意力、Flash Attention 等工作

## 与当前论文的关联

- **Transformer (2017)**：首次提出 Scaled Dot-Product Attention 作为 Self-Attention 和 Cross-Attention 的统一计算形式
- **GPT 系列**：在 Decoder 中使用因果掩码版本的 Scaled Dot-Product Attention
- **BERT**：在 Encoder 中使用双向（无掩码）版本的 Scaled Dot-Product Attention
- **所有现代 Transformer**：无论架构如何变（MQA, GQA, Flash Attention），核心计算 `softmax(QK^T/√d_k) × V` 从未改变

## 简单示例

假设我们有 3 个词："我 爱 你"，d_k = 4：

```python
import torch
import torch.nn.functional as F

# 每个词一个 4 维向量（实际中来自线性投影）
Q = torch.randn(3, 4)  # 查询
K = torch.randn(3, 4)  # 键
V = torch.randn(3, 4)  # 值

d_k = 4

# 步骤 1-2：计算缩放相似度
scores = Q @ K.T / (d_k ** 0.5)  # (3, 3)

# 步骤 3：归一化
attn_weights = F.softmax(scores, dim=-1)  # (3, 3), 每行和 = 1

# 步骤 4：加权聚合
output = attn_weights @ V  # (3, 4)

# output[i] = 所有位置的 V[j] 的加权平均
#             权重 = Q[i] 和 K[j] 的相似度
```

对于 "我"（第 0 行），`attn_weights[0]` 可能就是 `[0.5, 0.3, 0.2]`——"我"对自己关权重最高，对"爱"次之，对"你"最低。

## 延伸阅读

1. [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — 原始论文，第 3.2.1 节
2. [The Annotated Transformer](http://nlp.seas.harvard.edu/annotated-transformer/) — 逐行代码实现，带注释

## 用一句话记住它

**Attention 就是一个"软"查字典——用 Query 的相似度作为权重，对 Value 做加权平均。除以 √d_k 是为了让 softmax 别太"硬"。**
