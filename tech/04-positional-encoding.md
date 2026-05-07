# Positional Encoding — 位置编码

## 技术概述

Transformer 的 Self-Attention 本身是置换不变的——打乱输入顺序，输出也跟着打乱但每个位置的表示不变。Positional Encoding 向输入注入位置信息，让模型知道"谁在前面、谁在后面"。现代 LLM 中最主流的是 **RoPE（旋转位置编码）**。

## 核心原理

### 直觉理解

句子 "狗 咬 人" 和 "人 咬 狗" 包含完全相同的词，但意义截然相反。Self-Attention 只看词的内容（通过 Q·K），本身无法区分位置。Positional Encoding 给每个位置的词向量加上一个"位置标签"，让模型知道词在序列中的位置。

### 三种方案的演进

| 方案 | 代表工作 | 做法 | 优缺点 |
|------|---------|------|--------|
| **绝对位置编码** | Transformer (2017) | 正弦/余弦函数编码每个绝对位置 | 固定不可学，外推能力差 |
| **可学位置编码** | BERT, GPT | 每个位置有一个可学嵌入向量 | 灵活但无法处理训练时未见过的长度 |
| **相对位置编码** | Transformer-XL, T5 | 只关心两个位置间的相对距离 | 适合长序列但实现复杂 |
| **RoPE** | LLaMA, GPT-NeoX, Qwen | 通过旋转矩阵编码相对位置 | 自然支持外推，已成为主流 |

## 关键公式/算法

### 1. 正弦位置编码（原始 Transformer）

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

- `pos`：词在序列中的位置（0, 1, 2, ...）
- `i`：维度索引（0 到 d_model/2 - 1）
- `10000^(2i/d_model)`：频率——低维度变化快（短波长），高维度变化慢（长波长）

**核心直觉**：每个位置对应一个不同频率的正弦波组合，类似于二进制计数——不同位的变化频率不同。这使得模型可以通过波长的不同来区分不同尺度的位置关系。

关键性质：`PE(pos+k)` 可以被 `PE(pos)` 的线性变换表示（通过三角恒等式）。这意味着模型理论上可以学到"相对位置"的概念。

### 2. RoPE（旋转位置编码）— 当前主流

RoPE 的核心思想：**不是把位置编码"加"到词向量上，而是用位置信息"旋转"词向量**。旋转操作自然地使两个向量的内积只依赖它们的相对位置。

```
RoPE(x, pos) = x × R(pos)
```

其中 `R(pos)` 是旋转矩阵：

```
对于第 i 对维度 (2i, 2i+1)：
[ x_2i'  ]   [ cos(pos × θ_i)  -sin(pos × θ_i) ]   [ x_2i  ]
[ x_2i+1'] = [ sin(pos × θ_i)   cos(pos × θ_i) ] × [ x_2i+1]

其中 θ_i = 10000^(-2i/d)  （频率，与正弦编码相同）
```

**为什么有效**：

两个经过 RoPE 旋转后的向量做内积：
```
(RoPE(q, m))^T × (RoPE(k, n)) = q^T × R(n-m) × k
```

内积结果只依赖于相对位置 `(n-m)`，不依赖绝对位置！这意味着：
- 模型自动学到了相对位置关系
- 可以外推到比训练时更长的序列（只需调整旋转频率）
- 不需要额外学位置嵌入参数

**实现细节**：实际代码中不构造完整的旋转矩阵（太稀疏），而是用向量化操作：

```python
def apply_rotary_pos_emb(x, cos, sin):
    """对输入 x 应用旋转位置编码"""
    # x: (batch, n_heads, seq_len, head_dim)
    # 将每对相邻维度 (2i, 2i+1) 作为一个复数旋转
    x_rot = torch.cat([
        x[..., ::2] * cos - x[..., 1::2] * sin,   # 实部
        x[..., ::2] * sin + x[..., 1::2] * cos,   # 虚部
    ], dim=-1)
    return x_rot
```

## 与当前论文的关联

- **Transformer (2017)**：使用正弦位置编码，加在 Encoder 和 Decoder 的输入上
- **BERT**：使用可学习的绝对位置嵌入（max_len=512）
- **GPT-1/2/3**：使用可学习的绝对位置嵌入
- **LLaMA**：使用 RoPE，是其技术亮点之一
- **GPT-NeoX, Qwen, ChatGLM**：均使用 RoPE 或其变体
- **Llama 2/3, Mistral**：使用 RoPE 并调整了 θ 基数以支持更长的上下文窗口

## 简单示例

```python
import torch
import math

# --- 正弦位置编码 ---
def sinusoidal_pe(seq_len, d_model):
    pe = torch.zeros(seq_len, d_model)
    pos = torch.arange(seq_len).unsqueeze(1)       # (seq_len, 1)
    div = torch.exp(
        torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
    )                                                # (d_model/2,)
    pe[:, 0::2] = torch.sin(pos * div)              # 偶数维 = sin
    pe[:, 1::2] = torch.cos(pos * div)              # 奇数维 = cos
    return pe  # (seq_len, d_model)

# --- RoPE 频率计算 ---
def precompute_rope_freqs(dim, seq_len, theta=10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2) / dim))
    t = torch.arange(seq_len)
    freqs = torch.outer(t, freqs)  # (seq_len, dim/2)
    cos = freqs.cos().repeat_interleave(2, dim=-1)
    sin = freqs.sin().repeat_interleave(2, dim=-1)
    return cos, sin

# 使用
seq_len, d_model = 10, 512
# 正弦方式：直接加到词嵌入上
pe = sinusoidal_pe(seq_len, d_model)
tokens = torch.randn(1, seq_len, d_model)
tokens_with_pos = tokens + pe  # 最朴素的使用方式

# RoPE 方式：在注意力计算前旋转 Q 和 K
cos, sin = precompute_rope_freqs(64, seq_len)  # 64 = head_dim
q_rot = apply_rotary_pos_emb(q, cos, sin)       # q 被旋转
k_rot = apply_rotary_pos_emb(k, cos, sin)       # k 被旋转
attn = (q_rot @ k_rot.T) / math.sqrt(64)        # 内积只依赖相对位置
```

## 延伸阅读

1. [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Section 3.5, 正弦位置编码
2. [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) — RoPE 原始论文
3. [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971) — 使用 RoPE 的代表性 LLM

## 用一句话记住它

**Attention 本身分不清"狗咬人"和"人咬狗"——位置编码告诉模型谁在前、谁在后。RoPE 的方式最优雅：用旋转代替加法，让两个向量的相似度自动取决于相对位置。**
