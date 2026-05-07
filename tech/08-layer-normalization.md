# Layer Normalization & RMSNorm — 层归一化

## 技术概述

Layer Normalization 和 RMSNorm 是 Transformer 中用于稳定和加速训练的核心归一化技术。它们对每个样本的每一层输出进行归一化，防止数值爆炸/消失，让深层网络可以稳定训练。现代 LLM 中 RMSNorm 已成为主流。

## 核心原理

### 直觉理解

深层网络中，每一层的输入分布会随着参数更新不断漂移（Internal Covariate Shift）。如果把每一层想象成一个工人，前面的工人改变了数据的"尺度"，后面的工人就得不断重新适应。归一化相当于在每一层之后把数据重新"校准"到稳定的均值和方差，让每一层都能在一致的数据分布上学习。

Layer Normalization 与 Batch Normalization 的区别：

| 维度 | BatchNorm | LayerNorm |
|------|-----------|-----------|
| 归一化方向 | 跨 batch（同一特征，不同样本） | 跨特征（同一样本，不同特征） |
| 受 batch size 影响 | 是（小 batch 不稳定） | 否 |
| 训练/推理一致性 | 不一致（推理时用移动平均） | 一致 |
| NLP 适用性 | 差（序列长度变化导致统计不稳定） | 好 |

LayerNorm 在 Transformer 中占据绝对主导地位，因为 NLP 的 batch 内序列长度变化大，BatchNorm 的统计量不稳定。

### 在 Transformer 中的位置演变

```
Transformer 原版 (Post-Norm):
    x → Attention(x) → + → LayerNorm → FFN → + → LayerNorm → 下一层
    
现代 LLM (Pre-Norm):
    x → LayerNorm → Attention(x) → + → LayerNorm → FFN → + → 下一层
```

- **Post-Norm**（原版）：先计算子层，再归一化。训练可能不稳定（梯度需要穿越归一化层）
- **Pre-Norm**（现代）：先归一化，再计算子层。梯度有"直通路径"（通过残差连接），训练更稳定，现已成为默认选择

## 关键公式/算法

### Layer Normalization

```
LayerNorm(x) = γ × (x - μ) / √(σ² + ε) + β

其中：
  μ = mean(x, dim=-1)        # 沿特征维度的均值
  σ² = var(x, dim=-1)        # 沿特征维度的方差
  γ, β：可学习的缩放和偏移参数（形状 = d_model）
  ε：防止除零的小常数（通常 1e-5）
```

**符号说明**：
- `x`：形状 (..., d_model) — 最后一维是特征维度
- `μ, σ²`：沿最后一维（特征）计算，每个位置独立
- `γ, β`：可学参数，让模型有能力恢复任意分布（恒等映射时 γ=1, β=0）
- `ε`：数值稳定性，防止除零

**为什么不用 BatchNorm？**
- 文本序列各位置的语义不同（同一特征维度在不同位置上意义不同），跨 batch 统计无意义
- 序列长度可变，padding 位置会污染 BatchNorm 的统计量

### RMSNorm — 现代 LLM 主流选择

RMSNorm 是 LayerNorm 的简化版：**只做缩放，不做平移（去掉了均值中心化）**。

```
RMSNorm(x) = γ × x / RMS(x) × ε

其中 RMS(x) = √(mean(x²) + ε)  # 均方根，不是方差
```

**核心区别**：

| 操作 | LayerNorm | RMSNorm |
|------|-----------|---------|
| 中心化（减均值） | ✅ `x - μ` | ❌ 不减去均值 |
| 缩放（除标准差） | ✅ `x / σ` | ✅ `x / RMS(x)` |
| 可学参数 | γ, β（各 d_model 个） | γ（仅 d_model 个，无 β） |
| 计算量 | 2 次元素级运算 + 2 遍扫描 | 1 次元素级运算 + 1 遍扫描 |

**为什么去掉中心化有效？**

论文 "Root Mean Square Layer Normalization" (2019) 证明了：
1. LayerNorm 的成功主要来自**缩放不变性**（重新缩放不变），而非中心化
2. RMSNorm 计算**快 10-15%**，参数量减少一半（无 β）
3. 实验表明性能与 LayerNorm 持平甚至更好

**为什么现代 LLM 偏爱 RMSNorm：**
- 更少的计算开销（大模型每一层省一点，加起来可观）
- 更少的参数（无需存储 β 的梯度和优化器状态）
- 被 LLaMA 系列采用后成为开源 LLM 的事实标准

## 与当前论文的关联

- **Transformer (2017)**：使用 Post-Norm LayerNorm
- **GPT-2**：将 LayerNorm 移到子层之前（Pre-Norm 早期实践）
- **LLaMA**：使用 **Pre-Norm + RMSNorm**，是其三个核心改进之一（另两个是 RoPE 和 SwiGLU）
- **Llama 2/3, Mistral, Qwen**：均延续 Pre-Norm + RMSNorm 设计

## 简单示例

```python
import torch
import torch.nn as nn

# --- LayerNorm ---
class LayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))   # γ
        self.beta  = nn.Parameter(torch.zeros(d_model))  # β
        self.eps = eps
    
    def forward(self, x):
        # x: (batch, seq_len, d_model)
        mean = x.mean(dim=-1, keepdim=True)  # 每位置的特征均值
        var  = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.gamma * (x - mean) / (var + self.eps).sqrt() + self.beta

# --- RMSNorm ---
class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.eps = eps
    
    def forward(self, x):
        # 只做缩放，不做中心化
        rms = (x.pow(2).mean(dim=-1, keepdim=True) + self.eps).sqrt()
        return self.gamma * x / rms

# --- Pre-Norm Transformer Block (现代风格) ---
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.norm1 = RMSNorm(d_model)  # Pre-Norm for attention
        self.norm2 = RMSNorm(d_model)  # Pre-Norm for FFN
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ffn = FeedForward(d_model)
    
    def forward(self, x):
        # Pre-Norm: 先归一化再计算，残差直通
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x
```

## 延伸阅读

1. [Layer Normalization](https://arxiv.org/abs/1607.06450) — LayerNorm 原始论文 (Ba et al., 2016)
2. [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) — RMSNorm 论文
3. [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745) — Pre-Norm vs Post-Norm 的系统分析

## 用一句话记住它

**LayerNorm 在每一层"校准"数据分布，RMSNorm 只做缩放不做平移，更快更省却一样好用。Pre-Norm 让梯度走残差"高速公路"，Post-Norm 让它绕远路——所以现代模型都选前者。**
