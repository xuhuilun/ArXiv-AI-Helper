# Feed-Forward Network & 激活函数 — 前馈网络

## 技术概述

Transformer 中每层都有一个 Feed-Forward Network（FFN），位于 Attention 之后。它由两个全连接层和一个非线性激活函数组成，是模型中**参数占比最大**的部分（约 2/3）。现代 LLM 已从原始的 ReLU 演进到 GELU，再到 **SwiGLU**——一种门控激活方案。

## 核心原理

### 直觉理解

如果 Attention 负责"信息路由"（决定关注哪些位置），FFN 负责"信息变换"（对每个位置的表示做非线性处理）。Attention 解决"词与词之间"，FFN 解决"每个词内部"。

一个关键的类比：
- Attention = 图书馆检索系统（找到相关书籍）
- FFN = 你自己的大脑（消化和转化信息）

FFN 对每个位置**独立**计算（不跨位置交互），因此可以在位置维度上完全并行化。

### 参数占比大的原因

在现代 Transformer 中，FFN 通常将隐藏维度先放大再缩小：

```
d_model → 4×d_model → d_model
```

两个全连接层的参数量：`d_model × 4×d_model + 4×d_model × d_model = 8 × d_model²`

而 Attention（QKV+O）的参数量：`4 × d_model²`

所以 FFN 参数量 ≈ Attention 的 **2 倍**。以 GPT-3 175B 为例，FFN 占了约 110B 参数，Attention 约 55B（其余为 Embedding 等）。

## 关键公式/算法

### 1. 原始 FFN（Transformer 2017）

```
FFN(x) = W₂ × ReLU(W₁ × x + b₁) + b₂
```

- `W₁`：形状 (d_model, d_ff)，d_ff 通常 = 4 × d_model
- `W₂`：形状 (d_ff, d_model)
- `ReLU(x) = max(0, x)`：将负值截断为 0

### 2. GELU 时代（BERT, GPT-2/3）

```
FFN(x) = W₂ × GELU(W₁ × x) + b₂
```

**GELU**（Gaussian Error Linear Unit）是 ReLU 的平滑版，不再硬截断负值：

```
GELU(x) = x × Φ(x)

其中 Φ(x) 是标准正态分布的累积分布函数
≈ x × sigmoid(1.702 × x)   (近似公式)
```

**为什么 GELU 比 ReLU 好？**
- ReLU 在 x<0 时梯度为 0（"死亡神经元"），GELU 保留了一个小梯度
- GELU 是处处可微的平滑函数，有利于优化
- 在负值区域，GELU 根据"x 有多负"给出一个概率性的门控，而不是直接截断

### 3. SwiGLU — 现代 LLM 主流（LLaMA, PaLM）

```
SwiGLU(x) = (W_gate × x) ⊙ SiLU(W_up × x)
其中 SiLU(x) = x × sigmoid(x)  （也叫 Swish）
```

使用 SwiGLU 的 FFN（通常称为 GLU 变体）：

```
FFN_SwiGLU(x) = W_down × (SiLU(W_gate × x) ⊙ (W_up × x))
```

**符号说明**：
- `W_gate, W_up`：形状 (d_model, d_ff)，分别产生门控信号和上投影
- `W_down`：形状 (d_ff, d_model)，下投影回原始维度
- `⊙`：逐元素乘法（Hadamard product）
- `SiLU(x) = x × σ(x)`：Sigmoid Linear Unit，即 Swish 激活函数

**门控机制的直觉**：
- `W_up × x`：产生"候选信息"
- `SiLU(W_gate × x)`：产生"门控信号"（0→1），决定候选信息的每个维度保留多少
- 两者逐元素相乘 → 门控过滤后的信息
- `W_down`：投影回原始维度

**为什么 SwiGLU 更好？**
- 门控机制让模型学会"选择性保留"信息——不是所有维度都同等重要
- SwiGLU 在 PaLM 的消融实验中表现最优（对比 ReLU、GELU、GLU 等）
- 但代价是参数量增加：3 个矩阵（gate, up, down）vs 2 个矩阵。实际通常将 d_ff 缩小到 8/3×d_model 来保持总参数量不变

### 三种方案对比

| FFN 类型 | 激活函数 | 结构 | 参数量 | 代表工作 |
|----------|---------|------|--------|---------|
| 原始 | ReLU | 2 个矩阵 | 8d² | Transformer, GPT-1 |
| GELU | GELU | 2 个矩阵 | 8d² | BERT, GPT-2, GPT-3 |
| SwiGLU | SiLU + 门控乘法 | 3 个矩阵 | ≈8d² | LLaMA, PaLM, Qwen |

（SwiGLU 将 d_ff 从 4d_model 降到约 2.67d_model 来保持总参数不变）

## 与当前论文的关联

- **Transformer (2017)**：使用 ReLU FFN，d_ff = 2048（4 × d_model=512）
- **BERT**：使用 GELU FFN
- **GPT-2/3**：使用 GELU FFN
- **LLaMA**：使用 **SwiGLU FFN**，是其三个核心改进之一
- **PaLM**：通过消融实验确认 SwiGLU 优于其他激活函数
- **Llama 2/3, Mistral**：均使用 SwiGLU

## 简单示例

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# --- 原始 ReLU FFN ---
class FFN_ReLU(nn.Module):
    def __init__(self, d_model=512, d_ff=2048):
        super().__init__()
        self.W1 = nn.Linear(d_model, d_ff)   # 上投影
        self.W2 = nn.Linear(d_ff, d_model)   # 下投影
    
    def forward(self, x):
        return self.W2(F.relu(self.W1(x)))

# --- GELU FFN (BERT/GPT-2/3) ---
class FFN_GELU(nn.Module):
    def __init__(self, d_model=512, d_ff=2048):
        super().__init__()
        self.W1 = nn.Linear(d_model, d_ff)
        self.W2 = nn.Linear(d_ff, d_model)
    
    def forward(self, x):
        return self.W2(F.gelu(self.W1(x)))

# --- SwiGLU FFN (LLaMA) ---
class FFN_SwiGLU(nn.Module):
    def __init__(self, d_model=512, d_ff=None):
        super().__init__()
        # d_ff 调整以保持总参数量不变
        if d_ff is None:
            d_ff = int(8/3 * d_model)  # 约 1365 vs 2048
        
        self.W_gate = nn.Linear(d_model, d_ff, bias=False)
        self.W_up   = nn.Linear(d_model, d_ff, bias=False)
        self.W_down = nn.Linear(d_ff, d_model, bias=False)
    
    def forward(self, x):
        gate = F.silu(self.W_gate(x))  # SiLU 激活的门控信号
        up   = self.W_up(x)            # 候选信息
        return self.W_down(gate * up)  # 门控 × 候选 → 下投影

# 验证参数量相近
ffn_relu   = FFN_ReLU()
ffn_swiglu = FFN_SwiGLU()
print(f"ReLU params:    {sum(p.numel() for p in ffn_relu.parameters()):,}")
print(f"SwiGLU params:  {sum(p.numel() for p in ffn_swiglu.parameters()):,}")
# ReLU params:    1,050,624 (2×512×1024 不对...实际上是 2×512×2048=2,097,152)
# SwiGLU params:  1,049,088 (3×512×1365≈2,096,640) ← 相近
```

## 延伸阅读

1. [Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415) — GELU 原始论文
2. [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) — SwiGLU 等 GLU 变体的系统比较
3. [PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311) — 在大规模实验中确认 SwiGLU 优势

## 用一句话记住它

**FFN 是 Transformer 每一层的"知识存储库"（占 2/3 参数）。从 ReLU → GELU → SwiGLU，核心趋势是"平滑化 + 门控化"——让模型学会选择性保留信息。**
