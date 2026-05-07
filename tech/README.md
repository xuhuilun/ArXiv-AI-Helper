# Transformer 核心技术详解

按以下顺序阅读，从前置知识到高级优化逐层递进。

## 阶段一：输入处理

1. [Tokenization](01-tokenization.md) — 文本如何变成模型能理解的 token 序列

## 阶段二：注意力核心

2. [Scaled Dot-Product Attention](02-scaled-dot-product-attention.md) — Transformer 最核心的计算公式
3. [Multi-Head Attention](03-multi-head-attention.md) — 多组注意力并行，"分而治之"
4. [Positional Encoding](04-positional-encoding.md) — 让注意力知道"谁在前谁在后"
5. [Causal Masking](05-causal-masking.md) — 防止模型"偷看未来"
6. [Cross-Attention](06-cross-attention.md) — Encoder 和 Decoder 之间的信息桥梁

## 阶段三：层内组件

7. [Feed-Forward Network](07-feed-forward-network.md) — 每层的"知识存储库"，参数占比 2/3
8. [Layer Normalization](08-layer-normalization.md) — 稳定深层训练的归一化技术

## 阶段四：效率优化与扩展

9. [KV Cache](09-kv-cache.md) — 推理时缓存历史 Key/Value，避免重复计算
10. [Flash Attention](10-flash-attention.md) — IO-aware 精确注意力，用计算换内存带宽
11. [Mixture of Experts](11-mixture-of-experts.md) — 稀疏激活，参数量极大但计算量可控

## 技术演进速览

```
Tokenization (BPE)
    ↓
Scaled Dot-Product Attention ──→ Multi-Head Attention ──→ MQA / GQA (03 中)
    │                                    │
    ├→ Positional Encoding               ├→ Causal Masking
    │   (正弦 → RoPE)                    │   (Decoder-only)
    │                                    │
    └→ Cross-Attention ←─────────────────┘
        (Encoder-Decoder)
    ↓
FFN (ReLU → GELU → SwiGLU)  +  LayerNorm (Post-Norm → Pre-Norm → RMSNorm)
    ↓
KV Cache → Flash Attention → Mixture of Experts
(推理加速)  (IO 优化)        (稀疏扩展)
```
