# Cross-Attention — 交叉注意力

## 技术概述

Cross-Attention 是 Encoder-Decoder Transformer 中 Decoder 与 Encoder 输出交互的机制。与 Self-Attention（Q、K、V 来自同一序列）不同，Cross-Attention 的 Q 来自 Decoder，K 和 V 来自 Encoder 输出。一句话：**Decoder 用"自己当前的状态"作为查询，去 Encoder 的输出中查找相关信息**。

## 核心原理

### 直觉理解

- **Self-Attention**：同一段文字内部，词与词之间的关联（"我"与"自己"呼应）
- **Cross-Attention**：两段不同文字之间的关联（翻译时，英文 "cat" 对应中文 "猫"）

在机器翻译中：
- Encoder 读入源语言句子 "The cat sat on the mat" 并编码为一系列向量
- Decoder 逐词生成目标语言 "猫 坐 在 垫子 上"
- 生成 "猫" 时，Decoder 通过 Cross-Attention 找到 Encoder 中 "cat" 的位置并重点关注

### 为什么需要 Cross-Attention？

Decoder-only 架构（GPT）直接用 Self-Attention 做生成，但它依赖"输入和输出拼在一起"的设计（prompt + 续写）。Encoder-Decoder 架构（T5、原始 Transformer）将"理解输入"和"生成输出"解耦，Cross-Attention 是两者之间的桥梁。

## 关键公式/算法

```
CrossAttention(Q_dec, K_enc, V_enc) = softmax(Q_dec × K_enc^T / √d_k) × V_enc
```

这与 Scaled Dot-Product Attention **完全相同的公式**，区别仅在于输入来源：

| 组件 | Self-Attention | Cross-Attention |
|------|---------------|-----------------|
| Q 来源 | 当前序列自身 | Decoder 的当前层输出 |
| K 来源 | 当前序列自身 | Encoder 的最终层输出 |
| V 来源 | 当前序列自身 | Encoder 的最终层输出 |
| 注意力矩阵形状 | (N_dec, N_dec) | (N_dec, N_enc) |

**符号说明**：
- `Q_dec`：来自 Decoder，形状 (N_dec, d_k) — "我想要什么信息？"
- `K_enc`：来自 Encoder，形状 (N_enc, d_k) — "源序列每个位置提供什么信息？"
- `V_enc`：来自 Encoder，形状 (N_enc, d_v) — "源序列每个位置的实际内容"
- 注意力矩阵形状为 (N_dec, N_enc) — 每行是 Decoder 一个位置对 Encoder 所有位置的关注分布

### 在 Transformer 架构中的位置

```
Encoder:  [Self-Attention → FFN] × N 层
              ↓ (输出 K, V)
Decoder:  [Masked Self-Attention → Cross-Attention → FFN] × N 层
              ↑ Q=Decoder输出          ↑ K,V=Encoder输出
```

每个 Decoder 层包含两个注意力子层：
1. **Masked Self-Attention**：Decoder 内部，确保位置 i 只能看到 ≤ i 的位置
2. **Cross-Attention**：跨 Encoder-Decoder，无掩码（可以看到所有 Encoder 位置）

## 与当前论文的关联

- **Transformer (2017)**：首次提出 Cross-Attention（论文中称为 "Encoder-Decoder Attention"）
- **T5**：使用 Encoder-Decoder 架构，Cross-Attention 是核心组件
- **Stable Diffusion**：在 U-Net 中使用 Cross-Attention 将文本条件（CLIP 编码）注入图像生成过程——Q 来自图像特征，K、V 来自文本嵌入
- **GPT 系列 / LLaMA**：使用 Decoder-only 架构，**没有 Cross-Attention**，完全依赖因果自注意力

## 简单示例

```python
# Encoder 处理源序列
encoder_output = encoder(src_tokens)  # (batch, N_enc, d_model)

# Decoder 在生成时
for step in range(max_len):
    # Masked Self-Attention：只看已生成的部分
    dec_self_out = masked_self_attention(
        Q=decoder_hidden, K=decoder_hidden, V=decoder_hidden
    )
    # Cross-Attention：查询 Encoder 获取源信息
    cross_out = scaled_dot_product_attention(
        Q=dec_self_out,         # 来自 Decoder："我现在需要知道什么？"
        K=encoder_output,       # 来自 Encoder："源序列可以提供什么？"
        V=encoder_output        # 来自 Encoder："源序列的实际内容"
    )
    decoder_hidden = ffn(cross_out)
    next_token = lm_head(decoder_hidden[:, -1])
```

翻译 "Hello → 你好" 时：
- 生成 "你" 时，Cross-Attention 权重可能为 `[Hello: 0.7, <eos>: 0.3]`
- 生成 "好" 时，Cross-Attention 权重可能为 `[Hello: 0.6, <eos>: 0.4]`

Decoder 在每一步都会"回顾"Encoder 的不同部分。

## 延伸阅读

1. [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Section 3.2.3, "Encoder-Decoder Attention"
2. [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) — 可视化 Cross-Attention 的工作方式

## 用一句话记住它

**Cross-Attention = "翻译员的词典查阅"：Decoder 拿着自己要生成的词（Q），去 Encoder 那里（K, V）找到对应的源语言信息。**
