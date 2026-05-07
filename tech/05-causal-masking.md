# Causal Masking — 因果掩码

## 技术概述

Causal Masking 是一种强制自回归生成的技术：在计算 Self-Attention 时，用一个下三角掩码矩阵确保每个位置只能看到当前位置及之前的内容，不能"偷看"未来。一句话：**在注意力权重上盖一块三角形的布，挡住所有"未来的词"**。

## 核心原理

### 直觉理解

训练一个语言模型预测下一个词时：
- 输入：`"The cat sat on the"`
- 目标：预测 `"mat"`

如果模型在计算 `"cat"` 的表示时能看到 `"on the mat"`，那就是作弊——它已经知道了后面的词，就学不到真正的预测能力。推理时更不可能看到未来（因为未来还没生成）。

Causal Masking 确保：**位置 i 的表示仅依赖于位置 1, 2, ..., i 的信息，完全不知道 i+1 之后的内容。**

### 为什么 Decoder-only 架构用它？

Decoder-only（GPT 系列）将整个序列（prompt + 待生成内容）一次性输入，但需要保证每个位置不能看到未来：

```
输入：  [The,  cat,  sat,  on,  the,  mat]
位置：  [  0,    1,    2,   3,    4,    5]

位置 2 ("sat") 能看到：[0, 1, 2]  ← 自己及之前
位置 2 不能看到：[3, 4, 5]        ← 未来被掩码遮盖
```

## 关键公式/算法

Causal Self-Attention 的计算：

```
CausalAttention(Q, K, V) = softmax((QK^T / √d_k) + M) × V
```

其中 `M` 是因果掩码矩阵：

```
M[i, j] = 0      if j ≤ i   (正常计算注意力)
M[i, j] = -∞     if j > i   (softmax(-∞) = 0，完全排除)
```

掩码矩阵（N=4 时）：

```
     j→  0   1   2   3
i=0:  [  0, -∞, -∞, -∞ ]   ← 位置0只看自己
i=1:  [  0,  0, -∞, -∞ ]   ← 位置1看0和1
i=2:  [  0,  0,  0, -∞ ]   ← 位置2看0,1,2
i=3:  [  0,  0,  0,  0 ]   ← 位置3看所有
```

### 实现方式

```python
def create_causal_mask(N):
    """创建 (N, N) 的下三角掩码"""
    # 下三角为 True (保留)，上三角为 False (遮盖)
    mask = torch.tril(torch.ones(N, N)).bool()
    return mask

def causal_attention(Q, K, V):
    N = Q.shape[-2]
    d_k = Q.shape[-1]
    
    scores = Q @ K.transpose(-2, -1) / (d_k ** 0.5)  # (N, N)
    
    # 创建掩码：允许看到的位置为 0，禁止的为 -inf
    causal_mask = torch.triu(
        torch.full((N, N), float('-inf')), diagonal=1
    )
    scores = scores + causal_mask  # 未来位置变为 -inf
    
    attn = scores.softmax(dim=-1)  # softmax(-inf) = 0
    return attn @ V
```

### 训练 vs 推理

| 阶段 | 处理方式 | 效率 |
|------|---------|------|
| **训练** | 一次性输入整个序列 + 因果掩码，所有位置的 loss 并行计算 | 高效（teacher forcing） |
| **推理** | 逐 token 生成，每次生成一个后拼回输入序列，重新计算 | 低效（需 KV Cache 优化） |

训练时的并行化是 Transformer 相比 RNN 的核心优势——RNN 必须串行展开，Transformer 训练可以一次前向算出所有位置的预测。

## 与当前论文的关联

- **Transformer (2017)**：原始论文中 Decoder 的 Self-Attention 使用因果掩码；Encoder 的 Self-Attention 不使用（双向）
- **GPT 系列**：全部使用 Decoder-only + 因果掩码，这是 GPT 能做文本生成的基础
- **BERT**：使用 Encoder-only，**不使用因果掩码**（双向注意力），因此只能做理解任务，不能做生成
- **T5**：Encoder 中双向注意力，Decoder 中因果掩码 + Cross-Attention

## 简单示例

```python
# 输入："A B C D"（4个token）
# 计算完因果注意力后：
#
# token A 的表示 ← 只看 A         (0个上文)
# token B 的表示 ← 看 A, B        (1个上文)  
# token C 的表示 ← 看 A, B, C     (2个上文)
# token D 的表示 ← 看 A, B, C, D  (3个上文)
#
# 每个 token 的表示都是其"前缀"的加权聚合
# 这就是为什么 GPT 可以做到：
#   f("A") → 预测 B
#   f("A B") → 预测 C
#   f("A B C") → 预测 D

# 使用时，模型最后位置的输出用于预测下一个 token
logits = model("A B C D")         # 输入4个token
next_token = logits[:, -1, :]     # 只用位置3（D）的输出预测第5个token
next_token = logits[:, -1, :].argmax()  # 预测 "E"
```

## 延伸阅读

1. [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Section 3.2, 图 1 (Decoder 部分)
2. [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/) — 可视化因果掩码在 GPT 中的运作

## 用一句话记住它

**用一个下三角矩阵挡住所有"未来"位置——softmax(-∞) = 0，确保模型真正学会了"猜下一个词"而不是"偷看答案"。**
