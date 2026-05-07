# Mixture of Experts — 混合专家

## 技术概述

Mixture of Experts (MoE) 是一种稀疏激活架构：每层有多个"专家"子网络，但每次只激活其中一部分（如 8 个中激活 2 个）。这允许模型参数量极大（数百亿到万亿），而计算量只线性增长。一句话：**大模型的参数很多，但每个 token 只用到一小部分——"一群专家待命，但只调用最相关的几位"**。

## 核心原理

### 直觉理解

打个比方：
- **传统 Dense 模型**（如 GPT-3）：像一个"全科医生"，什么病都找同一个人。每个病人（token）都调用全部 175B 参数。
- **MoE 模型**（如 Mixtral 8×7B）：像一个"医院"，有 8 个专科医生（专家），每个病人根据症状（token 特征）由分诊台（Router）决定挂哪 2 个科，只用到 2 个医生的专业知识。

结果：Mixtral 8×7B 有 8×7=56B 总参数（加上 Router），但每个 token 只用 ~13B 参数。**用 13B 的计算量获得了接近 GPT-3.5（175B）的性能。**

### 为什么 MoE 有效？

深度学习中的一个普遍现象是：不同神经元对不同输入模式有专长。MoE 将这种专业化显式化：
- 专家 A 擅长处理数学推理
- 专家 B 擅长处理代码
- 专家 C 擅长处理文学描述
- Router 学会了根据输入内容选择合适的专家组合

这实现了**条件计算（Conditional Computation）**——不是所有参数对每个输入都有用。

## 关键公式/算法

### MoE 层的计算

```
MoE(x) = Σ_{i ∈ TopK(Router(x))} g_i × Expert_i(x)

其中：
  Router(x) = softmax(W_gate × x)           # (batch, seq_len, n_experts)
  TopK(r, k): 选择分数最高的 k 个专家的索引
  g_i: 第 i 个专家的门控权重（归一化后的 Router 分数）
  Expert_i(x): 通常就是一个 FFN（SwiGLU 结构）
```

**MoE Transformer 层的结构**：

```
原始 Dense FFN:
    x → Attention → FFN → 输出

MoE FFN:
    x → Attention → Router → Expert_1 (激活) → 加权合并 → 输出
                            → Expert_3 (激活) ↗
                            → Expert_5 (不激活)
                            → Expert_7 (不激活)
                            ... (其他 4 个也不激活)
```

### 关键设计选择

| 设计选择 | 说明 | 常见配置 |
|----------|------|---------|
| **专家数量 (E)** | 每层有多少个专家子网络 | 8, 16, 64 甚至 256 |
| **Top-K** | 每个 token 激活几个专家 | Top-2 最普遍；Top-1 更省但可能训练不稳定 |
| **专家容量** | 每个专家最多处理多少 token | 防止一个专家"过载" |
| **负载均衡** | 确保所有专家都被充分训练 | 辅助 loss 强制 token 均匀分配 |
| **Router 稀疏性** | softmax 后置零非 Top-K 权重 | `TopK(x, k) = x if x in top-k else 0` |

### 负载均衡 Loss

没有负载均衡，模型可能退化——Router 学会把所有 token 都分配给 1-2 个专家（"懒惰路由"），其余专家变成"僵尸参数"。辅助 loss 强制均匀分配：

```
L_balance = α × Σ_{i} f_i × P_i

其中：
  f_i = (分配给专家 i 的 token 比例)
  P_i = (Router 对专家 i 的平均概率)
  α：负载均衡 loss 权重（通常很小，如 0.01）
```

这个 loss 惩罚 Router 过度偏向少数专家——让所有专家都有机会被训练。

### 在 Decoder 中的位置

现代 MoE LLM（如 Mixtral）通常是：

```
每隔一层使用 MoE FFN（而非每层都用）：

Layer 1: Attention → Dense FFN
Layer 2: Attention → MoE FFN (8 个专家, Top-2)
Layer 3: Attention → Dense FFN
Layer 4: Attention → MoE FFN (8 个专家, Top-2)
...
```

每层都 MoE 会增加通信开销，每隔一层可以权衡。"每隔一层 MoE"是 MoE 的默认实践。

## MoE 的代表性工作

| 模型 | 年份 | 机构 | 总参数 | 激活参数 | 专家设置 |
|------|------|------|--------|---------|---------|
| GShard | 2020 | Google | 600B | ~50B | E=2048, Top-2 |
| Switch Transformer | 2021 | Google | 1.6T | ~100B | E=2048, Top-1 |
| GLaM | 2021 | Google | 1.2T | ~96B | E=64, Top-2 |
| ST-MoE | 2022 | Google | 269B | ~32B | E=64, Top-2 |
| **Mixtral 8×7B** | 2023 | Mistral | 46.7B | 12.9B | E=8, Top-2 |
| **GPT-4** (推测) | 2023 | OpenAI | ~1.7T | ~280B | E=8-16, Top-2 |
| DeepSeek-V2 | 2024 | DeepSeek | 236B | 21B | E=160, Top-6 |

## 与当前论文的关联

- **GPT-4**：据 SemiAnalysis 推测，GPT-4 是 8-way MoE 模型，每个专家约 220B 参数
- **Mixtral 8×7B**：开源 MoE 标杆，证明 MoE 可以在开源规模上工作
- **Switch Transformer**：证明 Top-1 路由（最简 MoE）也有效，简化了设计

## 简单示例

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MoE_FFN(nn.Module):
    def __init__(self, d_model, n_experts=8, top_k=2, d_ff=None):
        super().__init__()
        if d_ff is None:
            d_ff = int(8/3 * d_model)
        
        self.n_experts = n_experts
        self.top_k = top_k
        
        # 所有专家的参数（一个大矩阵 vs 列表，实际常用前者）
        self.experts = nn.ModuleList([
            SwiGLU_FFN(d_model, d_ff) for _ in range(n_experts)
        ])
        
        # Router（只有一个线性层）
        self.router = nn.Linear(d_model, n_experts, bias=False)
    
    def forward(self, x):
        # x: (batch, seq_len, d_model)
        B, N, D = x.shape
        
        # Router 计算每个 token 对应每个专家的分数
        router_logits = self.router(x)            # (B, N, E)
        router_probs = F.softmax(router_logits, dim=-1)
        
        # 只保留 Top-K 专家
        topk_probs, topk_indices = torch.topk(router_probs, self.top_k, dim=-1)
        # topk_probs: (B, N, K), topk_indices: (B, N, K)
        
        # 在 Top-K 内重新归一化
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)
        
        # 将输入发给选中的专家
        output = torch.zeros_like(x)
        for expert_idx in range(self.n_experts):
            # 找到路由到该专家的所有 token
            mask = (topk_indices == expert_idx).any(dim=-1)  # (B, N)
            if mask.any():
                expert_input = x[mask]                       # (n_tokens, D)
                expert_output = self.experts[expert_idx](expert_input)
                
                # 乘以 Router 分配的 gating 权重
                weight = topk_probs[mask][topk_indices[mask] == expert_idx]
                output[mask] += weight.unsqueeze(-1) * expert_output
        
        return output

# --- 负载均衡辅助 Loss ---
def load_balancing_loss(router_probs, topk_indices, n_experts):
    """鼓励 token 在各专家间均匀分布"""
    # router_probs: (B*N, E)
    # 计算每个专家被选中的频率
    expert_mask = F.one_hot(topk_indices.view(-1), n_experts).float()
    
    f = expert_mask.mean(dim=0)  # 每个专家的 token 比例
    P = router_probs.mean(dim=0)  # 每个专家的平均 router 概率
    
    return n_experts * (f * P).sum()  # 当 f 和 P 都均匀 (=1/E) 时最小
```

## MoE 的优缺点

| 优点 | 缺点 |
|------|------|
| 参数量大但计算量小（高效 scaling） | 显存占用大（所有专家都要加载） |
| 专家可以专业化分工 | 训练和推理的通信开销大（all-to-all） |
| 相同计算预算下性能更强 | 负载均衡难调（辅助 loss 可能影响主目标） |
| 容易做持续学习（加新专家） | 微调容易过拟合（参数多但数据少） |

## 延伸阅读

1. [Outrageously Large Neural Networks: The Sparsely-Gated MoE Layer](https://arxiv.org/abs/1701.06538) — MoE 用于深度学习的开创性工作 (Google, 2017)
2. [Switch Transformers: Scaling to Trillion Parameter Models](https://arxiv.org/abs/2101.03961) — Top-1 路由, 1.6T 参数
3. [Mixtral of Experts](https://arxiv.org/abs/2401.04088) — 开源 MoE 标杆 (Mistral, 2024)
4. [GShard: Scaling Giant Models with Conditional Computation](https://arxiv.org/abs/2006.16668) — 第一个将 MoE 大规模应用到 Transformer 的工作

## 用一句话记住它

**MoE = "专家会诊制"——模型有很多参数，但每个输入只激活一小部分专家。用一个小 Router 决定"这个 token 该找哪位专家看"。参数量可以极大，计算量却可控。**
