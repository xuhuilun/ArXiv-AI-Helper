# Flash Attention — 快速注意力

## 技术概述

Flash Attention 是一种 IO-aware 的精确注意力算法。它不改变注意力的数学定义，而是通过分块计算和重排操作顺序，大幅减少 GPU 高带宽内存（HBM）的读写次数。一句话：**同样的数学结果，但通过"就地计算"避免把整个注意力矩阵搬来搬去**。

## 核心原理

### 直觉理解

普通 Attention 的 GPU 计算过程：

```
1. Q×K^T → 注意力矩阵 S        (写入 HBM)
2. S = S/√d_k                  (读 HBM → 写 HBM)
3. P = softmax(S)              (读 HBM → 写 HBM)
4. O = P×V                     (读 HBM → 写 HBM)
5. 反向传播时再从 HBM 读回 S 和 P...
```

每一步都把巨大的注意力矩阵（N×N）写入 HBM 再读回来。HBM 的带宽（~1-2 TB/s）跟不上计算速度，成了瓶颈。

Flash Attention 的洞见：**我们不需要把整个注意力矩阵存到显存——可以把 Q、K、V 分块，每次只算一小块，用在线 softmax 技巧在寄存器/共享内存里就地完成计算，最终只输出 O。**

### 为什么这很重要？

注意力矩阵 (N, N) 的显存开销是 O(N²)，对于长序列来说极其昂贵：
- N=4K 时：16M 元素 × 2 bytes = 32MB（单头单层）
- N=32K 时：1B 元素 × 2 bytes = 2GB（单头单层）
- N=128K 时：16B 元素 × 2 bytes = 32GB（单头单层）—— H100 也只有 80GB！

Flash Attention 将**内存复杂度从 O(N²) 降到 O(N)**——不存储完整的注意力矩阵。

## 关键公式/算法

### 核心挑战：Softmax 不是分块友好的

标准 softmax 需要知道全局最大值和全局和：

```
softmax(x_i) = exp(x_i - max(x)) / Σ exp(x_j - max(x))
```

分块计算时，每个块不知道其他块的最大值和总和。

### 关键突破：在线 Softmax（Tiling + Recomputation）

**前向传播中的在线更新**：

对于softmax的分子分母，我们可以迭代更新：

```
# 处理第 j 个块时
m_new = max(m_old, m_j)               # 更新全局最大值
# 用修正因子调整之前累积的和
l_new = exp(m_old - m_new) × l_old + exp(m_j - m_new) × l_j
# 修正之前的输出
O_new = exp(m_old - m_new) × O_old + exp(m_j - m_new) × P_j × V_j
```

处理完所有块后：`O = O_new / l_new`

**反向传播**：不保存完整的注意力矩阵 P，而是从 Q、K、V 和输出梯度重新计算——用计算换内存。

### 计算/IO 对比

| | 标准 Attention | Flash Attention |
|------|---------------|----------------|
| 内存读写 | O(N² × d) HBM 访问 | O(N² × d² / M) HBM 访问 |
| 注意力矩阵存储 | O(N²) 显存 | O(N) 显存（不存储） |
| 计算量 | O(N² × d) | O(N² × d)（相同） |
| 反向传播 | 读取存储的 P | 重新计算 P |
| 加速（N=4K） | 1x | 2-5x |
| 加速（N=16K） | 1x | 5-10x |

其中 M 是 SRAM 大小。**序列越长，优势越明显**。

## Flash Attention 1/2/3 的演进

| 版本 | 年份 | 核心改进 | GPU 利用率 |
|------|------|---------|-----------|
| **V1** | 2022 | Tiling + Recomputation，O(N²) → O(N) 显存 | ~30-40% |
| **V2** | 2023 | 改进分块策略，额外减少非矩阵乘法操作，更好的并行化 | ~50-70% |
| **V3** | 2024 | 针对 H100 优化（FP8 + 异步），利用新的 Tensor Core 指令 | ~75% 理论峰值 |

Flash Attention V2 的主要改进：
- 调整 Q 和 K/V 的分块方式以减少非矩阵乘法操作
- 更好的 warp 调度策略，减少 warp 之间的同步开销
- 对于短序列（N≤512），性能也接近标准 Attention

## 与当前论文的关联

- 几乎所有现代 LLM 的训练/推理框架（PyTorch + `torch.compile`, JAX, Triton）都已集成 Flash Attention
- **GPT-4**：训练时必定使用了 Flash Attention 或其等效算法（处理长序列是刚需）
- **LLaMA 2/3**：训练和推理均使用 Flash Attention V2
- **Mistral**：使用 Flash Attention + Sliding Window Attention 处理长序列
- **所有开源训练框架**（Megatron-LM, DeepSpeed, ColossalAI）：均已集成

## 简单示例（算法伪代码）

```python
# 概念性实现——展示分块和在线 softmax
def flash_attention(Q, K, V, block_size_Br, block_size_Bc):
    N, d = Q.shape
    O = torch.zeros(N, d)
    l = torch.zeros(N, 1)       # softmax 分母累积
    m = torch.full((N, 1), -inf) # 最大值累积
    
    # 将 Q 分成 Tr 个块（按行）
    for i in range(0, N, block_size_Br):
        Qi = Q[i:i+block_size_Br]          # 加载到 SRAM
        Oi = torch.zeros(Br, d)
        li = torch.zeros(Br, 1)
        mi = torch.full((Br, 1), -inf)
        
        # 将 K、V 分成 Tc 个块（按列）
        for j in range(0, N, block_size_Bc):
            Kj = K[j:j+block_size_Bc]      # 加载到 SRAM
            Vj = V[j:j+block_size_Bc]
            
            # 计算局部注意力分数（在 SRAM 中）
            Sij = Qi @ Kj.T                 # (Br, Bc)
            
            # 在线 softmax 更新
            mi_new = torch.max(mi, Sij.max(dim=-1, keepdim=True).values)
            
            # 修正因子 + 累积
            Pij = torch.exp(Sij - mi_new)   # (Br, Bc)
            li_new = torch.exp(mi - mi_new) * li + Pij.sum(dim=-1, keepdim=True)
            
            # 用修正因子更新之前的输出
            Oi = torch.exp(mi - mi_new) * Oi + Pij @ Vj
            
            mi = mi_new
            li = li_new
            # Kj, Vj 从 SRAM 卸载（下一轮覆盖）
        
        # 最终归一化
        Oi = Oi / li
        O[i:i+block_size_Br] = Oi
        l[i:i+block_size_Br] = li
        m[i:i+block_size_Br] = mi
    
    return O  # 不返回注意力矩阵 P！
```

## 延伸阅读

1. [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135) — V1 论文
2. [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691) — V2 论文
3. [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision](https://arxiv.org/abs/2407.08608) — V3 论文
4. [ELI5: Flash Attention](https://github.com/Dao-AILab/flash-attention) — 官方仓库

## 用一句话记住它

**不是改数学，而是改"怎么算"——把注意力矩阵分块，在 GPU 的高速缓存里就地计算，只输出最终结果，用计算换内存带宽。长序列的必备优化。**
