# KV Cache — 键值缓存

## 技术概述

KV Cache 是自回归 Transformer 推理时的核心技术：缓存已生成 token 的 Key 和 Value，避免每次生成新 token 时重新计算所有历史 token 的 K、V。一句话：**把"算过的答案"存起来，下次直接用，省去 O(N²) 的重复计算**。

## 核心原理

### 直觉理解

生成"我 爱 你 中国"这四个词时：

- 没有 KV Cache：每生成一个词，整个序列（包括已生成的部分）重新计算一遍
  - 生成 "我"：计算 1 个 token
  - 生成 "爱"：计算 2 个 token（但 "我" 已经算过一遍！）
  - 生成 "你"：计算 3 个 token（"我" 和 "爱" 重复计算）
  - 生成 "中国"：计算 4 个 token（前三词重复计算）

- 有 KV Cache：只计算新 token，历史 K、V 直接复用
  - 生成 "我"：计算 1 个 token → 缓存 K_0, V_0
  - 生成 "爱"：只算 1 个新 token，复用 K_0, V_0 → 缓存 K_1, V_1
  - 生成 "你"：只算 1 个新 token，复用历史 K, V → 缓存 K_2, V_2
  - 生成 "中国"：只算 1 个新 token，复用历史 K, V

**计算复杂度对比**（生成 N 个 token）：
- 无缓存：O(N³ × d) — 第 i 步要算 (i+1)² 的注意力矩阵
- 有缓存：O(N² × d) — 每步只算 (cache_len) × 1 的注意力
- **加速比 ≈ N/3**

### 为什么可以缓存？

因果掩码确保：**新 token 的出现不会影响旧 token 的 Key 和 Value**。

```
注意力矩阵（因果掩码）：
     K0   K1   K2   K3(new)
Q0 [  √    ×    ×    ×   ]   ← 旧的 K0 已经算过，不变
Q1 [  √    √    ×    ×   ]   ← 旧的 K1 已经算过，不变
Q2 [  √    √    √    ×   ]   ← 旧的 K2 已经算过，不变
Q3 [  √    √    √    √   ]   ← NEW: 需要所有 K0-K3，但只需新算 K3！
```

因为掩码是下三角的，旧 token 不依赖新 token。所以 K_0、K_1、K_2 不会因为后面生成的内容而改变。

### 什么需要缓存，什么不需要？

```
Self-Attention:    Q_new = x_new × W_Q    ← 只算新 token 的 Q
                   K_new = x_new × W_K    ← 算新 token 的 K，存入缓存
                   V_new = x_new × W_V    ← 算新 token 的 V，存入缓存
                   
                   K = [K_cache | K_new]  ← 拼接
                   V = [V_cache | V_new]  ← 拼接
                   
                   out = attn(Q_new, K, V) ← Q 只有1个，K/V有N+1个
```

**不缓存 Q**：因为 Q 只在计算自己这一层的注意力时用到，不跨步骤复用。

## 关键公式/算法

### 内存开销

KV Cache 的显存占用（以 LLaMA 2 70B 为例）：

```
总缓存大小 = 2 × n_layers × n_heads × seq_len × head_dim × dtype_size

其中：
  2：K 和 V 各一份
  n_layers = 80
  n_heads = 64 (GQA 中 KV 头数 = 8)
  seq_len = 4096 (以 4K 上下文为例)
  head_dim = 128
  dtype_size = 2 (FP16)

= 2 × 80 × 8 × 4096 × 128 × 2 bytes
≈ 1.3 GB   (仅 KV Cache 就占 1.3GB)
```

使用 MHA（而非 GQA）时，KV 头数为 64，缓存扩大到 **≈10.5 GB**——这就是 GQA 能大幅降低推理成本的原理。

### 关键瓶颈

KV Cache 的瓶颈不是计算而是**内存带宽**：

- 生成每个 token 时，需要从显存读取整个 KV Cache（GB 级别）
- 计算注意力只做少量 FLOP（矩阵向量乘法）
- **内存带宽成为瓶颈** → GPU 计算单元大量空闲，等待数据

这驱动了后续的优化工作：GQA（减少缓存量）、Flash Attention（减少内存读写）、PagedAttention（高效内存管理）。

## 与当前论文的关联

- **Transformer (2017)**：推理时使用 KV Cache（论文提到但未展开讨论）
- **GPT-2/3**：推理依赖 KV Cache 实现高效自回归生成
- **MQA (2019)**：提出 Multi-Query Attention 缩减 KV Cache
- **GQA (2023)**：在 MHA 和 MQA 之间折中，LLaMA 2 采用
- **Flash Attention**：通过分块计算和 IO 优化加速含 KV Cache 的注意力
- **vLLM**：提出 PagedAttention，将 KV Cache 分页管理以消除内存碎片

## 简单示例

```python
import torch

class KVCache:
    def __init__(self):
        self.K_cache = None
        self.V_cache = None
    
    def update(self, K_new, V_new):
        """将新 token 的 K、V 追加到缓存"""
        if self.K_cache is None:
            self.K_cache = K_new
            self.V_cache = V_new
        else:
            self.K_cache = torch.cat([self.K_cache, K_new], dim=2)  # seq_len 维度
            self.V_cache = torch.cat([self.V_cache, V_new], dim=2)
    
    def get_cached_kv(self):
        return self.K_cache, self.V_cache

# --- 推理循环 ---
cache = KVCache()
generated = [start_token]

for step in range(max_new_tokens):
    # 只看最后一个 token（因为历史 token 的表示已通过缓存保留）
    x = embedding(generated[-1:])  # (1, 1, d_model)
    
    for layer in transformer.layers:
        # 投影新的 K, V（只算 1 个 token）
        Q = layer.W_Q(x)  # (1, 1, d_k)
        K_new = layer.W_K(x)
        V_new = layer.W_V(x)
        
        # 获取历史缓存
        K_cache, V_cache = cache.get_cached_kv()
        K = torch.cat([K_cache, K_new], dim=1)  # 拼接历史和新的
        V = torch.cat([V_cache, V_new], dim=1)
        
        # 注意力（Q 只有 1 个，K/V 有全部）
        attn_out = scaled_dot_product_attention(Q, K, V)
        x = x + attn_out
        x = x + layer.ffn(layer.norm2(x))
        
        # 更新缓存
        cache.update(K_new, V_new)
    
    next_token = lm_head(x[:, -1, :]).argmax()
    generated.append(next_token)
    
    if next_token == eos_token:
        break
```

**两阶段对比：**

```
Prefill（预填充）：
  输入："翻译：Hello → "（prompt）
  → 一次性计算所有 prompt token 的 K、V → 存入缓存
  → 生成第一个新 token

Decode（逐 token 生成）：
  输入：新生成的最后一个 token
  → 只算 1 个 token 的 Q、K、V
  → 与缓存拼接 → 注意力 → 生成下一个 token → 更新缓存
  → 重复直到遇到 EOS 或达到最大长度
```

## 延伸阅读

1. [Fast Transformer Decoding: One Write-Head Is All You Need](https://arxiv.org/abs/1911.02150) — MQA, 提出通过减少 KV 头数来压缩缓存
2. [vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180) — PagedAttention 和 KV Cache 内存管理

## 用一句话记住它

**KV Cache 是自回归生成的"记忆系统"——把已生成 token 的 Key 和 Value 存起来，新 token 只需算自己的一份，避免重复计算。它让推理从 O(N³) 降到 O(N²)。**
