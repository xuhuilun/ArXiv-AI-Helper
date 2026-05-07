# Tokenization — 分词/词元化

## 技术概述

Tokenization 是将原始文本转换为模型可以处理的离散 token 序列的过程。它是 LLM 流水线的第一步——所有文字、代码、数字在进入 Transformer 之前都必须经过 tokenization。现代 LLM 主流方案是 **BPE（Byte Pair Encoding）** 或其变体（如 SentencePiece 实现的 BPE/Unigram）。

## 核心原理

### 直觉理解

计算机只能处理数字，Transformer 的输入是 `[0, 1, 2, ..., vocab_size-1]` 这样的 token ID。Tokenization 的本质是回答一个问题：**如何把无限的、开放的文本切分成有限数量的、有意义的片段？**

三种粒度的 trade-off：

| 粒度 | 例子 "unhappiness" | 优点 | 缺点 |
|------|-------------------|------|------|
| **词级** | `["unhappiness"]` | 语义完整 | 词汇表巨大（OOV 问题严重） |
| **字符级** | `["u","n","h","a","p","p","i","n","e","s","s"]` | 无 OOV，词表小 | 序列极长，语义太分散 |
| **子词级** | `["un","happiness"]` 或 `["un","hap","pi","ness"]` | 词表适中，可处理新词 | 需要学习算法 |

子词级 tokenization 是黄金平衡点——既不像词级那样无法处理新词，也不像字符级那样把序列拉得太长。

### BPE 的核心思想

BPE（Byte Pair Encoding）通过**数据驱动的方式**找到最优的子词切分：

1. **从字符开始**：词汇表初始化为所有字符
2. **迭代合并**：反复找出最常共现的相邻 token 对，合并为一个新 token
3. **直到目标大小**：重复合并直到词汇表达到预设大小（如 50,257）

**直觉**：
- 频繁出现的字符串会"凝固"成单个 token（如 "the", "tion", "ing"）
- 罕见词被拆成多个 token（如 "deoxyribonucleic" → `["de","oxy","ribo","nucle","ic"]`）
- 完全没见过的词也不会 OOV——最坏情况退化为字符级

## 关键公式/算法

### BPE 训练算法

```
输入：语料库，目标词汇表大小 V
输出：vocab（子词 → ID 的映射）

1. 初始化 vocab = 所有字符集合
2. 将语料库中的每个词按字符拆分： "hello" → "h e l l o </w>"
3. while |vocab| < V:
   a. 统计语料库中所有相邻 token 对的频率
   b. 找出频率最高的 token 对 (A, B)
   c. 将 (A, B) 合并为新 token "AB"，加入 vocab
   d. 更新语料库中所有出现 (A, B) 的地方 → "AB"
   e. 如果频率最高的对有多组，选择 vocab 中较早出现的那组
```

### BPE 编码（推理）

```
输入：文本字符串，已训练好的 merge_rules（合并规则列表）
输出：token ID 序列

1. 将文本按字符拆分，每个词末尾加 </w>
2. 对每个词：
   a. 重复应用 merge_rules 中的规则（按训练时的顺序）
   b. 直到无法再合并
3. 将最终的子词单元映射为 vocab 中的 ID
```

### 核心算法细节

**1. BPE 合并规则**
训练时学到的是一个有序的合并规则列表：

```
BPE Merge Rules (训练顺序):
  ('t', 'h')    → 'th'      # 第 1 个合并
  ('i', 'n')    → 'in'      # 第 2 个合并
  ('th', 'e')   → 'the'     # 第 3 个合并  — "t"+"h" 合并后才出现
  ...
```

编码时严格按这个顺序应用——因为后面的规则依赖前面的合并结果。

**2. 变体选择：BPE vs Unigram vs WordPiece**

| 算法 | 代表 | 合并方向 | 核心思路 |
|------|------|---------|---------|
| **BPE** | GPT 系列 | 自底向上（合并） | 贪心找最高频 token 对 |
| **WordPiece** | BERT | 自底向上（合并） | 用似然比而非频率（选最大互信息的对） |
| **Unigram** | T5, LLaMA | 自顶向下（裁剪） | 从大词表开始，反复删掉最无用的 token |
| **SentencePiece** | LLaMA, Mistral | 框架（包装上述算法） | 将 tokenization 视为无监督文本规范化 |

**SentencePiece** 的特殊性：它直接在**原始 Unicode 文本**上操作（将空格也视为普通字符），不需要预先分词。这是现代 LLM 的标配。

### 特殊 Token

每个 tokenizer 都保留了一些特殊 token：

| 特殊 Token | 用途 | 示例 |
|-----------|------|------|
| `<s>` / `<bos>` | 序列开始 | 提示模型准备接收输入 |
| `</s>` / `<eos>` | 序列结束 | 标记生成终止 |
| `<pad>` | 填充符 | batch 中对齐不同长度 |
| `<unk>` | 未知 token | 处理超出词表的字符 |
| `<mask>` | 掩码 token | BERT 的 MLM 预训练 |
| `<|im_start|>` | 角色标记 | ChatML 格式标记用户/助手 |

## 与当前论文的关联

| 模型 | Tokenizer | 词汇表大小 | 特点 |
|------|-----------|-----------|------|
| GPT-1 | BPE (ftfy) | ~40K | 最早的 BPE LLM 实现 |
| GPT-2 | BPE (自研) | 50,257 | 引入字节级 BPE（处理任意 Unicode） |
| GPT-3/4 | cl100k_base | 100K+ | 为代码和多语言优化 |
| BERT | WordPiece | 30,522 | BERT 专用，用 `##` 标记子词 |
| T5 | SentencePiece (Unigram) | 32,000 | 直接处理原始文本 |
| **LLaMA** | SentencePiece (BPE) | 32,000 | 字节级回退 |
| **Mistral** | SentencePiece (BPE) | 32,000 | 类似 LLaMA |

### GPT-2 的字节级 BPE 突破

原始 BPE 的问题：遇到奇怪 Unicode 字符（如 emoji 🐱）会触发 `<unk>`。

GPT-2 的解决方案：**将所有 Unicode 字节（256 个）作为初始词表**。任何字符都可以用字节序列表示——彻底消灭了 OOV 问题。这是此后所有 GPT 系列和大部分现代 LLM 的基础。

## 简单示例

```python
# 用 tiktoken (OpenAI 的 tokenizer) 演示
# pip install tiktoken

import tiktoken

# GPT-4 的 tokenizer
enc = tiktoken.get_encoding("cl100k_base")

# 编码
text = "Hello, how are you? I'm learning about Transformers."
tokens = enc.encode(text)
print(f"文本: {text}")
print(f"Token IDs: {tokens}")
print(f"Token 数: {len(tokens)}")

# 解码（看到每个 token 对应的文本）
for tid in tokens:
    print(f"  {tid:>6} → '{enc.decode([tid])}'")

# 输出示例：
#    9906 → 'Hello'
#      11 → ','
#    1268 → ' how'
#     ...

# --- Token 合并的直观理解 ---
text_zh = "你好，世界！Transformer很棒。"
tokens_zh = enc.encode(text_zh)
print(f"中文: '{text_zh}' ({len(text_zh)} 字符) → {len(tokens_zh)} tokens")
# 中文字符通常 1 字符 = 1-2 tokens（取决于常见程度）

# --- 代码 tokenization ---
code = "def hello_world():\n    print('Hello')"
tokens_code = enc.encode(code)
print(f"代码 token 数: {len(tokens_code)}")

# --- 模拟 BPE 训练过程 ---
def train_bpe_simple(corpus, vocab_size):
    """概念性 BPE 训练——展示核心逻辑"""
    vocab = set(''.join(corpus))  # 初始：所有唯一字符
    while len(vocab) < vocab_size:
        # 统计所有相邻 token 对的频率
        pairs = {}
        for word in corpus:
            chars = list(word)
            for i in range(len(chars) - 1):
                pair = (chars[i], chars[i+1])
                pairs[pair] = pairs.get(pair, 0) + 1
        
        if not pairs:
            break
        
        # 合并最高频的对
        best_pair = max(pairs, key=pairs.get)
        new_token = best_pair[0] + best_pair[1]
        vocab.add(new_token)
        print(f"合并: {best_pair} → '{new_token}' (频率: {pairs[best_pair]})")
    
    return vocab
```

## BPE 的常见意外行为

Tokenization 有反直觉的特点，了解它们有助于理解模型行为：

1. **空格敏感**：`"hello"` 和 `" hello"`（前有空格）是不同的 token！模型对空格非常敏感。
2. **大小写不共享**：`"Apple"`（品牌）和 `"apple"`（水果）可能完全不同！
3. **代码的 tokenization 效率低**：缩进（空格/tab）每个都可能变成 token
4. **数字被拆分**：`"1234567"` 可能被拆成 `["123", "456", "7"]`——影响数学能力
5. **多语言不公平**：英文效率最高，中文次之，某些语言可能 1 个字符 = 多个 token

这就是为什么 LLM 的 context window 用 "tokens" 而非 "词" 或 "字符" 衡量。

## 延伸阅读

1. [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) — BPE 用于 NLP 的原始论文 (Sennrich et al., 2015)
2. [Language Models are Unsupervised Multitask Learners (GPT-2)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) — 字节级 BPE 的描述 (Section 2.2)
3. [SentencePiece: A simple and language independent subword tokenizer and detokenizer](https://arxiv.org/abs/1808.06226) — SentencePiece 论文
4. [tiktoken](https://github.com/openai/tiktoken) — OpenAI 的官方 tokenizer 库

## 用一句话记住它

**Tokenization 是把语言翻译给模型的"第一层翻译官"——BPE 学会了在输入中找常见模式并把它们"焊"成单个 token，罕见词则被拆成子词块。GPT-2 以来用字节做最小单位，彻底消灭了"不认识"的问题。**
