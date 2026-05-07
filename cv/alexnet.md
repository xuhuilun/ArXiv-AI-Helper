# AlexNet — 深度卷积神经网络

> 首次展示纯深度学习可以大幅超越手工特征，标志着 CV 领域深度学习革命的起点。

**作者**：Krizhevsky, Sutskever, Hinton
**年份**：2012
**会议**：NeurIPS

## 核心思想

用一个比 LeNet 深得多的 CNN（5 个卷积层 + 3 个全连接层），在 ImageNet 大规模数据集上做图像分类。几个关键技术：ReLU 激活函数（加速训练）、Dropout（防止过拟合）、双 GPU 训练（处理更大的模型）。

## 改进

此前 ImageNet 上的冠军方法都是手工特征（SIFT + Fisher Vectors 等）。AlexNet 是首个展示纯深度学习可以大幅超越手工特征的系统。它将 ImageNet 分类错误率从 25.8% 降到了 16.4%。

## 为什么重要

它标志着"深度学习革命"在 CV 领域的起点，CNN 从此成为视觉任务的标准骨架。
