# 实验六　基于 Inception-v3 的 Fashion-MNIST 迁移学习

计算机视觉课程实验六：加载 ImageNet 预训练的 Inception-v3，只替换最后的全连接层，在 Fashion-MNIST 的 1% 子集上微调，并分析混淆矩阵与逐类别表现。

测试准确率 **82%**（10 轮，600 张训练 / 100 张测试，CPU 约 25 分钟）；最高 84%（第 9 轮）。

## 文件说明

| 文件 | 说明 |
| :-- | :-- |
| `实验六.md` | 实验报告：目的、原理、代码、结果分析 |
| `inception.py` | 完整可运行代码（子集抽样、迁移学习、训练评估、混淆矩阵） |
| `images/` | 报告用图：训练曲线、混淆矩阵、预测样例、逐类别准确率 |

## 运行

```bash
pip install torch torchvision matplotlib
python inception.py
```

首次运行会自动下载 Fashion-MNIST 与 Inception-v3 预训练权重；结束后生成 `history.json`、`metrics.json` 和四张评估图。

## 关键设置

```
数据     Fashion-MNIST，按 n=100 抽取 → 训练 600 / 测试 100
预处理   Resize(299) → Grayscale(3) → ToTensor → ImageNet Normalize
骨干     torchvision Inception-v3（ImageNet 预训练，约 2700 万参数）
改动     仅 fc: Linear(2048, 10)
训练     Adam, lr=1e-4, batch=16, epochs=10, 交叉熵
```

## 结果

| 指标 | 数值 |
| :-- | --: |
| 最终测试准确率 | 82.00% |
| 最高测试准确率 | 84.00%（第 9 轮） |
| 训练损失 | 1.5164 → 0.0881 |
| 主要混淆 | Dress↔T-shirt、Coat↔Shirt |
| 满分类别 | Trouser、Sneaker、Bag、Ankle boot（100%） |

详细分析见 [实验六.md](实验六.md)。

## 注意

带预训练权重时 `aux_logits` 必须为 `True`；此时模型在训练模式返回 `InceptionOutputs(logits, aux)`，评估模式返回普通张量，代码中用 `logits()` 统一处理。