# 实验八：自编码器（Autoencoder）MNIST 图像重建

## 实验简介
基于 PyTorch 构建全连接自编码器，在 MNIST 数据集上进行无监督重建训练。
网络结构为 `784 → 128 → 64 → 128 → 784`，编码器提取 64 维特征，解码器还原图像。
损失函数采用 MSE，优化器采用 Adam（学习率 `1e-3`），共训练 20 轮。

## 运行环境
实测环境：Python 3.14.8、PyTorch 2.9.1+cu126、NVIDIA RTX 4060 Laptop GPU。
代码会自动检测 CUDA，无 GPU 时可使用 CPU 运行。

## 目录结构
```text
├── 实验八.md                      # 完整实验报告
├── README.md                     # 项目说明
├── autoencoder.py                # 实验源代码
└── images/                       # 真实运行截图与结果图
    ├── training_log.png          # 训练终端截图
    ├── reconstruction_result.png # 结果窗口截图
    └── reconstruction.png        # 原图与重建图对比
```

## 运行方法
安装依赖：
```bash
pip install torch torchvision matplotlib
```
执行训练：
```bash
python autoencoder.py
```
首次运行会自动下载 MNIST 数据并保存到 `data/` 目录。
训练结束后弹出重建对比窗口，并将结果图保存到 `images/reconstruction.png`。

## 实验结果
20 轮训练后，平均 MSE 从 `0.037706` 降至 `0.005078`。
重建图能准确恢复手写数字的主要轮廓与笔画。

![重建对比图](images/reconstruction.png)

## 补充说明
完整原理、代码、20 轮损失数据与真实截图见 [实验八.md](实验八.md)。
