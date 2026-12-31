# 实验八：自编码器（Autoencoder）MNIST 图像重建

基于 PyTorch 搭建全连接自编码器，在 MNIST 训练集上训练 20 轮并可视化手写数字重建效果。

## 目录结构

```text
├── 实验八.md                      # 完整实验报告
├── README.md                     # 项目说明
├── autoencoder.py                # 完整可运行代码
└── images/                       # 真实运行截图与结果图
    ├── training_log.png          # 训练终端截图
    ├── reconstruction_result.png # 结果窗口截图
    └── reconstruction.png        # 代码保存的原图/重建对比图
```

## 运行方法

```bash
pip install torch torchvision matplotlib
python autoencoder.py
```

首次运行会自动下载 MNIST 数据集到本地 `data/` 目录（上传到 GitHub 时无需提交 `data/`）。完整实验原理、代码与真实运行结果请查看 [实验八.md](实验八.md)。
