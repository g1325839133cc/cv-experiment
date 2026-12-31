# 实验七：ResNet 残差网络实验报告

## 一、实验内容
基于预训练 **ResNet-18**（ImageNet 预训练权重），将原 1000 类全连接层替换为 `nn.Linear(512, 10)`，在 FashionMNIST 服装数据集上进行迁移学习微调与分类测试。

## 二、环境与数据预处理
- **环境**：Python + PyTorch（CUDA 版，使用 RTX 4060 Laptop GPU 训练），torchvision、torchsummary、matplotlib、seaborn。
- **数据预处理**：将 28×28 单通道灰度图通过 `Resize(224)`、`Grayscale(3)`、`ToTensor()` 转为 3 通道 224×224 输入。
- **实验参数**：随机抽取 1/5 数据（训练集 12,000 张、测试集 2,000 张），`batch_size=16`，`epochs=10`，Adam 优化器，学习率 `1e-5`。

## 三、模型结构分析
通过 `summary` 打印可知，ResNet-18 由初始卷积层（Conv+BN+ReLU+MaxPool）、4 个阶段共 8 个 `BasicBlock` 残差块及分类头组成。残差连接将输入通过跳跃分支直接跨层相加，缓解了深层网络的梯度消失与退化问题。网络通道数从 64 逐步翻倍到 512，特征图尺寸从 56×56 逐步减半到 7×7；总参数量为 **11,181,642**，全部参与微调。

## 四、真实运行结果与截图
本地运行命令：`python code1.py`。第 1 轮准确率 86.95%，前 4 轮快速收敛，第 10 轮测试 **Loss 为 0.2518，最高准确率 Acc 达 0.9260**（最低测试 Loss 为第 7 轮的 0.2378），脚本正常结束（ExitCode: 0）。

![模型摘要与首轮结果](images/screenshots/01_model_summary_epoch1.png)

![训练中期结果](images/screenshots/02_training_progress.png)

![训练完成终端结果](images/screenshots/03_final_terminal.png)

## 五、曲线与混淆矩阵分析
![Loss与Accuracy曲线](images/res/resnet18_loss_acc.png)

测试损失整体下降后小幅波动，准确率稳定在 91.5%～92.6%，说明预训练特征使模型在较少数据和轮次下收敛较快且泛化较稳定。

![混淆矩阵](images/res/resnet18_confusion_matrix.png)

混淆矩阵对角线正确样本合计 1852 个（1852/2000 = 92.60%）。误分主要集中在标签 0 与 6（对应外形相近的短袖上衣 T-shirt/top 与衬衫 Shirt），其余类别间误判很少。

## 六、实验心得
通过本次实验理解了 ResNet 残差连接保留原始特征通路的设计思想，也验证了预训练模型在小数据迁移场景下的高效性。后续可补充 ImageNet 归一化预处理、冻结部分底层参数或针对易混类别做数据增强来进一步提升效果。
