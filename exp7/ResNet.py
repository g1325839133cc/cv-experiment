import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Subset, DataLoader
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
from torchsummary import summary
from sklearn.metrics import confusion_matrix
import seaborn as sns


def main():
    # 1. 基础设置
    batch_size = 16
    epochs = 10
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("res", exist_ok=True)
    torch.manual_seed(42)
    print(f"Using device: {device}")

    # 2. 数据预处理与加载（FashionMNIST -> 3通道 224x224）
    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),  # 注意首字母大写：ToTensor
    ])

    train_full = datasets.FashionMNIST(
        root="data", train=True, download=True, transform=transform
    )
    test_full = datasets.FashionMNIST(
        root="data", train=False, download=True, transform=transform
    )

    # 随机抽取 1/5 的数据以减少训练成本
    n = 5
    rng = np.random.default_rng(42)
    train_idx = rng.choice(len(train_full), len(train_full) // n, replace=False)
    test_idx = rng.choice(len(test_full), len(test_full) // n, replace=False)

    train_dataset = Subset(train_full, train_idx)
    test_dataset = Subset(test_full, test_idx)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 3. 加载预训练 ResNet-18 并替换分类头
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-5)

    # 打印模型结构（指定 device，避免无 GPU 时报错）
    summary(model, input_size=(3, 224, 224), device=device.type)

    # 4. 训练与测试
    accs, losses = [], []
    all_preds, all_labels = [], []

    for epoch in range(epochs):
        # --- 训练 ---
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            out = model(x)  # ResNet 直接返回 logits，没有 .logits 属性
            loss = F.cross_entropy(out, y)
            loss.backward()
            optimizer.step()

        # --- 每个 epoch 结束后测试 ---
        model.eval()
        correct = 0
        total_loss = 0.0
        all_preds, all_labels = [], []

        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                total_loss += F.cross_entropy(out, y).item()

                preds = out.argmax(dim=1)
                correct += (preds == y).sum().item()
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y.cpu().numpy())

        acc = correct / len(test_dataset)
        avg_loss = total_loss / len(test_loader)
        accs.append(acc)
        losses.append(avg_loss)
        print(f"Epoch [{epoch + 1}/{epochs}] Loss: {avg_loss:.4f} Acc: {acc:.4f}")

    # 5. 绘制损失与准确率曲线
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(losses, marker="o")
    plt.title("Test Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.subplot(1, 2, 2)
    plt.plot(accs, marker="o")
    plt.title("Test Accuracy Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")

    plt.tight_layout()
    plt.savefig("res/resnet18_loss_acc.png", dpi=150)
    plt.show()

    # 6. 绘制混淆矩阵
    class_names = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
    cm = confusion_matrix(all_labels, all_preds)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("res/resnet18_confusion_matrix.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
