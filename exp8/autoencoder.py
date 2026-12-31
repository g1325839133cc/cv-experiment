#%%
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# 项目根目录与图片保存目录
BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / "images"
IMAGE_DIR.mkdir(exist_ok=True)

# 固定随机种子，保证实验结果可复现
torch.manual_seed(42)


#%% 定义自编码器模型
class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()
        # 编码器：784 -> 128 -> 64，将图像压缩为 64 维特征
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU()
        )
        # 解码器：64 -> 128 -> 784，重建原始图像
        self.decoder = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 28 * 28),
            nn.Sigmoid()  # 使输出像素值位于 0~1 之间
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x


#%% 可视化重建图像（上排为原图，下排为重建图）
def visualize_reconstruction(model, images, rows=5):
    model.eval()
    device = next(model.parameters()).device
    images_flat = images.view(images.size(0), -1).to(device)
    with torch.no_grad():
        reconstructions = model(images_flat)

    reconstructions = reconstructions.cpu().view(-1, 1, 28, 28)
    plt.figure(figsize=(15, 5))
    for i in range(rows):
        plt.subplot(2, rows, i + 1)
        plt.imshow(images[i].reshape(28, 28).cpu(), cmap="gray")
        plt.title(f"Original {i + 1}")
        plt.axis("off")

        plt.subplot(2, rows, rows + i + 1)
        plt.imshow(reconstructions[i].reshape(28, 28).numpy(), cmap="gray")
        plt.title(f"Reconstructed {i + 1}")
        plt.axis("off")

    plt.tight_layout()
    save_path = IMAGE_DIR / "reconstruction.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Reconstruction figure saved to: {save_path}")
    plt.show()


#%% 主程序
if __name__ == "__main__":
    # 自动选择 GPU 或 CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    # 实例化模型，定义损失函数和优化器
    model = Autoencoder().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # 载入 MNIST 数据集（首次运行会自动下载）
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = datasets.MNIST(
        root=str(BASE_DIR / "data"), train=True, download=True, transform=transform
    )
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

    # 训练模型：按样本数加权统计每轮平均 MSE 损失
    num_epochs = 20
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for inputs, _ in train_loader:
            inputs = inputs.view(inputs.size(0), -1).to(device)

            # 前向传播与损失计算
            outputs = model(inputs)
            loss = criterion(outputs, inputs)

            # 反向传播和参数更新
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)

        epoch_loss = running_loss / len(train_dataset)
        print(f"Epoch [{epoch + 1:2d}/{num_epochs}], Loss: {epoch_loss:.6f}", flush=True)

    # 从训练集中取一批图像并展示重建效果
    images, _ = next(iter(train_loader))
    visualize_reconstruction(model, images, rows=5)
