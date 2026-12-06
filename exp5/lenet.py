#%%
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

batch_size = 512
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

trainloader = torch.utils.data.DataLoader(
    datasets.MNIST('data', train=True, download=True,
                   transform=transforms.Compose([transforms.ToTensor()])),
    batch_size=batch_size, shuffle=True)
testloader = torch.utils.data.DataLoader(
    datasets.MNIST('data', train=False, download=True,
                   transform=transforms.Compose([transforms.ToTensor()])),
    batch_size=batch_size, shuffle=True)

#%% 补全以下代码
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)   # 1->6, 5x5, padding=2
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)             # 6->16, 5x5
        self.fc1 = nn.Linear(5 * 5 * 16, 120)                    # 400 -> 120
        self.fc2 = nn.Linear(120, 84)                            # 120 -> 84
        self.clf = nn.Linear(84, 10)                             # 84 -> 10

    def forward(self, x):
        # conv1: 28x28 -> 28x28
        x = torch.sigmoid(self.conv1(x))
        # 平均池化，kernel=2x2，步长2：28x28 -> 14x14
        x = F.avg_pool2d(x, kernel_size=2, stride=2)

        # conv2: 14x14 -> 10x10
        x = torch.sigmoid(self.conv2(x))
        # 平均池化，2x2，步长2：10x10 -> 5x5
        x = F.avg_pool2d(x, kernel_size=2, stride=2)

        # 展平，从第1维开始：[B,16,5,5] -> [B,400]
        x = x.view(x.size(0), -1)

        # 全连接层1
        x = torch.sigmoid(self.fc1(x))
        # 全连接层2
        x = torch.sigmoid(self.fc2(x))
        # 分类层
        x = self.clf(x)
        return x


model = Net().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-2)
print(model)

epochs = 30
accs, losses = [], []

for epoch in range(epochs):
    model.train()
    for batch_idx, (x, y) in enumerate(trainloader):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()

    # 每个 epoch 结束后做一次测试
    model.eval()
    correct = 0
    testloss = 0
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(testloader):
            x, y = x.to(device), y.to(device)
            out = model(x)
            testloss += F.cross_entropy(out, y).item()
            pred = out.max(dim=1, keepdim=True)[1]
            correct += pred.eq(y.view_as(pred)).sum().item()

    acc = correct / len(testloader.dataset)
    testloss = testloss / (batch_idx + 1)
    accs.append(acc)
    losses.append(testloss)
    print('epoch:{}, loss:{:.4f}, acc:{:.4f}'.format(epoch, testloss, acc))

# 训练曲线
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(range(epochs), losses, label='test loss')
plt.xlabel('epoch')
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(range(epochs), accs, label='test acc')
plt.xlabel('epoch')
plt.legend()
plt.show()

#%% 特征图可视化
model.eval()
x, y = next(iter(testloader))
x = x.to(device)

with torch.no_grad():
    feature1 = torch.sigmoid(model.conv1(x))        # 28x28
    # feature1 = F.avg_pool2d(feature1, kernel_size=2, stride=2)  # 14x14
    feature2 = torch.sigmoid(model.conv2(feature1))  # 24x24（未池化时）
    # feature2 = F.avg_pool2d(feature2, kernel_size=2, stride=2)

n = 5
img = x.detach().cpu().numpy()[:n]
feature_map1 = feature1.detach().cpu().numpy()[:n]
feature_map2 = feature2.detach().cpu().numpy()[:n]

fig, ax = plt.subplots(3, n, figsize=(10, 10))
for i in range(n):
    ax[0, i].imshow(img[i].sum(0), cmap='gray')
    ax[0, i].set_title('input')
    ax[1, i].imshow(feature_map1[i].sum(0), cmap='gray')
    ax[1, i].set_title('conv1')
    ax[2, i].imshow(feature_map2[i].sum(0), cmap='gray')
    ax[2, i].set_title('conv2')
    for j in range(3):
        ax[j, i].axis('off')
plt.tight_layout()
plt.show()
# %%