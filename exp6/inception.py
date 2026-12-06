import json
import os
import random
import time

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Subset
from torchvision import datasets, models, transforms

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(max(1, os.cpu_count() - 1))

batch_size = 16
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('device:', device, 'threads:', torch.get_num_threads(), flush=True)

# ---- 1. 数据：Fashion-MNIST 3x299x299，仅取 1/n ----
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.Resize(299),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
test_tf = transforms.Compose([
    transforms.Resize(299),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

train_full = datasets.FashionMNIST('data', train=True, download=True, transform=train_tf)
test_full = datasets.FashionMNIST('data', train=False, download=True, transform=test_tf)

n = 100
rng = np.random.default_rng(SEED)
train_idx = rng.choice(len(train_full), len(train_full) // n, replace=False)
test_idx = rng.choice(len(test_full), len(test_full) // n, replace=False)
print('train samples:', len(train_idx), 'test samples:', len(test_idx), flush=True)

train_loader = torch.utils.data.DataLoader(Subset(train_full, train_idx),
                                           batch_size=batch_size, shuffle=True, num_workers=0)
test_loader = torch.utils.data.DataLoader(Subset(test_full, test_idx),
                                          batch_size=batch_size, shuffle=False, num_workers=0)

# ---- 2. Inception-v3 预训练权重，只换 fc ----
model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT, aux_logits=True)
model.fc = nn.Linear(model.fc.in_features, 10)
model = model.to(device)
print('fc:', model.fc, flush=True)


def logits(out):
    """训练模式下 Inception3 返回 InceptionOutputs(logits, aux)，评估模式返回 Tensor。"""
    return out.logits if hasattr(out, 'logits') else out

optimizer = optim.Adam(model.parameters(), lr=1e-4)

# ---- 3. 训练 / 测试 ----
epochs = 10
accs, losses, train_losses = [], [], []
CLASSES = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat',
           'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

for epoch in range(epochs):
    t0 = time.time()
    model.train()
    running = 0.0
    for batch_idx, (x, y) in enumerate(train_loader):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = logits(model(x))
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()
        running += loss.item()
    train_losses.append(running / (batch_idx + 1))

    model.eval()
    correct, total_loss = 0, 0.0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = logits(model(x))
            total_loss += F.cross_entropy(out, y).item()
            correct += (out.argmax(1) == y).sum().item()

    acc = correct / len(test_loader.dataset)
    avg_loss = total_loss / len(test_loader)
    accs.append(acc)
    losses.append(avg_loss)
    print('epoch {}: loss={:.4f}, acc={:.4f}, {:.1f}s'.format(
        epoch + 1, avg_loss, acc, time.time() - t0), flush=True)

with open('history.json', 'w', encoding='utf-8') as f:
    json.dump({'accs': accs, 'test_losses': losses, 'train_losses': train_losses}, f)
torch.save(model.state_dict(), 'inception_fashionmnist.pth')

# ---- 4. 评估：混淆矩阵 + 预测样例 ----
model.eval()
all_pred, all_true, all_prob = [], [], []
with torch.no_grad():
    for x, y in test_loader:
        x = x.to(device)
        out = logits(model(x))
        all_prob.append(torch.softmax(out, dim=1).cpu())
        all_pred.append(out.argmax(1).cpu())
        all_true.append(y)
pred = torch.cat(all_pred).numpy()
true = torch.cat(all_true).numpy()
prob = torch.cat(all_prob).numpy()

cm = np.zeros((10, 10), dtype=int)
for t, p in zip(true, pred):
    cm[t, p] += 1
per_class = cm.diagonal() / np.maximum(cm.sum(1), 1)

fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
im = ax.imshow(cm, cmap='Blues')
ax.set_xticks(range(10))
ax.set_yticks(range(10))
ax.set_xticklabels([str(i) for i in range(10)])
ax.set_yticklabels([str(i) for i in range(10)])
ax.set_xlabel('predicted')
ax.set_ylabel('true')
for i in range(10):
    for j in range(10):
        if cm[i, j] > 0:
            ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=7,
                    color='white' if cm[i, j] > cm.max() * 0.5 else 'black')
fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout()
fig.savefig('confusion_matrix.png', bbox_inches='tight')
plt.close(fig)

# 预测样例：取前 16 张，标注真值与预测
fig, axes = plt.subplots(4, 4, figsize=(8, 8), dpi=300)
for k, axx in enumerate(axes.flat):
    img_tensor = test_full[test_idx[k]][0]
    img = img_tensor.numpy().transpose(1, 2, 0)
    img = img * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
    img = np.clip(img, 0, 1)
    axx.imshow(img)
    ok = pred[k] == true[k]
    axx.set_title('{} / {}'.format(CLASSES[true[k]].split(' ')[0],
                                   CLASSES[pred[k]].split(' ')[0]),
                  fontsize=8, color='green' if ok else 'red')
    axx.axis('off')
fig.suptitle('true / predicted', fontsize=10)
fig.tight_layout()
fig.savefig('samples.png', bbox_inches='tight')
plt.close(fig)

# 训练曲线
plt.rcParams['font.size'] = 9
fig, axes = plt.subplots(1, 2, figsize=(8, 3), dpi=300)
axes[0].plot(range(1, epochs + 1), train_losses, label='train loss')
axes[0].plot(range(1, epochs + 1), losses, label='test loss')
axes[0].set_xlabel('epoch')
axes[0].set_ylabel('cross entropy loss')
axes[0].legend(frameon=False)
axes[1].plot(range(1, epochs + 1), [a * 100 for a in accs], color='tab:green')
axes[1].set_xlabel('epoch')
axes[1].set_ylabel('test accuracy (%)')
fig.tight_layout()
fig.savefig('train_curve.png', bbox_inches='tight')
plt.close(fig)

# 各类别准确率
fig, ax = plt.subplots(figsize=(7, 3), dpi=300)
ax.bar(range(10), per_class * 100, color='tab:blue')
ax.set_xticks(range(10))
ax.set_xticklabels([str(i) for i in range(10)])
ax.set_xlabel('class id')
ax.set_ylabel('accuracy (%)')
for i, v in enumerate(per_class * 100):
    ax.text(i, v + 1, '{:.0f}'.format(v), ha='center', fontsize=7)
fig.tight_layout()
fig.savefig('per_class_acc.png', bbox_inches='tight')
plt.close(fig)

with open('metrics.json', 'w', encoding='utf-8') as f:
    json.dump({'per_class': per_class.tolist(), 'cm': cm.tolist(),
               'classes': CLASSES, 'pred': pred.tolist(), 'true': true.tolist()}, f)

print('final acc: {:.4f}'.format(accs[-1]))
print('per class:', [round(float(v), 3) for v in per_class])
print('done')