"""
第 5 章：神經網路入門 — 教電腦看懂手寫數字

由 build.py 自動產生於 src/ 對應檔案。請編輯 src/ 內的來源，再重新執行 build.py。
"""

# ----------------------------------------------------------------------
# # 第 5 章：神經網路入門 — 教電腦看懂手寫數字
#
# **本章學習目標**
#
# 1. 從生物神經元出發，理解人工 **神經元 (Neuron)** 的數學模型。
# 2. 認識 **激活函數 (Activation Function)**：為什麼需要它？
# 3. 把神經元疊起來變成 **多層感知器 (Multi-Layer Perceptron, MLP)**。
# 4. 直覺理解 **反向傳播 (Backpropagation)** 是什麼。
# 5. 用 **PyTorch** 訓練第一個神經網路，辨識 MNIST 手寫數字。
#
# > 這一章我們先用 CPU 跑（速度沒問題）。下一章再加上 GPU + CNN。
# ----------------------------------------------------------------------

# === 環境設定 (由 build.py 自動注入) ===
import matplotlib
matplotlib.rcParams["font.sans-serif"] = [
    "Noto Sans CJK TC", "Noto Sans CJK SC", "PingFang TC",
    "Microsoft JhengHei", "Heiti TC", "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False
# ====================================

# ----------------------------------------------------------------------
# ## 5.1 從一顆神經元開始
#
# 你大腦裡有約 860 億個神經元，互相連接形成網路。**人工神經元** 是它的極簡化版本：
#
# ```
#         x1 ────w1───┐
#         x2 ────w2───┤ Σ (加總) → 激活函數 → 輸出
#         x3 ────w3───┤
#                    bias
# ```
#
# 數學上：
#
# $$
# z = w_1 x_1 + w_2 x_2 + \dots + w_n x_n + b
# $$
# $$
# y = \sigma(z)
# $$
#
# 看眼熟嗎？$z$ 的部分**根本就是線性回歸**！
# 神經網路的真正魔法在於後面的 $\sigma$（激活函數）和**疊很多層**。
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# ## 5.2 激活函數：為什麼需要它？
#
# 如果沒有激活函數，疊 100 層線性運算 **還是等於一個線性運算**——數學上推得出來。
# 想學會「貓臉 vs 狗臉」這種非線性關係，**必須**引入非線性。
#
# 三個常見激活函數：
# ----------------------------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-5, 5, 200)
sigmoid = 1 / (1 + np.exp(-x))
tanh = np.tanh(x)
relu = np.maximum(0, x)

plt.figure(figsize=(12, 3.5))
for i, (name, y_act, desc) in enumerate([
    ("Sigmoid",  sigmoid, "壓進 (0, 1)，老牌但梯度消失嚴重"),
    ("Tanh",     tanh,    "壓進 (-1, 1)，比 Sigmoid 好一點"),
    ("ReLU",     relu,    "簡單暴力：負的歸 0，正的不變。現代主流"),
]):
    plt.subplot(1, 3, i + 1)
    plt.plot(x, y_act, lw=2)
    plt.title(name)
    plt.axhline(0, color="gray", lw=0.5)
    plt.axvline(0, color="gray", lw=0.5)
    plt.grid(alpha=0.3)
    plt.xlabel(desc, fontsize=9)
plt.tight_layout()
plt.savefig("ch05_activations.png", dpi=100)
plt.show()

# ----------------------------------------------------------------------
# **記憶口訣：**
#
# - 二元分類**輸出層** → `Sigmoid`（產生機率）。
# - 多類分類**輸出層** → `Softmax`（多類別版的 Sigmoid）。
# - **隱藏層** 通通用 `ReLU` 就對了（除非有特殊需求）。
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# ## 5.3 把神經元疊起來：MLP
#
# **多層感知器 (MLP)** 就是把很多神經元排成層，前一層的輸出當下一層的輸入。
#
# ```
#  輸入層         隱藏層           隱藏層           輸出層
#  (784)         (128)            (64)            (10)
#  ┌─┐
#  │ │─┬─┐
#  │ │ │ │  ┌─┐               ┌─┐
#  │ │ │ │  │ │─┐             │ │─┐
#  │ │─┴─│  │ │ │  ┌─┐        │ │ │
#  │ │   ├─→│ │ │  │ │─┐      │ │ │  ┌─┐
#  │ │   │  │ │─┴─→│ │ │      │ │─┴─→│ │ → 預測「2」的機率
#  │ │   │  │ │    │ │ │      │ │    │ │ → 預測「3」的機率
#  │ │───┘  │ │────│ │─┴─────→│ │    │ │ ...
#  └─┘      └─┘    └─┘        └─┘    └─┘
# ```
#
# 每條線都有一個權重 (weight)。一個 784 → 128 → 64 → 10 的 MLP 大約有 **十萬個參數**。
# 訓練就是調整這十萬個權重，讓整個網路在資料上的損失最小。
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# ## 5.4 反向傳播 (Backpropagation)：怎麼調十萬個參數？
#
# 還記得第 3 章的 **梯度下降** 嗎？神經網路用的就是它，
# 只是參數變得超多，要用一個叫 **Backpropagation（反向傳播，簡稱 backprop）** 的演算法高效計算梯度。
#
# 直覺：
#
# 1. **Forward pass（前向）**：把資料丟進網路，算出預測。
# 2. **Loss（誤差）**：比較預測和真實答案。
# 3. **Backward pass（反向）**：用「鏈鎖律 (Chain Rule)」把誤差從後一層**反傳**到前一層，每層權重都得到一份梯度。
# 4. **Update（更新）**：朝梯度反方向走一小步。
#
# 我們**不會自己寫 backprop**——PyTorch 會自動幫我們算（這叫 `autograd`）。
# 但這個概念要記得：所有現代深度學習都基於這四步循環。
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# ## 5.5 PyTorch 速成
#
# **PyTorch** 是現在最流行的深度學習框架（另一個是 TensorFlow）。
# 核心物件是 `Tensor`：可以想成「會自動算梯度的 NumPy 陣列，還能丟到 GPU 上」。
# ----------------------------------------------------------------------

import torch

# 從 list / numpy 建立 tensor
t = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print("Tensor:\n", t)
print("形狀:", t.shape, "dtype:", t.dtype)

# 跟 NumPy 幾乎一樣的操作
print("t * 2:\n", t * 2)
print("t.sum():", t.sum().item())  # .item() 把 0-D tensor 變成 Python 數字

# 檢查 GPU
print("\nCUDA 可用嗎?", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU 名稱:", torch.cuda.get_device_name(0))

# ----------------------------------------------------------------------
# ### Autograd：自動微分的魔法
#
# `requires_grad=True` 標記後，PyTorch 會記錄所有運算，呼叫 `.backward()` 就會反推出梯度。
# 這是訓練神經網路的基石——我們再也不用手算微分了。
# ----------------------------------------------------------------------

w = torch.tensor(3.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)
x = torch.tensor(2.0)
y_true = torch.tensor(10.0)

# 假設一個簡單的「loss = (y_true - (w*x + b))^2」
loss = (y_true - (w * x + b)) ** 2
loss.backward()  # 反向傳播，自動算梯度

print(f"loss = {loss.item():.2f}")
print(f"dL/dw = {w.grad.item():.2f}")
print(f"dL/db = {b.grad.item():.2f}")

# ----------------------------------------------------------------------
# ## 5.6 實戰：MNIST 手寫數字辨識
#
# **MNIST** 是 ML 界的傳奇資料集：70000 張 28×28 灰階手寫數字 (0–9)。
# 它是「深度學習版的 Iris」，被當作所有新方法的試金石。
#
# 任務：給一張 28×28 的圖，預測它是 0~9 哪個數字。
# ----------------------------------------------------------------------

import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DATA_ROOT = "./data"
BATCH_SIZE = 128

transform = transforms.Compose([
    transforms.ToTensor(),                 # 變成 tensor 並把 [0,255] 縮成 [0,1]
    transforms.Normalize((0.1307,), (0.3081,)),  # MNIST 標準化常數
])

train_set = datasets.MNIST(DATA_ROOT, train=True,  download=True, transform=transform)
test_set  = datasets.MNIST(DATA_ROOT, train=False, download=True, transform=transform)
train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_set,  batch_size=1000, shuffle=False)

print(f"訓練樣本: {len(train_set)}, 測試樣本: {len(test_set)}")
img, label = train_set[0]
print(f"單張圖形狀: {img.shape}（C×H×W），標籤: {label}")

# ----------------------------------------------------------------------
# 看一些範例圖：
# ----------------------------------------------------------------------

fig, axes = plt.subplots(2, 5, figsize=(8, 3.5))
for ax, idx in zip(axes.flat, range(10)):
    img, label = train_set[idx]
    ax.imshow(img.squeeze(), cmap="gray")
    ax.set_title(f"label: {label}")
    ax.axis("off")
plt.suptitle("MNIST 樣本")
plt.tight_layout()
plt.savefig("ch05_mnist_samples.png", dpi=100)
plt.show()

# ----------------------------------------------------------------------
# ### 定義我們的 MLP
#
# 輸入：28×28 = 784 個像素 → 攤平成 1D 向量。
# 隱藏層：128 → 64，都用 ReLU。
# 輸出：10 個類別。
# ----------------------------------------------------------------------

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)   # 攤平
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)             # 輸出層不用激活，留給 loss 函數處理
        return x

model = MLP()
print(model)

n_params = sum(p.numel() for p in model.parameters())
print(f"模型總共 {n_params:,} 個參數")

# ----------------------------------------------------------------------
# ### 訓練迴圈 (Training Loop)
#
# **PyTorch 訓練的標準四步驟（每個 batch 都做）：**
#
# 1. `optimizer.zero_grad()` — 清掉上一輪的梯度。
# 2. `loss.backward()` — 反向傳播算梯度。
# 3. `optimizer.step()` — 用梯度更新權重。
# 4. 重複（一整個訓練集跑完叫一個 **epoch**）。
# ----------------------------------------------------------------------

device = torch.device("cpu")   # 這一章先用 CPU，下一章換 GPU
model = MLP().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

def train_one_epoch(epoch):
    model.train()
    running_loss = 0.0
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        out = model(data)
        loss = loss_fn(out, target)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        if batch_idx % 100 == 0:
            print(f"  Epoch {epoch} [{batch_idx*len(data):5d}/{len(train_loader.dataset)}]"
                  f"  loss={loss.item():.4f}")
    return running_loss / len(train_loader)

def evaluate():
    model.eval()
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            pred = model(data).argmax(dim=1)
            correct += (pred == target).sum().item()
    return correct / len(test_loader.dataset)

import time
EPOCHS = 2  # 在 CPU 上 2 個 epoch 足以拿到 ~97% 準確率
t0 = time.time()
for epoch in range(1, EPOCHS + 1):
    avg_loss = train_one_epoch(epoch)
    acc = evaluate()
    print(f"==> Epoch {epoch}: avg_loss={avg_loss:.4f}, 測試準確率={acc*100:.2f}%")
print(f"訓練總耗時: {time.time() - t0:.1f} 秒")

# ----------------------------------------------------------------------
# **見證奇蹟的時刻：** 一個只有十萬個參數的 MLP，在沒看過的測試集上能達到 **~97%** 的準確率！
# 而我們完全沒告訴它「0 長怎樣、1 長怎樣」——它只看了 6 萬張圖就自己學會了。
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# ### 看看模型的預測
# ----------------------------------------------------------------------

model.eval()
fig, axes = plt.subplots(2, 5, figsize=(8, 4))
data_iter = iter(test_loader)
images, labels = next(data_iter)
with torch.no_grad():
    preds = model(images).argmax(dim=1)

for ax, img, pred, true in zip(axes.flat, images[:10], preds[:10], labels[:10]):
    ax.imshow(img.squeeze(), cmap="gray")
    color = "green" if pred == true else "red"
    ax.set_title(f"pred: {pred.item()}", color=color, fontsize=10)
    ax.axis("off")
plt.suptitle("綠色=猜對，紅色=猜錯")
plt.tight_layout()
plt.savefig("ch05_mnist_pred.png", dpi=100)
plt.show()

# ----------------------------------------------------------------------
# ## 5.7 小結
#
# - 神經網路 = 把線性運算 + 激活函數疊很多層。
# - **激活函數**（特別是 ReLU）讓網路有能力學非線性關係。
# - **PyTorch** 自動幫你算梯度 (autograd) 和更新權重 (optimizer)。
# - 訓練 = 跑很多次「forward → loss → backward → update」的循環。
# - 一個簡單 MLP 在 MNIST 就能達到 97% 準確率。
#
# **下一章預告：** MLP 把圖片攤平成向量，丟失了「相鄰像素相關」的資訊。
# **卷積神經網路 (CNN)** 專為圖片設計，準確率可以推到 99%+。
# 同時我們會啟動 **GPU**，看看訓練速度差多少。
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# ## 5.8 自我練習
#
# 1. 把 `MLP` 的中間層改成 256 → 128，參數變多了，準確率上升嗎？訓練時間呢？
# 2. 把 `F.relu` 換成 `torch.sigmoid`，準確率會掉嗎？（提示：會 — 這就是 ReLU 流行的原因。）
# 3. 把 `EPOCHS` 改成 5，畫出 epoch vs 測試準確率的折線圖。
# ----------------------------------------------------------------------
