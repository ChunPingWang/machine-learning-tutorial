"""
第 6 章：GPU 加速與 CNN — 讓電腦真的會看圖

由 build.py 自動產生於 src/ 對應檔案。請編輯 src/ 內的來源，再重新執行 build.py。
"""

# ----------------------------------------------------------------------
# # 第 6 章：GPU 加速與 CNN — 讓電腦真的會看圖
#
# **本章學習目標**
#
# 1. 為什麼處理圖片需要 **卷積神經網路 (Convolutional Neural Network, CNN)**？
# 2. 理解卷積 (Convolution) 和池化 (Pooling) 的直覺。
# 3. 用 **PyTorch + GPU** 訓練 CNN，並親眼看到 GPU 比 CPU 快多少。
# 4. 學會把模型存檔 / 載回，以便日後部署。
# 5. 看看下一步可以學什麼。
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
# ## 6.1 MLP 處理圖片的兩個大缺點
#
# 上一章我們把 28×28 的圖片 **攤平 (flatten)** 成 784 維向量，丟進 MLP。它能拿到 97% 已經不錯，但有兩個致命弱點：
#
# 1. **丟失了空間結構**：像素 (3, 5) 跟 (3, 6) 本來是「鄰居」，攤平後變成第 89 個和第 90 個元素，
#    模型不知道它們本來相鄰。
# 2. **參數量爆炸**：784 → 128 那層就有約 10 萬個權重。如果是 1024×1024 彩色圖（300 萬像素），
#    第一層就 4 億參數，根本訓練不動。
#
# **CNN 就是為了解決這兩個問題而生。**
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# ## 6.2 卷積 (Convolution) 的直覺
#
# 卷積的概念：**用一個小小的「濾鏡 (filter / kernel)」滑過整張圖，找出特定的視覺特徵。**
#
# ```
#  原始圖 (5×5)              濾鏡 (3×3)
#  ┌───────────────┐         ┌─────┐
#  │ . . . . .     │         │ 1 0 -1│
#  │ . X X X .     │   ⊛     │ 1 0 -1│   → 特徵圖 (3×3)
#  │ . X X X .     │         │ 1 0 -1│     凸顯垂直邊緣
#  │ . X X X .     │         └─────┘
#  │ . . . . .     │
#  └───────────────┘
# ```
#
# 一個濾鏡只負責找一種特徵（垂直線、橫線、圓弧 …）。
# CNN 一層可以有 32 個、64 個濾鏡，自動學出哪些特徵最有用。
#
# **比 MLP 強的關鍵：**
#
# - **參數共享 (Parameter Sharing)**：同一個濾鏡走過整張圖，不管在哪個位置都用同一組權重。
# - **局部連接 (Local Connectivity)**：每個輸出只看周圍一小塊，符合「圖像是局部相關」的本質。
# - **平移不變性**：學會辨識「眼睛」後，不管眼睛在圖片左上還是右下都能找到。
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# ## 6.3 池化 (Pooling)：降解析度、抓重點
#
# 卷積之後通常接一個 **MaxPooling**：每 2×2 區塊只保留最大值，把圖片尺寸減半。
#
# 好處：
#
# - 計算量驟降。
# - 對「位置稍微偏移」更穩定（眼睛偏一個像素，模型還是認得）。
#
# 一個典型的 CNN 架構：
#
# ```
# 輸入圖 → [Conv → ReLU → Pool] → [Conv → ReLU → Pool] → 攤平 → Linear → 輸出
# ```
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# ## 6.4 動手做：先確認 GPU 可用
#
# 我們這台機器是 NVIDIA Jetson Orin，內建 GPU。
# 確認 PyTorch 抓得到：
# ----------------------------------------------------------------------

import torch

print("PyTorch 版本:", torch.__version__)
print("CUDA 可用嗎?", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU 名稱:", torch.cuda.get_device_name(0))
    print("CUDA 版本:", torch.version.cuda)
    device = torch.device("cuda")
else:
    print("沒抓到 GPU，本章會 fallback 到 CPU（會比較慢但仍可跑）。")
    device = torch.device("cpu")

print("本章使用裝置:", device)

# ----------------------------------------------------------------------
# ## 6.5 定義一個 CNN
#
# 我們設計：
#
# - **Conv1**: 1 → 16 channels, 3×3 kernel, padding=1 → ReLU → MaxPool 2×2  (28→14)
# - **Conv2**: 16 → 32 channels, 3×3 kernel, padding=1 → ReLU → MaxPool 2×2 (14→7)
# - 攤平 → Linear(32×7×7, 128) → ReLU → Dropout → Linear(128, 10)
#
# **Dropout** 是個小技巧：訓練時隨機把某些神經元「關掉」，強迫模型不要只依賴少數神經元，
# 是對抗 **過擬合** 的常用手段。
# ----------------------------------------------------------------------

import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # → (B, 16, 14, 14)
        x = self.pool(F.relu(self.conv2(x)))   # → (B, 32, 7, 7)
        x = x.view(x.size(0), -1)              # 攤平
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

cnn = SimpleCNN()
print(cnn)
n_params = sum(p.numel() for p in cnn.parameters())
print(f"\nCNN 參數量: {n_params:,}")

# 比較第 5 章 MLP 的參數量
mlp_params = 28*28*128 + 128 + 128*64 + 64 + 64*10 + 10
print(f"上一章 MLP 參數量: {mlp_params:,}")

# ----------------------------------------------------------------------
# ## 6.6 載入 MNIST + 訓練 CNN
# ----------------------------------------------------------------------

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DATA_ROOT = "./data"
BATCH_SIZE = 128

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])

train_set = datasets.MNIST(DATA_ROOT, train=True,  download=True, transform=transform)
test_set  = datasets.MNIST(DATA_ROOT, train=False, download=True, transform=transform)
train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
test_loader  = DataLoader(test_set,  batch_size=1000,        shuffle=False, num_workers=2, pin_memory=True)

print(f"訓練樣本: {len(train_set)}, 測試樣本: {len(test_set)}")

import time

def train_cnn(device_name: str, epochs: int = 2):
    device = torch.device(device_name)
    model = SimpleCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(data), target)
            loss.backward()
            optimizer.step()
        # 簡單評估
        model.eval()
        correct = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                correct += (model(data).argmax(1) == target).sum().item()
        acc = correct / len(test_loader.dataset)
        print(f"  [{device_name}] Epoch {epoch}: 測試準確率 {acc*100:.2f}%")
    elapsed = time.time() - t0
    print(f"  [{device_name}] 總訓練時間: {elapsed:.1f} 秒")
    return model, elapsed, acc

# ----------------------------------------------------------------------
# ### 跑一輪 GPU 訓練
# ----------------------------------------------------------------------

if torch.cuda.is_available():
    print("==== 在 GPU 上訓練 ====")
    gpu_model, gpu_time, gpu_acc = train_cnn("cuda", epochs=2)
else:
    print("沒有 GPU，跳過 GPU 訓練。")
    gpu_time = None

# ----------------------------------------------------------------------
# ### 跑一輪 CPU 訓練（用同樣設定，直接看時間差）
#
# > 注意：在 Jetson Orin 上 CPU 訓練同樣 2 個 epoch 大概要花好幾分鐘，請耐心。
# > 如果想跳過，把下面這個 cell 註解掉即可。
# ----------------------------------------------------------------------

print("\n==== 在 CPU 上訓練 ====")
cpu_model, cpu_time, cpu_acc = train_cnn("cpu", epochs=2)

if gpu_time is not None:
    speedup = cpu_time / gpu_time
    print("\n==== 速度比較 ====")
    print(f"CPU 訓練時間: {cpu_time:.1f} 秒")
    print(f"GPU 訓練時間: {gpu_time:.1f} 秒")
    print(f"GPU 加速倍數: {speedup:.1f}x")
    print(f"CPU 準確率: {cpu_acc*100:.2f}%  /  GPU 準確率: {gpu_acc*100:.2f}%")
    print("(準確率相近 — GPU 並不會讓模型更準，只是讓訓練更快)")

# ----------------------------------------------------------------------
# **結論：**
#
# - GPU 通常比 CPU 快 5–20 倍（在 Jetson Orin 這種嵌入式 GPU 上倍數會比桌機弱，
#   但仍然有感）。在大型資料集和大模型上，差距會更誇張（雲端 A100 可以快 50x+）。
# - **GPU 不會提升準確率**——它只是讓你能在合理時間內訓練更大的模型，間接讓更高準確率變得可能。
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# ## 6.7 視覺化：模型在看什麼？
#
# 我們可以把 **第一層卷積學到的濾鏡** 畫出來。它們其實就是模型自己發明的「邊緣偵測器」。
# ----------------------------------------------------------------------

import matplotlib.pyplot as plt
import numpy as np

# 拿訓練好的模型（GPU 版優先）
final_model = gpu_model if torch.cuda.is_available() else cpu_model
filters = final_model.conv1.weight.detach().cpu().numpy()  # shape (16, 1, 3, 3)

fig, axes = plt.subplots(2, 8, figsize=(12, 3))
for i, ax in enumerate(axes.flat):
    ax.imshow(filters[i, 0], cmap="gray")
    ax.set_title(f"filter {i}", fontsize=8)
    ax.axis("off")
plt.suptitle("第一層卷積學到的 16 個 3×3 濾鏡")
plt.tight_layout()
plt.savefig("ch06_filters.png", dpi=100)
plt.show()

# ----------------------------------------------------------------------
# 看到了嗎？每個濾鏡都長得不一樣——
# 有些對「橫向變化」敏感、有些對「直向變化」、有些對「斜向」。
# 這些都是模型**從資料中自己學出來的**，沒有任何人告訴它「邊緣很重要」。
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# ## 6.8 模型儲存與載入
#
# 訓練好之後，把權重存起來：
# ----------------------------------------------------------------------

SAVE_PATH = "mnist_cnn.pt"
torch.save(final_model.state_dict(), SAVE_PATH)
print(f"模型已存到 {SAVE_PATH}")

# 之後重新載入（部署、或下次繼續訓練）
loaded = SimpleCNN()
loaded.load_state_dict(torch.load(SAVE_PATH, map_location="cpu"))
loaded.eval()
print("模型載入成功，可以拿去做 inference。")

# ----------------------------------------------------------------------
# ## 6.9 把你的模型用在「自己手寫」的圖上
#
# 拿到任何手寫數字圖檔（白底黑字、正方形），都可以這樣推論：
# ----------------------------------------------------------------------

def predict_image(model, image_tensor):
    """image_tensor: shape (1, 28, 28) 已正規化"""
    model.eval()
    with torch.no_grad():
        logits = model(image_tensor.unsqueeze(0))   # 加上 batch 維度
        probs = F.softmax(logits, dim=1)
        pred = probs.argmax(1).item()
        confidence = probs.max().item()
    return pred, confidence

# 從測試集隨便抓 5 張示範
fig, axes = plt.subplots(1, 5, figsize=(10, 2.4))
for ax, idx in zip(axes, [0, 13, 27, 42, 100]):
    img, true_label = test_set[idx]
    pred, conf = predict_image(loaded, img)
    ax.imshow(img.squeeze(), cmap="gray")
    color = "green" if pred == true_label else "red"
    ax.set_title(f"pred {pred} ({conf*100:.0f}%)\ntrue {true_label}", color=color, fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.savefig("ch06_inference.png", dpi=100)
plt.show()

# ----------------------------------------------------------------------
# ## 6.10 小結與下一步
#
# **你已經完成的：**
#
# 1. 認識 ML 的本質（第 1 章）。
# 2. 掌握 Python 資料工具（第 2 章）。
# 3. 用線性回歸理解損失函數和梯度下降（第 3 章）。
# 4. 用邏輯回歸、KNN 做分類，學會混淆矩陣（第 4 章）。
# 5. 從零理解神經網路，用 PyTorch 訓練 MLP（第 5 章）。
# 6. 訓練 CNN、體驗 GPU 加速、學會存讀模型（本章）。
#
# 這條路徑涵蓋了現代深度學習工程師日常工作的 70% 概念。
#
# ### 接下來可以學什麼？
#
# **進階主題（會用到第 5–6 章的工具）：**
#
# - **過擬合 (Overfitting) 與正規化 (Regularization)**：Dropout、L2、Early Stopping。
# - **資料增強 (Data Augmentation)**：旋轉、翻轉、加噪聲，讓模型更穩健。
# - **遷移學習 (Transfer Learning)**：拿別人預訓練好的模型 (ResNet, ViT) 改成自己的任務。
# - **更深的 CNN**：ResNet、EfficientNet。
# - **序列模型**：RNN / LSTM / Transformer，處理文字、語音、時間序列。
# - **大型語言模型 (LLM)**：GPT、Claude 這類的，核心就是 Transformer 加上海量資料。
#
# **推薦資源：**
#
# - 入門經典：吳恩達 (Andrew Ng) Coursera《Machine Learning》、《Deep Learning Specialization》。
# - 互動書：[d2l.ai](https://d2l.ai/)（《動手學深度學習》中文版免費）。
# - 比賽練手：[Kaggle](https://www.kaggle.com)。
# - 預訓練模型寶庫：[Hugging Face](https://huggingface.co)。
# - PyTorch 官方教程：[pytorch.org/tutorials](https://pytorch.org/tutorials/)。
#
# ### 最重要的一句話
#
# > **學 ML 沒有捷徑：看 → 寫 → 跑 → 失敗 → 改 → 跑成功。**
# >
# > 每一次「我看懂了」都騙人，每一次「我跑出來了」才真實。
#
# 祝你玩得愉快 🚀
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# ## 6.11 自我練習
#
# 1. 把 CNN 改成 3 層卷積（多加一個 32→64 的層），準確率能不能上 99%？
# 2. 在訓練 loop 裡加上**訓練準確率**的紀錄，畫 train vs test 準確率曲線，
#    觀察 overfitting 是否發生。
# 3. 換一個資料集：`datasets.FashionMNIST`（衣服分類），看看同樣的 CNN 表現如何。
# 4. **挑戰**：用手機拍一張你自己寫的數字，存成 28×28 灰階 PNG，
#    用 `predict_image` 看模型猜得對不對。
# ----------------------------------------------------------------------
