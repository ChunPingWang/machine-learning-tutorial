# 機器學習入門教程 (Machine Learning Tutorial)

一份為**高中生程度初學者**設計的機器學習入門課程。
從「什麼是 ML」到親手訓練神經網路與 CNN，全程繁體中文，搭配關鍵英文術語。

> 預備知識：基本的 Python（變數、`for` 迴圈、`list`、函式）+ 一次方程式 `y = ax + b`。**不需要**微積分或線性代數。

---

## 📚 章節導覽

| # | 主題 | 主要內容 | 用什麼工具 |
|---|------|---------|-----------|
| **1** | [什麼是機器學習](docs/01_what_is_ml.md) | ML 的核心思想、三大類型、第一個直線擬合 | NumPy + Matplotlib |
| **2** | [Python 資料處理速成](docs/02_python_data_basics.md) | NumPy、Pandas、Matplotlib、認識 Iris 資料集 | NumPy + Pandas |
| **3** | [線性回歸](docs/03_linear_regression.md) | 損失函數、梯度下降（手刻一次！）、訓練/測試集 | scikit-learn |
| **4** | [分類問題](docs/04_classification.md) | 邏輯回歸、KNN、混淆矩陣、決策邊界 | scikit-learn |
| **5** | [神經網路入門](docs/05_neural_network_intro.md) | 神經元、激活函數、Backprop、MLP 跑 MNIST | PyTorch (CPU) |
| **6** | [GPU 加速 + CNN](docs/06_gpu_cnn.md) | 卷積、池化、GPU vs CPU 速度比較、模型存讀 | PyTorch (GPU) |

---

## 📁 三種閱讀 / 操作方式

每一章都有三個版本，**內容完全相同**，挑你喜歡的方式即可：

```
src/        — 單一來源 (使用 # %% 風格的 Jupytext 格式，給作者改)
notebooks/  — 可互動的 Jupyter Notebook (.ipynb) 🌟 最推薦
scripts/    — 可直接執行的 Python 腳本 (.py)
docs/       — 純文字 Markdown 教學文 (.md) 📖 適合線上閱讀
```

如果你只是**先看內容**，推薦讀 `docs/01_what_is_ml.md` 開始。
如果你想**邊看邊跑**，推薦用 Jupyter（見下方）。

---

## 🚀 環境準備

### 1. Python 版本

本教程使用 **Python 3.10**（PyTorch 在 Jetson 上的官方支援版本）。
本機已有 `/usr/bin/python3.10` 可用。

### 2. 安裝依賴

```bash
/usr/bin/python3.10 -m pip install --user -r requirements.txt
```

> **本機已預裝**：PyTorch 2.8 + CUDA 12.6（Jetson Orin GPU）、torchvision、numpy、pandas、matplotlib。
> 此次教程額外補裝：scikit-learn、jupyter、nbformat（已在第一次啟動時完成）。

### 3. 啟動 Jupyter（互動式學習）

```bash
./launch_jupyter.sh
```

或手動：

```bash
/usr/bin/python3.10 -m jupyter lab --no-browser --ip=0.0.0.0
```

啟動後打開瀏覽器到提示的網址，進到 `notebooks/` 目錄即可開始。

### 4. 直接執行 Python 腳本

```bash
cd /home/rexwang/workspace/machine-learning-tutorial
/usr/bin/python3.10 scripts/01_what_is_ml.py
/usr/bin/python3.10 scripts/02_python_data_basics.py
# ... 以此類推
```

每章腳本會把生成的圖檔（`ch0N_xxx.png`）存到當前目錄。

---

## ⏱️ 學習時間預估

| 章節 | 閱讀時間 | 執行時間 (CPU) | 執行時間 (GPU) |
|------|---------|----------------|----------------|
| 第 1 章 | 20 分鐘 | < 5 秒 | — |
| 第 2 章 | 25 分鐘 | < 10 秒 | — |
| 第 3 章 | 30 分鐘 | < 10 秒 | — |
| 第 4 章 | 30 分鐘 | < 15 秒 | — |
| 第 5 章 | 40 分鐘 | ~ 3 分鐘 (含 MNIST 下載) | < 1 分鐘 |
| 第 6 章 | 45 分鐘 | ~ 5 分鐘 | ~ 1 分鐘 |
| **合計** | **~ 3 小時** | **~ 10 分鐘** | **~ 2 分鐘** |

建議：**一週讀 1–2 章**，邊讀邊跑，並完成章末「自我練習」。

---

## 🛠️ 維護指南（給作者 / 想修改的人）

所有教學內容的「真實來源」是 `src/*.py`。
若要修改內容：

1. 編輯 `src/NN_xxx.py`（使用 `# %% [markdown]` 和 `# %%` 分隔 cell）。
2. 跑 `python3.10 build.py` 重新生成 `notebooks/`、`scripts/`、`docs/`。
3. 不要直接編輯生成檔——下次 build 會被覆蓋。

---

## 🐛 常見問題

**Q: 跑 PyTorch 顯示沒有 CUDA / 沒有 GPU？**
A: 確認用的是 `/usr/bin/python3.10` 而不是 `python3`（系統預設可能是 3.14，沒裝 PyTorch）。

**Q: matplotlib 圖中中文顯示成方塊？**
A: 系統需要安裝 CJK 字型。本機已預裝 `Noto Sans CJK TC`，`build.py` 會自動注入字型設定。
若你在別台機器跑，請先 `apt install fonts-noto-cjk`。

**Q: MNIST 下載很慢 / 失敗？**
A: 第一次跑第 5、6 章會自動下載 MNIST（約 11 MB）到 `./data/`，需要網路。
下載成功後檔案會被快取，之後不再重新下載。

**Q: 我是真的零基礎，這個教程適合我嗎？**
A: 適合。我們從第 1 章「直線擬合」開始，每章都會回顧前面的概念。
但你**確實**需要會基礎 Python（讀得懂 `for x in [1,2,3]: print(x)`）。
若完全沒寫過 Python，建議先花一兩個小時看 [Codecademy Python](https://www.codecademy.com/learn/learn-python-3) 或類似資源。

---

## 📜 授權

教程內容以教育目的撰寫，歡迎自由使用、修改、轉貼，請註明來源。

Have fun, and happy learning! 🚀
