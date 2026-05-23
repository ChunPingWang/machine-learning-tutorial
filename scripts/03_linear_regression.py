"""
第 3 章：你的第一個 ML 模型 — 線性回歸

由 build.py 自動產生於 src/ 對應檔案。請編輯 src/ 內的來源，再重新執行 build.py。
"""

# ----------------------------------------------------------------------
# # 第 3 章：你的第一個 ML 模型 — 線性回歸
#
# **本章學習目標**
#
# 1. 用 `y = wx + b` 的方式理解什麼是「模型 (Model)」。
# 2. 認識 ML 最核心的概念：**損失函數 (Loss Function)** 和 **訓練 (Training)**。
# 3. 用直覺理解 **梯度下降 (Gradient Descent)**——電腦怎麼「學」的。
# 4. 用 `scikit-learn` 一鍵訓練線性回歸，並學會 ML 的鐵則：**訓練集 / 測試集分離**。
# 5. 學會用 **MSE** 和 **R²** 評估模型好不好。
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
# ## 3.1 從直線開始
#
# 第 1 章我們用 `numpy.polyfit` 找了一條最佳直線。
# 現在我們要打開那個「黑盒子」，搞清楚電腦是怎麼找到 `w` 和 `b` 的。
#
# 一個「線性模型 (Linear Model)」其實就是：
#
# $$
# \hat{y} = w \cdot x + b
# $$
#
# - $x$ 是輸入特徵 (feature)。
# - $\hat{y}$（讀作 "y-hat"）是模型**預測**的答案。
# - $w$（weight，權重）和 $b$（bias，偏差）是「參數」。
# - **訓練 (Training)** 就是找到一組「最好」的 $w$ 和 $b$。
# ----------------------------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt

np.random.seed(0)
# 真實規則：y = 2x + 1，再加上隨機雜訊
X = np.linspace(0, 10, 30)
y_true = 2 * X + 1
y = y_true + np.random.normal(0, 1.5, size=X.shape)

plt.figure(figsize=(6, 4))
plt.scatter(X, y, label="實際資料 (有雜訊)", color="steelblue")
plt.plot(X, y_true, color="gray", linestyle="--", label="真實規則 y = 2x + 1")
plt.legend()
plt.title("我們收集到的資料")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("ch03_data.png", dpi=100)
plt.show()

# ----------------------------------------------------------------------
# ## 3.2 什麼叫「最好」的直線？—— 損失函數 (Loss Function)
#
# 「最好」是個模糊詞，必須先量化。常見的做法是：
#
# > **看所有點到直線的「直角距離平方」加起來，越小越好。**
#
# 這個指標叫做 **均方誤差 (Mean Squared Error, MSE)**：
#
# $$
# \text{MSE}(w, b) = \frac{1}{n} \sum_{i=1}^{n} \left( y_i - (w x_i + b) \right)^2
# $$
#
# 簡單來說：
# 1. 對每個樣本，算「真實答案」減「模型預測答案」 → 這個叫**誤差 (error)**。
# 2. 平方它（避免正負相消，也懲罰大誤差）。
# 3. 全部加起來除以個數。
#
# **訓練的目標 = 找一組 (w, b) 讓 MSE 最小。**
# ----------------------------------------------------------------------

def mse(w, b, X, y):
    pred = w * X + b
    return ((y - pred) ** 2).mean()

# 隨便試三組 (w, b) 看誰最好
for w_try, b_try in [(1.0, 0.0), (2.0, 1.0), (3.0, 5.0)]:
    print(f"w={w_try}, b={b_try}  →  MSE = {mse(w_try, b_try, X, y):.3f}")

# ----------------------------------------------------------------------
# 你會發現 `(2, 1)` 的 MSE 最小，這正是「真實規則」附近。
# 但人不可能用試的——我們要讓電腦自動找到最佳值。
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# ## 3.3 梯度下降 (Gradient Descent)：電腦學習的核心引擎
#
# 想像你站在山上，眼睛被矇住，要走到山谷的最低點。怎麼辦？
#
# > **方法：用腳感覺地面哪邊往下傾，就往那邊踏一步。**
#
# 梯度下降就是這個概念：
#
# 1. 隨便選一組起始 $(w, b)$。
# 2. 算 MSE 對 $w$、對 $b$ 的「斜率」（**梯度 / Gradient**）。
# 3. 朝斜率反方向走一小步（這個步伐大小叫 **學習率 / Learning Rate**）。
# 4. 重複 2–3，直到 MSE 不再下降。
#
# 對線性回歸，數學上可以直接算出最佳解，**不需要**梯度下降；
# 但梯度下降是訓練神經網路（第 5 章）的根本，先建立這個直覺。
# ----------------------------------------------------------------------

# 親手實作一個簡易梯度下降
def train_gradient_descent(X, y, lr=0.01, n_steps=200):
    w, b = 0.0, 0.0  # 隨便挑起點
    n = len(X)
    history = []
    for step in range(n_steps):
        pred = w * X + b
        error = pred - y                   # shape (n,)
        # MSE 對 w、b 的偏微分（高中微積分課會教，這裡先當公式記）
        grad_w = (2 / n) * (error * X).sum()
        grad_b = (2 / n) * error.sum()
        # 朝梯度反方向走一步
        w -= lr * grad_w
        b -= lr * grad_b
        history.append((w, b, mse(w, b, X, y)))
    return w, b, history

w_final, b_final, hist = train_gradient_descent(X, y, lr=0.01, n_steps=200)
print(f"梯度下降找到：w = {w_final:.3f}, b = {b_final:.3f}")
print(f"真實規則為   ：w = 2.000, b = 1.000")
print(f"最終 MSE     ：{hist[-1][2]:.3f}")

# 視覺化：MSE 如何隨著訓練步數下降
losses = [h[2] for h in hist]
plt.figure(figsize=(6, 3.5))
plt.plot(losses)
plt.xlabel("訓練步數 (step)")
plt.ylabel("MSE 損失")
plt.title("Loss 在訓練過程中下降")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("ch03_loss_curve.png", dpi=100)
plt.show()

# ----------------------------------------------------------------------
# 看到那條「往下掉再趨於平坦」的曲線了嗎？
# 這條 **損失曲線 (Loss Curve)** 是 ML 工程師最常盯的圖之一——
# 訓練順不順利、要不要調學習率，從這裡就能看出。
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# ## 3.4 用 scikit-learn 一行訓練
#
# 雖然手刻梯度下降很有教育意義，但實務上沒人這麼做。
# `scikit-learn`（簡稱 sklearn）提供了現成的 `LinearRegression`，內部用更聰明的數學方法直接解出最佳解。
# ----------------------------------------------------------------------

from sklearn.linear_model import LinearRegression

# sklearn 期望 X 的形狀是 (樣本數, 特徵數)，所以要把 1D 變 2D
X_2d = X.reshape(-1, 1)

model = LinearRegression()
model.fit(X_2d, y)   # 「訓練」

print(f"sklearn 學到：w = {model.coef_[0]:.3f}, b = {model.intercept_:.3f}")

# 預測
y_pred = model.predict(X_2d)
plt.figure(figsize=(6, 4))
plt.scatter(X, y, label="資料", color="steelblue")
plt.plot(X, y_pred, color="crimson", label="sklearn 模型")
plt.legend()
plt.title("LinearRegression 擬合結果")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("ch03_sklearn_fit.png", dpi=100)
plt.show()

# ----------------------------------------------------------------------
# ## 3.5 ML 的鐵則：訓練集 vs 測試集
#
# 我們前面犯了一個 ML 大忌：**用同一份資料去訓練、也去評估**。
# 這就像「考試前老師把答案給你看了，你考 100 分也不代表真的學會」。
#
# **正確做法：**
#
# 1. 把資料切兩份：**訓練集 (Training set)** 和 **測試集 (Test set)**，比例常為 80/20。
# 2. 模型**只能看到**訓練集。
# 3. 訓練完後，用測試集評估——這才是它在「沒看過的資料」上的真實表現。
#
# 我們改用 sklearn 內建的 **diabetes 糖尿病資料集**（442 位病人的 10 個生理特徵預測病情指數）來示範。
# ----------------------------------------------------------------------

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

data = load_diabetes()
X_full, y_full = data.data, data.target
print("資料形狀:", X_full.shape, "（442 位病人，10 個特徵）")
print("特徵名稱:", data.feature_names)
print("目標 y 範圍:", y_full.min(), "~", y_full.max(), "（病情指數，越大越嚴重）")

# 切 80/20，random_state 固定讓結果可重現
X_train, X_test, y_train, y_test = train_test_split(
    X_full, y_full, test_size=0.2, random_state=42
)
print(f"訓練集: {X_train.shape}, 測試集: {X_test.shape}")

model = LinearRegression()
model.fit(X_train, y_train)

# 在「沒看過的」測試集上預測
y_test_pred = model.predict(X_test)

mse_test = mean_squared_error(y_test, y_test_pred)
r2_test = r2_score(y_test, y_test_pred)
print(f"測試集 MSE: {mse_test:.2f}")
print(f"測試集 R² : {r2_test:.3f}")

# ----------------------------------------------------------------------
# ### 怎麼解讀這兩個數字？
#
# - **MSE**：誤差的平方平均。單位是「目標單位的平方」，數值大小依資料而定，**用來比較模型之間誰好**。
# - **R²（決定係數）**：介於 0 ~ 1（也可能為負）。
#   - 1.0 = 完美預測。
#   - 0.0 = 跟「永遠猜平均值」一樣爛。
#   - 負數 = 比猜平均值還爛。
# - 我們大概拿到 R² ≈ 0.45，意思是這個簡單線性模型解釋了測試資料中約 45% 的變異。
#   糖尿病這種複雜疾病能線性解釋一半已經不錯，剩下要靠更強的模型（後面章節）。
# ----------------------------------------------------------------------

# 看看每個特徵對應的權重
import pandas as pd

coef_df = pd.DataFrame({
    "feature": data.feature_names,
    "weight": model.coef_,
}).sort_values("weight", key=abs, ascending=False)
print(coef_df.to_string(index=False))

# ----------------------------------------------------------------------
# 權重絕對值越大，代表這個特徵對病情預測的「影響力」越大。
# 你會看到 `bmi`（身體質量指數）和 `s5`（血清三酸甘油脂的對數）排很前面——
# 醫學上也確實是糖尿病的關鍵指標。**ML 模型可以幫我們發現知識！**
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# ## 3.6 小結
#
# - **線性回歸** 把資料的關係假設成一條直線（多特徵時是一個「超平面」）。
# - **損失函數 (MSE)** 把「擬合好不好」量化成一個數字。
# - **梯度下降** 是電腦自動最小化損失函數的通用方法。
# - 永遠要切 **訓練集 / 測試集**，否則評估會欺騙你。
# - 用 **MSE** 比較模型、用 **R²** 直覺感受。
#
# **下一章預告：** 如果要預測的不是數字（分數、價格），而是**類別**（貓/狗、垃圾郵件/正常郵件）？
# 那就要用「分類 (Classification)」模型——下一章見。
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# ## 3.7 自我練習
#
# 1. 在自己手刻的 `train_gradient_descent` 把 `lr` 改成 `0.001`、`0.1`、`1.0`，觀察 loss 曲線。
#    （提示：太大會爆炸，太小會學很慢。）
# 2. 把訓練集比例從 80% 改成 50%，測試集 R² 會變好還是變壞？想想為什麼。
# 3. 從 `coef_df` 找出影響「最小」的兩個特徵，並查一下它們的醫學意義。
# ----------------------------------------------------------------------
