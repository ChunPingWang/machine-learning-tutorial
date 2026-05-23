# %% [markdown]
# # 第 1 章：什麼是機器學習？
#
# **本章學習目標 (Learning Objectives)**
#
# 讀完這一章，你將能夠：
#
# 1. 用一句話說明「機器學習 (Machine Learning, ML)」是什麼。
# 2. 看出機器學習和傳統程式設計的關鍵差異。
# 3. 認識三大類型的機器學習：監督式、非監督式、強化學習。
# 4. 親手跑一段 5 行程式碼，讓電腦從資料中「學會」一條直線。
#
# > 預備知識：只要你會解過 `y = ax + b` 這種一次方程式，就能讀懂這一章。

# %% [markdown]
# ## 1.1 從一個小故事開始
#
# 假設老師交給你一個任務：
#
# > 「請寫一支程式，看到貓的照片就印出 `cat`，看到狗的照片就印出 `dog`。」
#
# 一開始你可能會這樣想：「貓有尖耳朵、狗有圓眼睛 …… 我來寫一堆 if-else！」
#
# 但是當你拿出 100 張照片試試看：
#
# - 有的貓耳朵被毛蓋住，看起來像圓的。
# - 有的狗品種耳朵也是尖的（例如柯基）。
# - 拍照角度、光線、背景，每張都不一樣。
#
# 你會發現：**這個世界太複雜了，用人工寫死的規則永遠寫不完。**
#
# 機器學習換了一個思路：
#
# > **與其叫程式設計師寫規則，不如給電腦看一大堆例子，讓它自己找出規則。**
#
# 這就是機器學習最核心的精神。

# %% [markdown]
# ## 1.2 傳統程式設計 vs 機器學習
#
# 用一張圖比較兩者：
#
# ```
# 傳統程式設計 (Traditional Programming)
#
#     輸入 (Data) ──┐
#                   ├──→ 程式 (Rules) ──→ 答案 (Output)
#     規則 (人寫) ──┘
#
#
# 機器學習 (Machine Learning)
#
#     輸入 (Data)   ──┐
#                     ├──→ 學習演算法 ──→ 模型 (Model)
#     答案 (Labels) ──┘                       │
#                                              ▼
#                            新資料 ──→ 模型 ──→ 預測答案
# ```
#
# **重點：**
#
# - 傳統程式：人告訴電腦「規則」，電腦套用規則產出「答案」。
# - 機器學習：人給電腦「資料」和「答案」，電腦反推出「規則」（這個規則就叫做 **模型 (Model)**）。
#
# 模型一旦訓練好，遇到沒看過的新資料，就能自己預測答案。

# %% [markdown]
# ## 1.3 機器學習的三大類型
#
# ### (1) 監督式學習 (Supervised Learning)
#
# 給電腦看「題目 + 標準答案」的配對，讓它學會做題目。
#
# - 範例：給 1000 張貓狗照片（題目）+ 每張的標籤 (`cat` / `dog`)（答案），訓練後能辨識新照片。
# - 子類：**回歸 (Regression)** 預測連續數字（例如房價），**分類 (Classification)** 預測類別（例如貓/狗）。
#
# ### (2) 非監督式學習 (Unsupervised Learning)
#
# 只給電腦題目、不給答案，讓它自己找資料中的結構。
#
# - 範例：給 10000 位顧客的購買紀錄，叫電腦把「行為相似」的人分成幾群（**Clustering**）。
#
# ### (3) 強化學習 (Reinforcement Learning, RL)
#
# 電腦在環境中嘗試行動，做對給獎勵、做錯給懲罰，慢慢學出最佳策略。
#
# - 範例：AlphaGo 下圍棋、機器人學走路、自駕車變換車道。
#
# > 本教程聚焦在「監督式學習」，因為它是入門最直覺、應用最廣的一類。

# %% [markdown]
# ## 1.4 動手做：讓電腦學會一條直線
#
# 講了這麼多概念，我們來做一個真正的機器學習實驗。
#
# **情境：** 你在學校蒐集了 10 位同學的「每天讀書時數」和「考試分數」，想預測「如果某人每天讀 6 小時，分數大概多少？」
#
# 我們會：
#
# 1. 製造一組假資料（模擬同學的數據）。
# 2. 把它畫出來看一下。
# 3. 用 numpy 幫我們找一條「最貼近這些點」的直線。
# 4. 用這條直線預測新的同學分數。
#
# 這就是傳說中的 **線性回歸 (Linear Regression)**——機器學習的「Hello World」。

# %%
# 先匯入工具
import numpy as np
import matplotlib.pyplot as plt

# 固定隨機種子，讓每次跑出來的「假資料」都一樣，方便對照
np.random.seed(42)

# 假資料：x = 每天讀書時數 (0~8 小時)，y = 考試分數
study_hours = np.array([1, 2, 2, 3, 4, 4, 5, 6, 7, 8], dtype=float)
# 真實規則：分數 ≈ 10 * 時數 + 30，但加上一點隨機雜訊模擬現實
noise = np.random.normal(0, 5, size=study_hours.shape)
scores = 10 * study_hours + 30 + noise

print("讀書時數:", study_hours)
print("考試分數:", scores.round(1))

# %% [markdown]
# 把資料畫出來看看。每個點是一位同學。

# %%
plt.figure(figsize=(7, 4))
plt.scatter(study_hours, scores, color="steelblue", s=60, label="同學資料")
plt.xlabel("每天讀書時數 (hours)")
plt.ylabel("考試分數 (score)")
plt.title("讀書時數 vs 分數")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("ch01_scatter.png", dpi=100)
plt.show()
print("散佈圖已存成 ch01_scatter.png")

# %% [markdown]
# 你應該會看到一個明顯的趨勢：**讀越久、分數越高。**
#
# 我們的目標是找一條直線 `y = w * x + b`，讓所有點到這條線的距離平均來說最小。
# 這條直線就是「模型」，`w` 和 `b` 就是「模型的參數」。
#
# 不用自己解微積分——`numpy.polyfit` 幫我們搞定。

# %%
# polyfit(x, y, 1) 表示用 1 次多項式（也就是直線）擬合
w, b = np.polyfit(study_hours, scores, deg=1)
print(f"電腦學到的直線：y = {w:.2f} * x + {b:.2f}")
print(f"（真實規則為   ：y = 10.00 * x + 30.00 + 雜訊）")

# %% [markdown]
# 你會看到電腦學到的 `w` 跟 `b` 跟真實規則 `(10, 30)` 非常接近。
# 它**從來沒被告訴規則**，只是看了 10 個點就「猜」出來了。這就是學習！
#
# 把直線畫到圖上：

# %%
x_line = np.linspace(0, 9, 100)
y_line = w * x_line + b

plt.figure(figsize=(7, 4))
plt.scatter(study_hours, scores, color="steelblue", s=60, label="同學資料")
plt.plot(x_line, y_line, color="crimson", lw=2, label=f"模型: y = {w:.2f}x + {b:.2f}")
plt.xlabel("每天讀書時數 (hours)")
plt.ylabel("考試分數 (score)")
plt.title("機器學到的最佳直線")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("ch01_fit.png", dpi=100)
plt.show()
print("擬合圖已存成 ch01_fit.png")

# %% [markdown]
# ### 用模型做預測 (Prediction)
#
# 現在來解決一開始的問題：如果某位同學每天讀 6 小時，分數大概多少？

# %%
new_hours = 6
predicted_score = w * new_hours + b
print(f"預測：每天讀 {new_hours} 小時 → 分數約 {predicted_score:.1f}")

# 也可以一次預測很多人
batch_hours = np.array([0, 3, 6, 9])
batch_scores = w * batch_hours + b
for h, s in zip(batch_hours, batch_scores):
    print(f"  讀 {h} 小時 → 預測分數 {s:.1f}")

# %% [markdown]
# 恭喜你！你剛剛完成了人生第一個機器學習模型 🎓
#
# 雖然這只是一條直線，但整個流程跟超級複雜的 AI（例如 ChatGPT）**概念上是一樣的**：
#
# 1. **準備資料 (Data)**：我們有 10 對 (時數, 分數)。
# 2. **選擇模型 (Model)**：我們選了「直線」`y = wx + b`。
# 3. **訓練 (Training)**：用 `polyfit` 找到讓誤差最小的 `w` 和 `b`。
# 4. **預測 (Prediction)**：把新輸入丟進模型，得到答案。
#
# 後面每一章都會在這個骨架上加東西，但骨架本身不會變。

# %% [markdown]
# ## 1.5 小結
#
# - **機器學習** 就是「給資料和答案，讓電腦自己找出規則」。
# - **模型** 是電腦從資料中學到的「規則」，可以對新資料做預測。
# - 三大類型：**監督式、非監督式、強化學習**。
# - 你已經用 `numpy.polyfit` 完成了人生第一個監督式回歸模型。
#
# **下一章預告：** 在動手做更複雜的 ML 之前，我們需要學會用 Python 處理資料。
# 第 2 章會帶你認識 NumPy、Pandas、Matplotlib——三件 ML 工程師每天用的工具。

# %% [markdown]
# ## 1.6 自我練習 (Exercises)
#
# 1. 把 `np.random.seed(42)` 改成 `0` 或 `123`，再跑一次，觀察 `w` 和 `b` 變化。
# 2. 把雜訊大小從 `5` 改成 `20`，直線還能擬合得好嗎？為什麼？
# 3. 想一個你日常生活中可能可以用「直線」來預測的情境，並列出 `x` 和 `y` 分別是什麼。
