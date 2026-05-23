"""
第 4 章：分類問題 — 教電腦辨識鳶尾花

由 build.py 自動產生於 src/ 對應檔案。請編輯 src/ 內的來源，再重新執行 build.py。
"""

# ----------------------------------------------------------------------
# # 第 4 章：分類問題 — 教電腦辨識鳶尾花
#
# **本章學習目標**
#
# 1. 分清楚 **回歸 (Regression)** 和 **分類 (Classification)** 的差異。
# 2. 認識兩個經典分類模型：**邏輯回歸 (Logistic Regression)** 和 **K-近鄰 (K-Nearest Neighbors, KNN)**。
# 3. 學會用 **準確率 (Accuracy)** 和 **混淆矩陣 (Confusion Matrix)** 評估分類好不好。
# 4. 把模型的「決策邊界 (Decision Boundary)」畫出來，看電腦怎麼思考。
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
# ## 4.1 回歸 vs 分類
#
# 上一章我們做的是 **回歸**——預測一個連續的數字（例如病情指數、考試分數、房價）。
#
# 這一章要做 **分類**——預測一個**類別**（例如垃圾郵件 / 正常郵件、貓 / 狗）。
#
# | 任務 | 輸出 | 例子 |
# |------|------|------|
# | 回歸 (Regression) | 連續數字 | 預測明天氣溫 28.3°C |
# | 分類 (Classification) | 離散類別 | 預測明天會不會下雨（會 / 不會） |
#
# 我們繼續用第 2 章認識的 **Iris 鳶尾花資料集**：
# 4 個特徵（花萼長/寬、花瓣長/寬） → 3 個品種之一。
# ----------------------------------------------------------------------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

iris = load_iris()
X = iris.data           # shape (150, 4)
y = iris.target         # shape (150,)，值是 0/1/2
class_names = iris.target_names
feature_names = iris.feature_names

print("特徵:", feature_names)
print("類別:", class_names)
print("X 形狀:", X.shape, "y 形狀:", y.shape)
print("y 前 10 個:", y[:10])

# 切 80/20，stratify 確保訓練/測試集裡三種花的比例一樣
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"訓練 {X_train.shape}, 測試 {X_test.shape}")

# ----------------------------------------------------------------------
# ## 4.2 第一個分類器：邏輯回歸 (Logistic Regression)
#
# 名字裡有「回歸」但其實是**分類**模型——這是 ML 歷史遺留的小陷阱。
#
# 直覺：它跟線性回歸很像，但最後把輸出用一個叫 **Sigmoid** 的函數壓進 0~1 之間，
# 解讀成「機率」。對於多類別，sklearn 會自動處理。
# ----------------------------------------------------------------------

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train, y_train)

y_pred = log_reg.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"邏輯回歸測試準確率: {acc:.3f}  (= {acc*100:.1f}%)")

# ----------------------------------------------------------------------
# 準確率 (Accuracy) = 預測對的樣本數 / 總樣本數。
# Iris 太簡單了，常常一跑就 95%+。
#
# 模型不只給預測，還能給「機率」——這對醫療、金融等需要信心評估的場景超重要。
# ----------------------------------------------------------------------

# 看前 5 個測試樣本的「每個類別的機率」
probs = log_reg.predict_proba(X_test[:5])
print("每一列是一個樣本，每一行是該類別的機率：")
print(pd.DataFrame(probs, columns=class_names).round(3))
print("\n真實類別:", [class_names[i] for i in y_test[:5]])

# ----------------------------------------------------------------------
# ## 4.3 第二個分類器：K-近鄰 (KNN)
#
# KNN 是 ML 裡最「不像在學習」的演算法——它根本不訓練什麼，就只是記住所有訓練資料。
#
# **預測時的邏輯：**
#
# 1. 看新樣本和訓練集裡每一筆的「距離」（通常是歐式距離）。
# 2. 找最近的 K 個鄰居。
# 3. 多數決：那 K 個鄰居裡哪一類最多，就猜這一類。
#
# 是不是很像「物以類聚」？
# ----------------------------------------------------------------------

from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
acc_knn = knn.score(X_test, y_test)
print(f"KNN (k=5) 測試準確率: {acc_knn:.3f}")

# 試試不同的 k 看會怎樣
print("\n不同 k 值的表現：")
for k in [1, 3, 5, 7, 15, 30]:
    m = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
    print(f"  k={k:2d}  →  測試準確率 {m.score(X_test, y_test):.3f}")

# ----------------------------------------------------------------------
# **觀察：**
#
# - `k=1` 容易**過擬合 (Overfitting)**——對訓練資料記得太死，遇到新資料反而表現不穩。
# - `k` 太大會**欠擬合 (Underfitting)**——平均掉太多資訊，預測變糊。
# - 中間值（如 5、7）通常最好。這個「黃金 k」要靠驗證集挑，後面章節會講。
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# ## 4.4 混淆矩陣 (Confusion Matrix)：準確率以外的真相
#
# 只看準確率有時候會被誤導。例如假設 99% 的人沒得罕見病，模型就算每個人都猜「沒病」也有 99% 準確率——但完全沒用。
#
# **混淆矩陣** 把預測拆得更細：每一格 (i, j) 代表「真實類別 i 被預測成類別 j」的次數。
# ----------------------------------------------------------------------

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(y_test, y_pred)
print("混淆矩陣（列=真實，行=預測）:")
print(pd.DataFrame(cm, index=class_names, columns=class_names))

fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, cmap="Blues", colorbar=False)
plt.title("邏輯回歸的混淆矩陣")
plt.tight_layout()
plt.savefig("ch04_confusion_matrix.png", dpi=100)
plt.show()

# ----------------------------------------------------------------------
# 對角線上的數字 = 預測正確的數量。
# 對角線**之外**的數字 = 預測錯誤——而且你能看出**錯成什麼**。
#
# Iris 上常見的錯誤是 `versicolor` 跟 `virginica` 互相搞混（它們在花瓣特徵上確實重疊）。
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# ### 還有更詳細的：分類報告 (Classification Report)
#
# 介紹三個進階指標：
#
# - **Precision (精確率)**：模型說「這是 A」的，多少真的是 A？（避免亂喊 A）
# - **Recall (召回率)**：真的是 A 的，被抓到多少？（避免漏掉 A）
# - **F1-score**：Precision 和 Recall 的調和平均，平衡兩者。
# ----------------------------------------------------------------------

from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred, target_names=class_names))

# ----------------------------------------------------------------------
# ## 4.5 視覺化：決策邊界 (Decision Boundary)
#
# 模型內部到底「怎麼分」資料？我們只用兩個特徵重新訓練，就能把整個 2D 平面塗色，
# 看模型在哪裡判 setosa、哪裡判 versicolor、哪裡判 virginica。
# ----------------------------------------------------------------------

# 只用花瓣長、花瓣寬兩個特徵
X2 = X[:, 2:4]
X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN (k=1)": KNeighborsClassifier(n_neighbors=1),
    "KNN (k=15)": KNeighborsClassifier(n_neighbors=15),
}

# 建立網格，覆蓋整個花瓣特徵範圍
x_min, x_max = X2[:, 0].min() - 0.5, X2[:, 0].max() + 0.5
y_min, y_max = X2[:, 1].min() - 0.5, X2[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
grid = np.c_[xx.ravel(), yy.ravel()]

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (name, m) in zip(axes, models.items()):
    m.fit(X2_train, y2_train)
    Z = m.predict(grid).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.3, cmap="viridis")
    for cls, color in zip([0, 1, 2], ["tab:blue", "tab:orange", "tab:green"]):
        mask = y == cls
        ax.scatter(X2[mask, 0], X2[mask, 1], c=color, label=class_names[cls],
                   edgecolor="white", s=35)
    ax.set_xlabel("petal length (cm)")
    ax.set_ylabel("petal width (cm)")
    ax.set_title(f"{name}\nacc={m.score(X2_test, y2_test):.2f}")
    ax.legend(loc="lower right", fontsize=8)
plt.tight_layout()
plt.savefig("ch04_decision_boundary.png", dpi=100)
plt.show()

# ----------------------------------------------------------------------
# 仔細比較三張圖：
#
# - **邏輯回歸** 的邊界是**直線**——它的能力有限，但簡單穩定。
# - **KNN k=1** 的邊界很「鋸齒」，每一塊都遷就單一資料點。容易過擬合。
# - **KNN k=15** 邊界比較平滑，但有時會「吃掉」少數派的點，導致欠擬合。
#
# **這就是 ML 的核心藝術：在「太簡單」和「太複雜」之間找到平衡。**
# 這個權衡叫 **bias-variance tradeoff**，第 6 章我們再深入。
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# ## 4.6 小結
#
# - **分類** 預測類別，**回歸** 預測數字。
# - **邏輯回歸** 是入門首選的分類器——快、穩、可解釋。
# - **KNN** 直觀但對 `k` 敏感，且資料量大時預測會變慢（每次都要算距離）。
# - 評估分類除了 **accuracy**，要看 **confusion matrix** 才知道錯在哪。
# - **決策邊界** 幫你「看見」模型在想什麼。
#
# **下一章預告：** 線性模型和 KNN 各有極限。如果我們要解決真正困難的問題
# （手寫數字辨識、影像分類），就需要更強的工具——**神經網路 (Neural Networks)**。
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# ## 4.7 自我練習
#
# 1. 換掉 `random_state=42`（試 0, 1, 7…），看準確率變化幾個百分點。
#    這提醒我們：單次評估有運氣成分，正式比賽會用「交叉驗證 (Cross-Validation)」。
# 2. 改用 `sepal length` 和 `sepal width` 畫決策邊界，準確率會掉嗎？為什麼？
# 3. 計算 KNN 在 `k=1` 時對**訓練集**自身的準確率——你預期會是多少？實際跑跑看。
# ----------------------------------------------------------------------
