# 第 2 章：Python 資料處理速成

**本章學習目標**

1. 認識 ML 三大工具：**NumPy**（數字陣列）、**Pandas**（表格）、**Matplotlib**（畫圖）。
2. 學會基本的陣列運算與切片 (slicing)。
3. 學會用 Pandas 載入並觀察一份真實資料集。
4. 用視覺化發現「資料中的故事」。

> 預備知識：第 1 章內容；對 Python 的 `list` 和 `for` 迴圈有基本概念。

```python
# === 環境設定 (由 build.py 自動注入) ===
import matplotlib
matplotlib.rcParams["font.sans-serif"] = [
    "Noto Sans CJK TC", "Noto Sans CJK SC", "PingFang TC",
    "Microsoft JhengHei", "Heiti TC", "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False
# ====================================
```

## 2.1 為什麼資料這麼重要？

機器學習有一句名言：

> **"Garbage in, garbage out." — 垃圾資料進，垃圾結果出。**

一個 ML 模型再厲害，如果餵給它的資料品質不好，學出來也沒用。
所以「處理資料」往往佔掉一個資料科學家 70%–80% 的時間。

我們今天先學三個必備工具：

| 工具 | 用途 | 比喻 |
|------|------|------|
| **NumPy** | 操作數字陣列 (n-dim array) | 超快版的 Python list |
| **Pandas** | 操作表格資料 (DataFrame) | 程式版的 Excel |
| **Matplotlib** | 畫圖 | 程式版的 Excel 圖表 |

## 2.2 NumPy 入門

`NumPy` 提供一種叫 `ndarray`（N 維陣列）的資料結構，比 Python 內建的 `list` 快很多，
而且可以一次對整個陣列做運算。

```python
import numpy as np

# 從 list 建立 1D 陣列
a = np.array([1, 2, 3, 4, 5])
print("陣列 a:", a)
print("型別 (dtype):", a.dtype)
print("形狀 (shape):", a.shape)
print("總和:", a.sum(), "平均:", a.mean(), "最大:", a.max())
```

重點：你**不需要 for 迴圈**就能做整批運算。例如想把陣列每個元素都乘 2：

```python
print("a * 2     =", a * 2)
print("a + 10    =", a + 10)
print("a ** 2    =", a ** 2)
print("a > 3     =", a > 3)  # 比較會回傳布林陣列
```

### 二維陣列 (矩陣)

ML 的資料通常長這樣：**「每一列 (row) 是一筆樣本 (sample)，每一行 (column) 是一個特徵 (feature)」**。

```python
# 4 位同學的 (身高, 體重, 年齡)
people = np.array([
    [170, 65, 17],
    [165, 50, 16],
    [180, 75, 18],
    [158, 48, 16],
], dtype=float)

print("資料形狀 shape:", people.shape, "← (樣本數, 特徵數)")
print("第 1 位同學 (第 0 列):", people[0])
print("所有人的身高 (第 0 行):", people[:, 0])
print("身高平均:", people[:, 0].mean())
```

### 切片 (Slicing)

用 `arr[列範圍, 行範圍]` 取部分資料。
`:` 代表全部，`a:b` 代表索引 a 到 b-1。

```python
print("前 2 位同學的所有資料:\n", people[:2, :])
print("\n所有同學的前 2 個特徵 (身高、體重):\n", people[:, :2])
```

## 2.3 Pandas 入門：像 Excel 的 DataFrame

NumPy 適合純數字運算，但真實資料常常每一行有名字（「身高」「體重」），
還可能混合數字和文字。這時就用 **Pandas** 的 `DataFrame`。

```python
import pandas as pd

df = pd.DataFrame(
    people,
    columns=["height", "weight", "age"],
)
df["name"] = ["小明", "小美", "阿傑", "小芬"]
df = df[["name", "height", "weight", "age"]]  # 調整欄位順序
print(df)
```

常用操作：

```python
print("欄位名稱:", df.columns.tolist())
print("\n敘述統計 (describe):")
print(df.describe())

print("\n選一個欄位（會回傳 Series）:")
print(df["height"])

print("\n條件篩選：身高 > 165 的同學")
print(df[df["height"] > 165])
```

### 新增欄位

DataFrame 可以從現有欄位算出新欄位，就像 Excel 的公式。

```python
df["bmi"] = df["weight"] / (df["height"] / 100) ** 2
print(df.round(2))
```

## 2.4 Matplotlib：把資料畫出來

看數字看不出來的東西，畫出來就一目了然。

```python
import matplotlib.pyplot as plt

# 折線圖
x = np.linspace(0, 2 * np.pi, 100)
y_sin = np.sin(x)
y_cos = np.cos(x)

plt.figure(figsize=(7, 3))
plt.plot(x, y_sin, label="sin(x)")
plt.plot(x, y_cos, label="cos(x)", linestyle="--")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Sine vs Cosine")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("ch02_sin_cos.png", dpi=100)
plt.show()
```

```python
# 長條圖：每個人的 BMI
plt.figure(figsize=(6, 3.5))
plt.bar(df["name"], df["bmi"], color="teal")
plt.ylabel("BMI")
plt.title("四位同學的 BMI")
plt.tight_layout()
plt.savefig("ch02_bmi.png", dpi=100)
plt.show()
```

## 2.5 實戰：認識鳶尾花資料集 (Iris Dataset)

接下來我們會反覆使用一個 ML 經典資料集——**Iris 鳶尾花**。
它由統計學家 Fisher 在 1936 年蒐集，是初學者的「入門寶物」。

- 共有 **150 朵花**。
- 每朵花有 4 個測量值（特徵）：花萼長/寬、花瓣長/寬，單位 cm。
- 每朵花屬於 3 個品種之一：`setosa`、`versicolor`、`virginica`。

我們的目標：**只看 4 個測量值，就能猜出是哪個品種。** 這是個典型的「分類」問題。
第 4 章會真的訓練模型，這一章先把資料看清楚。

```python
from sklearn.datasets import load_iris

iris = load_iris(as_frame=True)
df_iris = iris.frame
df_iris["species"] = df_iris["target"].map(
    {0: "setosa", 1: "versicolor", 2: "virginica"}
)
print("資料形狀:", df_iris.shape)
print(df_iris.head())
```

用 `groupby` 看每個品種的平均特徵：

```python
feature_cols = [c for c in df_iris.columns if c not in ("target", "species")]
print(df_iris.groupby("species")[feature_cols].mean().round(2))
```

看得出來嗎？三個品種的「花瓣長 (petal length)」差異很大——
`setosa` 平均 1.46 cm，`virginica` 卻有 5.55 cm，幾乎差 4 倍！
這就是好的「特徵」：能拿來區分不同類別。

我們把兩個花瓣特徵畫成散佈圖：

```python
plt.figure(figsize=(7, 5))
colors = {"setosa": "tab:blue", "versicolor": "tab:orange", "virginica": "tab:green"}
for species, sub in df_iris.groupby("species"):
    plt.scatter(
        sub["petal length (cm)"], sub["petal width (cm)"],
        c=colors[species], s=40, label=species, alpha=0.7, edgecolor="white",
    )
plt.xlabel("petal length (cm)")
plt.ylabel("petal width (cm)")
plt.title("Iris：花瓣長 vs 花瓣寬")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("ch02_iris_scatter.png", dpi=100)
plt.show()
```

你應該會看到三個顏色的點**幾乎不重疊**——光靠這兩個特徵，肉眼就能把三類分開！

這意味著：**這個任務對機器來說會很簡單。** 第 4 章我們會讓電腦用幾行程式碼，把分類準確率推到 95% 以上。

## 2.6 小結

- **NumPy**：快速處理數值陣列；ML 內部到處都是它。
- **Pandas**：操作表格資料；載入、清洗、探索的主力。
- **Matplotlib**：視覺化是「看見資料的眼睛」。
- **Iris** 是我們之後常用的資料集；先觀察、再建模。

**下一章預告：** 我們要訓練第一個「真正的」ML 模型——
線性回歸 (Linear Regression)，並學一個 ML 最重要的概念：**訓練集 vs 測試集**。

## 2.7 自我練習

1. 用 `df_iris` 計算每個品種**花萼長 (sepal length)** 的最大值與最小值。
   （提示：`groupby(...).agg(["min", "max"])`）
2. 畫一張「花萼長 vs 花萼寬」的散佈圖，三品種會像花瓣那麼好分嗎？
3. 在 `people` 那個 numpy 陣列裡，計算每個人的 BMI（不要用 Pandas，用 NumPy）。
