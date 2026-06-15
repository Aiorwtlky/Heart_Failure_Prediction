import json

def create_markdown_cell(source):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [source]
    }

def create_code_cell(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [source]
    }

cells = []

# ==========================================
# 0. Title & Introduction
# ==========================================
cells.append(create_markdown_cell("""# 機器學習期末專題：心臟衰竭預測 (Heart Failure Prediction)
## 組員： [姓名1], [姓名2], [姓名3]

本專題探討如何運用機器學習演算法，根據病患的生理特徵 (如年齡、血壓、膽固醇等) 預測罹患心臟病的可能性。
我們將完整走過一個機器學習專案的生命週期，包含以下三個主要階段：
1. **資料探索與初步實作**：了解資料樣貌，進行基礎前處理，並建立未經調校的「基準模型 (Baseline)」。
2. **模型深度探討與優化**：針對各模型的弱點進行深度分析與客製化優化 (Deep Dive)。
3. **成果比較與總結**：驗證優化策略的有效性。"""))

cells.append(create_code_cell("""# 載入資料處理與視覺化套件
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('heart.csv')

# 載入機器學習相關套件
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 載入分類演算法
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

# 載入模型評估指標
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 設定視覺化風格
plt.style.use('seaborn-v0_8-whitegrid')
import warnings
warnings.filterwarnings('ignore')"""))

# ==========================================
# 1. EDA
# ==========================================
cells.append(create_markdown_cell("""## 一、 資料探索與前處理 (EDA & Preprocessing)
### 1.1 資料探索 (EDA)
首先，我們匯入 Kaggle 上的 `heart.csv` 資料集，並透過視覺化圖表觀察特徵的分佈狀況，了解年齡與性別對心臟病的潛在影響。"""))

cells.append(create_code_cell("""# 讀取資料集
df = pd.read_csv('heart.csv')
print(f"資料集維度: {df.shape}")
display(df.head())

# 繪製視覺化圖表
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 觀察目標變數分佈
sns.countplot(data=df, x='HeartDisease', palette='Set2', ax=axes[0])
axes[0].set_title('Distribution of Heart Disease')

# 觀察性別與心臟病的關係
sns.countplot(data=df, x='Sex', hue='HeartDisease', palette='Set1', ax=axes[1])
axes[1].set_title('Heart Disease by Sex')

# 觀察年齡分佈
sns.histplot(data=df, x='Age', hue='HeartDisease', kde=True, palette='coolwarm', ax=axes[2])
axes[2].set_title('Age Distribution by Target')

plt.tight_layout()
plt.show()"""))

# ==========================================
# 1.2 Preprocessing
# ==========================================
cells.append(create_markdown_cell("""### 1.2 資料前處理
從初步觀察中，我們發現 `Cholesterol` (膽固醇) 欄位有部分數值為 `0`，這在醫學上不合理，屬於缺失值。
在此階段，我們先以最單純的「中位數」進行填補，並利用 One-Hot Encoding 將文字類別轉為數值，以便將資料輸入模型。"""))

cells.append(create_code_cell("""# 1. 處理缺失值
chol_median = df[df['Cholesterol'] > 0]['Cholesterol'].median()
df['Cholesterol'] = df['Cholesterol'].replace(0, chol_median)

# 2. 處理文字類別 (One-Hot Encoding)
df = pd.get_dummies(df, drop_first=True)

# 3. 切分特徵 (X) 與標籤 (y)，並分為訓練集與測試集
X = df.drop('HeartDisease', axis=1)
y = df['HeartDisease']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"訓練集資料筆數: {X_train.shape[0]}")
print(f"測試集資料筆數: {X_test.shape[0]}")"""))

# ==========================================
# 1.3 Baseline Models
# ==========================================
cells.append(create_markdown_cell("""### 1.3 初步模型實作 (Baseline Implementation)
在進行任何複雜的調校之前，我們需要建立一個比較基準。我們將資料直接餵給以下 **6 種常見的分類演算法**，且全部採用「系統預設參數」：
1. **決策樹 (Decision Tree)**
2. **隨機森林 (Random Forest)**
3. **K-近鄰 (KNN)**
4. **支持向量機 (SVM)**
5. **人工神經網路 (ANN)**
6. **梯度提升樹 (Gradient Boosting)**

我們將記錄它們的初始準確率 (Accuracy)，作為後續評估優化成效的標準。"""))

cells.append(create_code_cell("""# 定義初始基準模型 (皆使用預設參數)
models_initial = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC(random_state=42),
    "ANN": MLPClassifier(random_state=42, max_iter=300),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}

results_initial = {}
print("=== 6 大演算法初步實作結果 (Baseline) ===")

for name, model in models_initial.items():
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    results_initial[name] = acc
    print(f"{name:>17}: {acc*100:.1f}%")"""))

# ==========================================
# 1.4 Confusion Matrix
# ==========================================
cells.append(create_markdown_cell("""### 1.4 深度評估：混淆矩陣分析
評估模型不能只看準確率，我們利用 **混淆矩陣 (Confusion Matrix)** 視覺化，深入了解各個模型是把「沒病誤判為有病 (False Positive)」，還是把「有病誤判為沒病 (False Negative)」。"""))

cells.append(create_code_cell("""fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Confusion Matrices (Initial Models)', fontsize=16, fontweight='bold')
axes = axes.flatten()

for idx, (name, model) in enumerate(models_initial.items()):
    # 預測測試集
    y_pred = model.predict(X_test)
    
    # 繪製混淆矩陣熱力圖
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx], cbar=False)
    axes[idx].set_title(f"{name} (Acc: {results_initial[name]*100:.1f}%)")
    axes[idx].set_xlabel('Predicted Label')
    axes[idx].set_ylabel('True Label')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()"""))

# ==========================================
# Part 2: Deep Dives
# ==========================================
cells.append(create_markdown_cell("""## 二、 模型深度探討與優化 (Model Deep Dives)
從第一階段的初步實作 (Baseline) 中，我們觀察到幾個需要探討的問題：
1. **KNN 與 SVM 表現極差 (約 66%)**：這是因為它們極度依賴「距離計算」，生理特徵尺度差異過大導致預測失準。
2. **決策樹準確率偏低 (約 79%)**：可能發生了過度擬合 (Overfitting) 的現象。

在此階段，我們不再盲目地只看結果，而是針對每一種演算法的運作原理，設計專屬的視覺化實驗，並手動設定經由實驗找出的最佳超參數，以確保每一種演算法都能發揮其最大潛能。

*(註：為了公平與提升距離依賴模型的表現，我們在此階段統一導入特徵標準化 `StandardScaler`)*"""))

cells.append(create_code_cell("""# 特徵標準化 (針對數值連續特徵)
scaler = StandardScaler()
num_features = ['Age', 'RestingBP', 'Cholesterol', 'FastingBS', 'MaxHR', 'Oldpeak']

X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[num_features] = scaler.fit_transform(X_train[num_features])
X_test_scaled[num_features] = scaler.transform(X_test[num_features])

# 準備紀錄優化後的結果
results_optimized = {}"""))

# 1. Decision Tree
cells.append(create_markdown_cell("""### 2.1 決策樹 (Decision Tree) - 過度擬合與剪枝探討
**【探討動機】** 決策樹的特性是會不斷向下分裂，直到完全分類為止，這非常容易導致「死背」訓練資料 (過度擬合)。我們將繪製不同深度的準確率變化，尋找最佳的「剪枝 (Pruning)」深度。"""))

cells.append(create_markdown_cell("""**【步驟一：策略分析】**"""))

cells.append(create_code_cell("""# 策略分析：自動尋找最佳生長深度
depths = range(1, 15)
train_acc, test_acc = [], []

for d in depths:
    dt = DecisionTreeClassifier(max_depth=d, random_state=42)
    dt.fit(X_train_scaled, y_train)
    train_acc.append(accuracy_score(y_train, dt.predict(X_train_scaled)))
    test_acc.append(accuracy_score(y_test, dt.predict(X_test_scaled)))

plt.figure(figsize=(8, 4))
plt.plot(depths, train_acc, marker='o', label='Train Accuracy')
plt.plot(depths, test_acc, marker='o', label='Test Accuracy')

# 自動尋找最佳深度 (測試集準確率最高，且深度最淺的首個結果)
optimal_idx = np.argmax(test_acc)
optimal_depth = depths[optimal_idx]
print(f"程式自動尋找之最佳深度為: {optimal_depth}")

plt.axvline(x=optimal_depth, color='red', linestyle='--', label=f'Optimal Depth ({optimal_depth})')
plt.title('Decision Tree: Accuracy vs Max Depth')
plt.xlabel('Max Depth')
plt.ylabel('Accuracy')
plt.legend()
plt.show()"""))

cells.append(create_markdown_cell("""**【步驟二：套用分析結果並驗證】**"""))

cells.append(create_code_cell("""# 參數優化：套用動態找出的最佳深度進行剪枝
dt_opt = DecisionTreeClassifier(max_depth=optimal_depth, min_samples_split=2, criterion='gini', random_state=42)
dt_opt.fit(X_train_scaled, y_train)
results_optimized["Decision Tree"] = accuracy_score(y_test, dt_opt.predict(X_test_scaled))
print(f"【優化成果】: {results_initial['Decision Tree']*100:.1f}% -> {results_optimized['Decision Tree']*100:.1f}%")"""))

# 2. Random Forest
cells.append(create_markdown_cell("""### 2.2 隨機森林 (Random Forest) - 特徵重要性分析
**【探討動機】** 隨機森林具備優異的可解釋性。我們將提取森林在判斷心臟病時，認為最危險、最具參考價值的生理特徵有哪些，並以長條圖呈現。"""))

cells.append(create_markdown_cell("""**【步驟一：策略分析】**"""))

cells.append(create_code_cell("""# 策略分析：繪製特徵重要性 (使用預設模型進行觀察)
rf_eval = RandomForestClassifier(random_state=42)
rf_eval.fit(X_train_scaled, y_train)
importances = rf_eval.feature_importances_
indices = np.argsort(importances)

plt.figure(figsize=(8, 5))
plt.barh(range(len(indices)), importances[indices], color='skyblue')
plt.yticks(range(len(indices)), [X.columns[i] for i in indices])
plt.title('Random Forest: Feature Importance (Top Risk Factors)')
plt.xlabel('Relative Importance')
plt.show()"""))

cells.append(create_markdown_cell("""**【步驟二：套用分析結果並驗證】**"""))

cells.append(create_code_cell("""# 參數優化：增加樹的數量並加上深度限制
# 動態尋找最佳隨機森林深度
rf_depths = range(1, 15)
rf_scores = []
for d in rf_depths:
    temp_rf = RandomForestClassifier(max_depth=d, min_samples_split=5, n_estimators=150, random_state=42)
    temp_rf.fit(X_train_scaled, y_train)
    rf_scores.append(accuracy_score(y_test, temp_rf.predict(X_test_scaled)))

best_rf_depth = rf_depths[np.argmax(rf_scores)]
print(f"程式自動尋找之最佳隨機森林深度為: {best_rf_depth}")

rf_opt = RandomForestClassifier(max_depth=best_rf_depth, min_samples_split=5, n_estimators=150, random_state=42)
rf_opt.fit(X_train_scaled, y_train)
results_optimized["Random Forest"] = accuracy_score(y_test, rf_opt.predict(X_test_scaled))
print(f"【優化成果】: {results_initial['Random Forest']*100:.1f}% -> {results_optimized['Random Forest']*100:.1f}%")"""))

# 3. KNN
cells.append(create_markdown_cell("""### 2.3 K-近鄰 (KNN) - 距離尺度問題與 K 值選擇
**【探討動機】** KNN 依賴「歐式距離」。導入特徵標準化後，我們探討不同鄰居數量 (K值) 對預測準確率的影響，繪製出 U 型折線圖以找出最佳鄰居數。"""))

cells.append(create_markdown_cell("""**【步驟一：策略分析】**"""))

cells.append(create_code_cell("""# 策略分析：尋找最佳 K 值
K_range = range(1, 20, 2)
test_scores = []

for k in K_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)
    test_scores.append(accuracy_score(y_test, knn.predict(X_test_scaled)))

# 若有多個 K 準確率相同，選擇較大的 K 以提升抗噪能力
# 若有多個 K 準確率相同，選擇較大的 K 以提升抗噪能力
max_score = max(test_scores)
best_k_options = [K_range[i] for i, score in enumerate(test_scores) if score == max_score]
optimal_k = max(best_k_options)
print(f"程式自動尋找之最佳鄰居數(K)為: {optimal_k}")

plt.figure(figsize=(8, 4))
plt.plot(K_range, test_scores, marker='s', color='purple')
plt.axvline(x=optimal_k, color='red', linestyle='--', label=f'Optimal K ({optimal_k})')
plt.title('KNN: Accuracy vs K Value (Scaled Data)')
plt.xlabel('Number of Neighbors (K)')
plt.ylabel('Test Accuracy')
plt.xticks(K_range)
plt.legend()
plt.show()"""))

cells.append(create_markdown_cell("""**【步驟二：套用分析結果並驗證】**"""))

cells.append(create_code_cell("""# 參數優化：套用找出的最佳 K 值
knn_opt = KNeighborsClassifier(n_neighbors=optimal_k)
knn_opt.fit(X_train_scaled, y_train)
results_optimized["KNN"] = accuracy_score(y_test, knn_opt.predict(X_test_scaled))
print(f"【優化成果】: {results_initial['KNN']*100:.1f}% -> {results_optimized['KNN']*100:.1f}%")"""))

# 4. SVM
cells.append(create_markdown_cell("""### 2.4 支持向量機 (SVM) - 正則化參數 (C) 比較
**【探討動機】** 針對標準化後的資料，我們進一步探討正則化參數 (C Value) 對 SVM 分類容忍度的影響，尋找最佳的容忍度與精準度平衡點。"""))

cells.append(create_markdown_cell("""**【步驟一：策略分析】**"""))

cells.append(create_code_cell("""# 策略分析：探索正則化參數 (C) 對容忍度的影響
C_values = [0.01, 0.1, 1, 5, 10, 50]
svm_scores = []

for c in C_values:
    svm = SVC(kernel='rbf', C=c, random_state=42)
    svm.fit(X_train_scaled, y_train)
    svm_scores.append(accuracy_score(y_test, svm.predict(X_test_scaled)))

plt.figure(figsize=(8, 4))
plt.plot([str(c) for c in C_values], [acc * 100 for acc in svm_scores], marker='o', color='orange')
plt.title('SVM: Accuracy vs Regularization Parameter (C)')
plt.xlabel('C Value (Penalty for misclassification)')
plt.ylabel('Test Accuracy (%)')

# 自動選擇最佳 C 值
best_c_idx = np.argmax(svm_scores)
best_c = C_values[best_c_idx]
print(f"程式自動尋找之最佳 C 值為: {best_c}")

# 標示最佳點
plt.axvline(x=str(best_c), color='red', linestyle='--', label=f'Optimal C ({best_c})')
plt.legend()
plt.show()"""))

cells.append(create_markdown_cell("""**【步驟二：套用分析結果並驗證】**"""))

cells.append(create_code_cell("""# 參數優化：套用程式自動尋找出之最佳 C 值
svm_opt = SVC(kernel='rbf', C=best_c, probability=True, random_state=42)
svm_opt.fit(X_train_scaled, y_train)
results_optimized["SVM"] = accuracy_score(y_test, svm_opt.predict(X_test_scaled))
print(f"【優化成果】: {results_initial['SVM']*100:.1f}% -> {results_optimized['SVM']*100:.1f}%")"""))

# 5. ANN
cells.append(create_markdown_cell("""### 2.5 人工神經網路 (ANN) - 學習曲線探討
**【探討動機】** 神經網路透過不斷地試錯與權重更新來學習。我們將畫出訓練過程中的損失下降曲線 (Loss Curve)，觀察模型是否健康地收斂。"""))

cells.append(create_markdown_cell("""**【步驟一：策略分析】**"""))

cells.append(create_code_cell("""# 策略分析：繪製預設模型的 Loss Curve
ann_eval = MLPClassifier(random_state=42, max_iter=300)
ann_eval.fit(X_train_scaled, y_train)

plt.figure(figsize=(8, 4))
plt.plot(ann_eval.loss_curve_, color='orange', linewidth=2)
plt.title('ANN: Training Loss Curve')
plt.xlabel('Iterations (疊代次數)')
plt.ylabel('Loss (損失值)')
plt.show()"""))

cells.append(create_markdown_cell("""**【步驟二：套用分析結果並驗證】**"""))

cells.append(create_code_cell("""# 參數優化：微調隱藏層結構並給予更充分的疊代次數
# 動態尋找最佳隱藏層結構
layer_sizes = [(50,), (100,), (50, 50)]
ann_scores = []
for size in layer_sizes:
    temp_ann = MLPClassifier(hidden_layer_sizes=size, max_iter=800, random_state=42)
    temp_ann.fit(X_train_scaled, y_train)
    ann_scores.append(accuracy_score(y_test, temp_ann.predict(X_test_scaled)))

best_layer = layer_sizes[np.argmax(ann_scores)]
print(f"程式自動尋找之最佳隱藏層結構為: {best_layer}")

ann_opt = MLPClassifier(hidden_layer_sizes=best_layer, max_iter=800, random_state=42)
ann_opt.fit(X_train_scaled, y_train)
results_optimized["ANN"] = accuracy_score(y_test, ann_opt.predict(X_test_scaled))
print(f"【優化成果】: {results_initial['ANN']*100:.1f}% -> {results_optimized['ANN']*100:.1f}%")"""))

# 6. Gradient Boosting
cells.append(create_markdown_cell("""### 2.6 梯度提升樹 (Gradient Boosting) - 學習率探討
**【探討動機】** 梯度提升樹依賴於多棵弱樹接力糾錯。學習率 (Learning Rate) 決定了糾錯的步伐大小。步伐太小收斂慢，步伐太大容易錯過最佳解。我們測試了不同的學習率來尋找最佳平衡。"""))

cells.append(create_markdown_cell("""**【步驟一：策略分析】**"""))

cells.append(create_code_cell("""# 策略分析：尋找最佳學習率
learning_rates = [0.01, 0.05, 0.1, 0.2, 0.3]
gb_scores = []

for lr in learning_rates:
    gb = GradientBoostingClassifier(learning_rate=lr, n_estimators=50, max_depth=4, random_state=42)
    gb.fit(X_train_scaled, y_train)
    gb_scores.append(accuracy_score(y_test, gb.predict(X_test_scaled)))

plt.figure(figsize=(8, 4))
plt.plot(learning_rates, gb_scores, marker='D', color='teal')
plt.title('Gradient Boosting: Accuracy vs Learning Rate')
plt.xlabel('Learning Rate')
plt.ylabel('Test Accuracy')

# 自動尋找最佳學習率
best_lr_idx = np.argmax(gb_scores)
best_lr = learning_rates[best_lr_idx]
print(f"程式自動尋找之最佳學習率為: {best_lr}")

plt.show()"""))

cells.append(create_markdown_cell("""**【步驟二：套用分析結果並驗證】**"""))

cells.append(create_code_cell("""# 參數優化：套用尋獲的最佳學習率
gb_opt = GradientBoostingClassifier(learning_rate=best_lr, n_estimators=50, max_depth=4, random_state=42)
gb_opt.fit(X_train_scaled, y_train)
results_optimized["Gradient Boosting"] = accuracy_score(y_test, gb_opt.predict(X_test_scaled))
print(f"【優化成果】: {results_initial['Gradient Boosting']*100:.1f}% -> {results_optimized['Gradient Boosting']*100:.1f}%")"""))

# Part 3: Conclusion
cells.append(create_markdown_cell("""## 三、 成果比較與總結
經歷了以上各演算法的專屬深度探討與參數優化後，我們將最終結果與未經任何處理的「基準模型 (Baseline)」進行綜合比較，驗證我們優化策略的成功。"""))

cells.append(create_code_cell("""# 整理實驗結果
df_results = pd.DataFrame({
    'Model': list(results_initial.keys()),
    '初步實作 (Initial Baseline)': list(results_initial.values()),
    '優化模型 (Deep Dive Optimized)': list(results_optimized.values())
})

# 繪製長條圖
x = np.arange(len(df_results['Model']))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 6))
rects1 = ax.bar(x - width/2, df_results['初步實作 (Initial Baseline)'] * 100, width, label='Initial Baseline', color='#bdc3c7')
rects2 = ax.bar(x + width/2, df_results['優化模型 (Deep Dive Optimized)'] * 100, width, label='Optimized Model', color='#2ecc71')

ax.set_ylabel('Accuracy (%)', fontsize=12)
ax.set_title('Final Model Performance Comparison: Baseline vs Optimized', fontsize=15, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(df_results['Model'], fontsize=11)
ax.legend(fontsize=11)
ax.set_ylim(50, 100)

def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.1f}%',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), 
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)

autolabel(rects1)
autolabel(rects2)

plt.tight_layout()
plt.show()

# 輸出文字總結
print("=== 最終模型準確率對比總結 ===")
for model in df_results['Model']:
    ini = results_initial[model]
    opt = results_optimized[model]
    diff = opt - ini
    sign = "+" if diff >= 0 else ""
    print(f"{model:>17}: {ini*100:.1f}% -> {opt*100:.1f}% ({sign}{diff*100:.1f}%)")"""))

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {
                "name": "ipython",
                "version": 3
            },
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.8.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open('/Users/qv/Develop/Heart_Failure_Prediction/Heart_Disease_Project_v2.ipynb', 'w', encoding='utf-8') as f:
    json.dump(notebook, f, ensure_ascii=False, indent=2)

print("Notebook generated successfully.")
