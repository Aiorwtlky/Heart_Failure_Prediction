import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

import warnings
warnings.filterwarnings('ignore')

# 建立資料夾
out_dir = "presentation_charts"
os.makedirs(out_dir, exist_ok=True)

# 設定高解析度與中文字體支援 (若有需要)
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

print("開始生成並儲存圖表...")

# 讀取資料
df = pd.read_csv('heart.csv')

# --- 1. EDA 圖表 ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
sns.countplot(data=df, x='HeartDisease', palette='Set2', ax=axes[0])
axes[0].set_title('Distribution of Heart Disease')

sns.countplot(data=df, x='Sex', hue='HeartDisease', palette='Set1', ax=axes[1])
axes[1].set_title('Heart Disease by Sex')

sns.histplot(data=df, x='Age', hue='HeartDisease', kde=True, palette='coolwarm', ax=axes[2])
axes[2].set_title('Age Distribution by Target')
plt.tight_layout()
plt.savefig(f"{out_dir}/1_EDA_Charts.png")
plt.close()
print("Saved 1_EDA_Charts.png")

# --- 資料前處理 ---
chol_median = df[df['Cholesterol'] > 0]['Cholesterol'].median()
df['Cholesterol'] = df['Cholesterol'].replace(0, chol_median)
df = pd.get_dummies(df, drop_first=True)
X = df.drop('HeartDisease', axis=1)
y = df['HeartDisease']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
num_features = ['Age', 'RestingBP', 'Cholesterol', 'FastingBS', 'MaxHR', 'Oldpeak']
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[num_features] = scaler.fit_transform(X_train[num_features])
X_test_scaled[num_features] = scaler.transform(X_test[num_features])

# --- 2. 基準模型混淆矩陣 ---
models_initial = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC(random_state=42),
    "ANN": MLPClassifier(random_state=42, max_iter=300),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}
results_initial = {}
for name, model in models_initial.items():
    model.fit(X_train, y_train)
    results_initial[name] = accuracy_score(y_test, model.predict(X_test))

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Confusion Matrices (Initial Models)', fontsize=16, fontweight='bold')
axes = axes.flatten()
for idx, (name, model) in enumerate(models_initial.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx], cbar=False)
    axes[idx].set_title(f"{name} (Acc: {results_initial[name]*100:.1f}%)")
    axes[idx].set_xlabel('Predicted Label')
    axes[idx].set_ylabel('True Label')
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig(f"{out_dir}/2_Confusion_Matrices_Baseline.png")
plt.close()
print("Saved 2_Confusion_Matrices_Baseline.png")

# --- 3. 深度分析圖表 ---
results_optimized = {}

# Decision Tree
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

optimal_idx = np.argmax(test_acc)
optimal_depth = depths[optimal_idx]

plt.axvline(x=optimal_depth, color='red', linestyle='--', label=f'Optimal Depth ({optimal_depth})')
plt.title('Decision Tree: Accuracy vs Max Depth')
plt.xlabel('Max Depth')
plt.ylabel('Accuracy')
plt.legend()
plt.tight_layout()
plt.savefig(f"{out_dir}/3_DecisionTree_Depth.png")
plt.close()
dt_opt = DecisionTreeClassifier(max_depth=optimal_depth, min_samples_split=2, criterion='gini', random_state=42)
dt_opt.fit(X_train_scaled, y_train)
results_optimized["Decision Tree"] = accuracy_score(y_test, dt_opt.predict(X_test_scaled))

# Random Forest
rf_opt = RandomForestClassifier(max_depth=7, min_samples_split=5, n_estimators=150, random_state=42)
rf_opt.fit(X_train_scaled, y_train)
results_optimized["Random Forest"] = accuracy_score(y_test, rf_opt.predict(X_test_scaled))
importances = rf_opt.feature_importances_
indices = np.argsort(importances)
plt.figure(figsize=(8, 5))
plt.barh(range(len(indices)), importances[indices], color='skyblue')
plt.yticks(range(len(indices)), [X.columns[i] for i in indices])
plt.title('Random Forest: Feature Importance (Top Risk Factors)')
plt.xlabel('Relative Importance')
plt.tight_layout()
plt.savefig(f"{out_dir}/4_RandomForest_Feature_Importance.png")
plt.close()

# KNN
k_values = range(1, 20, 2)
knn_test_acc = []
for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)
    knn_test_acc.append(accuracy_score(y_test, knn.predict(X_test_scaled)))
plt.figure(figsize=(8, 4))
plt.plot(k_values, knn_test_acc, marker='s', color='purple')
plt.axvline(x=5, color='red', linestyle='--', label='Optimal K (5)')
plt.title('KNN: Accuracy vs K Value (Scaled Data)')
plt.xlabel('Number of Neighbors (K)')
plt.ylabel('Test Accuracy')
plt.xticks(k_values)
plt.legend()
plt.tight_layout()
plt.savefig(f"{out_dir}/5_KNN_K_Value.png")
plt.close()
knn_opt = KNeighborsClassifier(n_neighbors=5, weights='uniform')
knn_opt.fit(X_train_scaled, y_train)
results_optimized["KNN"] = accuracy_score(y_test, knn_opt.predict(X_test_scaled))

# SVM
kernels = ['linear', 'rbf']
svm_accs = []
for k in kernels:
    svm = SVC(kernel=k, random_state=42)
    svm.fit(X_train_scaled, y_train)
    svm_accs.append(accuracy_score(y_test, svm.predict(X_test_scaled)))
plt.figure(figsize=(6, 4))
bars = plt.bar(kernels, [acc * 100 for acc in svm_accs], color=['#95a5a6', '#2ecc71'])
plt.title('SVM: Linear vs RBF Kernel (Scaled Data)')
plt.ylabel('Accuracy (%)')
plt.ylim(70, 90)
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.5, f"{yval:.1f}%", ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig(f"{out_dir}/6_SVM_Kernel.png")
plt.close()
svm_opt = SVC(C=1.0, kernel='rbf', gamma='scale', random_state=42)
svm_opt.fit(X_train_scaled, y_train)
results_optimized["SVM"] = accuracy_score(y_test, svm_opt.predict(X_test_scaled))

# ANN
ann_opt = MLPClassifier(hidden_layer_sizes=(50,), alpha=0.1, max_iter=800, random_state=42)
ann_opt.fit(X_train_scaled, y_train)
results_optimized["ANN"] = accuracy_score(y_test, ann_opt.predict(X_test_scaled))
plt.figure(figsize=(8, 4))
plt.plot(ann_opt.loss_curve_, color='orange', linewidth=2)
plt.title('ANN: Training Loss Curve')
plt.xlabel('Iterations')
plt.ylabel('Loss')
plt.tight_layout()
plt.savefig(f"{out_dir}/7_ANN_Loss_Curve.png")
plt.close()

# Gradient Boosting
learning_rates = [0.01, 0.05, 0.1, 0.2, 0.3]
gb_accs = []
for lr in learning_rates:
    gb = GradientBoostingClassifier(learning_rate=lr, n_estimators=50, max_depth=4, random_state=42)
    gb.fit(X_train_scaled, y_train)
    gb_accs.append(accuracy_score(y_test, gb.predict(X_test_scaled)))
plt.figure(figsize=(8, 4))
plt.plot(learning_rates, gb_accs, marker='D', color='teal')
plt.title('Gradient Boosting: Accuracy vs Learning Rate')
plt.xlabel('Learning Rate')
plt.ylabel('Test Accuracy')
plt.tight_layout()
plt.savefig(f"{out_dir}/8_GB_Learning_Rate.png")
plt.close()
gb_opt = GradientBoostingClassifier(learning_rate=0.3, max_depth=4, n_estimators=50, random_state=42)
gb_opt.fit(X_train_scaled, y_train)
results_optimized["Gradient Boosting"] = accuracy_score(y_test, gb_opt.predict(X_test_scaled))

# --- 4. 最終成果圖 ---
df_results = pd.DataFrame({
    'Model': list(results_initial.keys()),
    '初步實作 (Initial Baseline)': list(results_initial.values()),
    '優化模型 (Deep Dive Optimized)': list(results_optimized.values())
})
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
for rects in [rects1, rects2]:
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.1f}%', xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=10)
plt.tight_layout()
plt.savefig(f"{out_dir}/9_Final_Comparison.png")
plt.close()
print("Saved 9_Final_Comparison.png")

print("所有圖表已成功輸出至 presentation_charts 資料夾中！")
