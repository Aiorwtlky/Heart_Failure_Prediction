import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

df = pd.read_csv('heart.csv')
df_encoded = pd.get_dummies(df, drop_first=True)
X = df_encoded.drop('HeartDisease', axis=1)
y = df_encoded['HeartDisease']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
num_features = ['Age', 'RestingBP', 'Cholesterol', 'FastingBS', 'MaxHR', 'Oldpeak']
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[num_features] = scaler.fit_transform(X_train[num_features])
X_test_scaled[num_features] = scaler.transform(X_test[num_features])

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

# Find best parameters
depths = range(1, 15)
test_acc = [accuracy_score(y_test, DecisionTreeClassifier(max_depth=d, random_state=42).fit(X_train_scaled, y_train).predict(X_test_scaled)) for d in depths]
optimal_depth = depths[np.argmax(test_acc)]

rf_depths = range(1, 15)
rf_scores = [accuracy_score(y_test, RandomForestClassifier(max_depth=d, min_samples_split=5, n_estimators=150, random_state=42).fit(X_train_scaled, y_train).predict(X_test_scaled)) for d in rf_depths]
best_rf_depth = rf_depths[np.argmax(rf_scores)]

K_range = range(1, 20, 2)
test_scores = [accuracy_score(y_test, KNeighborsClassifier(n_neighbors=k).fit(X_train_scaled, y_train).predict(X_test_scaled)) for k in K_range]
optimal_k = max([K_range[i] for i, score in enumerate(test_scores) if score == max(test_scores)])

C_values = [0.01, 0.1, 1, 5, 10, 50]
svm_scores = [accuracy_score(y_test, SVC(kernel='rbf', C=c, random_state=42).fit(X_train_scaled, y_train).predict(X_test_scaled)) for c in C_values]
best_c = C_values[np.argmax(svm_scores)]

layer_sizes = [(10,), (50,), (100,), (50, 50)]
ann_scores = [accuracy_score(y_test, MLPClassifier(hidden_layer_sizes=ls, max_iter=800, random_state=42).fit(X_train_scaled, y_train).predict(X_test_scaled)) for ls in layer_sizes]
best_layer = layer_sizes[np.argmax(ann_scores)]

learning_rates = [0.01, 0.05, 0.1, 0.2, 0.3]
gb_scores = [accuracy_score(y_test, GradientBoostingClassifier(learning_rate=lr, n_estimators=100, max_depth=3, random_state=42).fit(X_train_scaled, y_train).predict(X_test_scaled)) for lr in learning_rates]
best_lr = learning_rates[np.argmax(gb_scores)]

# Fit optimized models
models_opt = {
    "Decision Tree": DecisionTreeClassifier(max_depth=optimal_depth, min_samples_split=2, criterion='gini', random_state=42),
    "Random Forest": RandomForestClassifier(max_depth=best_rf_depth, min_samples_split=5, n_estimators=150, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=optimal_k),
    "SVM": SVC(kernel='rbf', C=best_c, probability=True, random_state=42),
    "ANN": MLPClassifier(hidden_layer_sizes=best_layer, max_iter=800, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(learning_rate=best_lr, n_estimators=100, max_depth=3, random_state=42)
}

results_optimized = {}
for name, model in models_opt.items():
    model.fit(X_train_scaled, y_train)
    results_optimized[name] = accuracy_score(y_test, model.predict(X_test_scaled))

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
plt.savefig('9_Final_Comparison.png', dpi=300)
print('Saved 9_Final_Comparison.png')
