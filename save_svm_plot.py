import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC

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

best_c_idx = np.argmax(svm_scores)
best_c = C_values[best_c_idx]

plt.axvline(x=str(best_c), color='red', linestyle='--', label=f'Optimal C ({best_c})')
plt.legend()
plt.tight_layout()
plt.savefig('6_SVM_C_Value.png', dpi=300)
print('Saved 6_SVM_C_Value.png')
