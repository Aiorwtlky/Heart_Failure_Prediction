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

kernels = ['linear', 'rbf']
svm_scores = []

for k in kernels:
    svm = SVC(kernel=k, random_state=42)
    svm.fit(X_train_scaled, y_train)
    svm_scores.append(accuracy_score(y_test, svm.predict(X_test_scaled)))

best_kernel_idx = np.argmax(svm_scores)
best_kernel = kernels[best_kernel_idx]
print(f"程式自動尋找之最佳核函數為: {best_kernel}")
for i, k in enumerate(kernels):
    print(f"{k}: {svm_scores[i]}")
