import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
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

layer_sizes = [(50,), (100,), (50, 50)]
ann_scores = []
for size in layer_sizes:
    temp_ann = MLPClassifier(hidden_layer_sizes=size, max_iter=800, random_state=42)
    temp_ann.fit(X_train_scaled, y_train)
    acc = accuracy_score(y_test, temp_ann.predict(X_test_scaled))
    ann_scores.append(acc)
    print(f"{size}: {acc}")

best_layer = layer_sizes[np.argmax(ann_scores)]
print(f"程式自動尋找之最佳隱藏層結構為: {best_layer}")
