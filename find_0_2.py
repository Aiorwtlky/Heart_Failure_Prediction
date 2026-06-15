import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.ensemble import GradientBoostingClassifier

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

# Scenario 1: Unscaled
print("Unscaled:")
learning_rates = [0.01, 0.05, 0.1, 0.2, 0.3]
for lr in learning_rates:
    gb = GradientBoostingClassifier(learning_rate=lr, n_estimators=100, max_depth=3, random_state=42)
    gb.fit(X_train, y_train)
    print(f"lr={lr}: {accuracy_score(y_test, gb.predict(X_test))}")

# Scenario 2: What I had before I fixed max_depth=4? 
# The search used max_depth=3.
