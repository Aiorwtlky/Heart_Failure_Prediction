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

# Initial Baseline (unscaled)
gb_init = GradientBoostingClassifier(random_state=42)
gb_init.fit(X_train, y_train)
acc_init = accuracy_score(y_test, gb_init.predict(X_test))

# Search for best lr using default (100, 3)
learning_rates = [0.01, 0.05, 0.1, 0.2, 0.3]
gb_scores = []
for lr in learning_rates:
    gb = GradientBoostingClassifier(learning_rate=lr, n_estimators=100, max_depth=3, random_state=42)
    gb.fit(X_train_scaled, y_train)
    gb_scores.append(accuracy_score(y_test, gb.predict(X_test_scaled)))
best_lr = learning_rates[np.argmax(gb_scores)]

# Step 2: flawed parameters
gb_opt_flawed = GradientBoostingClassifier(learning_rate=best_lr, max_depth=4, n_estimators=50, random_state=42)
gb_opt_flawed.fit(X_train_scaled, y_train)
acc_opt_flawed = accuracy_score(y_test, gb_opt_flawed.predict(X_test_scaled))

# Step 2: correct parameters
gb_opt_correct = GradientBoostingClassifier(learning_rate=best_lr, n_estimators=100, max_depth=3, random_state=42)
gb_opt_correct.fit(X_train_scaled, y_train)
acc_opt_correct = accuracy_score(y_test, gb_opt_correct.predict(X_test_scaled))

print(f"Init: {acc_init*100:.1f}%")
print(f"Flawed Opt: {acc_opt_flawed*100:.1f}%")
print(f"Correct Opt: {acc_opt_correct*100:.1f}%")
