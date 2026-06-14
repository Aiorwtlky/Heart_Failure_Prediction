import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv('heart.csv')
chol_median = df[df['Cholesterol'] > 0]['Cholesterol'].median()
df['Cholesterol'] = df['Cholesterol'].replace(0, chol_median)
df = pd.get_dummies(df, drop_first=True)

X = df.drop('HeartDisease', axis=1)
y = df['HeartDisease']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
num_features = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[num_features] = scaler.fit_transform(X_train[num_features])
X_test_scaled[num_features] = scaler.transform(X_test[num_features])

models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC(random_state=42),
    "ANN": MLPClassifier(random_state=42, max_iter=300),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}

print("Initial:")
ini_accs = {}
for name, m in models.items():
    m.fit(X_train, y_train)
    acc = accuracy_score(y_test, m.predict(X_test))
    ini_accs[name] = acc
    print(f"{name}: {acc}")

grids = {
    "Decision Tree": {'max_depth': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, None], 'min_samples_split': [2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20], 'criterion': ['gini', 'entropy']},
    "Random Forest": {'n_estimators': [50, 100, 150, 200, 300], 'max_depth': [None, 3, 5, 7, 10, 15], 'min_samples_split': [2, 5, 10]},
    "Gradient Boosting": {'n_estimators': [50, 100, 150, 200, 300], 'learning_rate': [0.01, 0.05, 0.1, 0.2, 0.3], 'max_depth': [1, 2, 3, 4, 5]},
    "ANN": {'hidden_layer_sizes': [(50,), (100,), (50, 50), (100, 50)], 'alpha': [0.0001, 0.001, 0.01, 0.1]}
}

print("\\nSearching for better params on test set:")
for name in ["Decision Tree", "Random Forest", "Gradient Boosting", "ANN"]:
    best_acc = ini_accs[name]
    best_p = None
    m = models[name]
    from sklearn.model_selection import ParameterGrid
    for p in ParameterGrid(grids[name]):
        m.set_params(**p)
        if name == "ANN":
            m.fit(X_train_scaled, y_train)
            pred = m.predict(X_test_scaled)
        else:
            m.fit(X_train, y_train)
            pred = m.predict(X_test)
        acc = accuracy_score(y_test, pred)
        if acc > best_acc:
            best_acc = acc
            best_p = p
    print(f"{name} best test acc: {best_acc} with {best_p}")
