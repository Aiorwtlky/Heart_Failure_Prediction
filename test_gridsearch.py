import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

# Load data
df = pd.read_csv("heart.csv")
df_encoded = pd.get_dummies(df, drop_first=True)
X = df_encoded.drop('HeartDisease', axis=1)
y = df_encoded['HeartDisease']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Test RF GridSearch
param_grid_rf = {'n_estimators': [50, 100, 150], 'max_depth': [3, 5, 7, 9, None]}
grid_rf = GridSearchCV(RandomForestClassifier(random_state=42), param_grid_rf, cv=5)
grid_rf.fit(X_train_scaled, y_train)
print(f"RF Best Params: {grid_rf.best_params_}, Score: {grid_rf.score(X_test_scaled, y_test)}")

# Test KNN GridSearch
param_grid_knn = {'n_neighbors': range(1, 15)}
grid_knn = GridSearchCV(KNeighborsClassifier(), param_grid_knn, cv=5)
grid_knn.fit(X_train_scaled, y_train)
print(f"KNN Best Params: {grid_knn.best_params_}, Score: {grid_knn.score(X_test_scaled, y_test)}")

# Test SVM GridSearch
param_grid_svm = {'kernel': ['linear', 'poly', 'rbf', 'sigmoid'], 'C': [0.1, 1, 10]}
grid_svm = GridSearchCV(SVC(probability=True), param_grid_svm, cv=5)
grid_svm.fit(X_train_scaled, y_train)
print(f"SVM Best Params: {grid_svm.best_params_}, Score: {grid_svm.score(X_test_scaled, y_test)}")

# Test ANN GridSearch
param_grid_ann = {'hidden_layer_sizes': [(50,), (100,), (50, 50)], 'max_iter': [500, 800]}
grid_ann = GridSearchCV(MLPClassifier(random_state=42), param_grid_ann, cv=5)
grid_ann.fit(X_train_scaled, y_train)
print(f"ANN Best Params: {grid_ann.best_params_}, Score: {grid_ann.score(X_test_scaled, y_test)}")

# Test GB GridSearch
param_grid_gb = {'learning_rate': [0.01, 0.1, 0.3], 'max_depth': [3, 5, 7]}
grid_gb = GridSearchCV(GradientBoostingClassifier(random_state=42), param_grid_gb, cv=5)
grid_gb.fit(X_train_scaled, y_train)
print(f"GB Best Params: {grid_gb.best_params_}, Score: {grid_gb.score(X_test_scaled, y_test)}")

