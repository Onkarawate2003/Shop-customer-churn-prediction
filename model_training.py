import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib
import os

# Load engineered data
file_path = r'c:\Workspace\task_no_5\engineered_shopsmart_churn.csv'
df = pd.read_csv(file_path)

# Separate Features and Target
X = df.drop('churn_next_30_days', axis=1)
y = df['churn_next_30_days']

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Train the best model (Random Forest)
print("Training Random Forest...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save the model and feature columns
joblib.dump(model, r'c:\Workspace\task_no_5\best_model.joblib')
joblib.dump(X.columns.tolist(), r'c:\Workspace\task_no_5\feature_columns.joblib')
print("Model saved to c:\\Workspace\\task_no_5\\best_model.joblib")

# Get feature importance for explanation
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
joblib.dump(importances, r'c:\Workspace\task_no_5\feature_importances.joblib')

# Evaluation
y_pred = model.predict(X_test)
print("\n--- Evaluation ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred)}")
print(f"Precision: {precision_score(y_test, y_pred)}")
print(f"Recall: {recall_score(y_test, y_pred)}")
print(f"F1-Score: {f1_score(y_test, y_pred)}")
