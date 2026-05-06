import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, precision_recall_curve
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

# 1. Best Model (Random Forest performed best with 1.0 F1)
print("--- Step 1: Training the Best Model (Random Forest) ---")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 2. Extract Probability Scores for churn (class = 1)
y_probs = model.predict_proba(X_test)[:, 1]

# 3. Adjust classification threshold
thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]
optimization_results = []

print("\n--- Step 2: Evaluating Thresholds ---")
for t in thresholds:
    # Convert probabilities to binary predictions based on threshold
    y_pred_t = (y_probs >= t).astype(int)
    
    # Calculate Metrics
    precision = precision_score(y_test, y_pred_t, zero_division=0)
    recall = recall_score(y_test, y_pred_t)
    f1 = f1_score(y_test, y_pred_t)
    
    optimization_results.append({
        "Threshold": t,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    })

# 4. Comparison Table
results_df = pd.DataFrame(optimization_results)
print("\n--- Threshold Comparison Table ---")
print(results_df)

# 5. Identify Threshold for Highest Precision
best_precision_row = results_df.loc[results_df['Precision'].idxmax()]
print(f"\nThreshold with Highest Precision: {best_precision_row['Threshold']} (Precision: {best_precision_row['Precision']})")

# 6. Plot Precision vs Recall Curve
precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_probs)
plt.figure(figsize=(8, 6))
plt.plot(recall_vals, precision_vals, color='teal', lw=2)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.grid(True, linestyle='--', alpha=0.6)

# Save plot
plot_path = r'c:\Workspace\task_no_5\plots\precision_recall_curve.png'
if not os.path.exists(os.path.dirname(plot_path)):
    os.makedirs(os.path.dirname(plot_path))
plt.savefig(plot_path)
plt.close()
print(f"\nPrecision-Recall curve saved to: {plot_path}")

# 7. Select Optimal Threshold (Priority: High Precision)
# If multiple have 1.0 precision, we pick the one with highest recall
optimal_threshold = results_df[results_df['Precision'] == results_df['Precision'].max()].sort_values(by='Recall', ascending=False).iloc[0]
print("\n--- Selection Recommendation ---")
print(f"Optimal Threshold (High Precision Priority): {optimal_threshold['Threshold']}")
print(f"Resulting Recall: {optimal_threshold['Recall']}")
