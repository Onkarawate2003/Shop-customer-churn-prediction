import pandas as pd
from sklearn.model_selection import train_test_split

# Load engineered data
file_path = r'c:\Workspace\task_no_5\engineered_shopsmart_churn.csv'
df = pd.read_csv(file_path)

# 1. Separate Features and Target
X = df.drop('churn_next_30_days', axis=1)
y = df['churn_next_30_days']

# 2. Split Dataset into Training and Testing Sets
# 80% Training, 20% Testing
# Stratify based on y to maintain class distribution
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print("--- Step 1: Separation and Splitting ---")
print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"y_test shape: {y_test.shape}")

print("\n--- Step 2: Target Variable Distribution ---")
print("\nTraining Set Distribution:")
print(y_train.value_counts(normalize=True))
print("\nTesting Set Distribution:")
print(y_test.value_counts(normalize=True))

# Save splits for model training step if needed (optional but good practice)
# X_train.to_csv(r'c:\Workspace\task_no_5\X_train.csv', index=False)
# X_test.to_csv(r'c:\Workspace\task_no_5\X_test.csv', index=False)
# y_train.to_csv(r'c:\Workspace\task_no_5\y_train.csv', index=False)
# y_test.to_csv(r'c:\Workspace\task_no_5\y_test.csv', index=False)
