import pandas as pd

# Load the dataset
file_path = r'c:\Workspace\task_no_5\shopsmart_churn_dataset_50000.csv'
df = pd.read_csv(file_path)

print("--- Dataset Shape ---")
print(df.shape)

print("\n--- Column Names ---")
print(df.columns.tolist())

print("\n--- First 5 Rows ---")
print(df.head())

print("\n--- Brief Overview (Info) ---")
df.info()

print("\n--- Summary Statistics ---")
print(df.describe(include='all'))
