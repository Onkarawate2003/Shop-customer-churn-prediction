import pandas as pd
import numpy as np

# Load data
file_path = r'c:\Workspace\task_no_5\shopsmart_churn_dataset_50000.csv'
df = pd.read_csv(file_path)

print(f"Initial Dataset Shape: {df.shape}")

# 1. Remove Duplicate Rows
initial_count = len(df)
df = df.drop_duplicates()
final_count = len(df)
print(f"Step 1: Removed {initial_count - final_count} duplicate rows.")

# 2. Handle Missing Values
# Numerical columns
num_cols = df.select_dtypes(include=['int64', 'float64']).columns
for col in num_cols:
    if df[col].isnull().any():
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        print(f"  - Filled missing values in {col} with median ({median_val})")

# Categorical columns
cat_cols = df.select_dtypes(include=['object']).columns
for col in cat_cols:
    if df[col].isnull().any():
        mode_val = df[col].mode()[0]
        df[col] = df[col].fillna(mode_val)
        print(f"  - Filled missing values in {col} with mode ({mode_val})")

print("Step 2: Handled missing values (if any).")

# 3. Ensure Correct Data Types
# Convert customer_id and other objects to string/object if they aren't already
# The CSV loader usually does a good job, but let's be explicit
for col in cat_cols:
    df[col] = df[col].astype(str)

# Ensure numerical are floats/ints (already checked by num_cols)
print("Step 3: Verified data types.")

# 4. Standardize Categorical Values
# Strip whitespace and normalize case for gender and location
df['gender'] = df['gender'].str.strip().str.title()
df['location'] = df['location'].str.strip().str.title()
print("Step 4: Standardized categorical naming (Gender & Location).")

# 5. Check and Handle Outliers (IQR Method)
# We will check major numerical columns for outliers
cols_to_check = ['total_purchases_12m', 'avg_order_value', 'total_spend_12m', 'avg_session_time_minutes']
print("Step 5: Checking for outliers using IQR method...")

for col in cols_to_check:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # Cap the outliers (Winsorization) instead of removing to preserve data
    outliers_count = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
    if outliers_count > 0:
        df[col] = np.where(df[col] < lower_bound, lower_bound, df[col])
        df[col] = np.where(df[col] > upper_bound, upper_bound, df[col])
        print(f"  - Capped {outliers_count} outliers in {col}")
    else:
        print(f"  - No outliers detected in {col}")

# Final verification
print("\n--- Final Cleaning Summary ---")
print(f"Cleaned Dataset Shape: {df.shape}")
print(df.info())

# Save the cleaned dataset
cleaned_file_path = r'c:\Workspace\task_no_5\cleaned_shopsmart_churn.csv'
df.to_csv(cleaned_file_path, index=False)
print(f"\nCleaned dataset saved to: {cleaned_file_path}")
