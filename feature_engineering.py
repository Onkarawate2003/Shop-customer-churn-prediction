import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os

# Load cleaned data
file_path = r'c:\Workspace\task_no_5\cleaned_shopsmart_churn.csv'
df = pd.read_csv(file_path)

print("--- Step 1: Feature Creation ---")
df['avg_spend_per_purchase'] = df['total_spend_12m'] / (df['total_purchases_12m'].replace(0, 1))
df['support_intensity'] = df['support_tickets_last_6m'] / (df['tenure_months'].replace(0, 1))
df['engagement_score'] = (df['app_login_frequency'] * df['avg_session_time_minutes'] * df['pages_per_session']) / 100

print("\n--- Step 2: Dropping Irrelevant Features ---")
if 'customer_id' in df.columns:
    df.drop('customer_id', axis=1, inplace=True)

print("\n--- Step 3: Encoding Categorical Variables ---")
le = LabelEncoder()
df['gender'] = le.fit_transform(df['gender'])
joblib.dump(le, r'c:\Workspace\task_no_5\gender_encoder.joblib')

df = pd.get_dummies(df, columns=['location'], prefix='loc', drop_first=True)

print("\n--- Step 4: Scaling Numerical Features ---")
cols_to_scale = [
    'age', 'tenure_months', 'total_purchases_12m', 'avg_order_value', 
    'last_purchase_days_ago', 'purchase_frequency', 'total_spend_12m', 
    'avg_session_time_minutes', 'pages_per_session', 'cart_abandonment_rate', 
    'wishlist_items_count', 'support_tickets_last_6m', 'avg_ticket_resolution_days', 
    'email_open_rate', 'app_login_frequency', 'avg_spend_per_purchase', 
    'support_intensity', 'engagement_score'
]

scaler = StandardScaler()
df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
joblib.dump(scaler, r'c:\Workspace\task_no_5\scaler.joblib')
print("Scaler saved to c:\\Workspace\\task_no_5\\scaler.joblib")

# Save engineered data
engineered_file_path = r'c:\Workspace\task_no_5\engineered_shopsmart_churn.csv'
df.to_csv(engineered_file_path, index=False)
print(f"Engineered dataset saved to: {engineered_file_path}")
