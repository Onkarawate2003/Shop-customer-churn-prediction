import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set style
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# Load data (use the cleaned data if available, otherwise raw)
file_path = r'c:\Workspace\task_no_5\cleaned_shopsmart_churn.csv'
if not os.path.exists(file_path):
    file_path = r'c:\Workspace\task_no_5\shopsmart_churn_dataset_50000.csv'

df = pd.read_csv(file_path)

# Ensure plot directory exists
plot_dir = r'c:\Workspace\task_no_5\plots\eda'
if not os.path.exists(plot_dir):
    os.makedirs(plot_dir)

print(f"--- Generating EDA Plots using {file_path} ---")

# 1. Age Distribution
plt.figure(figsize=(8, 6))
sns.histplot(df['age'], kde=True, color='blue')
plt.title('Age Distribution')
plt.savefig(os.path.join(plot_dir, 'age_dist.png'))
plt.close()

# 2. Tenure Distribution
plt.figure(figsize=(8, 6))
sns.histplot(df['tenure_months'], kde=True, color='green')
plt.title('Tenure Distribution')
plt.savefig(os.path.join(plot_dir, 'tenure_dist.png'))
plt.close()

# 3. Churn Distribution
plt.figure(figsize=(8, 6))
sns.countplot(x='churn_next_30_days', data=df, palette='viridis')
plt.title('Churn Distribution')
plt.savefig(os.path.join(plot_dir, 'churn_dist.png'))
plt.close()

# 4. Gender vs Churn
plt.figure(figsize=(8, 6))
sns.countplot(x='gender', hue='churn_next_30_days', data=df, palette='magma')
plt.title('Gender vs Churn')
plt.savefig(os.path.join(plot_dir, 'gender_vs_churn.png'))
plt.close()

# 5. Correlation Heatmap
plt.figure(figsize=(12, 10))
# Filter numeric columns
numeric_df = df.select_dtypes(include=['float64', 'int64', 'bool'])
sns.heatmap(numeric_df.corr(), annot=False, cmap='coolwarm', linewidths=0.5)
plt.title('Feature Correlation Heatmap')
plt.savefig(os.path.join(plot_dir, 'correlation_heatmap.png'))
plt.close()

print(f"EDA Plots saved to {plot_dir}")
