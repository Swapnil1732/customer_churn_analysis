import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load customer churn dataset
df = pd.read_csv("Dataset/Customer-Churn-Dataset.csv")

# Display first 5 rows
print(df.head())

# Show column names
print(df.columns)

# Dataset information
print(df.info())

# Statistical summary
print(df.describe())

# Missing values check
print(df.isnull().sum())



# ---------------- DATA CLEANING ----------------

# Convert TotalCharges from string to numeric
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Check missing values after conversion
print(df.isnull().sum())

# Fill missing values with median
df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

# Remove duplicate rows
df = df.drop_duplicates()

print("Data cleaning completed ✅")
print(df.info())



# ---------------- FEATURE ENGINEERING ----------------

# Create customer tenure groups
df['Tenure_Group'] = pd.cut(
    df['tenure'],
    bins=[0,12,24,48,72],
    labels=['0-1 Year','1-2 Years','2-4 Years','4-6 Years']
)

# Create monthly charge groups
df['Charge_Group'] = pd.cut(
    df['MonthlyCharges'],
    bins=[0, 30, 60, 90, 200],
    labels=[
        'Low (<30)',
        'Medium (30-60)',
        'High (60-90)',
        'Very High (90+)'
    ]
)

# Preview new columns
print(df[['tenure', 'Tenure_Group', 'MonthlyCharges', 'Charge_Group']].head())

# Save cleaned dataset
df.to_csv('Cleaned_Data/churn_clean.csv', index=False)

print("✅ Data cleaning completed")
print("✅ Feature engineering completed")
print("✅ Clean dataset saved successfully")




# -------- CHART 1: Churn Distribution (Pie) --------

churn_counts = df['Churn'].value_counts()

plt.figure(figsize=(6,6))

plt.pie(
    churn_counts,
    labels=churn_counts.index,
    autopct='%1.1f%%'
)

plt.title('Customer Churn Distribution')
plt.show()



# -------- CHART 2: Churn by Contract Type --------

contract_churn = pd.crosstab(
    df['Contract'],
    df['Churn']
)

contract_churn.plot(
    kind='bar',
    figsize=(8,5)
)

plt.title('Churn by Contract Type')
plt.xlabel('Contract Type')
plt.ylabel('Customer Count')
plt.tight_layout()
plt.show()



# ---------CHART 3: CHURN BY INTERNET SERVICE ----------

internet_churn = pd.crosstab(
    df['InternetService'],
    df['Churn']
)

internet_churn.plot(
    kind='bar',
    figsize=(8,5)
)

plt.title('Churn by Internet Service')
plt.xlabel('Internet Service')
plt.ylabel('Customer Count')
plt.tight_layout()
plt.show()



# -------- CHART 4: Monthly Charges vs Churn (Boxplot)--------

sns.boxplot(
    data=df,
    x='Churn',
    y='MonthlyCharges'
)

plt.title('Monthly Charges by Churn')
plt.tight_layout()
plt.show()



# -------- CHART 5: Correlation Heatmap --------

plt.figure(figsize=(10, 7))
numeric_df = df.select_dtypes(include='number')
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    fmt='.2f',
    cmap='RdYlGn',
    center=0,
    linewidths=0.5
)
plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()




df = pd.read_csv('Cleaned_Data/churn_clean.csv')

# Tenure Group ko correct order dene ke liye number column banao
tenure_order = {
    '0-1 Year': 1,
    '1-2 Years': 2,
    '2-4 Years': 3,
    '4-6 Years': 4
}

df['Tenure_Order'] = df['Tenure_Group'].map(tenure_order)

df.to_csv('Cleaned_Data/churn_clean.csv', index=False)
print("✅ Tenure_Order column add ho gaya!")