import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned data
file_path = r"C:\Users\ASUS\Downloads\anime.csv"
df = pd.read_csv(file_path)

# 1. Basic info
print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nData Types:\n", df.dtypes)
print("\nMissing Values:\n", df.isnull().sum())

# 2. Summary statistics
print("\nNumerical Summary:\n", df.describe())
print("\nCategorical Summary:\n", df.describe(include='object'))

# 3. Unique values per column
print("\nUnique values per column:")
for col in df.columns:
    print(f"{col}: {df[col].nunique()}")

# 4. Value counts for categorical columns
cat_cols = df.select_dtypes(include='object').columns
for col in cat_cols:
    print(f"\nValue counts for {col}:\n", df[col].value_counts().head())

# 5. Distribution plots for numerical columns
num_cols = df.select_dtypes(include=['int64', 'float64']).columns
for col in num_cols:
    plt.figure(figsize=(6, 4))
    sns.histplot(df[col], kde=True, bins=30)
    plt.title(f'Distribution of {col}')
    plt.show()

# 6. Boxplots for outlier detection
for col in num_cols:
    plt.figure(figsize=(6, 2))
    sns.boxplot(x=df[col])
    plt.title(f'Boxplot of {col}')
    plt.show()

# 7. Correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(df[num_cols].corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

# 8. Pairplot for numerical columns (if not too many)
if len(num_cols) <= 5:
    sns.pairplot(df[num_cols])
    plt.show()

# 9. Bar plots for top categories
for col in cat_cols:
    plt.figure(figsize=(8, 4))
    df[col].value_counts().head(10).plot(kind='bar')
    plt.title(f'Top 10 {col}')
    plt.ylabel('Count')
    plt.show()

# 10. Cross-tabulation between two categorical columns (if available)
if len(cat_cols) >= 2:
    ctab = pd.crosstab(df[cat_cols[0]], df[cat_cols[1]])
    print(f"\nCrosstab between {cat_cols[0]} and {cat_cols[1]}:\n", ctab.head())

# 11. Check for duplicates
print("\nNumber of duplicate rows:", df.duplicated().sum())