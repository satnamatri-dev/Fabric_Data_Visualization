# ================================
# 1. IMPORT LIBRARIES
# ================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# ================================
# 2. LOAD DATA
# ================================

df = pd.read_excel("knitting_dataset.xlsx")

print("Basic Info:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

# ================================
# 3. DATA CLEANING
# ================================

print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())
print("\nDuplicate Rows:", df.duplicated().sum())

num_cols = df.select_dtypes(include=[np.number]).columns
df[num_cols] = df[num_cols].interpolate(method="linear", limit_direction="both")

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# ================================
# 4. FEATURE IDENTIFICATION
# ================================

numerical_features = df.select_dtypes(include=["int64", "float64"]).columns
categorical_features = df.select_dtypes(include=["object"]).columns

print("\nNumerical Features:", numerical_features)
print("Categorical Features:", categorical_features)

key_features = [
    "GSM",
    "contraction",
    "SHIFT-A",
    "SHIFT-B",
    "SHIFT-C",
    "Shift Total",
    "Machine Total"
]

key_features = [col for col in key_features if col in df.columns]

# ================================
# 5. EXPLORATORY DATA ANALYSIS
# ================================

plt.figure()
sns.histplot(df["contraction"], bins=20, kde=True)
plt.title("Distribution of Fabric Contraction")
plt.xlabel("Contraction")
plt.ylabel("Frequency")
plt.show()

plt.figure()
sns.scatterplot(x="GSM", y="contraction", data=df, alpha=0.6)
plt.title("GSM vs Fabric Contraction")
plt.xlabel("GSM")
plt.ylabel("Contraction")
plt.show()

# ================================
# 6. OUTLIER ANALYSIS
# ================================

for col in ["GSM", "contraction"]:
    if col in df.columns:
        plt.figure()
        sns.boxplot(y=df[col])
        plt.title(f"Outlier Analysis: {col}")
        plt.show()

# ================================
# 7. CORRELATION ANALYSIS
# ================================

df_corr = df[key_features].corr()

plt.figure(figsize=(8, 6))
sns.heatmap(df_corr, annot=True, cmap="inferno", fmt=".2f")
plt.title("Correlation Heatmap (Key Features)")
plt.show()

# ================================
# 8. IQR OUTLIER SUMMARY
# ================================

iqr_summary = []

for col in key_features:
    data = df[col].dropna()

    q1 = np.percentile(data, 25)
    q3 = np.percentile(data, 75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outliers = data[(data < lower) | (data > upper)]

    iqr_summary.append({
        "feature": col,
        "Q1": round(q1, 3),
        "Q3": round(q3, 3),
        "IQR": round(iqr, 3),
        "lower_bound": round(lower, 3),
        "upper_bound": round(upper, 3),
        "outlier_%": round(len(outliers) / len(data) * 100, 2)
    })

iqr_df = pd.DataFrame(iqr_summary).sort_values("outlier_%", ascending=False)

print("\nIQR Summary:")
print(iqr_df)

# ================================
# 9. MODEL TRAINING
# ================================

features = ["GSM", "SHIFT-A", "SHIFT-B", "SHIFT-C", "Machine Total"]
features = [f for f in features if f in df.columns]

X = df[features]
y = df["contraction"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = model.score(X_test, y_test)

print("\nModel Performance:")
print(f"MSE: {mse:.4f}")
print(f"R² Score: {r2:.4f}")

# ================================
# 10. PREDICTION PLOT
# ================================

plt.figure()

plt.scatter(y_test, y_pred, alpha=0.6)
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())

plt.plot([min_val, max_val], [min_val, max_val], linestyle="--")

plt.xlabel("Actual Contraction")
plt.ylabel("Predicted Contraction")
plt.title("Actual vs Predicted (Linear Regression)")
plt.grid(True)

plt.show()

# ================================
# 11. VISUALIZATIONS
# ================================

df["GSM_bins"] = pd.cut(df["GSM"], bins=6)

mean_contraction = df.groupby("GSM_bins")["contraction"].mean()

plt.figure()
mean_contraction.plot(kind="bar")
plt.title("Average Contraction Across GSM Ranges")
plt.xlabel("GSM Range")
plt.ylabel("Mean Contraction")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


plt.figure()
plt.plot(df["Machine Total"])
plt.title("Machine Output Trend")
plt.xlabel("Index")
plt.ylabel("Machine Total")
plt.show()


plt.figure()
sns.scatterplot(x="Shift Total", y="contraction", data=df, alpha=0.5)
plt.title("Shift Production vs Contraction")
plt.xlabel("Shift Total")
plt.ylabel("Contraction")
plt.show()


plt.figure()
sns.histplot(df["GSM"], bins=20, kde=True)
plt.title("Distribution of GSM")
plt.xlabel("GSM")
plt.ylabel("Frequency")
plt.show()

plt.figure()
sns.pairplot(df[key_features])
plt.title("Pairwise Relationships (Key Features)")
plt.show()

key_corr_features = ["GSM", "contraction", "Shift Total", "Machine Total"]
key_corr_features = [col for col in key_corr_features if col in df.columns]
plt.figure()
sns.heatmap(df[key_corr_features].corr(), annot=True, cmap="inferno", fmt=".2f")
plt.title("Focused Feature Correlation")
plt.show()

# ================================
# 12. HYPOTHESIS TESTING (T-TEST)
# ================================

from scipy.stats import t

# Example: Compare contraction between SHIFT-A and SHIFT-B production

group1 = df.loc[df["SHIFT-A"] > 0, "contraction"].dropna()
group2 = df.loc[df["SHIFT-B"] > 0, "contraction"].dropna()

# Sample sizes
n1 = len(group1)
n2 = len(group2)

# Means
mean1 = np.mean(group1)
mean2 = np.mean(group2)

# Variances
var1 = np.var(group1, ddof=1)
var2 = np.var(group2, ddof=1)

# Pooled variance
sp2 = ((n1 - 1)*var1 + (n2 - 1)*var2) / (n1 + n2 - 2)

# Standard error
se = np.sqrt(sp2 * (1/n1 + 1/n2))

# T-statistic
t_stat = (mean1 - mean2) / se

# Degrees of freedom
df_simple = n1 + n2 - 2

# P-value (two-tailed)
p_value = 2 * (1 - t.cdf(abs(t_stat), df=df_simple))

# Results
print("\nHypothesis Testing Results (SHIFT-A vs SHIFT-B):")
print(f"Mean Contraction (SHIFT-A): {mean1:.4f} (n={n1})")
print(f"Mean Contraction (SHIFT-B): {mean2:.4f} (n={n2})")
print(f"T-statistic: {t_stat:.4f}")
print(f"Degrees of freedom: {df_simple}")
print(f"P-value: {p_value:.4f}")

# Decision
alpha = 0.05

if p_value < alpha:
    print("Conclusion: Reject H0 → Significant difference in contraction between SHIFT-A and SHIFT-B.")
else:
    print("Conclusion: Fail to reject H0 → No significant difference in contraction.")
