import pandas as pd

full = pd.read_csv("data/secret_candidates.csv")      # overview only (counts, missing values)
df = pd.read_csv("data/processed/dev_clean.csv")      # statistics: development data only, test never inspected

print("=== DATASET OVERVIEW ===")
print("Rows (full dataset):", len(full))
print("Columns:", len(full.columns))
print("Rows (clean development data used for statistics):", len(df))

print("\n=== MISSING VALUES ===")
print(full.isnull().sum())

print("\n=== DUPLICATES ===")
print("Duplicate rows (full dataset):", full.duplicated().sum())

print("\n=== CLASS DISTRIBUTION ===")
print(df["label"].value_counts())
print(df["label"].value_counts(normalize=True))

features = [
    "length",
    "entropy",
    "digit_ratio",
    "uppercase_ratio",
    "special_char_ratio",
    "character_diversity"
]

print("\n=== FEATURE STATISTICS ===")
print(df[features].describe())

print("\n=== MEAN FEATURES BY CLASS ===")
print(df.groupby("label")[features].mean())

print("\n=== LABEL TYPES ===")
print(df["label_type"].value_counts().head(20))

# ---- Save summary statistics for the report (Task 1) ----
import os
os.makedirs("results", exist_ok=True)
df[features].describe().T.to_csv("results/summary_statistics.csv")
df.groupby("label")[features].mean().T.to_csv("results/feature_means_by_class.csv")
df["label_type"].value_counts().to_csv("results/label_type_counts.csv")
print("\nSaved: results/summary_statistics.csv, feature_means_by_class.csv, label_type_counts.csv")
