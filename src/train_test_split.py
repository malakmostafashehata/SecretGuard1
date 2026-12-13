import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os

# Load clean development data
df = pd.read_csv("data/processed/dev_clean.csv")

# Create log-transformed length
df["log_length"] = np.log1p(df["length"])

features = [
    "log_length",
    "entropy",
    "digit_ratio",
    "uppercase_ratio",
    "special_char_ratio",
    "character_diversity"
]

X = df[features]
y = df["label"]

# 80% training / 20% validation
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

os.makedirs("data/processed", exist_ok=True)

# Save training set
train = X_train.copy()
train["label"] = y_train.values

train.to_csv(
    "data/processed/train.csv",
    index=False
)

# Save validation set
validation = X_val.copy()
validation["label"] = y_val.values

validation.to_csv(
    "data/processed/validation.csv",
    index=False
)

print("=== TRAIN / VALIDATION SPLIT ===")

print("\nTraining:")
print("Rows:", len(train))
print(train["label"].value_counts())

print("\nValidation:")
print("Rows:", len(validation))
print(validation["label"].value_counts())

print("\nFeatures:")
for feature in features:
    print("-", feature)

print("\nSaved:")
print("data/processed/train.csv")
print("data/processed/validation.csv")