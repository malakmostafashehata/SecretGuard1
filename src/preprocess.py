"""
Preprocessing of the TEST set (the development data is prepared by
check_leakage.py -> dev_clean.csv and train_test_split.py).

* No missing values exist in the data (see analyze_dataset.py), so no imputation is needed.
* Features are numeric, so no categorical encoding is needed
  (label_type is kept ONLY for error analysis; it is never a model input).
* Feature engineering: log1p(length) to compress the heavy right tail.
* Scaling: not needed for tree models; Naive Bayes uses StandardScaler
  inside a Pipeline (fitted on training data only).
* Test rows are not deduplicated or modified, so the test set stays an
  honest, untouched benchmark.
"""
import os
import numpy as np
import pandas as pd

df = pd.read_csv("data/secret_candidates.csv")
test = df[df["split"] == "test"].copy()

test["log_length"] = np.log1p(test["length"])

features = ["log_length", "entropy", "digit_ratio", "uppercase_ratio",
            "special_char_ratio", "character_diversity"]

os.makedirs("data/processed", exist_ok=True)
out = test[features + ["label", "label_type"]]
out.to_csv("data/processed/test_processed.csv", index=False)

print("Test rows:", len(out))
print(out["label"].value_counts())
print("Saved: data/processed/test_processed.csv")
