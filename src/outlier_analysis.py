"""
Outlier analysis (Task 2).

Uses the IQR rule on the raw (unscaled) features of the development data.
Decision: outliers are KEPT, not removed, because
  * extreme lengths / entropies are genuine properties of real secrets
    (e.g. private keys, JWT tokens), so removing them would delete signal;
  * the ratio features are bounded in [0, 1], so they cannot explode;
  * the only unbounded feature (length) is compressed with log1p;
  * tree models are insensitive to outliers, and Naive Bayes is standardised
    after the log transform.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)

df = pd.read_csv("data/processed/dev_clean.csv")
features = ["length", "entropy", "digit_ratio", "uppercase_ratio",
            "special_char_ratio", "character_diversity"]

rows = []
for f in features:
    q1, q3 = df[f].quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((df[f] < low) | (df[f] > high)).sum())
    rows.append({
        "feature": f, "Q1": q1, "Q3": q3,
        "lower_fence": low, "upper_fence": high,
        "n_outliers": n_out,
        "pct_outliers": 100 * n_out / len(df),
        "max": df[f].max(),
    })

out = pd.DataFrame(rows)
out.to_csv("results/outlier_summary.csv", index=False)
print(out.round(3).to_string(index=False))

# Length before / after the log transform
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].boxplot(df["length"], orientation="horizontal")
ax[0].set_title("length (raw)")
ax[1].boxplot(np.log1p(df["length"]), orientation="horizontal")
ax[1].set_title("log(1 + length)")
plt.tight_layout()
plt.savefig("results/outliers_length_before_after_log.png", dpi=200)
plt.close()
print("\nSaved: results/outlier_summary.csv, results/outliers_length_before_after_log.png")
