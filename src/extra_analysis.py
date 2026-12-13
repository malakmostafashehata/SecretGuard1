"""
Extra evaluation on the SAME final models (no re-tuning, test set never used
for any choice). Adds what the basic comparison is missing:

  1. A majority-class DummyClassifier as a sanity baseline.
  2. Test results on the full test set AND on a de-duplicated test set
     (the original test split repeats many candidates, mostly look-alikes).
  3. 95% bootstrap confidence intervals for F1.
  4. Paired comparison Random Forest vs Decision Tree (bootstrap on the F1
     difference + exact McNemar test on the per-sample errors).

Outputs: results/extra_dummy_and_dedup.csv, results/extra_significance.txt
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)
from common import FEATURES, RANDOM_STATE, tuning_setup, load_train_val

train, val = load_train_val()
dev = pd.concat([train, val], ignore_index=True)
test = pd.read_csv("data/processed/test_processed.csv")

# candidate strings of the test split (same row order as preprocess.py)
raw = pd.read_csv("data/secret_candidates.csv")
raw_test = raw[raw["split"] == "test"].reset_index(drop=True)
assert len(raw_test) == len(test)
unique_mask = ~raw_test["candidate"].duplicated().values

with open("results/best_params.json") as f:
    best_params = json.load(f)

X_dev, y_dev = dev[FEATURES], dev["label"]
X_test, y = test[FEATURES], test["label"].values

preds, probs = {}, {}
for name, (est, _) in tuning_setup().items():
    model = clone(est).set_params(**best_params[name]).fit(X_dev, y_dev)
    preds[name] = model.predict(X_test)
    probs[name] = model.predict_proba(X_test)[:, 1]
dummy = DummyClassifier(strategy="most_frequent").fit(X_dev, y_dev)
preds["Majority-class (dummy)"] = dummy.predict(X_test)

rows = []
for name, p in preds.items():
    for tag, mk in [("full test", np.ones(len(y), bool)),
                    ("de-duplicated test", unique_mask)]:
        rows.append({
            "Model": name, "Test set": tag, "n": int(mk.sum()),
            "Positive rate": y[mk].mean(),
            "Accuracy": accuracy_score(y[mk], p[mk]),
            "Precision": precision_score(y[mk], p[mk], zero_division=0),
            "Recall": recall_score(y[mk], p[mk], zero_division=0),
            "F1": f1_score(y[mk], p[mk], zero_division=0),
            "ROC_AUC": (roc_auc_score(y[mk], probs[name][mk])
                        if name in probs else np.nan),
        })
table = pd.DataFrame(rows)
table.to_csv("results/extra_dummy_and_dedup.csv", index=False)
print(table.round(3).to_string(index=False))

# ---- bootstrap CIs + paired RF vs DT ----
rng = np.random.default_rng(RANDOM_STATE)
N, B = len(y), 1000
f1s = {n: [] for n in probs}
diff = []
for _ in range(B):
    i = rng.integers(0, N, N)
    for n in probs:
        f1s[n].append(f1_score(y[i], preds[n][i]))
    diff.append(f1s["Random Forest"][-1] - f1s["Decision Tree"][-1])

lines = ["95% bootstrap CI of F1 on the full test set (1000 resamples):"]
for n, v in f1s.items():
    lo, hi = np.percentile(v, [2.5, 97.5])
    lines.append(f"  {n:14s} F1 = {f1_score(y, preds[n]):.3f}  [{lo:.3f}, {hi:.3f}]")
lo, hi = np.percentile(diff, [2.5, 97.5])
lines.append(f"\nRandom Forest - Decision Tree, F1 difference CI: [{lo:.4f}, {hi:.4f}]")

rf_ok = preds["Random Forest"] == y
dt_ok = preds["Decision Tree"] == y
b, c = int((rf_ok & ~dt_ok).sum()), int((~rf_ok & dt_ok).sum())
p = binomtest(min(b, c), b + c, 0.5).pvalue
lines.append(f"McNemar (exact): RF right & DT wrong = {b}, DT right & RF wrong = {c}, p = {p:.3f}")
text = "\n".join(lines)
print("\n" + text)
with open("results/extra_significance.txt", "w") as f:
    f.write(text + "\n")
