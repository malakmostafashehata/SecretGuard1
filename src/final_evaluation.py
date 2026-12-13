"""
FINAL evaluation (Task 4).

All three models:
  * use their tuned hyper-parameters (results/best_params.json, found with
    cross-validation on the training set only),
  * are re-fitted on train + validation,
  * are evaluated ONCE on the SAME untouched test set.
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import (confusion_matrix, classification_report,
                             roc_auc_score, roc_curve)
from common import FEATURES, tuning_setup, metrics, load_train_val

os.makedirs("results", exist_ok=True)

train, val = load_train_val()
dev = pd.concat([train, val], ignore_index=True)
test = pd.read_csv("data/processed/test_processed.csv")

X_dev, y_dev = dev[FEATURES], dev["label"]
X_test, y_test = test[FEATURES], test["label"]

with open("results/best_params.json") as f:
    best_params = json.load(f)

print("=== FINAL MODEL TRAINING ===")
print("Development samples (train+val):", len(dev))
print("Test samples                   :", len(test))

rows, fitted, cms, probs = [], {}, {}, {}
report_txt = []
for name, (estimator, _) in tuning_setup().items():
    model = clone(estimator).set_params(**best_params[name])
    model.fit(X_dev, y_dev)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    m = metrics(y_test, pred)
    m["ROC_AUC"] = roc_auc_score(y_test, proba)
    rows.append({"Model": name, **m})

    fitted[name], probs[name] = model, proba
    cms[name] = confusion_matrix(y_test, pred)
    report_txt.append(f"===== {name} =====\n"
                      f"{classification_report(y_test, pred, target_names=['Non-Secret','Secret'])}\n")
    test[f"pred_{name}"] = pred

results = pd.DataFrame(rows)
print("\n=== FINAL TEST RESULTS (same test set for all models) ===")
print(results.round(4).to_string(index=False))
results.to_csv("results/final_results.csv", index=False)

with open("results/classification_reports.txt", "w") as f:
    f.write("\n".join(report_txt))

# ---- Validation vs test (distribution-shift discussion) ----
tuned_val = pd.read_csv("results/tuning_results.csv")[
    ["Model", "Accuracy", "Precision", "Recall", "F1"]]
cmp_ = tuned_val.merge(results[["Model", "Accuracy", "Precision", "Recall", "F1"]],
                       on="Model", suffixes=("_val", "_test"))
cmp_.to_csv("results/validation_vs_test.csv", index=False)
print("\n=== VALIDATION vs TEST ===")
print(cmp_.round(4).to_string(index=False))

# ---- Confusion matrices (all models) ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (name, cm) in zip(axes, cms.items()):
    ax.imshow(cm, cmap="Blues")
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks([0, 1], ["Non-Secret", "Secret"])
    ax.set_yticks([0, 1], ["Non-Secret", "Secret"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.tight_layout()
plt.savefig("results/final_confusion_matrices.png", dpi=250)
plt.close()
pd.DataFrame({n: c.ravel() for n, c in cms.items()},
             index=["TN", "FP", "FN", "TP"]).to_csv("results/confusion_matrices.csv")

# ---- ROC curves ----
plt.figure(figsize=(6, 5))
for name, p in probs.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, p):.3f})")
plt.plot([0, 1], [0, 1], "k--", linewidth=0.8)
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("ROC curves on the test set")
plt.legend()
plt.tight_layout()
plt.savefig("results/roc_curves.png", dpi=250)
plt.close()

# ---- Feature importance (tree models) ----
imp = pd.DataFrame({"feature": FEATURES})
for name in ["Decision Tree", "Random Forest"]:
    imp[name] = fitted[name].feature_importances_
imp = imp.sort_values("Random Forest", ascending=False)
imp.to_csv("results/feature_importance.csv", index=False)
print("\n=== FEATURE IMPORTANCE ===")
print(imp.round(4).to_string(index=False))

# ---- Error analysis: where does each model fail? ----
err_rows = []
for name in fitted:
    test["error"] = test[f"pred_{name}"] != test["label"]
    g = (test.groupby(["label", "label_type"])["error"]
             .agg(["size", "sum", "mean"]).reset_index())
    g.columns = ["label", "label_type", "n", "n_errors", "error_rate"]
    g.insert(0, "Model", name)
    err_rows.append(g)
err = pd.concat(err_rows)
err.to_csv("results/error_analysis_by_type.csv", index=False)

rf_err = err[(err.Model == "Random Forest") & (err.n >= 30)]
print("\n=== RANDOM FOREST: hardest categories (n>=30) ===")
print(rf_err.sort_values("error_rate", ascending=False).head(10)
      .round(3).to_string(index=False))

print("\nSaved results to results/")
