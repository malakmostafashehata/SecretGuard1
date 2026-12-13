"""Hyper-parameter tuning for ALL three models with the same protocol:
5-fold stratified cross-validation on the TRAINING set, optimising F1.
The best configuration is then checked on the VALIDATION set.
The test set is never used here."""
import json
import os
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import confusion_matrix
from common import (FEATURES, RANDOM_STATE, tuning_setup, metrics,
                    load_train_val)

train, val = load_train_val()
X_train, y_train = train[FEATURES], train["label"]
X_val, y_val = val[FEATURES], val["label"]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
os.makedirs("results", exist_ok=True)

best_params, rows = {}, []
for name, (estimator, grid) in tuning_setup().items():
    print("\n" + "=" * 55 + f"\nTuning {name}\n" + "=" * 55)
    gs = GridSearchCV(estimator, grid, cv=cv, scoring="f1", n_jobs=-1)
    gs.fit(X_train, y_train)

    pred = gs.best_estimator_.predict(X_val)
    m = metrics(y_val, pred)
    print("Best params :", gs.best_params_)
    print(f"CV F1 (train): {gs.best_score_:.4f}")
    print("Validation  :", {k: round(v, 4) for k, v in m.items()})
    print("Confusion matrix:\n", confusion_matrix(y_val, pred))

    best_params[name] = gs.best_params_
    rows.append({"Model": name, "CV_F1_train": gs.best_score_, **m,
                 "Best_params": json.dumps(gs.best_params_)})

pd.DataFrame(rows).to_csv("results/tuning_results.csv", index=False)
with open("results/best_params.json", "w") as f:
    json.dump(best_params, f, indent=2)

print("\n=== TUNED MODELS - VALIDATION ===")
print(pd.DataFrame(rows).drop(columns="Best_params").round(4).to_string(index=False))
print("\nSaved: results/tuning_results.csv, results/best_params.json")
