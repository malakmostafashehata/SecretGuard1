"""Baseline models with default/hand-picked hyper-parameters, evaluated on the
VALIDATION set only (the test set is never touched here)."""
import os
import pandas as pd
from sklearn.metrics import confusion_matrix
from common import FEATURES, default_models, metrics, load_train_val

train, val = load_train_val()
X_train, y_train = train[FEATURES], train["label"]
X_val, y_val = val[FEATURES], val["label"]

os.makedirs("results", exist_ok=True)
rows = []
for name, model in default_models().items():
    model.fit(X_train, y_train)
    pred = model.predict(X_val)
    m = metrics(y_val, pred)
    print(f"\n{name}\n{m}\nConfusion matrix:\n{confusion_matrix(y_val, pred)}")
    rows.append({"Model": name, **m})

df = pd.DataFrame(rows)
print("\n=== BASELINE (default hyper-parameters) - VALIDATION ===")
print(df.round(4).to_string(index=False))
df.to_csv("results/model_comparison.csv", index=False)
print("Saved: results/model_comparison.csv")
