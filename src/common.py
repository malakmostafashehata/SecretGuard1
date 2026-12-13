"""Shared constants and helpers used by all modelling scripts."""
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score)

FEATURES = ["log_length", "entropy", "digit_ratio", "uppercase_ratio",
            "special_char_ratio", "character_diversity"]
RANDOM_STATE = 42


def default_models():
    """Baseline (untuned) models."""
    return {
        "Naive Bayes": Pipeline([("scaler", StandardScaler()),
                                 ("clf", GaussianNB())]),
        "Decision Tree": DecisionTreeClassifier(max_depth=5,
                                                random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10,
                                                random_state=RANDOM_STATE,
                                                n_jobs=-1),
    }


def tuning_setup():
    """(estimator, parameter grid) for every model - all tuned the same way."""
    return {
        "Naive Bayes": (
            Pipeline([("scaler", StandardScaler()), ("clf", GaussianNB())]),
            {"clf__var_smoothing": [1e-12, 1e-9, 1e-6, 1e-3, 1e-2, 1e-1]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {"max_depth": [3, 5, 7, 10, 15, None],
             "min_samples_split": [2, 5, 10],
             "min_samples_leaf": [1, 2, 5],
             "criterion": ["gini", "entropy"]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            {"n_estimators": [100, 200],
             "max_depth": [5, 10, 15, None],
             "min_samples_split": [2, 5],
             "min_samples_leaf": [1, 2]},
        ),
    }


def metrics(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
    }


def load_train_val():
    train = pd.read_csv("data/processed/train.csv")
    val = pd.read_csv("data/processed/validation.csv")
    return train, val
