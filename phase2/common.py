# I wrote this file since it has a generic template that all our phase2 code shares: 1.loading data, 2.CV folds, 3.scoring
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from student_project.student_project import RandomForest, build_preprocessor, load_data, train_gb_pipeline

warnings.filterwarnings("ignore")

SEED = 42
RESULTS = Path(__file__).resolve().parents[1] / "results"
RF_SETTINGS = dict(n_estimators=100, max_depth=8, random_state=SEED)


def load_full():
    # loading full dataset
    df = load_data("datasets/student-mat.csv")
    grade = pd.to_numeric(df["G3"]).to_numpy()
    y = (grade < 10).astype(int)
    X = df.drop(columns=["G1", "G2", "G3"]).reset_index(drop=True)
    return X, y, grade


def cv_splits(y, repeats=3):
    # 5 fold CV repeated 3 times = 15 train/test splits. Every code will use these exact splits so the comparisons are paired fold by fold.
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=SEED)
    return list(cv.split(np.zeros(len(y)), y))


def score(y_true, proba, threshold=0.5):
    return {
        "f1": f1_score(y_true, proba >= threshold, zero_division=0),
        "auc": roc_auc_score(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
    }


def summarize(folds):
    table = folds.groupby("model", sort=False)[["auc", "f1", "brier"]].agg(["mean", "std"])
    table.columns = [f"{m}_{s}" for m, s in table.columns]
    return table.round(3)


def compare(folds, pairs):
    # For each pair: average scores and on how many of folds the new model was better. Here wins matter more than the mean
    rows = []
    for new, old in pairs:
        a = folds[folds.model == new].set_index("fold")
        b = folds[folds.model == old].set_index("fold")
        row = {"new": new, "compared_to": old}
        for metric in ["auc", "f1"]:
            row[f"{metric}_old"] = round(b[metric].mean(), 3)
            row[f"{metric}_new"] = round(a[metric].mean(), 3)
            row[f"{metric}_wins"] = f"{int((a[metric] > b[metric]).sum())}/{len(a)}"
        rows.append(row)
    return pd.DataFrame(rows)


def fit_rf(X_train, y_train):
    pre = build_preprocessor().fit(X_train)
    forest = RandomForest(**RF_SETTINGS).fit(pre.transform(X_train), y_train)
    return pre, forest


def rf_proba(pre, forest, X):
    return forest.predict_proba(pre.transform(X))[:, 1]


def gb_proba(X_train, y_train, X_test):
    return train_gb_pipeline(X_train, y_train).predict_proba(X_test)[:, 1]


def oob_proba(forest, X):
    total, count = np.zeros(len(X)), np.zeros(len(X))
    for tree, rows in zip(forest.trees, forest.bootstrap_indices_):
        out = np.ones(len(X), dtype=bool)
        out[rows] = False
        if out.any():
            p = tree.predict_proba(X[out])
            total[out] += p[:, 1] if len(tree.classes_) == 2 else float(tree.classes_[0] == 1)
            count[out] += 1
    return total / np.maximum(count, 1)
