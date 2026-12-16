# Ensemble learning: stacking on top of the phase 1 models.

# Base models: phase 1 random forest, phase 1 gradient boosting, Bayes net.
# The Bayes net is a very different kind of model, so its mistakes should not line up with the trees' mistakes, whole point of stacking is that

# LR learns how much to trust each base model. It has to be trained on predictions for rows the base models did NOT see:
#  1. random forest: its OOB predictions
#  2. GB and Bayes net: 5 fold out of fold predictions inside training fold
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .bayes_net import bagged_proba, encode, fit_bagged
from .common import SEED, compare, cv_splits, fit_rf, gb_proba, load_full, oob_proba, rf_proba, score


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def base_predictions(X_train, y_train, D_train, X_test, D_test, names, cards):
    pre, forest = fit_rf(X_train, y_train)
    train = {"rf": oob_proba(forest, pre.transform(X_train)),
             "gb": np.zeros(len(y_train)), "bn": np.zeros(len(y_train))}
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for a, b in inner.split(X_train, y_train):
        train["gb"][b] = gb_proba(X_train.iloc[a], y_train[a], X_train.iloc[b])
        train["bn"][b] = bagged_proba(fit_bagged(D_train[a], names, cards), D_train[b])
    test = {"rf": rf_proba(pre, forest, X_test),
            "gb": gb_proba(X_train, y_train, X_test),
            "bn": bagged_proba(fit_bagged(D_train, names, cards), D_test)}
    return pd.DataFrame(train), pd.DataFrame(test)


def stack(train_meta, y_train, test_meta):
    # 0.5 cutoff, same as phase 1 models
    meta = LogisticRegression(class_weight="balanced").fit(logit(train_meta), y_train)
    weights = dict(zip(train_meta.columns, meta.coef_[0]))
    return meta.predict_proba(logit(test_meta))[:, 1], weights


def run(X, y, splits):
    D, names, cards = encode(X, y)
    rows, weights = [], []
    for k, (tr, te) in enumerate(splits):
        train_meta, test_meta = base_predictions(X.iloc[tr], y[tr], D[tr], X.iloc[te], D[te], names, cards)
        proba, w = stack(train_meta, y[tr], test_meta)
        rows.append({"model": "Stacking (RF + GB + Bayes net)", "fold": k, **score(y[te], proba)})
        weights.append(w)
        print(f"  fold {k + 1}/{len(splits)}: meta weights " + ", ".join(f"{m} {v:.2f}" for m, v in w.items()))
    return pd.DataFrame(rows), pd.DataFrame(weights)


if __name__ == "__main__":
    from .feature_selection import run as run_baselines

    X, y, _ = load_full()
    splits = cv_splits(y)
    folds, weights = run(X, y, splits)
    folds = pd.concat([run_baselines(X, y, splits)[0], folds])
    print(compare(folds, [("Stacking (RF + GB + Bayes net)", "RF (phase 1)"),
                          ("Stacking (RF + GB + Bayes net)", "GB (phase 1)")]).to_string())
    print(weights.describe().round(2).to_string())
