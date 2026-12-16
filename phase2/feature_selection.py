# Dimensionality reduction by feature selection, put on top of the phase 1
# random forest and gradient boosting.
#
# Idea: use the forest's own out of bag rows as a free validation set. For each
# original column (Mjob, absences, ...) shuffle it on the OOB rows and see how
# much the OOB AUC drops. One-hot columns that came from the same original
# column are shuffled together, otherwise "Mjob" would be split into five weak
# pieces that each look useless. Any column whose shuffling doesn't hurt is dropped.
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .common import SEED, compare, cv_splits, fit_rf, gb_proba, load_full, oob_proba, rf_proba, score


def column_groups(pre, raw_columns):
    # mapping each original column to positions of columns after ohe, e.g. Mjob -> Mjob_at_home, Mjob_health, ...
    names = list(pre.get_feature_names_out())
    return {raw: [i for i, n in enumerate(names) if n == raw or n.startswith(raw + "_")]
            for raw in raw_columns}


def oob_importance(forest, Xm, y, groups, shuffles=5, seed=SEED):
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, oob_proba(forest, Xm))
    importance = {}
    for name, cols in groups.items():
        drops = []
        for _ in range(shuffles):
            shuffled = Xm.copy()
            shuffled[:, cols] = Xm[rng.permutation(len(Xm))][:, cols]
            drops.append(base - roc_auc_score(y, oob_proba(forest, shuffled)))
        importance[name] = np.mean(drops)
    return pd.Series(importance).sort_values(ascending=False)


def select_columns(X_train, y_train, pre=None, forest=None):
    if forest is None:
        pre, forest = fit_rf(X_train, y_train)
    importance = oob_importance(forest, pre.transform(X_train), y_train,
                                column_groups(pre, X_train.columns))
    return list(importance[importance > 0].index), importance


def run(X, y, splits):
    rows, kept = [], []
    for k, (tr, te) in enumerate(splits):
        X_train, X_test, y_train, y_test = X.iloc[tr], X.iloc[te], y[tr], y[te]
        pre, forest = fit_rf(X_train, y_train)
        cols, _ = select_columns(X_train, y_train, pre, forest)  # picked on the training fold only
        kept.append(cols)
        pre_small, forest_small = fit_rf(X_train[cols], y_train)
        rows += [
            {"model": "RF (phase 1)", "fold": k, **score(y_test, rf_proba(pre, forest, X_test))},
            {"model": "RF + selection", "fold": k, **score(y_test, rf_proba(pre_small, forest_small, X_test[cols]))},
            {"model": "GB (phase 1)", "fold": k, **score(y_test, gb_proba(X_train, y_train, X_test))},
            {"model": "GB + selection", "fold": k, **score(y_test, gb_proba(X_train[cols], y_train, X_test[cols]))},
        ]
        print(f"  fold {k + 1}/{len(splits)}: kept {len(cols)} of {X.shape[1]} columns")
    share = pd.Series([c for cols in kept for c in cols]).value_counts() / len(splits)
    share = share.reindex(X.columns, fill_value=0).sort_values(ascending=False)
    return pd.DataFrame(rows), share.rename("share_of_folds_kept")


if __name__ == "__main__":
    X, y, _ = load_full()
    folds, share = run(X, y, cv_splits(y))
    print(compare(folds, [("RF + selection", "RF (phase 1)"), ("GB + selection", "GB (phase 1)")]).to_string())
    print(share.round(2).to_string())
