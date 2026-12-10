# student_project/student_project.py
"""
Student starter (broken by design) for CS4100/5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

TARGET = "at_risk"
LEAKAGE_COLUMNS = ("G1", "G2", "G3", TARGET)
REPO_ROOT = Path(__file__).resolve().parents[1]

# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    NOTE TO STUDENTS: Implement this to read CSV using the correct separator
    (UCI full dataset uses ';'). If you don't have the full dataset locally,
    run the provided generator script to create the mini CSV.

    Currently this function is left as a TODO for you to implement.
    """
    # Helpful explicit error rather than returning None
    # Students should implement the loading logic described above.
    if path is None:
        path = os.environ.get("STUDENT_DATA_PATH")
    candidates = [path] if path else [
        "student-mat-mini.csv",
        "datasets/student-mat-mini.csv",
        "datasets/student-mat.csv",
        "student-mat.csv",
    ]
    for candidate in candidates:
        for folder in (Path.cwd(), REPO_ROOT):
            file = folder / candidate
            if file.is_file():
                with open(file, encoding="utf-8-sig") as fh:
                    header = fh.readline()
                sep = ";" if header.count(";") > header.count(",") else ","
                df = pd.read_csv(file, sep=sep, encoding="utf-8-sig")
                df.columns = df.columns.str.strip()
                return df
    raise FileNotFoundError(f"Dataset not found. Looked for: {candidates}")


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}

    TODO: implement using load_data().
    """
    df = load_data()
    return {
        "mean_G3": float(df["G3"].mean()),
        "median_absences": float(df["absences"].median()),
        "at_risk_rate": float((df["G3"] < 10).mean()),
    }


def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.

    TODO: implement using load_data().
    """
    return load_data().corr(numeric_only=True)


def _feature_columns(X, numeric):
    X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    picked = []
    for i, col in enumerate(X.columns):
        if str(col) in LEAKAGE_COLUMNS:
            continue
        column = X.iloc[:, i]
        is_number = is_numeric_dtype(column) and not is_bool_dtype(column)
        if is_number == numeric:
            picked.append(i)
    return picked


def _numeric_columns(X):
    return _feature_columns(X, numeric=True)


def _categorical_columns(X):
    return _feature_columns(X, numeric=False)


def build_preprocessor():
    """
    Unfitted ColumnTransformer:
      numeric columns:     median imputation -> min-max scaling to [0, 1]
      categorical columns: most-frequent imputation -> one-hot encoding
                           (yes/no style columns become a single 0/1 column)
      G1, G2, G3, at_risk: dropped
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", MinMaxScaler(clip=True)),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [("numeric", numeric, _numeric_columns),
         ("categorical", categorical, _categorical_columns)],
        verbose_feature_names_out=False,
    )


def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
    data = df.copy()
    data["G3"] = pd.to_numeric(data["G3"], errors="coerce")
    data = data[data["G3"].notna()]
    y = (data["G3"] < 10).astype(int)
    X = data.drop(columns=[c for c in LEAKAGE_COLUMNS if c in data.columns])

    preprocessor = build_preprocessor()
    processed = pd.DataFrame(
        preprocessor.fit_transform(X),
        columns=preprocessor.get_feature_names_out(),
        index=X.index,
    )
    processed[TARGET] = y.to_numpy()
    return processed


# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - Must return a fitted sklearn-like pipeline with .predict() and preferably .predict_proba()
    - Tests expect a named step "preprocessor" to exist (if you return a Pipeline)

    Fixes vs. the starter: the pipeline now has the "preprocessor" step, is
    actually fitted, uses a fixed random_state, and weights the two classes
    equally (only about 1 student in 3 is at risk).

    TODO: implement. The starter returns an unfitted pipeline / raises if sklearn is missing.
    """
    try:
        from sklearn.pipeline import Pipeline
        from sklearn.ensemble import GradientBoostingClassifier
    except Exception:
        raise NotImplementedError("sklearn not available in the environment; install dependencies.")

    # Intentionally bare-bones pipeline (not fitted) so students must build preprocessor + fit
    model = Pipeline([("classifier", GradientBoostingClassifier())])
    # The correct implementation should construct and include a named "preprocessor"
    # and call model.fit(X_train, y_train) before returning.
    if X_train is None or y_train is None:
        raise ValueError("train_gb_pipeline needs X_train and y_train.")
    X = X_train if isinstance(X_train, pd.DataFrame) else pd.DataFrame(X_train)
    y = np.asarray(y_train).ravel()

    model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=2, subsample=0.8, random_state=42,
        )),
    ])
    model.fit(X, y, classifier__sample_weight=balanced_weights(y))
    return model


def balanced_weights(y):
    """Row weights n / (n_classes * class_count), so every class has the same total weight."""
    _, idx, counts = np.unique(np.asarray(y).ravel(), return_inverse=True, return_counts=True)
    return len(idx) / (len(counts) * counts[idx])


# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
def _to_matrix(X):
    """2-D float array. The trees need numeric input without missing values."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or np.isnan(X).any():
        raise ValueError("X must be 2-D, numeric and without missing values (run preprocess_data first).")
    return X


class DecisionTree:
    def __init__(self, max_depth=None, min_samples_leaf=1, max_features=None,
                 class_weight=None, random_state=None):
        """
        Simple DecisionTree skeleton. Students may implement any reasonable tree
        representation (tuple/dict/class with 'predict' method).

        Simple DecisionTree (CART with Gini impurity). Each node is a dict:
          leaf:  {"value": class probabilities}
          split: {"value": ..., "feature": j, "threshold": t, "left": node, "right": node}
        Rows with X[:, j] <= t go left.

        max_features: features tried at each split (None = all, "sqrt", or an int)
        class_weight: None, or "balanced" to weight classes inversely to their frequency
        """
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.class_weight = class_weight
        self.random_state = random_state
        self.tree = None

    def fit(self, X, y):
        """Student: implement recursive split building and store in self.tree

        Recursive split building; the root node is stored in self.tree.
        """
        X = _to_matrix(X)
        self.classes_, y = np.unique(np.asarray(y).ravel(), return_inverse=True)  # labels -> 0..K-1
        w = balanced_weights(y) if self.class_weight == "balanced" else np.ones(len(y))

        n_features = X.shape[1]
        if self.max_features is None:
            self._k = n_features
        elif self.max_features == "sqrt":
            self._k = max(1, int(np.sqrt(n_features)))
        else:
            self._k = min(n_features, max(1, int(self.max_features)))
        self._rng = np.random.default_rng(self.random_state)

        self.tree = self._grow(X, y, w, depth=0)
        return self

    def _grow(self, X, y, w, depth):
        """Make a node for these rows, then split it in two and recurse (unless we should stop)."""
        counts = np.bincount(y, weights=w, minlength=len(self.classes_))
        node = {"value": counts / counts.sum()}
        if (self.max_depth is not None and depth >= self.max_depth) or np.count_nonzero(counts) <= 1:
            return node
        split = self._best_split(X, y, w, counts)
        if split is None:
            return node
        feature, threshold = split
        left = X[:, feature] <= threshold
        node.update(
            feature=feature,
            threshold=threshold,
            left=self._grow(X[left], y[left], w[left], depth + 1),
            right=self._grow(X[~left], y[~left], w[~left], depth + 1),
        )
        return node

    def _best_split(self, X, y, w, counts):
        """
        Best (feature, threshold) by weighted Gini impurity, or None if nothing beats the parent.
        Features are tried in random order until self._k features that can be split were scored.
        """
        n, total = len(y), counts.sum()
        best_score = 1.0 - np.sum((counts / total) ** 2) - 1e-12
        best = None

        onehot = np.zeros((n, len(self.classes_)))
        onehot[np.arange(n), y] = w
        n_left = np.arange(1, n)
        tried = 0
        for feature in self._rng.permutation(X.shape[1]):
            order = np.argsort(X[:, feature], kind="mergesort")
            xs = X[order, feature]
            ok = (xs[:-1] < xs[1:]) & (n_left >= self.min_samples_leaf) & (n - n_left >= self.min_samples_leaf)
            if not ok.any():
                continue
            tried += 1

            left = np.cumsum(onehot[order], axis=0)[:-1]
            right = counts - left
            score = 1.0 - (np.sum(left ** 2, axis=1) / left.sum(axis=1)
                           + np.sum(right ** 2, axis=1) / right.sum(axis=1)) / total
            score[~ok] = np.inf
            i = int(np.argmin(score))
            if score[i] < best_score:
                best_score = score[i]
                threshold = (xs[i] + xs[i + 1]) / 2
                if threshold >= xs[i + 1]:
                    threshold = xs[i]
                best = (int(feature), float(threshold))
            if tried >= self._k:
                break
        return best

    def predict_proba(self, X):
        """Class probabilities of the leaf each row ends up in (columns follow self.classes_)."""
        if self.tree is None:
            raise RuntimeError("Call fit(X, y) before predicting.")
        rows = _to_matrix(X)
        proba = []
        for row in rows:
            node = self.tree
            while "feature" in node:
                node = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
            proba.append(node["value"])
        return np.array(proba)

    def predict(self, X):
        """Student: implement prediction traversal using self.tree"""
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42,
                 max_features="sqrt", class_weight="balanced"):
        """
        RandomForest skeleton (bagging). Students must implement fit/predict.
        The autograder expects:
         - fit(X, y): populates self.trees (list of DecisionTree instances)
         - predict(X): returns a list/array of labels (same length as X)

        RandomForest (bagging + a random subset of features at every split).
         - fit(X, y): populates self.trees (list of DecisionTree instances), each
           trained on a bootstrap sample of sample_size rows (default: all rows)
         - predict(X): returns an array of labels (same length as X), by majority vote

        max_features and class_weight are passed to every tree. "balanced" stops
        the trees from always answering "not at risk" (about 2 students in 3).
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.max_features = max_features
        self.class_weight = class_weight
        self.trees = []

    def fit(self, X, y):
        """Student: implement bagging + DecisionTree training"""
        X = _to_matrix(X)
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        rng = np.random.default_rng(self.random_state)
        n_draw = len(X) if self.sample_size is None else int(self.sample_size)

        self.trees = []
        self.bootstrap_indices_ = []
        for _ in range(self.n_estimators):
            rows = rng.integers(0, len(X), size=n_draw)
            tree = DecisionTree(
                max_depth=self.max_depth,
                max_features=self.max_features,
                class_weight=self.class_weight,
                random_state=int(rng.integers(2**31 - 1)),
            )
            self.trees.append(tree.fit(X[rows], y[rows]))
            self.bootstrap_indices_.append(rows)
        return self

    def predict(self, X):
        """Student: implement majority-vote across self.trees"""
        proba = self.predict_proba(X)
        votes = np.array([tree.predict(X) for tree in self.trees]).T
        predictions = []
        for i, row_votes in enumerate(votes):
            tally = Counter(row_votes.tolist())
            top = max(tally.values())
            tied = [label for label, count in tally.items() if count == top]
            predictions.append(max(tied, key=lambda label: proba[i, np.searchsorted(self.classes_, label)]))
        return np.array(predictions)

    def predict_proba(self, X):
        """Average of the trees' class probabilities (gives the scores for ROC-AUC)."""
        if not self.trees:
            raise RuntimeError("Call fit(X, y) before predicting.")
        proba = np.zeros((len(X), len(self.classes_)))
        for tree in self.trees:
            proba[:, np.searchsorted(self.classes_, tree.classes_)] += tree.predict_proba(X)
        return proba / len(self.trees)