# Our Model learns the structure of a Bayes net from scratch.

# Idea: instead of trusting 1 learned graph, we learn a graph on many bootstrap resamples. How often an edge shows up tells us how sure we can be about it and averaging the predictions of all the graphs gives a smoother P(at_risk).

# For search we go with greedy hill climbing algo (adding, deleting, reversing 1 edge at a time)
# scored with BIC
# We can also see that arrows can not point back in time, so nothing can cause a student's age, sex or parents' jobs.

import numpy as np
import pandas as pd

from .common import SEED, compare, cv_splits, load_full, score

TIERS = [
    # student can't change features
    ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
     "Mjob", "Fjob", "reason", "guardian",  "traveltime", "nursery", "internet"],
    # support, plans and past history features
    ["schoolsup", "famsup", "paid", "higher", "famrel", "failures"],
    # current habits and outcome features
    ["studytime", "activities", "romantic", "freetime", "goout", "Dalc", "Walc",
     "health", "absences", "at_risk"],
]


def discretize(X, y):
    # discretizing or binning into feature gorups
    d = pd.DataFrame(index=X.index)
    for col in X.columns:
        v = X[col]
        if col == "age":
            d[col] = v.clip(15, 19) - 15                      # 15, 16, 17, 18, 19+
        elif col == "absences":
            d[col] = pd.cut(v, [-1, 0, 4, 10, np.inf], labels=False)  # 0, 1-4, 5-10, 11+
        elif col == "failures":
            d[col] = v.clip(0, 2)                             # 0, 1, 2+
        elif col in ("Medu", "Fedu", "Dalc"):
            d[col] = v.clip(1, 4) - 1                         # merge the tiny end groups
        elif pd.api.types.is_numeric_dtype(v):
            d[col] = v - 1                                    # the rest are 1-4 or 1-5 scales
        else:
            d[col] = pd.Categorical(v).codes                  # yes/no, school, jobs, ...
    d["at_risk"] = y
    return d.astype(int)


def family_score(D, cards, child, parents):
    # BIC for 1 node is log likelihood of the child given its parents - (log N / 2) per free parameter. 
    # BIC is a sum of these, so a move only needs the families it touches to be rescored
    n = len(D)
    if parents:
        config = np.ravel_multi_index(D[:, parents].T, [cards[p] for p in parents])
        q = int(np.prod([cards[p] for p in parents]))
    else:
        config, q = np.zeros(n, dtype=int), 1
    r = cards[child]
    counts = np.bincount(config * r + D[:, child], minlength=q * r).reshape(q, r)
    totals = np.repeat(counts.sum(axis=1, keepdims=True), r, axis=1)
    seen = counts > 0
    loglik = np.sum(counts[seen] * np.log(counts[seen] / totals[seen]))
    return loglik - 0.5 * np.log(n) * q * (r - 1)


def reaches(parents, start, goal):
    # is there a directed path start -> intermediate nodes -> goal? walk up from goal
    stack, seen = [goal], set()
    while stack:
        node = stack.pop()
        if node == start:
            return True
        if node not in seen:
            seen.add(node)
            stack.extend(parents[node])
    return False


def hill_climb(D, cards, tier, max_parents=3):
    m = D.shape[1]
    parents = [[] for _ in range(m)]
    cache = {}

    def fs(child, pa):
        key = (child, tuple(sorted(pa)))
        if key not in cache:
            cache[key] = family_score(D, cards, child, sorted(pa))
        return cache[key]

    while True:
        best_gain, best_move = 1e-6, None
        for a in range(m):
            for b in range(m):
                if a == b:
                    continue
                if a in parents[b]:
                    without = [p for p in parents[b] if p != a]
                    gain = fs(b, without) - fs(b, parents[b])
                    if gain > best_gain:
                        best_gain, best_move = gain, ("delete", a, b)
                    # reverse a -> b into b -> a
                    if tier[b] <= tier[a] and len(parents[a]) < max_parents:
                        trial = list(parents)
                        trial[b] = without
                        if not reaches(trial, a, b):
                            gain += fs(a, parents[a] + [b]) - fs(a, parents[a])
                            if gain > best_gain:
                                best_gain, best_move = gain, ("reverse", a, b)
                elif b not in parents[a] and tier[a] <= tier[b] and len(parents[b]) < max_parents:
                    if not reaches(parents, b, a):
                        gain = fs(b, parents[b] + [a]) - fs(b, parents[b])
                        if gain > best_gain:
                            best_gain, best_move = gain, ("add", a, b)
        if best_move is None:
            return parents
        move, a, b = best_move
        if move in ("delete", "reverse"):
            parents[b] = [p for p in parents[b] if p != a]
        if move == "add":
            parents[b] = parents[b] + [a]
        if move == "reverse":
            parents[a] = parents[a] + [b]


class BayesNet:
    def __init__(self, names, cards, max_parents=3, alpha=1.0, naive=False):
        self.names, self.cards = list(names), np.asarray(cards)
        self.target = self.names.index("at_risk")
        self.max_parents, self.alpha, self.naive = max_parents, alpha, naive
        where = {name: t for t, group in enumerate(TIERS) for name in group}
        self.tier = [where[name] for name in self.names]

    def fit(self, D):
        if self.naive:
            # naive Bayes is bayes net with a fixed structure: at_risk -> everything
            self.parents = [[] if i == self.target else [self.target] for i in range(len(self.names))]
        else:
            self.parents = hill_climb(D, self.cards, self.tier, self.max_parents)
        # CPTs with alpha pseudo counts so that a parent combination never seen in training still gets a sane distribution
        self.cpts = []
        for child, pa in enumerate(self.parents):
            q = int(np.prod([self.cards[p] for p in pa])) if pa else 1
            r = self.cards[child]
            counts = np.bincount(self._config(D, pa) * r + D[:, child], minlength=q * r).reshape(q, r)
            counts = counts + self.alpha
            self.cpts.append(counts / counts.sum(axis=1, keepdims=True))
        return self

    def _config(self, D, pa):
        if not pa:
            return np.zeros(len(D), dtype=int)
        return np.ravel_multi_index(D[:, pa].T, [self.cards[p] for p in pa])

    def predict_proba(self, D):
        # P(at_risk | everything else) only depends on our target's Markov blanket: its own CPT and the CPTs of its children.
        t = self.target
        family = [t] + [c for c, pa in enumerate(self.parents) if t in pa]
        logp = np.zeros((len(D), self.cards[t]))
        for value in range(self.cards[t]):
            Dv = D.copy()
            Dv[:, t] = value
            for node in family:
                logp[:, value] += np.log(self.cpts[node][self._config(Dv, self.parents[node]), Dv[:, node]])
        logp -= logp.max(axis=1, keepdims=True)
        p = np.exp(logp)
        return (p / p.sum(axis=1, keepdims=True))[:, 1]

    def edges(self):
        return [(self.names[p], self.names[c]) for c, pa in enumerate(self.parents) for p in pa]


def fit_bagged(D, names, cards, n_nets=25, seed=SEED):
    rng = np.random.default_rng(seed)
    nets = []
    for _ in range(n_nets):
        rows = rng.integers(0, len(D), size=len(D))
        nets.append(BayesNet(names, cards).fit(D[rows]))
    return nets


def bagged_proba(nets, D):
    # rough way of integrating out structure uncertainty
    return np.mean([net.predict_proba(D) for net in nets], axis=0)


def edge_confidence(nets):
    # NOTE: an edge and its reverse count as same link, since BIC often can't tell the direction apart, both graphs explain the data equally well
    counts = {}
    for net in nets:
        for a, b in net.edges():
            key = tuple(sorted((a, b)))
            counts[key] = counts.get(key, 0) + 1
    rows = [{"link": f"{a} - {b}", "share_of_graphs": c / len(nets)} for (a, b), c in counts.items()]
    return pd.DataFrame(rows).sort_values("share_of_graphs", ascending=False).reset_index(drop=True)


def encode(X, y):
    Dd = discretize(X, y)
    D = Dd.to_numpy()
    return D, list(Dd.columns), D.max(axis=0) + 1


def run(X, y, splits):
    D, names, cards = encode(X, y)
    rows = []
    for k, (tr, te) in enumerate(splits):
        # these are honest probabilities (not class balanced like the trees), so a student is flagged when their risk is above the training base rate
        cut = y[tr].mean()
        naive = BayesNet(names, cards, naive=True).fit(D[tr])
        single = BayesNet(names, cards).fit(D[tr])
        nets = fit_bagged(D[tr], names, cards)
        rows += [
            {"model": "Naive Bayes", "fold": k, **score(y[te], naive.predict_proba(D[te]), cut)},
            {"model": "Bayes net (1 graph)", "fold": k, **score(y[te], single.predict_proba(D[te]), cut)},
            {"model": "Bayes net (25 graphs)", "fold": k, **score(y[te], bagged_proba(nets, D[te]), cut)},
        ]
    # 200 bootstrap graphs structure uncertainty
    nets = fit_bagged(D, names, cards, n_nets=200)
    return pd.DataFrame(rows), edge_confidence(nets)


if __name__ == "__main__":
    X, y, _ = load_full()
    folds, links = run(X, y, cv_splits(y))
    print(compare(folds, [("Bayes net (25 graphs)", "Naive Bayes"),
                          ("Bayes net (25 graphs)", "Bayes net (1 graph)")]).to_string())
    print(links.head(20).to_string())
