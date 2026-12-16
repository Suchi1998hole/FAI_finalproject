# Transformer: a small transformer for one row of tabular data.

# Method 1: treat each student as a "sentence" of 30 words, 1 word per column.
# The word is (column, value) pair, e.g. "failures=1" or "goout=4" and gets its own learned vector. Self attention lets every column look at every other
# column, and a [CLS] token collects it all into one at_risk score. It uses the
# same discretized columns as Bayes net, so both models see same input.

# Method 2: at_risk is just "final grade < 10", which throws away a lot. 
# exmaple: A student with a 9 and one with a 0 get the same label. 
# So the network gets a secondsmall head that also predicts the final grade while training. The grade is only ever a training target, never an input, and test students' grades are
# never touched, so there's no leakage. 
import pandas as pd
import torch
import numpy as np

from sklearn.model_selection import train_test_split
from torch import nn

from .bayes_net import encode
from .common import compare, cv_splits, load_full, score

torch.set_num_threads(1)  # small model, and one thread keeps runs repeatable
SEEDS = (0, 1, 2)


class Block(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))

    def forward(self, h):
        x = self.norm1(h)
        out, weights = self.attn(x, x, x, need_weights=True)
        h = h + out
        return h + self.ff(self.norm2(h)), weights


class TabTransformer(nn.Module):
    def __init__(self, cards, d=16, heads=2, layers=2, dropout=0.2):
        super().__init__()
        # one big lookup table; offsets make "goout=4" and "health=4" different rows
        self.register_buffer("offsets", torch.tensor(np.r_[0, np.cumsum(cards)[:-1]], dtype=torch.long))
        self.embed = nn.Embedding(int(np.sum(cards)), d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(layers)])
        self.risk_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.grade_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, x):
        h = torch.cat([self.cls.expand(len(x), -1, -1), self.embed(x + self.offsets)], dim=1)
        for block in self.blocks:
            h, weights = block(h)
        self.cls_attention = weights[:, 0, 1:]  # how much [CLS] looked at each column, last layer
        return self.risk_head(h[:, 0]).squeeze(-1), self.grade_head(h[:, 0]).squeeze(-1)


def fit_transformer(D, y, grade, cards, seed=0, grade_weight=30.0, epochs=200, patience=25, batch=32):
    torch.manual_seed(seed)
    # hold out 20% of the training fold to decide when to stop
    tr, va = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed)
    X_tr, X_va = torch.tensor(D[tr]), torch.tensor(D[va])
    y_tr, y_va = torch.tensor(y[tr], dtype=torch.float32), torch.tensor(y[va], dtype=torch.float32)
    g_tr = torch.tensor(grade[tr] / 20.0, dtype=torch.float32)  # grade scaled to 0..1

    model = TabTransformer(cards)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    # only 1 in 3 students is at risk, so missing 1 of them costs about twice
    bce = nn.BCEWithLogitsLoss(pos_weight=(y_tr == 0).sum() / (y_tr == 1).sum())

    best, best_state, waited = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(y_tr)).split(batch):
            opt.zero_grad()
            risk, g = model(X_tr[idx])
            # the grade error is tiny on a 0..1 scale
            loss = bce(risk, y_tr[idx]) + grade_weight * ((g - g_tr[idx]) ** 2).mean()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = bce(model(X_va)[0], y_va).item()  # early stopping only looks at at_risk
        if val < best:
            best, best_state, waited = val, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval()


def transformer_proba(models, D):
    with torch.no_grad():
        return np.mean([torch.sigmoid(m(torch.tensor(D))[0]).numpy() for m in models], axis=0)


def cls_attention(models, D):
    with torch.no_grad():
        out = []
        for m in models:
            m(torch.tensor(D))
            out.append(m.cls_attention.mean(dim=0).numpy())
    return np.mean(out, axis=0)


def run(X, y, grade, splits):
    D, names, cards = encode(X, y)
    D, names, cards = D[:, :-1], names[:-1], cards[:-1]  # drop the at_risk column, it's the label
    rows, attention = [], []
    for k, (tr, te) in enumerate(splits):
        plain = [fit_transformer(D[tr], y[tr], grade[tr], cards, s, grade_weight=0.0) for s in SEEDS]
        multi = [fit_transformer(D[tr], y[tr], grade[tr], cards, s) for s in SEEDS]
        rows += [
            {"model": "Transformer", "fold": k, **score(y[te], transformer_proba(plain, D[te]))},
            {"model": "Transformer + grade head", "fold": k, **score(y[te], transformer_proba(multi, D[te]))},
        ]
        attention.append(cls_attention(multi, D[te]))
        print(f"  fold {k + 1}/{len(splits)} done")
    attention = pd.Series(np.mean(attention, axis=0), index=names, name="cls_attention")
    return pd.DataFrame(rows), attention.sort_values(ascending=False)


if __name__ == "__main__":
    X, y, grade = load_full()
    folds, attention = run(X, y, grade, cv_splits(y))
    print(compare(folds, [("Transformer + grade head", "Transformer")]).to_string())
    print(attention.round(3).head(10).to_string())
