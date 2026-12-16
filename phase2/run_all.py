
# command to run this:  python -m phase2.run_all
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

from . import bayes_net, feature_selection, stacking, transformer
from .common import RESULTS, compare, cv_splits, load_full, summarize

BLUE, GRAY = "#257de0", "#a3a3a3"
PHASE_1 = ["RF (phase 1)", "GB (phase 1)"]

# (new, old): what each phase 2 addition is judged against
ADDITIONS = [
    ("RF + selection", "RF (phase 1)"),
    ("GB + selection", "GB (phase 1)"),
    ("Bayes net (25 graphs)", "Naive Bayes"),
    ("Bayes net (25 graphs)", "Bayes net (1 graph)"),
    ("Bayes net (25 graphs)", "GB (phase 1)"),
    ("Stacking (RF + GB + Bayes net)", "RF (phase 1)"),
    ("Stacking (RF + GB + Bayes net)", "GB (phase 1)"),
    ("Transformer + grade head", "Transformer"),
    ("Transformer + grade head", "GB (phase 1)"),
]


def bar_chart(values, title, xlabel, filename):
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(values) + 1.2))
    ax.barh(values.index[::-1], values.values[::-1], height=0.6, color=BLUE)
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel(xlabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(RESULTS / filename, dpi=200)
    plt.close(fig)


def auc_dot_plot(summary):
    # dots instead of bars: AUC differences are a few hundredths, and 0.5 (a coin
    # flip) is the natural left edge, not 0
    order = summary.sort_values("auc_mean")
    fig, ax = plt.subplots(figsize=(7, 0.36 * len(order) + 1.2))
    for i, (name, row) in enumerate(order.iterrows()):
        color = GRAY if name in PHASE_1 else BLUE
        ax.plot([row.auc_mean - row.auc_std, row.auc_mean + row.auc_std], [i, i], color=color, lw=2, alpha=0.4)
        ax.plot(row.auc_mean, i, "o", color=color, ms=8)
        ax.text(row.auc_mean + row.auc_std + 0.005, i, f"{row.auc_mean:.3f}", va="center", fontsize=9)
    ax.set_yticks(range(len(order)), order.index)
    ax.set_xlim(0.5, 0.82)
    ax.set_xlabel("test ROC-AUC (dot = mean of 15 folds, line = 1 std)")
    ax.set_title("Every model on the same 15 folds", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6")
    ax.set_axisbelow(True)
    ax.legend(handles=[Patch(color=GRAY, label="phase 1"), Patch(color=BLUE, label="phase 2")],
              frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS / "auc_by_model.png", dpi=200)
    plt.close(fig)


def make_figures(summary, kept, links, attention):
    auc_dot_plot(summary)
    bar_chart(kept, "How often each column survived OOB feature selection", "share of the 15 training folds",
              "kept_columns.png")
    # which variables sit right next to at_risk, and how sure we are about it
    near = links[links.link.str.contains("at_risk") & (links.share_of_graphs >= 0.02)].copy()
    near.index = near.link.str.replace("at_risk", "").str.strip(" -")
    bar_chart(near.share_of_graphs, "Direct neighbours of at_risk in 200 bootstrap Bayes nets",
              "share of graphs with a direct link to at_risk", "at_risk_neighbours.png")
    bar_chart(attention.head(15), "Where the transformer's [CLS] token looks (last layer)",
              "average attention weight", "transformer_attention.png")


def main():
    start = time.time()
    RESULTS.mkdir(exist_ok=True)
    X, y, grade = load_full()
    splits = cv_splits(y)
    print(f"{len(y)} students, {y.mean():.0%} at risk, {len(splits)} CV folds\n")

    print("1/4 feature selection")
    fs, kept = feature_selection.run(X, y, splits)
    print("2/4 Bayes net structure learning")
    bn, links = bayes_net.run(X, y, splits)
    print("3/4 stacking")
    st, weights = stacking.run(X, y, splits)
    print("4/4 transformer")
    tf, attention = transformer.run(X, y, grade, splits)

    folds = pd.concat([fs, bn, st, tf], ignore_index=True)
    summary = summarize(folds)
    additions = compare(folds, ADDITIONS)

    folds.to_csv(RESULTS / "fold_scores.csv", index=False)
    summary.to_csv(RESULTS / "summary.csv")
    additions.to_csv(RESULTS / "additions.csv", index=False)
    kept.to_csv(RESULTS / "kept_columns.csv")
    links.to_csv(RESULTS / "bayes_net_links.csv", index=False)
    weights.to_csv(RESULTS / "stacking_weights.csv", index=False)
    attention.to_csv(RESULTS / "transformer_attention.csv")
    make_figures(summary, kept, links, attention)

    pd.set_option("display.width", 200)
    print("\nAll models (mean and std over folds):\n", summary.to_string())
    print("\nWhat each addition did:\n", additions.to_string(index=False))
    print("\nStacking weights (mean over folds):\n", weights.mean().round(2).to_string())
    print(f"\nDone in {time.time() - start:.0f}s, everything saved to {RESULTS}")


if __name__ == "__main__":
    main()
