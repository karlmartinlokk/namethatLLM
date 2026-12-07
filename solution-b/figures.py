"""
Draws the report figures from the saved results (no retraining). Run experiments.py first.

   figures/fig1.pdf  CV balanced accuracy of each rung of the ladder (bar chart, error bar = std over folds)
   figures/fig2.pdf  18x18 row-normalised confusion matrix of the final model (out-of-fold predictions)
   figures/fig3.pdf  learning curve: Open Pool passages added vs CV score (only if learning_curve.csv exists);
                     a point run on fewer than 5 folds is drawn separately and labelled
   figures/fig4.pdf  box plots of two stylometric features per model
PNG copies go to figures/png/ (used in README.md / results.md).

All text is at least 14 pt when a figure is printed at its natural size (the figsize below, in inches):
fig1 11 x 6.5, fig2 15 x 13.5, fig3 10 x 6.5, fig4 16 x 10 - poster size. Scaled down to a report column the
fonts shrink with it, so place them on the poster at (about) that width.

Usage:
   python figures.py [--results-dir results] [--figures-dir figures]
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window needed, works in Docker / on Kaggle
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from common import HERE, N_FOLDS

# Every font at least 14 pt (course requirement), including tick labels.
plt.rcParams.update({"font.size": 14, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 14,
                     "ytick.labelsize": 14, "legend.fontsize": 14, "pdf.fonttype": 42})
BLUE = "#257de0"        # the one colour used for "our result"
DARK_BLUE = "#174e8c"   # the final model
GREY = "#9c9c9c"        # references, not-run and not-kept entries
TEXT = "#191919"

# Ladder rows in the order they appear in fig1, with a readable label each.
LADDER = [
    ("r1_baseline", "1  baseline: word TF-IDF + LogReg"),
    ("r2_raw_text", "2  raw text (case + punctuation)"),
    ("r3_char_word", "3  + char 2-5 & word 1-2 grams"),
    ("r4a_plus_stylo", "4a + stylometric columns appended"),
    ("r4b_lgbm_blend", "4b + LightGBM-on-stylometric blend"),
    ("r5_open_pool", "5  + Open Pool"),
    ("r6_ensemble", "6  ensemble"),  # the members are added from the results (see ENSEMBLE_NAMES)
]
ENSEMBLE_NAMES = {"e_char_word": "char | word", "e_char_word_lgbm": "char | word | LightGBM"}


def save(fig, figures_dir, name):
    # CreationDate=None keeps the PDF identical when nothing changed (no noisy git diffs)
    fig.savefig(figures_dir / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(figures_dir / "png" / f"{name}.png", bbox_inches="tight", dpi=110)
    plt.close(fig)
    print(f"wrote {figures_dir / (name + '.pdf')}")


def fig1_ladder(cv, summary, figures_dir):
    ladder = cv[cv["stage"] == "ladder"].set_index("config")
    chance = ladder.loc["r0_majority", "ba_mean"]
    final = summary["final_name"]

    fig, ax = plt.subplots(figsize=(11, 6.5))
    for pos, (name, label) in enumerate(LADDER):
        row = ladder.loc[name]
        if pd.isna(row["ba_mean"]):
            # rung not run (Open Pool): keep an empty labelled slot so the ladder still reads in order
            ax.text(chance + 0.005, pos, f"not run: {row['status'].replace('not run - ', '')}",
                    va="center", color=TEXT, style="italic")
            continue
        kept = not str(row["status"]).endswith("not kept")
        colour = DARK_BLUE if name == final else (BLUE if kept else GREY)
        ax.barh(pos, row["ba_mean"], xerr=row["ba_std"], color=colour, height=0.6,
                error_kw={"ecolor": TEXT, "capsize": 4, "lw": 1.5})
        note = "  final model" if name == final else ("  (not kept)" if not kept else "")
        ax.text(row["ba_mean"] + row["ba_std"] + 0.006, pos, f"{row['ba_mean']:.3f}{note}", va="center",
                color=TEXT, fontweight="bold" if name == final else "normal")
    ax.axvline(chance, color=GREY, ls="--", lw=1.5)
    ax.text(chance + 0.004, len(LADDER) - 0.35, f"majority class = {chance:.3f}", color=TEXT, va="bottom")

    tick_labels = [label for _, label in LADDER]
    pool_rows = summary.get("open_pool", {}).get("rung5_pool_rows")
    if pool_rows:  # how many Open Pool rows rung 5 used, e.g. "(100k rows)"
        rows_text = "all" if pool_rows == "all" else f"{int(pool_rows) / 1000:g}k"
        tick_labels[[n for n, _ in LADDER].index("r5_open_pool")] += f" ({rows_text} rows)"
    tick_labels[-1] += f" ({ENSEMBLE_NAMES.get(ladder.loc['r6_ensemble', 'features'], '?')})"
    ax.set_yticks(range(len(LADDER)), tick_labels)
    ax.invert_yaxis()  # rung 1 on top
    best = ladder["ba_mean"].max()
    ax.set_xlim(0, best + 0.12)
    ax.set_ylim(len(LADDER) - 0.2, -0.6)
    ax.set_xlabel("balanced accuracy (mean of 5 grouped folds, bar = std)")
    ax.set_ylabel("configuration (ladder rung)")
    ax.grid(axis="x", color="#e5e5e5")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, figures_dir, "fig1")


def fig2_confusion(summary, results_dir, figures_dir):
    labels = summary["labels"]
    oof = pd.read_csv(results_dir / "oof_predictions.csv")
    cm = confusion_matrix(oof["model"], oof["predicted"], labels=labels)
    rates = cm / cm.sum(axis=1, keepdims=True)  # each row = one true model, sums to 1

    fig, ax = plt.subplots(figsize=(15, 13.5))
    # pcolormesh draws every cell as a vector rectangle (imshow would put a bitmap into the PDF);
    # the cell centres are at 0, 1, ..., 17 like in imshow
    edges = np.arange(len(labels) + 1) - 0.5
    image = ax.pcolormesh(edges, edges, rates, cmap="Blues", vmin=0, vmax=1, edgecolors="none")
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(edges[-1], edges[0])  # first true model at the top
    ax.set_aspect("equal")
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j] > 0:
                pct = round(100 * rates[i, j])
                ax.text(j, i, f"{pct}", ha="center", va="center", fontsize=14,
                        color="white" if rates[i, j] > 0.5 else TEXT)
    ax.set_xticks(range(len(labels)), labels, rotation=50, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted model")
    ax.set_ylabel("true model")
    score = summary["final_scores"]
    ax.set_title(f"Final model {summary['final_name']} (out-of-fold, pooled balanced accuracy "
                 f"{score['oof_ba']:.3f}); cell = % of the true model's passages")
    bar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
    bar.set_label("share of the row (true model)")
    bar.ax.tick_params(labelsize=14)
    bar.solids.set_rasterized(False)  # keep the colour bar vector too
    save(fig, figures_dir, "fig2")


def fig3_learning_curve(results_dir, figures_dir):
    path = results_dir / "learning_curve.csv"
    if not path.exists():
        print("fig3 skipped: results/learning_curve.csv does not exist - it is only made by "
              "`experiments.py --open-pool POOL_FILE`")
        return
    curve = pd.read_csv(path)
    if "n_folds" not in curve:  # learning_curve.csv from an older version: every point used all folds
        curve["n_folds"] = N_FOLDS
    full = curve[curve["n_folds"] == N_FOLDS]
    reduced = curve[curve["n_folds"] < N_FOLDS]

    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.errorbar(full["n_pool"], full["ba_mean"], yerr=full["ba_std"], color=BLUE, marker="o", ms=8, lw=2,
                capsize=4, label=f"mean of {N_FOLDS} folds (bar = std)", zorder=3)
    for _, row in full.iterrows():
        # value to the right of the point, so it does not collide with the error bar
        ax.annotate(f"{row['ba_mean']:.3f}", (row["n_pool"], row["ba_mean"]), textcoords="offset points",
                    xytext=(8, -4), ha="left", va="top", fontsize=14, color=BLUE)
    if len(reduced):
        # A point that was only run on fold 0 cannot be compared with a 5-fold mean, so we also draw fold 0
        # of every size: on that line all points are measured on the same validation passages.
        ax.plot(curve["n_pool"], curve["fold_0"], color=GREY, ls="--", marker="s", ms=7, lw=1.5,
                label="fold 0 only (all sizes)", zorder=2)
        for _, row in reduced.iterrows():
            ax.annotate(f"{row['fold_0']:.3f}\n(fold 0 only)", (row["n_pool"], row["fold_0"]),
                        textcoords="offset points", xytext=(0, -46), ha="center", fontsize=14, color=TEXT)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:g}k"))
    ax.set_xlabel("Open Pool passages added to each training fold")
    ax.set_ylabel("balanced accuracy on train.csv folds")
    top = max(curve["ba_mean"].max(), curve.get("fold_0", curve["ba_mean"]).max())
    ax.set_ylim(min(curve["ba_mean"].min(), curve.get("fold_0", curve["ba_mean"]).min()) - 0.06, top + 0.04)
    ax.legend(loc="lower right")
    ax.grid(color="#e5e5e5")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, figures_dir, "fig3")


def fig4_stylometric(results_dir, figures_dir):
    stylo = pd.read_csv(results_dir / "stylometric_features.csv")
    # em dashes per 100 words: the punctuation habit that differs most visibly between models
    stylo["em_dash_per_100_words"] = 100 * stylo["n_em_dash"] / stylo["n_words"]
    panels = [("em_dash_per_100_words", "em dashes per 100 words"),
              ("mean_sentence_words", "mean sentence length (words)")]
    order = stylo.groupby("model")[panels[0][0]].mean().sort_values().index.tolist()

    fig, axes = plt.subplots(1, 2, figsize=(16, 10), sharey=True)
    for ax, (column, label) in zip(axes, panels):
        groups = [stylo.loc[stylo["model"] == m, column] for m in order]
        ax.boxplot(groups, vert=False, widths=0.6, showfliers=False, patch_artist=True,
                   boxprops={"facecolor": "#cfe2f8", "edgecolor": BLUE},
                   medianprops={"color": DARK_BLUE, "lw": 2}, whiskerprops={"color": BLUE},
                   capprops={"color": BLUE})
        ax.set_yticks(range(1, len(order) + 1), order)
        ax.set_xlabel(label)
        ax.grid(axis="x", color="#e5e5e5")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("model (sorted by mean em-dash rate)")
    fig.suptitle(f"Two stylometric features per model (all {len(stylo):,} train passages; outliers hidden)",
                 fontsize=16)
    fig.tight_layout()
    save(fig, figures_dir, "fig4")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=str(HERE / "results"))
    ap.add_argument("--figures-dir", default=str(HERE / "figures"))
    args = ap.parse_args()
    results_dir, figures_dir = Path(args.results_dir), Path(args.figures_dir)
    (figures_dir / "png").mkdir(parents=True, exist_ok=True)

    cv = pd.read_csv(results_dir / "cv_results.csv")
    summary = json.loads((results_dir / "summary.json").read_text())
    fig1_ladder(cv, summary, figures_dir)
    fig2_confusion(summary, results_dir, figures_dir)
    fig3_learning_curve(results_dir, figures_dir)
    fig4_stylometric(results_dir, figures_dir)


if __name__ == "__main__":
    main()
