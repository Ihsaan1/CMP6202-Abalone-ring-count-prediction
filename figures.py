"""Draw the report figures directly from the analysis, with no manual data entry.

Charts summarise the data, validation, held-out predictions and manual review.
All quantitative inputs come from Nash et al. (1994), UCI Abalone, CC BY 4.0.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, TEAL, BLUE, ORANGE, GRID = "#183047", "#007A75", "#2F6499", "#AD481C", "#D9E1E7"


def style(ax, direction="y"):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#A6B7C3")
    ax.grid(axis=direction, color=GRID, lw=0.65)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=4, colors=INK)


def save(fig, path):
    fig.savefig(path, dpi=240, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def distribution(train, folder):
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.2, 3.22), layout="constrained")
    counts = train.Rings.value_counts().sort_index()
    a.bar(counts.index, counts, color=[ORANGE if k >= 15 else BLUE for k in counts.index],
          width=0.84)
    a.set(xlim=(0, 30), xticks=[1, 5, 10, 15, 20, 25, 29], ylim=(0, 600),
          xlabel="Observed rings", ylabel="Number of shells")
    a.set_title("Most counts are near 9 or 10", loc="left")
    a.text(15.2, 422, f"15 or more rings\n{int((train.Rings >= 15).sum())} shells",
           color=ORANGE, weight="bold", va="top")
    style(a)
    # This describes the raw training measurements, before modelling corrections.
    edges = [0, 0.4, 0.5, 0.6, 0.7, np.inf]
    groups = list(train.groupby(pd.cut(train.Length, edges), observed=True))
    values = [part.Rings.to_numpy() for _, part in groups]
    assert sum(map(len, values)) == len(train)
    b.boxplot(values, patch_artist=True, widths=0.65, boxprops=dict(facecolor="#C3E6E1",
              edgecolor=TEAL), medianprops=dict(color=INK, lw=2.0),
              capprops=dict(color=TEAL), whiskerprops=dict(color=TEAL),
              flierprops=dict(marker="o", markersize=2.8, markerfacecolor="none",
                              markeredgecolor=TEAL, alpha=0.62))
    b.set(ylim=(0, 31), ylabel="Observed rings", xlabel="Upper limit of length band (UCI scale)",
          xticks=np.arange(1, 6), xticklabels=["0.40", "0.50", "0.60", "0.70", ">0.70"])
    b.set_title("Longer shells overlap in count", loc="left")
    style(b)
    save(fig, folder / "01_training_data.png")


def generalisation(results, folder):
    keys = ["External_Ridge", "External_Spline", "External_Forest", "PlusSex_Forest",
            "Full_Forest"]
    labels = ["External ridge", "External spline", "External forest", "Forest with sex",
              "Full forest"]
    table = results.loc[keys]
    fig, a = plt.subplots(figsize=(8.2, 2.92), layout="constrained")
    y = np.arange(len(keys))
    for i, (field, name, colour, marker, off) in enumerate(
        [("train_mae", "Training", BLUE, "o", -0.12), ("cv_mae", "Validation", ORANGE, "D", 0.12)]
    ):
        a.scatter(table[field], y + off, color=colour, label=name, marker=marker, s=44, zorder=3)
    for pos, row in enumerate(table.itertuples()):
        a.plot([row.train_mae, row.cv_mae], [pos - .12, pos + .12], color="#95A8B8", lw=2)
    style(a, "x")
    a.set(yticks=y, yticklabels=labels, xlabel="Mean absolute error (rings)",
          xticks=np.arange(1.2, 2.0, 0.1), xlim=(1.2, 1.91), ylim=(4.5, -.5))
    a.set_title("The forest loses more of its advantage in validation", loc="left", pad=27)
    a.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0,
             frameon=False, handletextpad=0.4, columnspacing=1.6)
    save(fig, folder / "02_training_validation.png")


def predictions(pred, winners, folder):
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8), layout="constrained", sharey=True)
    for ax, panel, title in zip(axes, ["External", "Full"],
                                ["Four external measurements", "All eight inputs"]):
        style(ax)
        ax.plot([0, 25], [0, 25], ls="--", lw=1.5, color=INK)
        for mask, col in [(pred.Rings < 15, TEAL), (pred.Rings >= 15, ORANGE)]:
            ax.scatter(pred.loc[mask, "Rings"], pred.loc[mask, winners[panel]], c=col,
                       alpha=0.46, s=15, lw=0)
        ax.set(xlim=(0, 25), ylim=(0, 25), xlabel="Observed rings", xticks=range(0, 26, 5))
        ax.set_title(title, loc="left")
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("Predicted rings")
    save(fig, folder / "03_observed_prediction.png")


def capacity(budgets, folder):
    fig, ax = plt.subplots(figsize=(8.2, 3.05), layout="constrained")
    style(ax)
    rows = budgets.loc[budgets.model.eq("External_Forest")]
    positions = np.arange(len(rows))
    for shift, key, label, color in [(-0.25, None, "Random expectation", "#60768B"),
                                     (0, "External_Forest", "External forest", TEAL),
                                     (0.25, "External_Ridge", "External ridge", BLUE)]:
        values = rows.random_expected if key is None else budgets.loc[budgets.model.eq(key), "found"]
        bars = ax.bar(positions + shift, values, width=.225, label=label, color=color)
        ax.bar_label(bars, fmt="%.1f" if key is None else "%d", padding=2, fontsize=10.5)
    ax.set(xticks=positions, xticklabels=[f"{v} checks" for v in rows.checked],
           ylim=(0, 46), ylabel="High counts found (out of 75)")
    ax.set_title("Ranking shells for manual checks", loc="left", pad=27)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, borderaxespad=0, frameon=False,
              handlelength=1.1, columnspacing=1.5)
    save(fig, folder / "04_manual_review.png")


def draw_all(train, results, pred, winners, budgets, folder):
    folder.mkdir(exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11,
                         "text.color": INK, "axes.labelcolor": INK, "axes.labelpad": 6,
                         "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlepad": 10}):
        distribution(train, folder)
        generalisation(results, folder)
        predictions(pred, winners, folder)
        capacity(budgets, folder)
