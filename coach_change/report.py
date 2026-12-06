"""Figures and the auto-generated markdown report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from .evaluation import RULES  # noqa: E402
from .models import BASELINES, MODELS  # noqa: E402

COLORS = {  # fixed categorical order (validated reference palette), baselines in gray
    "logistic_regression": "#257de0", "random_forest": "#f47230",
    "gradient_boosting": "#00b894", "svm": "#6a4ce2",
    "worst_teams": "#8a8a8a", "no_change": "#bdbdbd",
}
LABELS = {**{k: v.label for k, v in MODELS.items()}, **{k: v[0] for k, v in BASELINES.items()}}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.bbox": "tight", "font.size": 9, "axes.titlesize": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False, "lines.linewidth": 2,
})


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_label_history(dataset: pd.DataFrame, path: Path, first_year: int):
    labelled = dataset.loc[dataset["year"].ge(first_year) & dataset["target"].notna()]
    data = labelled.groupby("year")["target"].agg(["mean", "sum", "size"])
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.bar(data.index, data["mean"], width=0.8, color=COLORS["logistic_regression"])
    ax.axhline(data["sum"].sum() / data["size"].sum(), color=MUTED, linestyle="--", linewidth=1)
    ax.text(data.index.max() + 0.6, data["sum"].sum() / data["size"].sum(), "average", color=MUTED, va="center")
    ax.set(title="Share of teams with a coaching change under the selected definition", ylabel="teams that changed (%)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    _save(fig, path)


def plot_rate_by_feature(dataset: pd.DataFrame, path: Path, first_year: int):
    data = dataset.loc[dataset["year"].ge(first_year) & dataset["target"].notna()]
    panels = [("prev_points_z", "Previous-season points (z-score, quintiles)"),
              ("coach_career_points_pct", "Coach career points % (quintiles)"),
              ("offseason_change", "Coach hired in the off-season")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), sharey=True)
    for ax, (column, title) in zip(axes, panels):
        values = data[column]
        if values.notna().any():
            if column == "offseason_change":
                groups = values.map({0: "no", 1: "yes"})
            else:
                bins = (pd.qcut(values, 5, labels=False, duplicates="drop")
                        if values.nunique() > 1 else values * 0)
                groups = bins.map(lambda value: f"Q{int(value) + 1}" if pd.notna(value) else None)
            rate = data.groupby(groups, sort=True, observed=True)["target"].mean()
            ax.bar(rate.index, rate.values, color=COLORS["logistic_regression"], width=0.6)
        else:
            ax.text(0.5, 0.5, "Unavailable in this scenario", transform=ax.transAxes, ha="center")
        ax.axhline(data["target"].mean(), color=MUTED, linestyle="--", linewidth=1)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("coaching change rate")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    _save(fig, path)


def plot_curves(pred: pd.DataFrame, path_roc: Path, path_pr: Path):
    keys = [k for k in [*MODELS, "worst_teams"] if k in pred["model"].unique()]
    for kind, path in [("roc", path_roc), ("pr", path_pr)]:
        fig, ax = plt.subplots(figsize=(5, 4.2))
        for key in keys:
            frame = pred.loc[pred["model"].eq(key)]
            y, s = frame["target"].astype(int), frame["score"]
            style = dict(color=COLORS[key], label=LABELS[key], linestyle="--" if key in BASELINES else "-")
            if kind == "roc":
                fpr, tpr, _ = roc_curve(y, s)
                ax.plot(fpr, tpr, **style)
            else:
                precision, recall, _ = precision_recall_curve(y, s)
                ax.plot(recall, precision, **style)
        if kind == "roc":
            ax.plot([0, 1], [0, 1], color=GRID, linewidth=1)
            ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (pooled test seasons)")
        else:
            base = pred.loc[pred["model"].eq(keys[0]), "target"].mean()
            ax.axhline(base, color=MUTED, linewidth=1, linestyle=":")
            ax.text(0.5, base - 0.045, "random (base rate)", color=MUTED, ha="center")
            ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves (pooled test seasons)", ylim=(0, 1))
        ax.legend(loc="lower right" if kind == "roc" else "upper right")
        _save(fig, path)


def plot_metric_ci(pooled: pd.DataFrame, ci: pd.DataFrame, path: Path):
    metrics = [("average_precision", "Average precision (PR-AUC)"), ("roc_auc", "ROC AUC"),
               ("top_k_f1", "F1 — top-k rule"), ("threshold_f1_f1", "F1 — tuned threshold")]
    order = [k for k in [*MODELS, *BASELINES] if k in pooled["model"].values]
    fig, axes = plt.subplots(1, len(metrics), figsize=(12, 2.8), sharey=True)
    for ax, (metric, title) in zip(axes, metrics):
        for i, key in enumerate(order):
            value = pooled.set_index("model").loc[key, metric]
            band = ci.loc[ci["model"].eq(key) & ci["metric"].eq(metric)]
            if not band.empty:
                ax.plot([band["ci_low"].iloc[0], band["ci_high"].iloc[0]], [i, i], color=COLORS[key], linewidth=2, alpha=0.45)
            ax.plot(value, i, "o", color=COLORS[key], markersize=8)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)), [LABELS[k] for k in order])
    axes[0].invert_yaxis()
    _save(fig, path)


def plot_per_season(per_season: pd.DataFrame, path: Path, metric="top_k_f1"):
    keys = [k for k in [*MODELS, "worst_teams"] if k in per_season["model"].values]
    table = per_season.pivot(index="model", columns="year", values=metric).loc[keys]
    fig, ax = plt.subplots(figsize=(10, 2.6))
    image = ax.imshow(table.values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=90)
    ax.set_yticks(range(len(keys)), [LABELS[k] for k in keys])
    ax.grid(False)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if v > 0.55 else TEXT)
    ax.set_title("F1 per test season (top-k rule)")
    fig.colorbar(image, ax=ax, fraction=0.02)
    _save(fig, path)


def plot_calibration(pred: pd.DataFrame, path: Path):
    columns = [("score", "Raw model scores")]
    if "prob" in pred and pred.loc[pred["model"].isin(MODELS), "prob"].notna().all():
        columns.append(("prob", "After Platt calibration"))
    fig, axes = plt.subplots(1, len(columns), figsize=(4.6 * len(columns), 4.2), sharey=True, squeeze=False)
    for ax, (column, title) in zip(axes[0], columns):
        ax.plot([0, 1], [0, 1], color=GRID, linewidth=1)
        for key in MODELS:
            frame = pred.loc[pred["model"].eq(key)]
            true, predicted = calibration_curve(frame["target"].astype(int), frame[column], n_bins=8, strategy="quantile")
            ax.plot(predicted, true, "o-", color=COLORS[key], label=LABELS[key], markersize=5)
        ax.set(xlabel="Mean predicted probability", title=f"{title} (pooled test seasons)", xlim=(0, 1), ylim=(0, 1))
    axes[0, 0].set_ylabel("Observed change rate")
    axes[0, 0].legend(loc="upper left")
    _save(fig, path)


def plot_rules(pooled: pd.DataFrame, path: Path):
    keys = [k for k in MODELS if k in pooled["model"].values]
    fig, ax = plt.subplots(figsize=(7, 3))
    width = 0.8 / len(RULES)
    shades = ["#257de0", "#84b9f3", "#007f78", "#cce3fd", "#f47230"]
    for i, rule in enumerate(RULES):
        values = pooled.set_index("model").loc[keys, f"{rule}_f1"]
        ax.bar(np.arange(len(keys)) + (i - (len(RULES) - 1) / 2) * width, values,
               width=width * 0.92, color=shades[i], label=rule)
    worst = pooled.set_index("model").loc["worst_teams", "top_k_f1"]
    ax.axhline(worst, color=MUTED, linestyle="--", linewidth=1)
    ax.text(len(keys) - 0.5, worst + 0.01, "baseline (worst teams)", color=MUTED, ha="right")
    ax.set_xticks(range(len(keys)), [LABELS[k] for k in keys])
    ax.set(ylabel="pooled F1", title="Turning probabilities into a set of teams: decision rules")
    ax.legend(ncol=3, loc="upper left")
    ax.grid(axis="x", visible=False)
    _save(fig, path)


def plot_importance(importance: pd.DataFrame, model_key: str, path: Path, top: int = 15):
    data = importance.loc[importance["model"].eq(model_key)]
    features = data.loc[data["kind"].eq("feature")].nlargest(top, "importance").iloc[::-1]
    groups = data.loc[data["kind"].eq("group")].sort_values("importance")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
    a.barh(features["name"], features["importance"], xerr=features["std"], color=COLORS[model_key], height=0.6,
           error_kw={"ecolor": MUTED, "elinewidth": 1})
    a.set(title=f"{LABELS[model_key]}: top features", xlabel="drop in average precision when shuffled")
    b.barh(groups["name"], groups["importance"], xerr=groups["std"], color=COLORS[model_key], height=0.6,
           error_kw={"ecolor": MUTED, "elinewidth": 1})
    b.set(title="Feature groups", xlabel="drop in average precision")
    for ax in (a, b):
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.grid(axis="y", visible=False)
    _save(fig, path)


# ---------------------------------------------------------------- markdown
def table(frame: pd.DataFrame, digits: int = 3) -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "n/a" if pd.isna(v) else f"{v:.{digits}f}"
        return str(v)
    head = "| " + " | ".join(frame.columns) + " |\n| " + " | ".join("---" for _ in frame.columns) + " |\n"
    return head + "\n".join("| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False))
