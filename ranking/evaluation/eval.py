from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import kendalltau, spearmanr, wilcoxon

ev_dir = Path(__file__).resolve().parent
plots = ev_dir / "plots"
plots.mkdir(exist_ok=True)

metrics = pd.read_csv(ev_dir / "metrics.csv")
val_preds = pd.read_csv(ev_dir / "val_preds.csv")
pred_2010 = pd.read_csv(ev_dir / "pred_2010.csv")

# compute kendall tau per model across all 30 validation division slices
tau_rows = []
model_cols = [c for c in val_preds.columns if c not in ["year", "tmID", "divID", "rank"]]
for m in model_cols:
    taus = [kendalltau(g["rank"], g[m]).statistic for _, g in val_preds.groupby(["year", "divID"])]
    tau_rows.append({"model": m, "val_kendall": float(np.mean(taus))})
summary = metrics.merge(pd.DataFrame(tau_rows), on="model")
print("evaluation summary:\n", summary.round(3).to_string(index=False))

# test statistical significance against previous rank baseline across 30 division seasons
base_rhos = [spearmanr(g["rank"], g["Baseline prev_rank"]).statistic for _, g in val_preds.groupby(["year", "divID"])]
for m in ["Ridge (team only)", "Ridge (all + SelectKBest)", "RandomForest", "LogReg_rank (clf)"]:
    m_rhos = [spearmanr(g["rank"], g[m]).statistic for _, g in val_preds.groupby(["year", "divID"])]
    stat, p = wilcoxon(m_rhos, base_rhos, zero_method="wilcox")
    print(f"wilcoxon vs baseline ({m}): p={p:.4f}")

# plot 1 train vs validation spearman correlation per model
fig, ax = plt.subplots(figsize=(9, 4.8))
x = np.arange(len(summary))
w = 0.36
ax.bar(x - w / 2, summary["train_rho"].fillna(0), w, label="Train Spearman", color="#9ecae1")
ax.bar(x + w / 2, summary["val_rho"], w, label="Validation Spearman", color="#2171b5")
ax.axhline(summary.loc[summary["model"] == "Baseline prev_rank", "val_rho"].iloc[0], color="red", linestyle="--", label="Prev-rank baseline")
ax.set_xticks(x, summary["model"], rotation=25, ha="right")
ax.set_ylabel("Mean Division Spearman Correlation")
ax.set_title("Model Comparison and Overfitting Check (2005-2009 Validation)")
ax.legend()
fig.tight_layout()
fig.savefig(plots / "01_model_comparison.png", dpi=150)
plt.close(fig)

# plot 2 predicted 2010 team strength by division
divs = sorted(pred_2010["divID"].unique())
fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), sharex=True)
for ax, d in zip(axes.flat, divs):
    sub = pred_2010[pred_2010["divID"] == d].sort_values("pred_rank", ascending=False)
    labels = [f"{r['pred_rank']}. {r['tmID']} (prev {int(r['prev_rank'])})" for _, r in sub.iterrows()]
    colors = ["#2171b5" if v >= 0 else "#cb181d" for v in sub["pred_pts_c"]]
    ax.barh(labels, sub["pred_pts_c"], color=colors)
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_title(f"Division {d}")
    ax.set_xlabel("Predicted Centered Points")
fig.suptitle("Predicted 2010 Regular Season Division Rankings")
fig.tight_layout()
fig.savefig(plots / "02_pred_2010_rankings.png", dpi=150)
plt.close(fig)

print("\n2010 predicted division rankings:\n", pred_2010[["divID", "pred_rank", "tmID", "name", "prev_rank", "pred_pts_c"]].round(2).to_string(index=False))
