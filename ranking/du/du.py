from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression

raw = Path(__file__).resolve().parents[2] / "raw_data"
tst = Path(__file__).resolve().parents[2] / "hockey_test_season" / "hockey_test_season"
out = Path(__file__).resolve().parent / "plots"
out.mkdir(exist_ok=True)

# load raw nhl tables and test season tables
teams = pd.read_csv(raw / "Teams.csv")
coaches = pd.read_csv(raw / "Coaches.csv")
scoring = pd.read_csv(raw / "Scoring.csv")
goalies = pd.read_csv(raw / "Goalies.csv")
splits = pd.read_csv(raw / "TeamSplits.csv")
post = pd.read_csv(raw / "TeamsPost.csv")
t_test = pd.read_csv(tst / "Teams.csv")
c_test = pd.read_csv(tst / "Coaches.csv")
s_test = pd.read_csv(tst / "Scoring.csv")
g_test = pd.read_csv(tst / "Goalies.csv")

# filter to modern nhl seasons starting in 1995
nhl = teams[(teams["lgID"] == "NHL") & (teams["year"] >= 1995)].copy()
nhl["gd"] = nhl["GF"] - nhl["GA"]
nhl["pts_c"] = nhl["Pts"] - nhl.groupby("year")["Pts"].transform("mean")

# check four data quality dimensions across tables
print("completeness nhl teams nulls:", nhl.isna().sum()[lambda s: s > 0].to_dict())
c95 = coaches[(coaches["lgID"] == "NHL") & (coaches["year"] >= 1995) & (coaches["stint"] == 1)]
print("uniqueness team dupes:", int(nhl.duplicated(["year", "tmID"]).sum()), "coach stint1 dupes:", int(c95.duplicated(["year", "tmID"]).sum()))
g_ok = (nhl["G"] == nhl["W"] + nhl["L"] + nhl["T"].fillna(0) + nhl["OTL"].fillna(0)).all()
p_ok = (nhl["Pts"] == 2 * nhl["W"] + nhl["T"].fillna(0) + nhl["OTL"].fillna(0)).all()
print("consistency games match:", bool(g_ok), "points match:", bool(p_ok))
nhl_all = teams[(teams["lgID"] == "NHL") & (teams["year"] >= 1990)]
print("validity games range 1990 to 2009:", nhl_all.groupby("year")["G"].mean().loc[[1994, 1995, 2009]].to_dict())

# check iqr outliers on points and goal difference in 1995 to 2009
for col in ["Pts", "gd", "PIM"]:
    q1, q3 = nhl[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = int(((nhl[col] < q1 - 1.5 * iqr) | (nhl[col] > q3 + 1.5 * iqr)).sum())
    print(f"iqr outliers {col}: {n_out}")

# check 2010 test coverage against historical tables
print("2010 coverage coaches:", round(c_test["coachID"].isin(coaches["coachID"]).mean(), 3),
      "skaters:", round(s_test["playerID"].isin(scoring["playerID"]).mean(), 3),
      "goalies:", round(g_test["playerID"].isin(goalies["playerID"]).mean(), 3))

# compute 1d descriptive statistics across rule eras
nhl["era"] = pd.cut(nhl["year"], [1994, 1998, 2003, 2010], labels=["1995-1998", "1999-2003", "2005-2009"])
print("\nera stats:\n", nhl.groupby("era", observed=True)["Pts"].agg(["count", "mean", "std", "median"]))

# build simple lagged team table for 2d correlation and 3d regression
nhl = nhl.sort_values(["franchID", "year"])
nhl["prev_rank"] = nhl.groupby("franchID")["rank"].shift(1)
nhl["prev_pts_c"] = nhl.groupby("franchID")["pts_c"].shift(1)
nhl["prev_gd"] = nhl.groupby("franchID")["gd"].shift(1)
nhl["prev_pim"] = nhl.groupby("franchID")["PIM"].shift(1)
div_sum = nhl.groupby(["year", "divID"])["prev_pts_c"].transform("sum")
div_cnt = nhl.groupby(["year", "divID"])["prev_pts_c"].transform("count")
nhl["div_prev_pts_c"] = (div_sum - nhl["prev_pts_c"]) / (div_cnt - 1).replace(0, np.nan)

# compute 2d spearman correlations against next season rank
sub = nhl[nhl["year"] >= 2000].dropna(subset=["prev_rank", "prev_pts_c", "prev_gd", "div_prev_pts_c"]).copy()
print("\nspearman corr with rank (2000-2009):")
for col in ["prev_rank", "prev_pts_c", "prev_gd", "prev_pim", "div_prev_pts_c"]:
    r, p = spearmanr(sub[col], sub["rank"])
    print(f"  {col}: rho={r:.3f} p={p:.2e}")

# fit 3d linear regression showing own strength and division strength effects
reg = LinearRegression().fit(sub[["prev_pts_c", "div_prev_pts_c", "prev_pim"]], sub["rank"])
print("\n3d ols rank coeffs:", dict(zip(["prev_pts_c", "div_prev_pts_c", "prev_pim"], np.round(reg.coef_, 4))), "r2:", round(reg.score(sub[["prev_pts_c", "div_prev_pts_c", "prev_pim"]], sub["rank"]), 3))

# plot 1 points distribution per season showing lockout and rule steps
fig, ax = plt.subplots(figsize=(9, 4.5))
yrs = sorted(nhl_all["year"].unique())
ax.boxplot([nhl_all[nhl_all["year"] == y]["Pts"].values for y in yrs], tick_labels=[str(y)[2:] for y in yrs])
ax.axvline(yrs.index(1999) + 0.5, color="orange", linestyle="--", label="OTL rule (1999)")
ax.axvline(yrs.index(2005) + 0.5, color="red", linestyle="--", label="Shootout rule (2005)")
ax.set_title("Team Points by Season (1990-2009 NHL)")
ax.set_xlabel("Season (short year)")
ax.set_ylabel("Regular Season Points")
ax.legend()
fig.tight_layout()
fig.savefig(out / "01_points_by_season.png", dpi=150)
plt.close(fig)

# plot 2 points by division rank in 2000 to 2009
d00 = nhl[nhl["year"] >= 2000]
fig, ax = plt.subplots(figsize=(7, 4.5))
ranks = [1, 2, 3, 4, 5]
ax.boxplot([d00[d00["rank"] == r]["Pts"].values for r in ranks], tick_labels=ranks)
for r in ranks:
    vals = d00[d00["rank"] == r]["Pts"].values
    ax.scatter(np.full(len(vals), r) + np.random.default_rng(42).uniform(-0.12, 0.12, len(vals)), vals, alpha=0.35, s=16)
ax.set_title("Points Overlap Across Division Ranks (2000-2009)")
ax.set_xlabel("Division Rank")
ax.set_ylabel("Regular Season Points")
fig.tight_layout()
fig.savefig(out / "02_points_by_rank.png", dpi=150)
plt.close(fig)

# plot 3 four variable visual scatter of goals for against rank and penalty minutes
fig, ax = plt.subplots(figsize=(7.5, 5))
sizes = ((d00["PIM"] - d00["PIM"].min()) / (d00["PIM"].max() - d00["PIM"].min())) * 220 + 25
sc = ax.scatter(d00["GF"], d00["GA"], c=d00["rank"], cmap="viridis_r", s=sizes, alpha=0.75, edgecolors="k", linewidths=0.4)
cb = fig.colorbar(sc, ax=ax, ticks=ranks)
cb.set_label("Division Rank (1 = Best)")
for p_val in [800, 1200, 1600]:
    s_val = ((p_val - d00["PIM"].min()) / (d00["PIM"].max() - d00["PIM"].min())) * 220 + 25
    ax.scatter([], [], s=s_val, c="gray", alpha=0.6, edgecolors="k", label=f"{p_val} PIM")
ax.legend(title="Circle Size (PIM)", loc="upper right", frameon=True)
ax.set_title("Goals For vs Goals Against by Rank and PIM Size (2000-2009)")
ax.set_xlabel("Goals For (GF)")
ax.set_ylabel("Goals Against (GA)")
fig.tight_layout()
fig.savefig(out / "03_goals_rank_pim_3d.png", dpi=150)
plt.close(fig)

# plot 4 previous rank to current rank transition counts
ct = pd.crosstab(sub["prev_rank"].astype(int), sub["rank"].astype(int))
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(ct.values, cmap="Blues")
for i in range(5):
    for j in range(5):
        ax.text(j, i, str(ct.values[i, j]), ha="center", va="center", color="white" if ct.values[i, j] > 18 else "black")
ax.set_xticks(range(5), ranks)
ax.set_yticks(range(5), ranks)
ax.set_xlabel("Current Division Rank")
ax.set_ylabel("Previous Division Rank")
ax.set_title("Rank Persistence and Movement Counts (2000-2009)")
fig.tight_layout()
fig.savefig(out / "04_rank_transitions.png", dpi=150)
plt.close(fig)
print("\nsaved 4 plots to", out)
