from pathlib import Path
import numpy as np
import pandas as pd

raw = Path(__file__).resolve().parents[2] / "raw_data"
tst = Path(__file__).resolve().parents[2] / "hockey_test_season" / "hockey_test_season"
out = Path(__file__).resolve().parent

# load raw nhl tables and filter to 1995 onward to exclude lockout 1994
teams = pd.read_csv(raw / "Teams.csv")
teams = teams[(teams["lgID"] == "NHL") & (teams["year"] >= 1995)].copy()
t_test = pd.read_csv(tst / "Teams.csv")

# combine historical teams with 2010 test shell for uniform lag computation
all_teams = pd.concat([teams, t_test], ignore_index=True)
teams["pts_c"] = teams["Pts"] - teams.groupby("year")["Pts"].transform("mean")
teams["gd_pg"] = (teams["GF"] - teams["GA"]) / teams["G"]
teams["pp_pk"] = (teams["PPG"] / teams["PPC"].replace(0, np.nan)) + (1 - teams["PKG"] / teams["PKC"].replace(0, np.nan))
teams["luck"] = (teams["W"] / teams["G"]) - ((teams["GF"] ** 2) / (teams["GF"] ** 2 + teams["GA"] ** 2))

# compute late season win percentage from february through april splits
splits = pd.read_csv(raw / "TeamSplits.csv")
splits = splits[(splits["lgID"] == "NHL") & (splits["year"] >= 1995)].fillna(0)
late_w = splits["FebW"] + splits["MarW"] + splits["AprW"]
late_g = late_w + splits["FebL"] + splits["MarL"] + splits["AprL"] + splits["FebT"] + splits["MarT"] + splits["AprT"] + splits["FebOL"] + splits["MarOL"] + splits["AprOL"]
splits["late_w_pct"] = late_w / late_g.replace(0, np.nan)

# extract playoff games played with structural zero for non qualifiers
post = pd.read_csv(raw / "TeamsPost.csv")
post = post[(post["lgID"] == "NHL") & (post["year"] >= 1995)][["year", "tmID", "G"]].rename(columns={"G": "post_g"})

# merge historical team stats back to combined table before lagging by franchise
hist_cols = teams[["year", "tmID", "pts_c", "gd_pg", "pp_pk", "luck"]]
df = all_teams.merge(hist_cols, on=["year", "tmID"], how="left")
df = df.merge(splits[["year", "tmID", "late_w_pct"]], on=["year", "tmID"], how="left")
df = df.merge(post, on=["year", "tmID"], how="left")
df.loc[df["year"] < 2010, "post_g"] = df.loc[df["year"] < 2010, "post_g"].fillna(0)

# shift prior season stats by franchise id to handle relocations and 2004 lockout
df = df.sort_values(["franchID", "year"]).reset_index(drop=True)
for col in ["rank", "pts_c", "gd_pg", "pp_pk", "luck", "late_w_pct", "post_g"]:
    df["prev_" + col] = df.groupby("franchID")[col].shift(1)
df["avg3_pts_c"] = df.groupby("franchID")["pts_c"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())

# compute average prior strength of division rivals using known pre season divisions
div_sum = df.groupby(["year", "divID"])["prev_pts_c"].transform("sum")
div_cnt = df.groupby(["year", "divID"])["prev_pts_c"].transform("count")
df["div_prev_pts_c"] = (div_sum - df["prev_pts_c"]) / (div_cnt - 1).replace(0, np.nan)

# map each nhl season to the next valid season so 2003 links to 2005
years = sorted(df["year"].unique())
next_yr = {years[i]: years[i + 1] for i in range(len(years) - 1)}

# aggregate skaters prior season totals onto pre season stint 1 rosters
sc_raw = pd.read_csv(raw / "Scoring.csv")
sc_raw = sc_raw[(sc_raw["lgID"] == "NHL") & (sc_raw["year"] >= 1995)]
sc_tot = sc_raw.groupby(["year", "playerID"])[["Pts", "+/-"]].sum().reset_index()
sc_tot["target_year"] = sc_tot["year"].map(next_yr)

sc_test = pd.read_csv(tst / "Scoring.csv")[["year", "tmID", "playerID"]]
sc_rost = pd.concat([sc_raw[sc_raw["stint"] == 1][["year", "tmID", "playerID"]], sc_test]).drop_duplicates()

master = pd.concat([pd.read_csv(raw / "Master.csv"), pd.read_csv(tst / "Master.csv")]).drop_duplicates("playerID")
sc_rost = sc_rost.merge(master[["playerID", "birthYear"]], on="playerID", how="left")
sc_rost["age"] = sc_rost["year"] - sc_rost["birthYear"]
sc_rost = sc_rost.merge(sc_tot[["target_year", "playerID", "Pts", "+/-"]], left_on=["year", "playerID"], right_on=["target_year", "playerID"], how="left")
sc_agg = sc_rost.groupby(["year", "tmID"]).agg(roster_prev_pts=("Pts", "sum"), roster_prev_pm=("+/-", "sum"), roster_avg_age=("age", "mean")).reset_index()
df = df.merge(sc_agg, on=["year", "tmID"], how="left")

# compute prior season weighted save percentage for pre season goalies and clip extremes
go_raw = pd.read_csv(raw / "Goalies.csv")
go_raw = go_raw[(go_raw["lgID"] == "NHL") & (go_raw["year"] >= 1995)]
go_tot = go_raw.groupby(["year", "playerID"])[["SA", "GA"]].sum().reset_index()
go_tot["target_year"] = go_tot["year"].map(next_yr)

go_test = pd.read_csv(tst / "Goalies.csv")[["year", "tmID", "playerID"]]
go_rost = pd.concat([go_raw[go_raw["stint"] == 1][["year", "tmID", "playerID"]], go_test]).drop_duplicates()
go_rost = go_rost.merge(go_tot[["target_year", "playerID", "SA", "GA"]], left_on=["year", "playerID"], right_on=["target_year", "playerID"], how="left")
go_agg = go_rost.groupby(["year", "tmID"])[["SA", "GA"]].sum().reset_index()
go_agg["goalie_prev_sv"] = ((go_agg["SA"] - go_agg["GA"]) / go_agg["SA"].replace(0, np.nan)).clip(0.85, 0.94)
df = df.merge(go_agg[["year", "tmID", "goalie_prev_sv"]], on=["year", "tmID"], how="left")

# compute cumulative prior coach win rate from all seasons strictly before target year
co_raw = pd.read_csv(raw / "Coaches.csv")
co_raw = co_raw[(co_raw["lgID"] == "NHL") & (co_raw["year"] >= 1995)]
co_st1 = co_raw[co_raw["stint"] == 1].sort_values("g", ascending=False).drop_duplicates(["year", "tmID"])
co_test = pd.read_csv(tst / "Coaches.csv")[["year", "tmID", "coachID"]]
co_all = pd.concat([co_st1[["year", "tmID", "coachID"]], co_test], ignore_index=True)

co_tot = co_raw.groupby(["year", "coachID"])[["g", "w"]].sum().reset_index()
co_keys = co_all[["year", "coachID"]].drop_duplicates()
co_hist = co_keys.merge(co_tot, on="coachID", suffixes=("", "_past"))
co_hist = co_hist[co_hist["year_past"] < co_hist["year"]].groupby(["year", "coachID"])[["g", "w"]].sum().reset_index()
co_hist["coach_win_pct"] = co_hist["w"] / co_hist["g"].replace(0, np.nan)

co_all = co_all.merge(co_hist[["coachID", "year", "coach_win_pct"]], on=["coachID", "year"], how="left")
df = df.merge(co_all[["year", "tmID", "coachID", "coach_win_pct"]], on=["year", "tmID"], how="left")
df = df.sort_values(["franchID", "year"]).reset_index(drop=True)
df["new_coach"] = (df["coachID"] != df.groupby("franchID")["coachID"].shift(1)).astype(int)

# drop redundant raw columns and remove prev_gd_pg due to 0.965 collinearity with prev_pts_c
feat_cols = [
    "prev_rank", "prev_pts_c", "prev_pp_pk", "prev_luck",
    "prev_late_w_pct", "prev_post_g", "avg3_pts_c", "div_prev_pts_c",
    "roster_prev_pts", "roster_prev_pm", "roster_avg_age",
    "goalie_prev_sv", "coach_win_pct", "new_coach",
]
keep = ["year", "tmID", "franchID", "divID", "name", "rank", "pts_c"] + feat_cols

# check pairwise correlations to confirm no redundant features above 0.90
train_df = df[(df["year"] >= 1996) & (df["year"] < 2010)][keep].copy()
test_df = df[df["year"] == 2010][keep].copy()
corr = train_df[feat_cols].corr().abs()
high_corr = [(c1, c2, round(corr.loc[c1, c2], 3)) for i, c1 in enumerate(feat_cols) for c2 in feat_cols[i + 1:] if corr.loc[c1, c2] > 0.90]
print("high corr pairs (>0.90):", high_corr)
print("train shape:", train_df.shape, "test 2010 shape:", test_df.shape)
print("train nulls:", train_df[feat_cols].isna().sum()[lambda s: s > 0].to_dict())
print("test 2010 nulls:", test_df[feat_cols].isna().sum()[lambda s: s > 0].to_dict())

train_df.to_csv(out / "team_features.csv", index=False)
test_df.to_csv(out / "test_2010_features.csv", index=False)
