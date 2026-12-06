import pandas as pd

sc = pd.read_csv("Scoring.csv")
sc = sc[sc["lgID"] == "NHL"]  # same league as our target

def agg(g):
    top = g.sort_values("Pts", ascending=False)
    return pd.Series({
        "n_players": g["playerID"].nunique(),
        "GP": g["GP"].sum(),
        "G": g["G"].sum(),
        "A": g["A"].sum(),
        "Pts": g["Pts"].sum(),
        "PIM": g["PIM"].sum(),
        "PPG": g["PPG"].sum(),
        "SHG": g["SHG"].sum(),
        "top1_pts": top["Pts"].iloc[0],
        "top3_pts": top["Pts"].head(3).sum(),
        "top10_pts": top["Pts"].head(10).sum(),
        "plusminus_sum": g["+/-"].sum(),
    })

team_sc = (sc.groupby(["year", "tmID"]).apply(agg).reset_index())
team_sc.to_csv("scoring_team_agg.csv", index=False)
print(team_sc.shape)