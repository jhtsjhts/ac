"""Load the raw tables and build one row per team-season, plus the target labels.

Nothing here builds model inputs: it only summarises what happened in each
season. `features.py` is responsible for using strictly earlier seasons.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw_data"

LABELS = {
    "in_season": "No coach who started the season was coaching at the end.",
    "any_in_season": "The set of coaches changed between recorded stints, including temporary replacements.",
    # Alternative definition used as a sensitivity analysis.
    "turnover": "The coach who starts season t is not the coach who starts season t+1 "
                "(in-season firing or firing after the season).",
}

LABEL_COLUMNS = {"in_season": "in_season_change", "any_in_season": "any_in_season_change", "turnover": "turnover"}


def load_raw(raw_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    names = ["Teams", "Coaches", "SeriesPost", "AwardsCoaches", "Master", "TeamSplits"]
    return {name: pd.read_csv(raw_dir / f"{name}.csv") for name in names}


def clean_coaches(coaches: pd.DataFrame) -> pd.DataFrame:
    """Numeric columns; drop explicit 0-game stints (they are not real stints)."""
    coaches = coaches.copy()
    for column in ["year", "stint", "g", "w", "l", "t", "postg", "postw"]:
        coaches[column] = pd.to_numeric(coaches[column], errors="coerce")
    coaches = coaches.dropna(subset=["coachID", "year", "stint"])
    coaches = coaches.loc[coaches["g"].isna() | coaches["g"].gt(0)].copy()
    coaches["year"] = coaches["year"].astype(int)
    return coaches


def starting_coach_ids(coaches: pd.DataFrame) -> pd.Series:
    """Pick a reproducible representative from stint 1 without using game totals."""
    first = coaches.loc[pd.to_numeric(coaches["stint"], errors="coerce").eq(1)]
    return first.dropna(subset=["coachID"]).groupby(["year", "lgID", "tmID"])["coachID"].min()


def coach_seasons(coaches: pd.DataFrame) -> pd.DataFrame:
    """One row per (year, lgID, tmID): who started, who finished, and the label.

    Co-coaches share a stint, so starting/finishing coaches are *sets*. A team
    only counts as an in-season change when the two sets do not intersect
    (e.g. OTT 2001: Martin -> Neilson for 2 games -> Martin is NOT a change).
    """
    rows = []
    for (year, league, team), group in coaches.groupby(["year", "lgID", "tmID"]):
        first = group.loc[group["stint"].eq(group["stint"].min())]
        last = group.loc[group["stint"].eq(group["stint"].max())]
        start_set, final_set = set(first["coachID"]), set(last["coachID"])
        stint_sets = group.groupby("stint")["coachID"].agg(frozenset)
        # Games coached by the end of a past season are available to the fallback.
        final_main = last.assign(_g=last["g"].fillna(0)).sort_values(
            ["_g", "coachID"], ascending=[False, True]).iloc[0]
        games = last["g"].sum(min_count=1)
        rows.append({
            "year": int(year), "lgID": league, "tmID": team,
            "start_coachID": min(start_set),
            "start_coaches": frozenset(start_set),
            "final_coachID": final_main["coachID"],
            "final_coaches": frozenset(final_set),
            "coach_count": group["coachID"].nunique(),
            "in_season_change": int(not (start_set & final_set)),
            "any_in_season_change": int(stint_sets.nunique() > 1),
            "final_coach_win_rate": last["w"].sum(min_count=1) / games if games and games > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def team_seasons(raw: dict[str, pd.DataFrame], league: str = "NHL") -> pd.DataFrame:
    """Season results per team (league-relative), joined with coach summaries."""
    teams = raw["Teams"].loc[raw["Teams"]["lgID"].eq(league)].copy()
    if teams.empty:
        raise ValueError(f"No teams for league {league!r}")
    teams["franchID"] = teams["franchID"].fillna(teams["tmID"])
    for column in ["G", "W", "L", "T", "OTL", "Pts", "GF", "GA"]:
        teams[column] = pd.to_numeric(teams[column], errors="coerce")
    games = teams["G"].replace(0, np.nan)
    teams["points_pct"] = teams["Pts"] / (2 * games)          # share of available points
    teams["win_rate"] = teams["W"] / games
    teams["gf_pg"] = teams["GF"] / games
    teams["ga_pg"] = teams["GA"] / games
    teams["gd_pg"] = (teams["GF"] - teams["GA"]) / games

    by_year = teams.groupby("year")
    for column, name in [("points_pct", "points_z"), ("gf_pg", "gf_z"), ("ga_pg", "ga_z")]:
        std = by_year[column].transform("std").replace(0, np.nan)
        teams[name] = (teams[column] - by_year[column].transform("mean")) / std
    teams["n_teams"] = by_year["tmID"].transform("size")
    # Rank percentile: 0 = best team of the league, 1 = worst.
    teams["league_rank_pct"] = (by_year["points_pct"].rank(ascending=False, method="average") - 1) / (teams["n_teams"] - 1)
    division = teams["divID"].fillna("ALL")
    div_group = teams.groupby([teams["year"], division])["points_pct"]
    div_size = div_group.transform("size")
    teams["div_rank_pct"] = ((div_group.rank(ascending=False, method="average") - 1) / (div_size - 1).replace(0, np.nan))
    teams["made_playoffs"] = teams["playoff"].notna().astype(int)

    series = raw["SeriesPost"]
    wins = series.loc[series["lgIDWinner"].eq(league)].groupby(["year", "tmIDWinner"]).size()
    teams["playoff_series_won"] = [wins.get((y, t), 0) for y, t in zip(teams["year"], teams["tmID"])]

    # Form at the end of the season (Feb-Apr) relative to the whole season.
    splits = raw["TeamSplits"].loc[raw["TeamSplits"]["lgID"].eq(league)].copy()
    late_w = sum(splits[f"{m}W"].fillna(0) for m in ["Feb", "Mar", "Apr"])
    late_g = sum(splits[f"{m}{r}"].fillna(0) for m in ["Feb", "Mar", "Apr"] for r in ["W", "L", "T", "OL"])
    splits["late_win_rate"] = late_w / late_g.replace(0, np.nan)
    teams = teams.merge(splits[["year", "tmID", "late_win_rate"]], on=["year", "tmID"], how="left")
    teams["late_form"] = teams["late_win_rate"] - teams["win_rate"]

    summary = coach_seasons(clean_coaches(raw["Coaches"]))
    teams = teams.merge(summary, on=["year", "lgID", "tmID"], how="left", validate="one_to_one")
    teams = teams.sort_values(["franchID", "year"]).reset_index(drop=True)

    # Alternative label: did the starting coach of t also start t+1 (same franchise)?
    nxt = teams.groupby("franchID")["start_coachID"].shift(-1)
    teams["turnover"] = np.where(nxt.isna() | teams["start_coachID"].isna(), np.nan,
                                 (teams["start_coachID"] != nxt).astype(float))
    teams.loc[teams["in_season_change"].eq(1), "turnover"] = 1.0
    # Use the same game-independent source as future forecasts, even when a
    # preseason roster has zero games or the historical first stint is missing.
    starters = starting_coach_ids(raw["Coaches"]).rename("preseason_coachID")
    teams = teams.join(starters, on=["year", "lgID", "tmID"])
    teams["start_coachID"] = teams.pop("preseason_coachID")
    return teams.sort_values(["year", "tmID"]).reset_index(drop=True)
