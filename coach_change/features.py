"""Pre-season features for every (team, season t).

Rule: every value is computable on the day before the first game of season t.
That means results of seasons < t, plus the identity of the coach who starts
season t (announced before the season). Nothing about season t's games is used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import LABEL_COLUMNS

TEAM_FEATURES = [
    "prev_points_pct", "prev_win_rate", "prev_gf_pg", "prev_ga_pg", "prev_gd_pg",
    "prev_points_z", "prev_gf_z", "prev_ga_z", "prev_league_rank_pct", "prev_div_rank_pct",
    "prev_made_playoffs", "prev_playoff_series_won", "prev_late_form",
    "points_z_change", "mean_points_z_last3", "playoff_drought", "franchise_seasons",
]
ORGANISATION_FEATURES = [
    "prev_in_season_change", "in_season_changes_last3", "in_season_changes_last5",
    "distinct_coaches_last5", "offseason_change",
]
COACH_FEATURES = [
    "coach_team_tenure", "coach_promoted_interim", "coach_career_seasons",
    "coach_career_games", "coach_career_points_pct", "coach_career_playoff_win_rate",
    "coach_prior_teams", "coach_prior_dismissals", "coach_dismissal_rate",
    "coach_awards", "coach_former_player",
]
FEATURES = TEAM_FEATURES + ORGANISATION_FEATURES + COACH_FEATURES
FEATURE_GROUPS = {
    "team": TEAM_FEATURES, "organisation": ORGANISATION_FEATURES,
    "coach": COACH_FEATURES,
}
COACH_MODES = ("known", "unknown")
COACH_TEAM_FEATURES = ["coach_team_games", "coach_team_win_rate"]


def as_set(value) -> frozenset:
    return value if isinstance(value, frozenset) else frozenset()


class CoachHistory:
    """Career facts of every coach, queried 'as of' the start of a season."""

    def __init__(self, coaches: pd.DataFrame, all_coach_seasons: pd.DataFrame,
                 awards: pd.DataFrame, master: pd.DataFrame):
        self.coaches = coaches
        self.awards = awards.assign(year=pd.to_numeric(awards["year"], errors="coerce"))
        players = master.loc[master["coachID"].notna() & master["playerID"].notna()]
        debut = players[["firstNHL", "firstWHA"]].apply(pd.to_numeric, errors="coerce").min(axis=1)
        self.player_debut = debut.groupby(players["coachID"]).min().dropna().to_dict()
        starts = all_coach_seasons[["year", "start_coaches", "in_season_change"]].explode("start_coaches")
        self.starts = starts.rename(columns={"start_coaches": "coachID"})

    def as_of(self, coach_id: str, year: int) -> dict:
        past = self.coaches.loc[self.coaches["coachID"].eq(coach_id) & self.coaches["year"].lt(year)]
        starts = self.starts.loc[self.starts["coachID"].eq(coach_id) & self.starts["year"].lt(year)]
        games = past["g"].sum()
        post_games = past["postg"].sum()
        dismissals = int(starts["in_season_change"].sum())
        return {
            "coach_career_seasons": past["year"].nunique(),
            "coach_career_games": games,
            "coach_career_points_pct": (past["w"].sum() + 0.5 * past["t"].fillna(0).sum()) / games if games > 0 else np.nan,
            "coach_career_playoff_win_rate": past["postw"].sum() / post_games if post_games > 0 else np.nan,
            "coach_prior_teams": past["tmID"].nunique(),
            "coach_prior_dismissals": dismissals,
            "coach_dismissal_rate": dismissals / len(starts) if len(starts) else np.nan,
            "coach_awards": int((self.awards["coachID"].eq(coach_id) & self.awards["year"].lt(year)).sum()),
            "coach_former_player": int(self.player_debut.get(coach_id, np.inf) < year),
        }


def build_features(seasons: pd.DataFrame, rows: pd.DataFrame, history: CoachHistory,
                   label: str = "in_season", coach_mode: str = "known") -> pd.DataFrame:
    """Build the feature matrix for `rows` (columns year, lgID, tmID, franchID, name).

    The starting coach is read from `rows["start_coachID"]` when present (known
    pre-season); otherwise the coach who finished the previous season is assumed.
    In unknown mode every current-season identity is withheld, including in training.
    """
    if coach_mode not in COACH_MODES:
        raise ValueError(f"Unknown coach availability mode: {coach_mode}")
    franchises = {key: group.sort_values("year") for key, group in seasons.groupby("franchID")}
    out = []
    for team in rows.to_dict("records"):
        year = int(team["year"])
        past = franchises.get(team["franchID"], seasons.iloc[:0])
        past = past.loc[past["year"].lt(year)]
        row = {key: team.get(key) for key in ["year", "lgID", "tmID", "franchID", "name"]}
        row.update(dict.fromkeys(FEATURES, np.nan))
        row["franchise_seasons"] = len(past)

        coach = team.get("start_coachID") if coach_mode == "known" else None
        row["start_coach_source"] = "missing" if pd.isna(coach) else "known"
        row["start_coach_assumed"] = 0
        if not past.empty:
            prev = past.iloc[-1]
            for name in ["points_pct", "win_rate", "gf_pg", "ga_pg", "gd_pg", "points_z", "gf_z", "ga_z",
                         "league_rank_pct", "div_rank_pct", "made_playoffs", "playoff_series_won",
                         "late_form", "in_season_change"]:
                row[f"prev_{name}"] = prev[name]
            if len(past) >= 2:
                row["points_z_change"] = prev["points_z"] - past.iloc[-2]["points_z"]
            row["mean_points_z_last3"] = past.tail(3)["points_z"].mean()
            drought = 0
            for made in past["made_playoffs"].iloc[::-1]:
                if made:
                    break
                drought += 1
            row["playoff_drought"] = drought
            row["in_season_changes_last3"] = past.tail(3)["in_season_change"].sum()
            row["in_season_changes_last5"] = past.tail(5)["in_season_change"].sum()
            recent = past.tail(5)
            row["distinct_coaches_last5"] = len(set().union(*map(as_set, recent["start_coaches"]),
                                                            *map(as_set, recent["final_coaches"])))
            if pd.isna(coach) and pd.notna(prev["final_coachID"]):
                coach = prev["final_coachID"]
                row["start_coach_source"] = "previous"
                row["start_coach_assumed"] = 1
            if pd.notna(coach):
                final_prev = as_set(prev["final_coaches"])
                if row["start_coach_source"] == "known" and final_prev:
                    row["offseason_change"] = int(coach not in final_prev)
                    row["coach_promoted_interim"] = int(
                        coach in final_prev and coach not in as_set(prev["start_coaches"])
                    )
                tenure = 0
                for _, season in past.iloc[::-1].iterrows():
                    coached = as_set(season["start_coaches"]) | as_set(season["final_coaches"])
                    if coach not in coached:
                        break
                    tenure += 1
                row["coach_team_tenure"] = tenure
        if pd.notna(coach):
            row.update(history.as_of(coach, year))
        row["start_coachID"] = coach
        row["target"] = team.get(LABEL_COLUMNS[label], np.nan)
        out.append(row)
    return pd.DataFrame(out)


def build_dataset(seasons: pd.DataFrame, history: CoachHistory, label: str,
                  coach_mode: str = "known") -> pd.DataFrame:
    """Features + label for every historical team-season of the league."""
    rows = seasons[["year", "lgID", "tmID", "franchID", "name", "start_coachID", LABEL_COLUMNS[label]]]
    return build_features(seasons, rows, history, label, coach_mode)


def add_coach_team_features(
    dataset: pd.DataFrame, seasons: pd.DataFrame, coaches: pd.DataFrame,
) -> pd.DataFrame:
    """Add regular-season experience and wins of the starter with this franchise."""
    team_season_key = ["year", "lgID", "tmID"]
    stints = coaches[team_season_key + ["coachID", "g", "w"]].merge(
        seasons[team_season_key + ["franchID"]], on=team_season_key, validate="many_to_one",
    )
    by_coach_team = dict(tuple(stints.groupby(["lgID", "franchID", "coachID"])))
    games, win_rates = [], []
    for row in dataset.itertuples(index=False):
        if pd.isna(row.start_coachID):
            games.append(np.nan)
            win_rates.append(np.nan)
            continue
        career = by_coach_team.get((row.lgID, row.franchID, row.start_coachID))
        prior = career.loc[career["year"].lt(row.year)] if career is not None else stints.iloc[:0]
        games.append(prior["g"].sum(min_count=1) if not prior.empty else 0)
        recorded = prior.loc[prior["g"].gt(0) & prior["w"].notna()]
        win_rates.append(recorded["w"].sum() / recorded["g"].sum() if not recorded.empty else np.nan)
    return dataset.assign(coach_team_games=games, coach_team_win_rate=win_rates)
