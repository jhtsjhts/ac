"""Verify that the default team-season dataset excludes league aggregates."""

import unittest

from coach_change.data import clean_coaches, coach_seasons, load_raw, team_seasons
from coach_change.features import FEATURES, CoachHistory, build_dataset


class PreseasonFeaturesTests(unittest.TestCase):
    def test_league_aggregates_are_absent_from_the_training_data(self):
        raw = load_raw()
        for name in ("Teams", "Coaches"):
            raw[name] = raw[name].loc[raw[name]["year"].between(2008, 2009)]
        seasons = team_seasons(raw, "NHL")
        coaches = clean_coaches(raw["Coaches"])
        history = CoachHistory(coaches, coach_seasons(coaches), raw["AwardsCoaches"], raw["Master"])

        dataset = build_dataset(seasons, history, "in_season", "known")

        for column in ("league_change_rate_last5", "league_teams"):
            self.assertNotIn(column, dataset.columns)
            self.assertNotIn(column, FEATURES)
        self.assertEqual(dataset[FEATURES].shape, (60, 33))
        self.assertTrue(dataset.loc[dataset["year"].eq(2009), "prev_points_z"].notna().all())
