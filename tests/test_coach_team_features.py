"""Check that the experimental features respect the prediction date and franchise."""

import unittest

import numpy as np
import pandas as pd

from coach_change import features


class CoachTeamFeaturesTests(unittest.TestCase):
    def test_only_earlier_stints_for_the_same_coach_and_franchise_count(self):
        seasons = pd.DataFrame(
            [(2006, "NHL", "OLD", "FR"), (2007, "NHL", "NEW", "FR"),
             (2007, "NHL", "OTHER", "OTHER"), (2008, "NHL", "NEW", "FR"),
             (2009, "NHL", "NEW", "FR")],
            columns=["year", "lgID", "tmID", "franchID"],
        )
        stints = pd.DataFrame(
            [(2006, "NHL", "OLD", "coach_a", 10, 4),
             (2007, "NHL", "NEW", "coach_a", 20, 12),
             (2007, "NHL", "NEW", "coach_a", 5, np.nan),
             (2007, "NHL", "NEW", "coach_a", 10, 5),
             (2007, "NHL", "NEW", "coach_b", 30, 20),
             (2007, "NHL", "OTHER", "coach_a", 20, 20),
             (2007, "WHA", "NEW", "coach_a", 40, 35),
             (2008, "NHL", "NEW", "coach_a", 60, 53),
             (2009, "NHL", "NEW", "coach_a", 82, 70)],
            columns=["year", "lgID", "tmID", "coachID", "g", "w"],
        )
        dataset = pd.DataFrame(
            [(2008, "NHL", "NEW", "FR", "coach_a", 1),
             (2008, "NHL", "OTHER", "OTHER", "new_coach", 0),
             (2008, "NHL", "EXP", "EXP", None, 0)],
            columns=["year", "lgID", "tmID", "franchID", "start_coachID", "target"],
        )
        self.assertTrue(hasattr(features, "add_coach_team_features"))
        result = features.add_coach_team_features(dataset, seasons, stints)
        pd.testing.assert_frame_equal(result[dataset.columns], dataset)
        # All four earlier stints count as games; the one without results
        # contributes neither games nor wins to the win-rate denominator.
        self.assertEqual(result.loc[0, "coach_team_games"], 45)
        self.assertAlmostEqual(result.loc[0, "coach_team_win_rate"], 21 / 40)
        self.assertEqual(result.loc[1, "coach_team_games"], 0)
        self.assertTrue(pd.isna(result.loc[1, "coach_team_win_rate"]))
        self.assertTrue(pd.isna(result.loc[2, "coach_team_games"]))
        self.assertTrue(pd.isna(result.loc[2, "coach_team_win_rate"]))
