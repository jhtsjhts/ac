# Data preparation (ranking)

## Operations and alignment with criteria

1. **Sampling for domain-specific purposes**:
   - Filtered `raw_data` from `1909-2009` multi-league data down to `lgID == "NHL"` and `year >= 1995` (all 82-game modern seasons; excludes the 48-game 1994 lockout and older eras).
   - Uses `1995` to compute lags, producing `377` modeling rows (`1996-2009`) and `30` test rows (`2010`).

2. **Data integration**:
   - Integrated 7 tables (`Teams`, `TeamSplits`, `TeamsPost`, `Scoring`, `Goalies`, `Coaches`, `Master`) across `raw_data` and `hockey_test_season`.
   - Matched franchise continuity via `franchID` (handling `ANA`/`AND`, `HAR`->`CAR`, `WIN`->`PHO`), linked `2003` directly to `2005` across the 2004 lockout, deduplicated `1998 DET` co-coaches, and aligned pre-season rosters/coaches via `stint == 1`.

3. **Feature engineering (14 pre-season features)**:
   - **Team lagged (`Teams`)**: `prev_rank`, `prev_pts_c` (season-centered points), `prev_pp_pk` (`PP% + PK%`), `prev_luck` (Pythagorean residual `W/G - GF^2/(GF^2+GA^2)`), `avg3_pts_c` (3-year rolling trend), `div_prev_pts_c` (mean prior strength of division rivals).
   - **Momentum & playoffs (`TeamSplits`, `TeamsPost`)**: `prev_late_w_pct` (Feb-Apr win%), `prev_post_g` (playoff games, structural `0` if missed).
   - **Roster, goalies, coach (`Scoring`, `Master`, `Goalies`, `Coaches`)**: `roster_prev_pts`, `roster_prev_pm`, `roster_avg_age`, `goalie_prev_sv`, `coach_win_pct` (cumulative strictly prior years), `new_coach`.

4. **Redundancy removal**:
   - Dropped raw target-leaking in-season totals (`W`, `L`, `T`, `OTL`, `GF`, `GA`, `Pts`, `PIM`) and redundant IDs (`lgID`, `coachID`).
   - Checked pairwise correlations (`|r| > 0.90`): dropped `prev_gd_pg` because it had `r = 0.965` with `prev_pts_c` (and `r = 0.904` with `roster_prev_pm`), leaving 0 pairs above `0.90`.

5. **Outliers, missing data, and transformations**:
   - **Outliers**: small-sample goalie save percentages (`goalie_prev_sv`) are clipped to `[0.85, 0.94]`; genuine extreme team seasons in 82-game NHL are retained.
   - **Missing data & scaling**: `4` inaugural expansion seasons (`NAS` 98, `ATL` 99, `CBS`/`MIN` 00) have `NaN` in `prev_*` and rookie coaches (`47` train, `3` test) have `NaN` in `coach_win_pct`. Imputation (`SimpleImputer(strategy="median")`) and scaling (`StandardScaler`) are fitted strictly inside training folds in `models/train.py` to prevent leakage.
   - **Imbalanced data**: division `rank` (`1..5`) is naturally balanced (20% per rank in every 5-team division).
   - **Feature selection & sampling for development**: handled strictly within training splits in `models/train.py` (filter `SelectKBest` + wrapper `RFE`).

- Reproducibility: `python ranking/dp/dp.py` -> outputs `team_features.csv` and `test_2010_features.csv`.
