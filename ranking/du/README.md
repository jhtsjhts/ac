# Data understanding (ranking)

## Scope and pre-season alignment

- Historical data comes from modern NHL seasons (`1995-2009`, 403 team-seasons, with `2004` missing due to the lockout). Older seasons (`1990-1994`) are checked only to confirm schedule differences (`1994` had only 48 games).
- From `2000-2009` (270 team-seasons), the league layout is identical to `2010`: 30 teams split into 6 divisions of 5 teams playing 82 games each.
- In the `2010` test folder, we only know pre-season assignments (teams, coaches, starting rosters). Most of `2010` is present in history (`90.0%` of coaches, `84.8%` of skaters, `81.6%` of goalies), and historical pre-season rosters match `stint = 1`.

## Data quality (4 dimensions)

- **Completeness**: missing values in `Teams` come from rule changes rather than missing records (`T` ended in 2005, `OTL` started in 1999, `SoW`/`SoL` started in 2005, and `playoff` is blank when a team missed the playoffs).
- **Uniqueness**: no duplicate `(year, tmID)` rows in `Teams`; 1 duplicate `stint = 1` coach entry (`1998 DET`) handled in data preparation.
- **Consistency**: `G = W + L + T + OTL` and `Pts = 2W + T + OTL` hold across 100% of `1995-2009` NHL rows.
- **Validity and outliers**: `1994` had 48 games (excluded) and `2004` is absent; inside `1995-2009`, IQR flags 4 points outliers, 3 goal-difference outliers, and 4 penalty-minute outliers (all genuine strong or weak seasons).

## What the numbers show (in plain terms)

1. **League points keep creeping upward across eras**: average team points jumped from `82.0` (`1995-1998`) to `86.4` (`1999-2003`, overtime loser point) to `91.4` (`2005-2009`, shootout). Because 90 points meant something very different in 1996 than in 2009, we center points around each season's average (`pts_c`) before modeling.
2. **Last season's points and goal difference beat last season's rank**: teams that scored well above what they allowed (`prev_gd`) or finished with high centered points (`prev_pts_c`) are much more likely to finish near the top next year than simply assuming everyone repeats their exact division rank (`prev_rank`). Penalty minutes (`prev_pim`) barely relate to next-year standing.
3. **Your division rivals matter just as much as your own team**: fitting a 3-variable linear model with own prior points (`prev_pts_c`), division rivals' prior points (`div_prev_pts_c`), and penalty minutes (`prev_pim`) explains about a quarter of rank variance (`R^2 = 0.249`) with almost equal and opposite weights on own strength (`-0.039`) and division rivals' strength (`+0.037`). Being an average team in a weak division gives a much better rank than being the same team in a tough division.

## Visual exploration (4 data plots)

1. `01_points_by_season.png`: shows the 48-game 1994 lockout dip and the upward shift in points after the 1999 and 2005 rule changes.
2. `02_points_by_rank.png`: shows how much point totals overlap across division ranks 1 through 4 (around 85 to 98 points), so predicting raw points alone is not enough without comparing teams inside each division.
3. `03_goals_rank_pim_3d.png`: a 4-variable visual map plotting Goals For (x), Goals Against (y), Division Rank (color), and Penalty Minutes (circle size). Top-ranked teams (yellow/green) sit cleanly in the bottom-right (high scoring, low goals allowed), while large and small PIM circles appear across every rank.
4. `04_rank_transitions.png`: transition table showing that 1st and 5th place teams often stay put, whereas middle teams (ranks 2 to 4) swap places constantly.

![Team points by season](plots/01_points_by_season.png)

![Points overlap across division ranks](plots/02_points_by_rank.png)

![Goals for vs against by rank and PIM](plots/03_goals_rank_pim_3d.png)

![Rank transitions heatmap](plots/04_rank_transitions.png)

- Reproducibility: `python ranking/du/du.py`
