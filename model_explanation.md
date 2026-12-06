# Normalization and Model Explanation

## 1. Purpose of the project

The project uses historical hockey data to answer two questions:

1. How can teams, players, goalies, and coaches be compared fairly across seasons?
2. Can recent team performance provide a useful prediction of the next season's ranking or coaching changes?

The raw data contains totals from seasons with very different schedules, league sizes, rules, and scoring environments. The normalization scripts transform those totals into comparable variables. The model then uses a small selection of the normalized team variables to create simple historical predictions.

The implementation described here is in [`normalization_scripts/`](</home/koikoikoikoi/Documents/uni/meic/1ºs/ac/ac/normalization_scripts>) and [`model.py`](</home/koikoikoikoi/Documents/uni/meic/1ºs/ac/ac/model.py>).

---

## 2. Data normalization

### 2.1 What normalization means here

In this project, normalization does not mean splitting the data into database tables under 1NF, 2NF, or 3NF. It means cleaning the CSV data and deriving rates that make historical records more comparable.

For example, comparing a team's total goals in a 22-game season with a team's total goals in an 82-game season would be misleading. Dividing by games played produces a per-game statistic that is easier to compare.

The scripts:

1. Read files from `raw_data/`.
2. Interpret empty values and common missing-value strings as missing data.
3. Convert selected columns to numeric types.
4. Calculate rates and derived statistics.
5. Write new files to `normalized_data/`.

The raw files are not modified.

### 2.2 Shared utility functions

The common functions are defined in [`normalization_scripts/common.py`](</home/koikoikoikoi/Documents/uni/meic/1ºs/ac/ac/normalization_scripts/common.py>).

#### Loading CSV files

`load_csv()` reads a CSV from the `raw_data` directory. Empty strings, spaces, `NA`, and `N/A` are converted to pandas missing values (`NaN`).

#### Numeric conversion

`convert_numeric_columns()` converts specified columns with `pandas.to_numeric()`. Invalid numeric text is converted to missing data rather than causing the whole process to fail.

#### Safe division

`safe_divide()` replaces zero denominators with missing values before dividing. Therefore, a statistic such as `wins / games` is missing when the number of games is zero instead of producing an infinite value.

#### Saving output

`save_normalized()` creates the `normalized_data` directory if necessary and writes the result as a CSV without including the pandas index.

---

## 3. Team normalization

The team script is [`normalization_scripts/normalize_teams.py`](</home/koikoikoikoi/Documents/uni/meic/1ºs/ac/ac/normalization_scripts/normalize_teams.py>). It reads `raw_data/Teams.csv` and writes `normalized_data/teams.csv`.

### 3.1 Basic team statistics

| Statistic | Formula | Interpretation |
|---|---|---|
| `points_per_game` | `Pts / G` | Average standings points obtained per game |
| `win_rate` | `W / G` | Proportion of games won |
| `goals_for_per_game` | `GF / G` | Average goals scored per game |
| `goals_against_per_game` | `GA / G` | Average goals conceded per game |
| `goal_differential` | `GF - GA` | Total goals scored minus goals conceded |
| `goal_differential_per_game` | `(GF - GA) / G` | Average scoring margin per game |

The original identifiers and totals are retained together with these derived values:

```text
year, lgID, tmID, rank, G, W, Pts, GF, GA
```

The definitions are also listed in [`normalized_glossary.md`](</home/koikoikoikoi/Documents/uni/meic/1ºs/ac/ac/normalized_glossary.md>).

### 3.2 Why these statistics are useful

- `points_per_game` adjusts points for different season lengths.
- `win_rate` adjusts wins for different numbers of games.
- `goals_for_per_game` measures offensive production.
- `goals_against_per_game` measures defensive performance.
- `goal_differential_per_game` combines offense and defense into one scoring-margin measure.

The model uses `points_per_game` and `goal_differential_per_game` because they provide a compact description of team quality.

---

## 4. Coach normalization

The coach script is [`normalization_scripts/normalize_coaches.py`](</home/koikoikoikoi/Documents/uni/meic/1ºs/ac/ac/normalization_scripts/normalize_coaches.py>). It reads `raw_data/Coaches.csv` and writes `normalized_data/coaches.csv`.

It converts the season, stint, game, win, loss, tie, and postseason columns to numeric values and calculates:

| Statistic | Formula | Interpretation |
|---|---|---|
| `win_rate` | `w / g` | Regular-season wins per game coached |
| `postseason_win_rate` | `postw / postg` | Postseason wins per postseason game coached |

The coach output also retains:

```text
coachID, year, tmID, lgID, stint, g, w, postg, postw
```

The coach statistics are not used to calculate the team ranking in the current model. They are used to identify whether the coach changed between two seasons.

---

## 5. Historical context

The current model in `ac/model.py` uses the simpler normalized files from `ac/`. The more extensive historical-context functions are implemented in the separate [`ac_2/normalization_scripts/`](</home/koikoikoikoi/Documents/uni/meic/1ºs/ac/ac_2/normalization_scripts>) version.

That newer pipeline adds:

- Era labels such as `early_league`, `expansion`, `dead_puck`, and `post_lockout`
- Indicators for ties, overtime losses, and shootouts
- The expected number of NHL games in each season
- The number of teams qualifying for the playoffs
- Within-season and within-league z-scores
- Normalized player and goalie statistics

These features are useful because the league changed substantially over time. For example, schedules ranged from fewer than 20 games to 82 games, and the number of playoff teams also changed. The historical mappings are documented in [`changes.md`](</home/koikoikoikoi/Documents/uni/meic/1ºs/ac/ac/changes.md>).

---

## 6. What the model does

The implementation is a **simple baseline comparison and historical backtest**, not a fitted machine-learning model. It does not train a regression, classification, or neural-network model.

The model is implemented in [`model.py`](</home/koikoikoikoi/Documents/uni/meic/1ºs/ac/ac/model.py>).

It evaluates each target season using only seasons that occurred before it. This avoids using future information when constructing a prediction.

### 6.1 Input data

`load_data()` loads:

```text
normalized_data/teams.csv
normalized_data/coaches.csv
```

The default league is `NHL`, although another league can be selected with `--league`.

### 6.2 Historical window

For a target season, `available_history()` selects up to the three most recent seasons before that target year.

For example, if the target season is 2009 and the available previous seasons are 2008, 2007, and 2006, the history is ordered as:

```text
[2008, 2007, 2006]
```

The intended weights are:

```text
most recent season: 0.6
second most recent: 0.3
third most recent: 0.1
```

If a team is missing one of those seasons, the available weights are renormalized so that they still sum to one.

### 6.3 Actual and baseline rankings

`season_rank()` creates a consistent ranking by sorting teams in this order:

1. `Pts`, descending
2. `GF - GA`, descending
3. `GF`, descending

The resulting sequential positions are assigned as ranks from 1 onward.

The model calculates:

- `actual_rank`: ranking created from the target season
- `baseline_rank`: ranking from the immediately preceding season
- `simple_rank`: ranking from the model's weighted recent-performance score

This ranking is deliberately reconstructed from points and goal statistics rather than relying directly on the historical `rank` column. The historical meaning of `rank` changed across eras, so it is not always comparable between seasons.

### 6.4 Weighted team score

For each team and each available historical season, the model calculates:

```text
season_score =
    0.7 * points_per_game
  + 0.3 * goal_differential_per_game
```

The season scores are then combined using the recency weights:

```text
simple_score =
    0.6 * most_recent_score
  + 0.3 * second_recent_score
  + 0.1 * third_recent_score
```

The team with the largest `simple_score` receives `simple_rank = 1`.

The score gives more importance to points per game than to goal differential per game:

- 70% of each season's score comes from points per game.
- 30% comes from goal differential per game.

The model therefore assumes that recent results are more informative than older results and that standings performance is more important than scoring margin.

---

## 7. Coaching-change prediction

> **Note:** this section describes the early heuristic in `model.py`. The full machine-learning solution for task (b) — four models, walk-forward evaluation and analysis — is explained in **Part B** at the end of this document.

The model compares the first and final coach recorded for each team-season using `coach_at_season()`.

### 7.1 Actual coaching change

The actual label is calculated as:

```text
actual_coach_change = 1
```

when the final coach of the previous season is different from the first coach of the target season.

Otherwise:

```text
actual_coach_change = 0
```

This represents whether a team began the target season with a different coach from the one who finished the previous season.

### 7.2 Baseline prediction

The baseline always predicts no coaching change:

```text
baseline_coach_change = 0
```

This is a deliberately simple reference point. A more sophisticated rule must perform better than this baseline to be useful.

### 7.3 Simple prediction rule

The simple rule predicts a coaching change when the team's previous-season `points_per_game` is below the median points per game of all teams in that previous season:

```text
simple_coach_change =
    1 if previous_team_points_per_game < previous_season_median
    0 otherwise
```

This tests the hypothesis that teams performing below the previous season's middle point are more likely to change coaches.

It is a heuristic, not a causal claim. Poor performance may be associated with coaching changes, but this model does not prove that poor performance causes them.

---

## 8. Statistics printed by the model

For each evaluable season, `report()` prints four sections.

### 8.1 Ranking table

The ranking table contains:

| Column | Meaning |
|---|---|
| `tmID` | Team identifier |
| `actual_rank` | Rank reconstructed from the target season's results |
| `baseline_rank` | Previous-season rank |
| `simple_rank` | Rank produced by the weighted recent-performance score |

The table is sorted by `actual_rank`, so the strongest actual team appears first.

### 8.2 Coaching-change lists

The model prints:

- `Actual`: teams for which a coaching change really occurred
- `Predicted`: teams selected by the simple below-median rule
- `Baseline`: always an empty list because the baseline predicts no changes

These lists show exactly which teams are counted as positive cases for the coaching-change metrics.

### 8.3 Ranking MAE

`Ranking MAE` means **mean absolute error** between predicted and actual ranks:

```text
MAE = mean(abs(actual_rank - predicted_rank))
```

Interpretation:

- `0` means perfect rank predictions.
- A value of `2` means predictions are, on average, two ranking positions away from the actual rank.
- Lower is better.

The model reports MAE for:

- `baseline_rank`
- `simple_rank`

### 8.4 Spearman rank correlation

`Ranking Spearman` is Spearman's rank correlation between predicted and actual rankings.

Interpretation:

- `1` means the order is identical.
- `0` means there is no monotonic relationship.
- `-1` means the order is reversed.
- Higher is better.

This metric evaluates whether the model identifies the ordering of teams, even when individual positions are not exact.

### 8.5 Precision

Precision answers:

> Of the teams predicted to change coaches, how many actually changed coaches?

```text
precision = true positives / (true positives + false positives)
```

High precision means the model's coaching-change alerts are usually correct.

### 8.6 Recall

Recall answers:

> Of all teams that actually changed coaches, how many did the model identify?

```text
recall = true positives / (true positives + false negatives)
```

High recall means the model misses relatively few actual changes.

### 8.7 F1 score

The F1 score combines precision and recall using their harmonic mean:

```text
F1 = 2 * precision * recall / (precision + recall)
```

Interpretation:

- `1` means perfect precision and recall.
- `0` means the model has no useful positive predictions.
- Higher is better.

F1 is useful here because coaching changes may be less frequent than non-changes. Accuracy alone could look high simply by predicting no change every time.

---

## 9. Overall results

When the program is run without `--year`, it evaluates every season for which enough previous data exists.

It then concatenates all per-season prediction tables and prints an `Overall results` section. The same ranking and coaching metrics are recalculated over all evaluated team-season rows.

This gives an aggregate view, but it should be interpreted carefully:

- Each season can have a different number of teams.
- Historical rules and schedules changed.
- Rows from different seasons are not completely independent.
- The model is intentionally simple and should be treated as a baseline for comparison.

## 10. Running the model

Evaluate every possible NHL season:

```bash
python model.py
```

Evaluate one season:

```bash
python model.py --year 2009
```

Evaluate another league:

```bash
python model.py --league WNBA
```

The selected league must exist in the normalized team and coach CSV files.

## 11. Main limitations

The current implementation is useful as a transparent baseline, but it has several limitations:

1. It uses only two team features: points per game and goal differential per game.
2. It does not train model parameters from data.
3. The coaching-change rule uses only the previous season's points per game.
4. It does not account for injuries, payroll, player quality, ownership, or other contextual factors.
5. The historical `rank` field is not used directly because its meaning changes across eras.
6. Missing seasons or missing team records can cause a team to be excluded from a prediction table.
7. Historical changes in league rules and schedules can still affect comparability, even after per-game normalization.

The main value of this implementation is therefore interpretability: every prediction and every metric can be traced directly to a small number of explicit formulas.

---
---

# Part B — Task (b): predicting which teams will change coach

This part explains the solution to task (b): the problem definition, the features, the **4 models** compared, the evaluation protocol, the results, the choice of the final configuration and the prediction for the 2010/11 test season.

## Summary

| | |
|---|---|
| **Goal** | On the day before the first game, predict the set of teams that will change coach **during** the season |
| **Training data** | NHL seasons 1967–2009 (938 team-seasons, 20.3% with a change) |
| **Features** | 33 pre-season features: team (17), organisation (5), coach who starts the season (11) |
| **Models** | Logistic Regression, Random Forest, Gradient Boosting, SVM (RBF) + 2 baselines |
| **Validation** | *Walk-forward* over 19 seasons (1990–2009): 522 team-seasons, 89 changes |
| **Final configuration** | **Gradient Boosting + fixed threshold of 0.50** (`--rule p50`), chosen by the highest validation F1 (0.341) |
| **Unbiased estimate** | Nested selection (choosing the pair with earlier seasons only): F1 **0.284** in 1995–2009, vs. 0.250 for the "worst teams" baseline |
| **Probabilities** | Calibrated (Platt) inside the walk-forward: GB Brier 0.187 → 0.137; in 2010 the model expects 3.6 changes |
| **2010/11 test** | 9 teams flagged; the **2** real changes (NYI, NJD) are among them. Precision 22.2%, recall 100%, F1 0.364 |

Code:

| File | Role |
|---|---|
| [`predict_coach_changes.py`](predict_coach_changes.py) | Main script: validation, comparison, report, figures and final prediction |
| [`coach_change/data.py`](coach_change/data.py) | Reads the tables and builds one row per team-season, with the target |
| [`coach_change/features.py`](coach_change/features.py) | Builds the 33 pre-season features (past information only) |
| [`coach_change/models.py`](coach_change/models.py) | The 4 models, their hyperparameter grids and the 2 baselines |
| [`coach_change/evaluation.py`](coach_change/evaluation.py) | Walk-forward, decision rules, metrics, bootstrap, Friedman, importance, nested selection, calibration |
| [`coach_change/report.py`](coach_change/report.py) | Figures and tables of the automatic report |
| [`coach_change_experiments.md`](coach_change_experiments.md) | Log of the experiments that led to the final configuration |

This version replaces the first version (`coach_model.py` / `coach_experiment.py`), which is still available in the git history. The differences are listed in section B.12.

---

## B.1 The problem

The assignment asks for "the set of teams that will change coach" in the test season, assuming the prediction is made **on the day before the first game**.

At that point, the coach who will start the season **is already known** (off-season hirings have already happened). So the only change that is still uncertain is a **change during the season**: the coach who starts the season leaves before the end.

### Target definition (`in_season`, main definition)

For each team and season `t`, using the `Coaches` table:

```text
start_coaches = coaches with the lowest stint of the season
final_coaches = coaches with the highest stint of the season

change = 1  if  start_coaches ∩ final_coaches = ∅
change = 0  otherwise
```

In other words: **the coach who started the season is not the one who finished it.** Important details:

- **Co-coaches** share the same stint, so coaches are handled as sets (e.g. DET 1998).
- **Interim coaches who hand the job back do not count.** OTT 2001: Martin → Neilson (2 games) → Martin. The coach who starts is the one who finishes, so `change = 0`.
- Rows with `g = 0` (stints without games) are ignored.

### Alternative definitions

| Option | Definition | Use |
|---|---|---|
| `--label any_in_season` | Any difference between the coach sets of the stints, including an interim who later hands the job back | To adapt the target if the instructor counts temporary replacements |
| `--label turnover` | The coach who starts `t` is not the one who starts `t+1` (leaves during **or** after the season) | Sensitivity analysis (B.9). Not the main definition because it includes decisions made after the season ends |

### How frequent is it?

![Change rate per season](plots/coach_change/in_season/known/change_rate_by_season.png)

Since 1967 (start of the NHL expansion era), **20.3%** of teams changed coach during the season (190 of 938). The rate varies a lot between seasons (from 8% to 44%). The problem is **imbalanced** (1 positive for every 4 negatives) and **noisy**: a dismissal depends on factors that are not in the data (injuries, ownership, locker room, market).

---

## B.2 Data used

| Table | Used for |
|---|---|
| `Teams` | Previous-season results (points, goals, playoffs, division) |
| `Coaches` | Target; who starts the season; each coach's career (all leagues) |
| `TeamSplits` | Form at the end of the previous season (Feb.–Apr.) |
| `SeriesPost` | Playoff series won in the previous season |
| `AwardsCoaches` | Coach awards before the season |
| `Master` | Whether the coach was a player (has both `playerID` and `coachID`) |

The model uses the **NHL** only. Coaching careers include all leagues (e.g. WHA), because that experience is also known before the season.

**Training seasons:** from **1967** onwards. Before 1967 the league had only 6 teams and the context was very different. Older seasons are still used to compute *history* (e.g. a coach's career), but not as training examples. The 2004 season does not exist (lockout); the code works with "previous available season", not "year − 1".

**Test season:** the `hockey_test_season/` folder contains the 30 teams of 2010 (`Teams.csv`) and the coach who starts the season for each one (`Coaches.csv`), without results.

---

## B.3 Features (33)

**Golden rule:** each feature of a row (team, season `t`) may only use information that exists **on the day before the first game of season `t`**. That means: results of seasons `< t` and the **identity** of the coach who starts season `t`. Nothing from the games of season `t` is used: neither the coach's `g`/`w` in that season nor how many stints there were. In the code this is guaranteed by construction: every history lookup filters `year < t` (see `CoachHistory.as_of` and `build_features` in [features.py](coach_change/features.py)).

All team statistics are **relative to the league** (z-score or percentile within the season), so that they are comparable across eras with different schedules and scoring levels.

### Team — previous season (17)

| Feature | Meaning |
|---|---|
| `prev_points_pct`, `prev_win_rate` | % of possible points and % of wins |
| `prev_gf_pg`, `prev_ga_pg`, `prev_gd_pg` | Goals for / against / difference per game |
| `prev_points_z`, `prev_gf_z`, `prev_ga_z` | The same values as z-scores within the season |
| `prev_league_rank_pct`, `prev_div_rank_pct` | Position in the league and division (0 = 1st, 1 = last) |
| `prev_made_playoffs`, `prev_playoff_series_won` | Did the team make the playoffs? How many series did it win? |
| `prev_late_form` | Win % in Feb.–Apr. minus the season win % (did the team finish well or badly?) |
| `points_z_change` | Change in the points z-score between the last two seasons (is the team getting worse?) |
| `mean_points_z_last3` | Average over the last 3 seasons ("structural" level) |
| `playoff_drought` | Consecutive seasons without playoffs |
| `franchise_seasons` | Number of previous seasons of the franchise (expansion teams) |

### Organisation (5)

| Feature | Meaning |
|---|---|
| `prev_in_season_change` | Did the team change coach during the previous season? |
| `in_season_changes_last3`, `..._last5` | Number of mid-season changes in the last 3/5 seasons (club instability) |
| `distinct_coaches_last5` | Distinct coaches in the last 5 seasons |
| `offseason_change` | Is the coach who starts the season new (hired in the off-season)? |

### Coach who starts the season (11)

| Feature | Meaning |
|---|---|
| `coach_team_tenure` | Consecutive seasons already spent with this team |
| `coach_promoted_interim` | Was this the interim who finished the previous season and kept the job? |
| `coach_career_seasons`, `coach_career_games` | Experience as head coach |
| `coach_career_points_pct` | Career % of points |
| `coach_career_playoff_win_rate` | Career playoff win % |
| `coach_prior_teams` | Number of different teams coached before |
| `coach_prior_dismissals`, `coach_dismissal_rate` | How many times (and in what proportion) the coach started a season and did not finish it |
| `coach_awards` | Coaching awards (e.g. Jack Adams) before the season |
| `coach_former_player` | Was the coach a professional player? |

### Features tested and not included

The decisions below were made with Gradient Boosting, the `top_k` rule and the same 19 validation seasons. Details are in the [experiment log](coach_change_experiments.md).

| Experiment | Result in the 1990–2009 validation | Decision |
|---|---|---|
| Remove `league_change_rate_last5` and `league_teams` (35 → 33 features). They are constant within each season, so they do not help to tell teams of the same season apart | F1 0.306 → **0.328**; AP 0.301 → **0.315**. In 2005–2009: F1 0.453 → 0.491, AP 0.442 → 0.416 | Removed |
| Add `coach_team_games` and `coach_team_win_rate` (coach's history with the club), on top of the 35-feature base | F1 0.306 → 0.328; AP 0.301 → 0.294. In 2005–2009: same F1, lower AP | Not included (AP dropped and the F1 gain is 2 hits) |

### What the data show before any model

![Change rate by feature](plots/coach_change/in_season/known/change_rate_by_feature.png)

- Teams that finished in the bottom half of the table change more often (≈26% in the two bottom quintiles, vs. 15–17% in the others).
- Coaches with a poor career record are dismissed much more often (31% in the lowest quintile vs. 12% in the highest). This is the strongest single-feature relationship.
- A coach hired in the off-season gets a small "grace period" (17% vs. 21%).
- The effect of **tenure** is not linear:

| Seasons with the team | 0 | 1 | 2 | 3–4 | 5+ |
|---|---|---|---|---|---|
| Change rate | 16.8% | 18.4% | 25.9% | 28.5% | 12.2% |

The risk rises when the grace period ends (2–4 seasons) and falls for well-established coaches. A linear model cannot represent this "inverted U" shape. Tree models can, which explains part of the Gradient Boosting advantage (B.7).

### Preprocessing

Each model contains a `Pipeline` that is **fitted on the training data only** of each split:

1. `SimpleImputer(strategy="median", add_indicator=True)`: missing values (e.g. a first-time coach has no `coach_career_points_pct`) are filled with the training median, and a "was missing" indicator column is added. Being a first-time coach is useful information.
2. `StandardScaler` for Logistic Regression and SVM (scale-sensitive). Trees do not need it.

---

## B.4 Models and baselines

The four classifiers receive the same 33 pre-season features and learn to
estimate each team's risk of a coaching change. Each one combines the
features in a different way. A decision rule (B.5) then turns the risk
values into the predicted list.

- **Logistic Regression.** Learns a weight for each feature, adds up the
  contributions and turns the sum into an estimate between 0 and 1 with the
  logistic function. The coefficients help to interpret the model, but they
  describe associations in the data. [scikit-learn documentation](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)
- **Random Forest.** Trains 300 trees on random samples of the data and
  considers random subsets of features at each split. The risk is the
  average of the trees' estimates. A tree can learn, for example, that a
  drop in performance weighs differently depending on how long the coach
  has been with the team. [scikit-learn documentation](https://scikit-learn.org/stable/modules/ensemble.html#random-forests)
- **Gradient Boosting.** Builds small trees in sequence. Each new tree
  corrects the error of the previous ones. The implementation used,
  `HistGradientBoostingClassifier`, bins numeric values to search for tree
  splits with less computation. [scikit-learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html)
- **SVM with RBF kernel.** Learns a non-linear boundary between the
  "changes" and "keeps" classes based on the examples most relevant to that
  separation (support vectors). The probability is estimated from the
  decision value (Platt calibration). [scikit-learn documentation](https://scikit-learn.org/stable/modules/svm.html#scores-and-probabilities)

| Model | Hyperparameters compared in the inner validation |
|---|---|
| Logistic Regression | `C` ∈ {0.003, 0.01, 0.03, 0.1, 0.3, 1}. Controls the regularisation strength. |
| Random Forest | `max_depth` ∈ {3, 6, no limit} and `min_samples_leaf` ∈ {5, 20}. The number of trees is fixed at 300. |
| Gradient Boosting | `learning_rate` ∈ {0.03, 0.1}, `max_depth` ∈ {2, 3} and `max_iter` ∈ {100, 250}. |
| SVM with RBF kernel | `C` ∈ {0.1, 0.3, 1, 3} and `gamma` ∈ {scale, 0.01}. `gamma` controls the influence of each example. |

To give more weight to the rare class, the models use `class_weight="balanced"`
(in the Random Forest, `"balanced_subsample"`, which computes the weights on
each tree's sample). This helps ranking, but **inflates the probabilities**.
That is why, in each training run, the raw risk is corrected by a **Platt
calibration** (see B.5 and B.7). [Implementation](coach_change/models.py)

### Baselines

| Baseline | Rule | What it checks |
|---|---|---|
| **Nobody changes** (`no_change`) | Assigns zero risk to every team and returns an empty list. | Shows that accuracy can be high (≈83%) while missing every change. That is why accuracy is not used. |
| **Worst previous season** (`worst_teams`) | Ranks by the negative of `prev_points_z` and picks the `k` teams with the worst record. | Measures whether the models do better than the heuristic "the losing coach gets fired". |

---

## B.5 Evaluation protocol

### Walk-forward

The data are **temporal**. A random train/test split would let the model "see the future" (e.g. train on 2008 and test on 2003), so it is not valid. We use a **walk-forward evaluation** (rolling origin), which simulates the real situation season by season:

```text
For each test season T = 1990, 1991, …, 2009   (19 seasons, 522 team-seasons, 89 changes)

  training = seasons 1967 … T-1
  ┌──────────────────────────────────────────────────────────┐
  │ 1) Tuning (inner validation, also walk-forward)          │
  │    for each hyperparameter combination:                  │
  │      predict T-5 with a model trained up to T-6          │
  │      …                                                   │
  │      predict T-1 with a model trained up to T-2          │
  │    pick the combination with the highest Average Prec.   │
  │ 2) Learn decision thresholds and the calibration on      │
  │    those predictions                                     │
  │ 3) Refit on ALL seasons up to T-1                        │
  │ 4) Predict season T  (only now is T looked at)           │
  └──────────────────────────────────────────────────────────┘
```

- **No decision** (hyperparameters, threshold, calibration, preprocessing) uses the season being evaluated.
- The model is refitted 19 times and the hyperparameters may change from season to season (Gradient Boosting used 5 different combinations; see `fold_details.csv`).
- The 19 seasons give 522 out-of-sample predictions. This is a much more stable estimate than evaluating a single season (2009 has only 3 changes).

### Metrics

| Metric | What it measures | Note |
|---|---|---|
| **Average Precision (AP, PR-AUC)** | Quality of the risk ranking, focused on the positives | Used to tune the hyperparameters. Random value = base rate (0.17) |
| ROC AUC | Probability that a team that changes gets a higher risk than one that does not | 0.5 = random |
| Brier score | Squared error of the probabilities (calibration) | Lower is better. Always predicting 0.17 gives ≈0.141 |
| Precision / Recall / **F1** | Quality of the predicted **set** of teams | This is what the assignment asks for. Used to choose the final configuration |

### Probability calibration

The raw risk produced by the models is inflated by `class_weight="balanced"`. In each training run (for each season T), a **Platt calibration** is fitted on the inner validation predictions (the same seasons T-5 … T-1 used for tuning):

```text
calibrated probability = sigmoid(a · logit(raw risk) + b)
```

Since `a > 0`, the transformation is **monotonic**: it does not change the order of the teams, so AP, ROC AUC and the `top_k`, `threshold_f1` and `threshold_f05` rules stay the same. What changes is the meaning of the numbers: a calibrated probability of 0.30 means "≈30% of teams with this value change coach". If the inner validation has no signal (`a ≤ 0`), the probability becomes the base rate.

### From risk to a set of teams: decision rules

The model gives a risk per team, but the assignment asks for a **set**. Five rules were compared:

| Rule | Definition |
|---|---|
| `top_k` | The *k* riskiest teams, with *k* = change rate of the last 10 seasons × number of teams (k between 4 and 6; k = 5 in 2010) |
| `threshold_f1` | Risk ≥ the threshold that maximised F1 in the inner validation |
| `threshold_f05` | Risk ≥ the threshold that maximised F0.5 (more weight on precision) |
| `p50` | **Raw** (uncalibrated) risk ≥ 0.50 |
| `expected_count` | The *n* riskiest teams, with *n* = sum of the season's calibrated probabilities (the number of changes the model expects). Unlike `top_k`, *n* adapts to the season: if many teams are at risk, it flags more |

All rules are computed with seasons before the evaluated season only. `top_k` uses the same *k* for every model and for the baseline, so its F1 directly compares the **ranking ability**. Note: the "0.50" of `p50` is on the model's raw scale and does **not** mean a 50% probability (on the calibrated scale, a raw GB score of 0.50 in 2010 corresponds to ≈0.21).

The final model + rule pair is chosen by the pooled F1 over the 19 seasons (B.8). Since that choice looks at all seasons, its real quality is estimated separately with **nested selection** (B.8).

---

## B.6 Statistical analysis

With so few positives per season, we need to know whether the differences between models are real or noise:

1. **95% bootstrap confidence intervals**: **whole seasons** are resampled (not rows, because teams of the same season are not independent) 1000 times.
2. **Paired bootstrap** against the best model: in each resample, the difference between two models is computed **on the same seasons**. If the interval of the difference does not contain 0, the difference is consistent.
3. **Friedman test** on the per-season AP, with the average rank of each model.
4. **Out-of-sample permutation importance**: in each test season one feature (or a whole group) is shuffled and the drop in AP is measured.
5. **Ablation**: the whole experiment is repeated **without the coach features**.

---

## B.7 Validation results (1990–2009)

All numbers are **out-of-sample** predictions for 1990–2009 (19 seasons, 522 team-seasons, 89 changes, base rate 17.0%), with 33 features and the starting coach known. Automatically generated report: [`outputs/coach_change/in_season/known/report.md`](outputs/coach_change/in_season/known/report.md).

### Main table (ranking + `top_k` rule, the same for all)

| Model | Avg. Precision | ROC AUC | Brier (raw) | Brier (calibrated) | **F1 (top-k)** | Hits / predicted |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.234 | 0.595 | 0.228 | 0.140 | 0.197 | 18 / 94 |
| Random Forest | 0.251 | 0.606 | 0.172 | 0.140 | 0.295 | 27 / 94 |
| **Gradient Boosting** | **0.315** | **0.631** | 0.187 | **0.137** | **0.328** | **30 / 94** |
| SVM (RBF) | 0.270 | 0.589 | 0.140 | 0.140 | 0.262 | 24 / 94 |
| Baseline: nobody changes | 0.170 | 0.500 | – | – | 0 | 0 / 0 |
| Baseline: worst previous season | 0.222 | 0.578 | – | – | 0.262 | 24 / 94 |

95% intervals for Gradient Boosting: AP [0.222, 0.411], ROC AUC [0.541, 0.723], F1 top-k [0.223, 0.415].

![Metrics with confidence intervals](plots/coach_change/in_season/known/metrics_with_ci.png)

![Precision-recall curves](plots/coach_change/in_season/known/pr_curves.png)

![ROC curves](plots/coach_change/in_season/known/roc_curves.png)

### Interpretation

**1. Gradient Boosting is the best at ranking risk.** It has the highest AP (0.315, almost twice the 0.17 base rate) and the highest ROC AUC. Paired bootstrap (difference = other − GB):

| Comparison | AP difference | 95% CI | F1 top-k difference | 95% CI |
|---|---|---|---|---|
| Logistic Regression | −0.080 | [−0.139, −0.017] | −0.132 | [−0.221, −0.043] |
| Random Forest | −0.061 | [−0.107, −0.016] | −0.035 | [−0.102, 0.034] |
| SVM | −0.044 | [−0.107, 0.015] | −0.067 | [−0.160, 0.011] |
| "Worst teams" baseline | −0.091 | [−0.166, −0.012] | −0.068 | [−0.165, 0.043] |

- In **ranking (AP)**, GB is consistently better than LR, RF and the baseline. Against the SVM the difference is not significant.
- In the **set (F1 top-k)**, GB is only significantly better than LR. With ≈5 changes per season, 19 seasons are not enough to separate the other F1 differences from noise.

**2. Differences between seasons are large.** In the Friedman test on per-season AP, χ² = 8.50 and p = 0.075 (not significant at 5%). Average ranks (1 = best): GB 2.40, RF 2.68, SVM 2.84, LR 3.40, baseline 3.68. The order is the same as in the pooled metrics.

![F1 per season](plots/coach_change/in_season/known/f1_per_season.png)

There are seasons in which every model fails (1992, F1 = 0) and others in which all of them do well (1994, F1 ≈ 0.57). A large part of the dismissals cannot be predicted with these data.

**3. Calibration: the raw risk is inflated; after calibration it is realistic.**

![Calibration](plots/coach_change/in_season/known/calibration.png)

- **Before (left panel):** because of `class_weight="balanced"`, LR and the tree models assign risks above the real frequency: when GB says ≈0.65, the observed rate is ≈0.33. The SVM already has an internal Platt calibration, but it squeezes everything close to 0.17 (it never reaches 0.5).
- **After (right panel):** with the Platt calibration learned on the inner validation, the points lie close to the diagonal. The mean probability predicted by GB is 0.173 for a real rate of 0.170, and the Brier score drops from 0.187 to **0.137**. It is the only model below always predicting the base rate (≈0.141), although only slightly.
- Calibrated probabilities never exceed ≈0.35: **no team has more than a one-in-three chance of changing coach**. This is the limit of what the data can predict.
- The 0.50 threshold of the `p50` rule is on the raw scale. It does not mean "50% probability": in validation, the flagged teams changed coach in 28% of cases.

### Decision rules

![Decision rules](plots/coach_change/in_season/known/decision_rules.png)

Pooled F1 over 1990–2009 (19 seasons, 89 changes):

| Model | `top_k` | `threshold_f1` | `threshold_f05` | `p50` | `expected_count` |
|---|---|---|---|---|---|
| Logistic Regression | 0.197 | 0.281 | 0.226 | 0.285 | 0.222 |
| Random Forest | 0.295 | 0.293 | 0.217 | 0.205 | 0.271 |
| **Gradient Boosting** | 0.328 | 0.333 | 0.205 | **0.341** | 0.333 |
| SVM | 0.262 | 0.302 | 0.260 | 0.000 | 0.295 |
| "Worst teams" baseline (top-k) | 0.262 | | | | |

Gradient Boosting in detail:

| Rule | Alerts | Hits | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **`p50`** | 134 | 38 | 28.4% | 42.7% | **0.341** |
| `threshold_f1` | 181 | 45 | 24.9% | 50.6% | 0.333 |
| `expected_count` | 91 | 30 | 33.0% | 33.7% | 0.333 |
| `top_k` | 94 | 30 | 31.9% | 33.7% | 0.328 |
| `threshold_f05` | 38 | 13 | 34.2% | 14.6% | 0.205 |

- `top_k` and `expected_count` predict a number of changes close to the real one (94 and 91 for 89) and have the best precision among the rules with reasonable recall. `expected_count` does the same as `top_k` with fewer alerts, because the number of teams comes from the model itself.
- `p50` and `threshold_f1` raise more alerts: they gain recall at the cost of precision.
- `threshold_f05` learns high thresholds from few examples and ends up flagging very few teams.
- The rules that depend on the raw scale behave very differently from one model to another (e.g. `p50` never flags anyone with the SVM). `expected_count`, which uses the calibrated probabilities, is stable across the 4 models (87–91 alerts).

### What the model learned (permutation importance)

![Importance — Gradient Boosting](plots/coach_change/in_season/known/importance_gradient_boosting.png)

Drop in AP when each feature group is shuffled:

| Feature group | GB | LR | RF | SVM |
|---|---|---|---|---|
| Team | 0.116 | 0.035 | 0.070 | 0.092 |
| **Coach** | 0.105 | 0.008 | 0.030 | 0.035 |
| Organisation | −0.006 | 0.016 | 0.000 | 0.014 |

- GB relies on **two** sources of information: team performance and the coach's profile.
- GB's most important feature is **`coach_team_tenure`** (0.067), the tenure with the team. This is the non-linear relationship from section B.3, which LR cannot use.
- Next come `prev_win_rate` (0.043), `prev_ga_pg` (0.031), `points_z_change` (0.025), `prev_ga_z` (0.020), `prev_gd_pg` (0.017) and `coach_awards` (0.013).
- LR relies on simple linear effects: `offseason_change`, `prev_made_playoffs`, `prev_win_rate`.

### Ablation: without the coach features

| Model | AP (all → without coach) | ROC AUC (all → without coach) |
|---|---|---|
| Logistic Regression | 0.234 → 0.221 | 0.595 → 0.559 |
| Random Forest | 0.251 → 0.220 | 0.606 → 0.557 |
| **Gradient Boosting** | **0.315 → 0.191** | 0.631 → 0.537 |
| SVM | 0.270 → 0.208 | 0.589 → 0.561 |

Without the coach features **every model gets worse** and falls to (or below) the level of the "worst previous season" baseline (AP 0.222). **Knowing who the coach starting the season is, is the main contribution of this solution.** Knowing only how the team played the previous year is not enough.

---

## B.8 Choice of the final configuration

**Criterion:** the model + rule pair with the highest **pooled F1** over the 19 validation seasons, because F1 directly evaluates the set of teams the assignment asks for. AP is used to compare the ranking.

**Choice:** **Gradient Boosting + `p50`** (F1 0.341). Best rule of each model:

| Model or baseline | Best rule | Alerts | Hits | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| **Gradient Boosting** | `p50` | 134 | 38 | 28.4% | 42.7% | **0.341** |
| SVM | `threshold_f1` | 209 | 45 | 21.5% | 50.6% | 0.302 |
| Random Forest | `top_k` | 94 | 27 | 28.7% | 30.3% | 0.295 |
| Logistic Regression | `p50` | 206 | 42 | 20.4% | 47.2% | 0.285 |
| Worst previous season | `top_k` | 94 | 24 | 25.5% | 27.0% | 0.262 |

Caveats:

- The difference between `p50` and the other GB rules is small: `p50` − `threshold_f1` = +0.007, 95% CI [−0.030, 0.048]. The choice of rule hardly matters; what matters is the model.
- Against the "worst teams" baseline, GB + `p50` gains +0.079 F1, 95% CI [−0.025, 0.180]: over 19 seasons the F1 advantage is not significant, although the AP advantage is (B.7).
- In the 5 most recent seasons (2005–2009), GB with `top_k` reached F1 0.491, `p50` 0.471 and the "worst teams" baseline 0.226 (difference GB top-k − baseline +0.264, 95% CI [0.113, 0.407]).
- The `--rule auto` option chooses among the 5 rules of the 4 models (20 pairs) and, with these data, arrives at GB + `p50`. The final prediction can be obtained with or without `--rule p50`.

### Unbiased estimate: nested selection

The F1 of 0.341 is the **best of 20 pairs** evaluated on the same seasons, so it is optimistic: part of the value comes from having picked, with the results in view, the pair that got luckiest. To measure what the procedure "choose the best pair and predict" is really worth, the choice was repeated **inside** the walk-forward:

```text
For each season T = 1995, …, 2009:
  choose the model + rule pair with the highest F1 on validation seasons 1990 … T-1
  apply that pair to season T
```

The predictions for the earlier seasons were already made without seeing T, so season T never influences the choice. The first 5 seasons (1990–1994) only serve as initial history.

| Procedure (1995–2009, 14 seasons, 74 changes) | Alerts | Hits | Precision | Recall | **F1** | 95% CI |
|---|---|---|---|---|---|---|
| **Nested selection** (honest estimate) | 144 | 31 | 21.5% | 41.9% | **0.284** | [0.212, 0.355] |
| GB + `p50` chosen at the end, with all seasons (optimistic) | 100 | 28 | 28.0% | 37.8% | 0.322 | [0.221, 0.422] |
| "Worst teams" baseline (`top_k`) | 70 | 18 | 25.7% | 24.3% | 0.250 | [0.163, 0.340] |

- The **selection optimism** is ≈0.04 F1 (0.322 → 0.284; difference −0.037, CI [−0.097, 0.021]). The value to expect on new seasons is ≈0.28, not 0.34.
- Nested selection is above the "worst teams" baseline (+0.034), but not significantly (CI [−0.058, 0.120]).
- The choices change over time: GB is chosen in 8 of the 14 seasons (1996–1997, 1999–2000 and 2006–2009) and the SVM in the other 6 (1995, 1998 and 2001–2005, with `expected_count` or `threshold_f1`). With few seasons of history, the choice is unstable and therefore loses F1. From 2006 onwards the procedure always chooses GB, with `p50` in 2006, 2007 and 2009, which matches the final choice.

[Choice per season](outputs/coach_change/in_season/known/nested_selection.csv) · [Summary](outputs/coach_change/in_season/known/nested_summary.csv)

### Starting coach known vs. unknown

If the coach who starts the season is not provided, the script uses the coach who finished the previous season (`--coach-mode unknown` also hides this information during training, so that validation is fair). In a comparison made with the previous 35-feature version, over 2005–2009:

| Target | Starting coach | Best pair | F1 |
|---|---|---|---:|
| `in_season` | Known | Gradient Boosting, `top_k` | 0.453 |
| `in_season` | Unknown | SVM, `threshold_f05` | 0.326 |
| `any_in_season` | Known | Gradient Boosting, `top_k` | 0.407 |
| `any_in_season` | Unknown | Random Forest, `threshold_f05` | 0.326 |

With the same GB + `top_k`, F1 fell from 0.453 to 0.264 when the starting coach was hidden. This confirms the ablation: **providing the coach who starts the season matters** (which is what the `hockey_test_season/` folder does).

---

## B.9 Sensitivity analysis: `turnover` target

With `turnover` (leaves during **or** after the season), the base rate rises to 35%. Test on 1990–2008 (18 seasons; 2009 has no label because it would need 2010). This run was made with the previous 35-feature version:

| Model | Avg. Precision | ROC AUC | F1 (top-k) |
|---|---|---|---|
| Logistic Regression | 0.426 | 0.580 | 0.420 |
| Random Forest | 0.403 | 0.551 | 0.426 |
| Gradient Boosting | 0.394 | 0.545 | 0.415 |
| SVM | **0.432** | 0.578 | 0.426 |
| "Worst teams" baseline | 0.358 | 0.494 | 0.358 |
| "Nobody changes" baseline (base rate) | 0.352 | 0.500 | 0 |

The 4 models still beat the baselines, but the signal is weaker (AUC ≈ 0.55–0.58) and the simpler models come out slightly ahead. The absolute F1 values are higher only because there are more positives; the gain over the base rate is **smaller** than with the main definition. Report: [`outputs/coach_change/turnover/report.md`](outputs/coach_change/turnover/report.md).

---

## B.10 Final prediction for the test season (2010/11)

Gradient Boosting is refitted on all seasons from 1967 to 2009 (938 team-seasons), with hyperparameters tuned on the 2005–2009 seasons (`learning_rate=0.1, max_depth=2, max_iter=100`). The 2010 features use the 30 teams and the **real starting coaches** from `hockey_test_season/` (no coach assumed).

**Predicted teams (risk ≥ 0.50), by order of risk:**

| Team | Raw risk (GB) | Calibrated probability | Changed in 2010/11? |
|---|---|---|---|
| ATL — Atlanta Thrashers | 0.587 | 0.336 | no |
| NYI — New York Islanders | 0.579 | 0.322 | **yes** (Gordon → Capuano) |
| FLO — Florida Panthers | 0.576 | 0.318 | no |
| AND — Anaheim Ducks | 0.560 | 0.290 | no |
| NAS — Nashville Predators | 0.548 | 0.271 | no |
| TOR — Toronto Maple Leafs | 0.533 | 0.248 | no |
| NJD — New Jersey Devils | 0.527 | 0.239 | **yes** (MacLean → Lemaire) |
| CAR — Carolina Hurricanes | 0.502 | 0.206 | no |
| OTT — Ottawa Senators | 0.501 | 0.205 | no |

**Result:** 2 hits, 7 false positives, 0 missed changes → precision 22.2%, recall 100%, **F1 0.364**.

The calibrated probabilities make the prediction easy to read:
- The model expected **≈3.6 changes** in the whole league (sum of the 30 probabilities); there were 2.
- Among the 9 flagged teams it expected **≈2.4 changes** (sum of the 9 probabilities), i.e. an expected precision of ≈27%; there were 2 (22%).
- No team exceeds 34%: even the riskiest team had a 2-in-3 chance of **not** changing.

| Rule / reference | List | Hits | F1 |
|---|---|---|---|
| **GB + `p50`** (final) | the 9 teams above | **2 / 2** | **0.364** |
| GB + `expected_count` (n = 4) | ATL, NYI, FLO, AND | 1 / 2 | 0.333 |
| GB + `top_k` (k = 5) | ATL, NYI, FLO, AND, NAS | 1 / 2 | 0.286 |
| "Worst teams" baseline (k = 5) | EDM, TOR, FLO, CBS, NYI | 1 / 2 | 0.286 |
| Random choice of 9 teams | – | 0.6 expected | P(catching both) = 8.3% |

Caveats:

- With only **2 real changes**, one hit more or less moves F1 between 0.36 and 0.18. The result is consistent with validation (precision ≈28%, expected F1 ≈0.28 from nested selection), but a single season does not prove anything.
- The risks are all between 0.50 and 0.59: the model sees several teams with similar risk, and the 0.50 cut-off is what decides how many get in.
- The real 2010/11 results were already public when the configuration was fixed, but the choice (model, rule, features) was based only on the 1990–2009 validation. The comparison with the NHL is a retrospective check.

Files: [prediction](outputs/coach_change/official_test/2010/p50_33/final_predictions_2010.csv) · [check](outputs/coach_change/official_test/2010/p50_33/coach_change_evaluation_2010.csv) · [metrics](outputs/coach_change/official_test/2010/p50_33/test_metrics_2010.json).

### B.10.1 The test season can be any year after 2009

The pipeline is not tied to 2010. It works for **any test season** and always guarantees the same rule: **nothing from the test season, or from later seasons, is used** for training, tuning or evaluation.

- By default, the year to predict is the season **after the last season with results**.
- If the CSV files include the rows of the test season (teams and coaches, without results), the script **detects automatically** that this is the season to predict.
- The year can also be given explicitly: `--predict-year 2012`.

| Scenario | What the script does |
|---|---|
| CSV files with the rows of the test season (without results) | Uses results up to the previous season and reads the **coach who starts** the season (first stint). Labels of that season are ignored, even if present |
| Teams and coaches in separate files (like `hockey_test_season/`) | `--roster Teams.csv --start-coaches Coaches.csv` |
| Only the current data (up to 2009) and a later year (e.g. 2013) | Warns that seasons are missing (2010–2012), uses 2009 as the "previous season" and assumes the 2009 coaches stay |
| A past year (e.g. `--predict-year 2008`) | Simulates the prediction on the day before that season and, at the end, shows how many it got right |
| Starting coach missing for a team | Uses the coach who finished the previous season (`start_coach_assumed = 1`). With no starting coach at all, it switches to `--coach-mode unknown` |

If seasons are missing between the data and the test year, the "previous season" features become outdated and the prediction loses quality. The script warns when this happens.

---

## B.11 How the program works

```mermaid
flowchart TD
    A["Historical CSV files"] --> B["One row per team and season<br/>Historical target: was there a change?"]
    B --> C{"Starting coach available?"}
    C -->|Yes| D["Use the known identity"]
    C -->|No| E["Use the previous season's final coach"]
    D --> F["Build 33 pre-season features<br/>Team, organisation and coach"]
    E --> F
    F --> G["Walk-forward validation<br/>Train on the past and predict each historical season"]
    G --> H["Compare models and rules<br/>(pooled F1)"]
    H --> I["Refit with the seasons before the target season"]
    I --> J["Estimate each team's risk and apply the rule"]
    J --> K["Save the predicted list and each team's risk"]
```

1. **Prepare the data.** Joins `Teams`, `Coaches`, `TeamSplits`, `SeriesPost`, `AwardsCoaches` and `Master`, and computes the target of each team-season.
2. **Simulate the information available the day before.** Each row uses results, experience and changes from seasons before its own, plus the identity of the starting coach.
3. **Train and compare.** For each historical season, the 4 models are trained on the earlier seasons, tune their hyperparameters by AP and learn the thresholds and the calibration on the inner validation.
4. **Predict the target season.** The chosen model is refitted on all data before the target season. The final CSV stores each team's raw risk, calibrated probability and `predicted_change` decision; the JSON records the list, the rule, the hyperparameters, the calibration and the training seasons.

With `--predict-only`, the program skips the historical comparison and uses the given model (`--model`) and rule (`--rule`). It still tunes the hyperparameters, thresholds and calibration on the seasons before the prediction.

---

## B.12 Improvements over the first version

| Aspect | Previous version | Current version |
|---|---|---|
| Target definition | "≥2 stints and ≥2 coaches" (counted interims who hand the job back, e.g. OTT 2001) | Starting coach ≠ final coach (sets, handles co-coaches) |
| Coach | Coach who **finished the previous season** | Coach who **starts the season** (known the day before): career, tenure, past dismissals, awards, former player, off-season hire |
| Features | 19, absolute values | 33, relative to the league (z-scores/percentiles), late-season form, playoffs, playoff drought |
| Evaluation | A single test season (2009, only **3** changes) | Walk-forward over **19 seasons** (89 changes), with temporal inner tuning |
| Training | Since 1917 | Since 1967 (modern era), with older history used only in the features |
| Comparison | 3 algorithms without tuning | 4 models, each tuned in every season, plus 2 baselines |
| Predicted set | Threshold chosen on 3 seasons | 5 rules compared over 19 seasons; chosen by validation F1, with an unbiased estimate from nested selection |
| Probabilities | Inflated by `class_weight` | Platt calibration inside the walk-forward (GB Brier 0.187 → 0.137) |
| Analysis | Point metrics | Season-level bootstrap CIs, paired bootstrap, Friedman, calibration, out-of-sample importance, ablation, nested selection, target sensitivity |
| Test season | 2010 coaches assumed | Real starting coaches from `hockey_test_season/` |

---

## B.13 Limitations and conclusions

**Limitations**

- **The problem is inherently hard.** ROC AUC ≈ 0.63 means there is signal, but most dismissals depend on factors outside the data: ownership, salaries, injuries, the locker room and, above all, the **start of the current season**, which by definition cannot be used.
- **Few positives.** ≈5 changes per season: the F1 of a single season is very unstable. Conclusions should rely on pooled results and confidence intervals, not on an isolated season (including 2010/11, with 2 changes).
- **Optimistic selection.** The F1 of 0.341 is the best of 20 pairs on the same validation. Nested selection shows that the value to expect on new seasons is ≈0.28, and that the F1 advantage over the "worst teams" baseline is not significant.
- **Calibration with little data.** The Platt calibration is learned on 5 seasons (≈150 teams, ≈25–35 changes). It works well in aggregate, but each individual probability is uncertain.
- **Regime changes.** The league and the change rate varied over time; the league-relative features reduce, but do not remove, this effect.

**Conclusions**

1. The 4 models beat the trivial baseline and, in ranking, the "the losing coach gets fired" heuristic.
2. **Gradient Boosting** is the best at ranking risk (AP 0.315, significantly better than LR, RF and the heuristic) and has the highest F1 (0.341 with `p50`). The unbiased estimate of the selection procedure is F1 ≈0.28.
3. After calibration, the probabilities are realistic and show the limit of the problem: **no team exceeds ≈35% probability** of changing coach before the season starts.
4. Most of the gain comes from **knowing who the coach starting the season is**: their record, how long they have been at the club and whether they are a new hire. Without these features, the models do no better than looking at the previous year's standings.
5. The relationship between tenure and dismissal is **not linear** (highest risk in the 3rd–4th season), which favours tree models.
6. In the 2010/11 test season, the final model flagged 9 teams and caught the 2 real changes (F1 0.364). The model expected ≈2.4 changes among those 9 teams, which is in line with the result.

---

## B.14 How to run

```powershell
# Full experiment (~7 min): 1990–2009 validation, comparison, nested selection, statistics,
# figures and prediction for 2010 (the automatic rule chooses GB + p50)
python predict_coach_changes.py --predict-year 2010 --roster hockey_test_season/Teams.csv --start-coaches hockey_test_season/Coaches.csv --coach-mode known

# Final prediction only (fast): configuration chosen for the presentation
python predict_coach_changes.py --data-dir raw_data --predict-year 2010 --roster hockey_test_season/Teams.csv --start-coaches hockey_test_season/Coaches.csv --coach-mode known --predict-only --model gradient_boosting --rule p50 --output-dir outputs/coach_change/official_test/2010/p50_33

# Sensitivity analysis with the alternative definition
python predict_coach_changes.py --label turnover --no-final --skip-ablation
```

Other options: `--data-dir`, `--label {in_season,any_in_season,turnover}`, `--predict-year`, `--predict-only`, `--model`, `--roster`, `--start-coaches`, `--coach-mode {auto,known,unknown}`, `--compare-coach-modes`, `--rule {auto,top_k,threshold_f1,threshold_f05,p50,expected_count}`, `--selection-metric {f1,f0.5}`, `--nested-burn-in`, `--test-from`, `--test-to`, `--output-dir`.

| Output (`outputs/coach_change/<label>/<mode>/`) | Contents |
|---|---|
| `report.md` | Report with all tables and figures |
| `comparison.csv`, `per_season.csv`, `decision_comparison.csv` | Pooled metrics (including raw and calibrated Brier), per season and per model–rule pair |
| `nested_selection.csv`, `nested_summary.csv` | Pair chosen in each season by nested selection, and its evaluation |
| `bootstrap_ci.csv`, `paired_vs_best.csv` | Confidence intervals and paired comparisons |
| `permutation_importance.csv`, `ablation_no_coach_features.csv` | Feature importance and ablation |
| `backtest_predictions.csv`, `fold_details.csv` | All walk-forward predictions and each season's hyperparameters/thresholds/calibration |
| `final_predictions_<year>.csv`, `final_selection_<year>.json`, `final_model_<year>.joblib` | Final prediction (raw risk `p_*` and calibrated probability `prob_*` for each model), summary (teams, rule, k, calibration, expected number of changes, training seasons) and trained model |
| `dataset.csv` | Full feature matrix |

Figures are saved in `plots/coach_change/<label>/<mode>/` (e.g. `plots/coach_change/in_season/known/`).
