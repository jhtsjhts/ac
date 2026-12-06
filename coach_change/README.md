# Task (b): coaching changes

The model predicts, on the day before the first game, which teams will change coach **during** the season. The final configuration is Gradient Boosting with 33 pre-season features and the `p50` rule. Details are in the task (b) slides and annexes of `presentation.pptx`.

## Code

| File | Role |
|---|---|
| `predict_coach_changes.py` | Entry point: validation, model comparison, report, figures and final prediction |
| `data.py` | Reads the tables and builds one row per team-season, with the target |
| `features.py` | Builds the 33 pre-season features (past information only) |
| `models.py` | The 4 models, their hyperparameter grids and the 2 baselines |
| `evaluation.py` | Walk-forward validation, decision rules, metrics, bootstrap, Friedman test, importance, nested selection, calibration |
| `report.py` | Figures and tables of the automatic report |

## Requirements

Python 3.11+ with `pandas`, `numpy`, `scikit-learn`, `scipy`, `matplotlib` and `joblib`:

```bash
pip install pandas numpy scikit-learn scipy matplotlib joblib
```

## How to run

Run the commands from the project root (the folder that contains `coach_change/`).

```bash
# Prediction for the 2010 test season (~30 s)
python -m coach_change.predict_coach_changes --predict-year 2010 --roster hockey_test_season/Teams.csv --start-coaches hockey_test_season/Coaches.csv --coach-mode known --predict-only --model gradient_boosting --rule p50

# Full experiment, with validation, comparison of the 4 models, report and figures (~7 min)
python -m coach_change.predict_coach_changes --predict-year 2010 --roster hockey_test_season/Teams.csv --start-coaches hockey_test_season/Coaches.csv --coach-mode known

# Tests of the features
python -m unittest discover -s tests
```

Main results: the 2010 prediction is in `coach_change/outputs/in_season/known/final_predictions_2010.csv` and the model comparison in `coach_change/outputs/in_season/known/comparison.csv`.

## Predicting another season

Any season can be predicted with `--predict-year`. The model is trained only on earlier seasons.

```bash
# 2012 season, with the teams and the coaches who start that season
python -m coach_change.predict_coach_changes --predict-year 2012 --roster teams_2012.csv --start-coaches coaches_2012.csv --coach-mode known --predict-only --model gradient_boosting --rule p50

# Folder with new CSV files in the raw_data/ format; the season to predict is detected automatically
python -m coach_change.predict_coach_changes --data-dir new_data --predict-only --model gradient_boosting --rule p50
```

- `--roster`: CSV with the `tmID` column (and, optionally, `franchID` and `name`). The `Teams.csv` and `Coaches.csv` files in `hockey_test_season/` can be used as examples.
- `--start-coaches`: CSV with the columns `tmID,coachID` of the coaches who start the season. Without this file, the coach who finished the previous season is assumed, and the prediction loses quality.
- If seasons are missing between the data and the requested year, the script warns and uses the last season with results.

## Where the results are saved

| Path | Contents |
|---|---|
| `coach_change/outputs/in_season/known/final_predictions_<year>.csv` | Prediction per team. With `--output-dir` it goes to the given folder |
| `coach_change/outputs/in_season/known/final_selection_<year>.json` | Summary: predicted teams, model, rule, hyperparameters and expected number of changes |
| `coach_change/outputs/in_season/known/report.md` | Report of the full experiment (comparison of the 4 models, statistics, nested selection) |
| `coach_change/plots/in_season/known/` | Figures of the full experiment |

## Reading `final_predictions_<year>.csv`

| Column | Meaning |
|---|---|
| `tmID`, `name` | Team |
| `start_coachID` | Coach who starts the season |
| `start_coach_assumed` | `1` if the coach was not provided and the previous season's coach was assumed |
| `p_<model>` | Raw model risk. Used to rank the teams, but it is inflated and is not a real probability. The `p50` rule flags the teams with risk ≥ 0.50 |
| `prob_<model>` | Calibrated probability that the team changes coach during the season. The column sum gives the expected number of changes |
| `predicted_change` | `1` if the team is in the predicted list |
| `actual_change` | Only present when predicting a past season: `1` if there was a change, to compare with the prediction |

Teams are sorted from highest to lowest risk.
