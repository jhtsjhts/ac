# AC Project — Ice Hockey (NHL)

Pre-season predictions for the 2010 NHL season, using only the historical data up to 2009 in `raw_data/`. The project has three tasks:

| Task | Question | Folder | Documentation |
|---|---|---|---|
| **(a) Ranking** | Final regular-season division ranking of each team | `ranking/` | `ranking/README.md` and the README in each step folder |
| **(b) Coaching changes** | Which teams will change coach during the season | `coach_change/`, `predict_coach_changes.py` | Part B of `model_explanation.md` |
| **(c) Penalty minutes (PIM)** | How many penalty minutes each player will accumulate | `pim_c/` | `pim_c/README.md` |

## Structure

| Path | Contents |
|---|---|
| `raw_data/` | Original data (CSV) provided for the project |
| `hockey_test_season/` | 2010 test season: teams, starting coaches and rosters, without results |
| `normalization_scripts/`, `normalized_data/`, `normalized_glossary.md` | Normalization of the team and coach tables |
| `model.py` | Simple reference model (rankings and coaching changes) |
| `ranking/` | **Task (a)**, organised by CRISP-DM phase: `bu/` (business understanding), `du/` (data understanding), `dp/` (data preparation), `models/` (modelling), `evaluation/` (evaluation and 2010 rankings) |
| `coach_change/`, `predict_coach_changes.py` | **Task (b)**: predict which teams will change coach during the season |
| `compare_coach_team_features.py` | Auxiliary experiment for task (b) |
| `tests/` | Tests for the task (b) features |
| `pim_c/` | **Task (c)**: numbered scripts `01`–`10`, data in `pim_c/data/`, figures in `pim_c/plots/` |
| `plots/` | Figures (task (b) figures are in `plots/coach_change/in_season/known/`) |
| `outputs/` | Generated results of task (b). Only the files cited in the documentation are tracked in Git |
| `model_explanation.md` | Explanation of the models (Part 1: normalization and simple model; Part B: task (b)) |
| `relatorio_objetivo_b.md` | Task (b) text for the report |
| `coach_change_experiments.md` | Log of the task (b) experiments |

## Requirements

Python 3.11+ with `pandas`, `numpy`, `scikit-learn`, `scipy`, `matplotlib` and `joblib`:

```bash
pip install pandas numpy scikit-learn scipy matplotlib joblib
```

## How to run

All commands are run from the project root.

```bash
# Data normalization and simple model
python normalization_scripts/run_normalization.py
python model.py --year 2009

# Task (a): ranking — data understanding, data preparation, modelling, evaluation and 2010 rankings
python ranking/du/du.py
python ranking/dp/dp.py
python ranking/models/train.py
python ranking/evaluation/eval.py

# Task (b): prediction for the 2010 test season (~30 s)
python predict_coach_changes.py --predict-year 2010 --roster hockey_test_season/Teams.csv --start-coaches hockey_test_season/Coaches.csv --coach-mode known --predict-only --model gradient_boosting --rule p50

# Task (b): full experiment, with validation, comparison of the 4 models, report and figures (~7 min)
python predict_coach_changes.py --predict-year 2010 --roster hockey_test_season/Teams.csv --start-coaches hockey_test_season/Coaches.csv --coach-mode known

# Task (c): PIM — run the scripts in order
python pim_c/01_clean_players.py
python pim_c/02_build_dataset.py
python pim_c/03_train_baseline.py
python pim_c/04_two_stage_model.py
python pim_c/05_final_evaluation.py
python pim_c/06_predict_2010.py
python pim_c/07_add_player_features.py
python pim_c/08_compare_features.py
python pim_c/09_data_visualization.py
python pim_c/10_model_visualization.py
```

### Main results

| Task | Final prediction | Model comparison |
|---|---|---|
| (a) | `ranking/evaluation/pred_2010.csv` | `ranking/evaluation/metrics.csv` |
| (b) | `outputs/coach_change/official_test/2010/p50_33/final_predictions_2010.csv` | `outputs/coach_change/in_season/known/comparison.csv` |
| (c) | `pim_c/data/pim_predictions_2010_final.csv` | `pim_c/data/pim_final_comparison.csv` |

## Task (b): coaching changes

The model predicts, on the day before the first game, which teams will change coach **during** the season. The final configuration is Gradient Boosting with 33 pre-season features and the `p50` rule. Details are in Part B of `model_explanation.md`.

### Predicting another season

Any season can be predicted with `--predict-year`. The model is trained only on earlier seasons.

```bash
# 2012 season, with the teams and the coaches who start that season
python predict_coach_changes.py --predict-year 2012 --roster teams_2012.csv --start-coaches coaches_2012.csv --coach-mode known --predict-only --model gradient_boosting --rule p50

# Folder with new CSV files in the raw_data/ format; the season to predict is detected automatically
python predict_coach_changes.py --data-dir new_data --predict-only --model gradient_boosting --rule p50
```

- `--roster`: CSV with the `tmID` column (and, optionally, `franchID` and `name`). The `Teams.csv` and `Coaches.csv` files in `hockey_test_season/` can be used as examples.
- `--start-coaches`: CSV with the columns `tmID,coachID` of the coaches who start the season. Without this file, the coach who finished the previous season is assumed, and the prediction loses quality.
- If seasons are missing between the data and the requested year, the script warns and uses the last season with results.

### Where the results are saved

| Path | Contents |
|---|---|
| `outputs/coach_change/in_season/known/final_predictions_<year>.csv` | Prediction per team. With `--output-dir` it goes to the given folder |
| `outputs/coach_change/in_season/known/final_selection_<year>.json` | Summary: predicted teams, model, rule, hyperparameters and expected number of changes |
| `outputs/coach_change/in_season/known/report.md` | Report of the full experiment (comparison of the 4 models, statistics, nested selection) |
| `plots/coach_change/in_season/known/` | Figures of the full experiment |

### Reading `final_predictions_<year>.csv`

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
