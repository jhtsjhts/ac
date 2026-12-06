# Team Ranking Prediction (CRISP-DM)

Sub-project for task **(a)**: predicting the final `2010` NHL regular season division rankings using pre-season information only.

## Project management and plan

- **Methodology**: CRISP-DM followed step-by-step across dedicated directories:
  1. `bu/`: business requirements, goals, and data mining translation.
  2. `du/`: data quality audit (4 dimensions), era/correlation/3D analyses, and 4 visual plots.
  3. `dp/`: domain sampling (`1995-2009` NHL), multi-table integration, feature engineering, redundancy removal, and outlier clipping.
  4. `models/`: development sampling check, temporal expanding-window validation, feature selection, systematic tuning across regression and classification algorithms.
  5. `evaluation/`: overfitting analysis, Kendall/Spearman/MAE comparison, Wilcoxon significance test, and `2010` rankings.
- **Task sharing**: Ranking (`a`) is implemented here; coach changes (`b`) and player PIM (`c`) are handled separately by the other two group members.

## Reproduce all steps

```bash
python ranking/du/du.py
python ranking/dp/dp.py
python ranking/models/train.py
python ranking/evaluation/eval.py
```
