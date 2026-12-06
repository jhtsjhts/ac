# Modeling (ranking)

## Experimental setup

- **Development sampling**: verified pipeline first on a small 3-season slice (`2006-2008` -> `2009`, 90 train rows: Spearman `0.350`, MAE `1.200`) before scaling to the full `1996-2009` dataset (`377` rows).
- **Temporal validation**: expanding-window splits across `5` seasons (`2005, 2006, 2007, 2008, 2009`). For each validation year `Y`, only seasons `< Y` are used for median imputation, scaling, feature selection, and tuning.
- **Feature selection**: tested filter (`SelectKBest(f_regression)` inside `Pipeline`) and wrapper (`RFE(Ridge)` fitted only on training rows).

## Diversity of tasks and algorithms

1. **Ridge Regression** (`alpha` tuned in `[10, 30, 60]`): L2-regularized linear model; shrinks correlated coefficients and prevents overfitting on small sports samples (`377` rows).
2. **Decision Tree Regressor** (`max_depth` `[2, 3, 4]`, `min_samples_leaf` `[10, 20]`): white-box axis-aligned splits; high variance on noisy season outcomes.
3. **Random Forest Regressor** (`max_depth` `[3, 4, 5]`, `min_samples_leaf` `[8, 15]`): bags `150` trees to reduce single-tree variance while capturing non-linearities.
4. **K-Nearest Neighbors Regressor** (`n_neighbors` `[10, 20, 30]`): non-parametric local averaging in scaled feature space; sensitive to irrelevant dimensions.
5. **Logistic Regression (Classification task)** (`C` `[0.1, 0.5, 1.0]`): predicts probabilities over division ranks `1..5`, converted to expected rank `-sum(p * class)` for division ordering.

- **Tuning**: `GridSearchCV` with 3-fold chronological `TimeSeriesSplit` inside every training window.

## White-box analysis and feature importance

- **Decision Tree (`max_depth=3`)**: first splits on multi-year strength `avg3_pts_c <= 9.53`; weak franchises (`prev_pts_c <= -17.10`) drop to `-10.9` to `-21.2` centered points, while strong franchises (`avg3_pts_c > 9.53`, `prev_pp_pk > 1.04`) reach `+15.1` to `+18.9`.
- **Feature importance (Random Forest & Ridge coefficients)**:
  - Strongest positive drivers: `prev_pts_c` (RF `0.394`, Ridge `+2.28`), `avg3_pts_c` (RF `0.205`, Ridge `+1.01`), `roster_prev_pm` (RF `0.123`, Ridge `+1.51`), `roster_avg_age` (Ridge `+1.57`), `prev_pp_pk` (Ridge `+1.38`), `roster_prev_pts` (Ridge `+1.21`), `prev_late_w_pct` (Ridge `+0.76`).
  - Domain regression-to-mean effect: `prev_luck` has a negative Ridge weight (`-1.20`), confirming teams that out-won their goal differential tend to regress next season.

- Reproducibility: `python ranking/models/train.py`
