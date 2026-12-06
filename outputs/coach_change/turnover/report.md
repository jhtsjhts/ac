# Task (b) — coach changes: experiment report (`turnover`)

Label: The coach who starts season t is not the coach who starts season t+1 (in-season firing or firing after the season).

Walk-forward test seasons: 1990–2008 (18 seasons, 492 team-seasons, 173 changes). Training starts in 1967; tuning uses the last 5 training seasons.

## Pooled test metrics

| model | average_precision | roc_auc | brier | top_k_precision | top_k_recall | top_k_f1 | threshold_f1_precision | threshold_f1_recall | threshold_f1_f1 | p50_f1 | p50_predicted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.426 | 0.580 | 0.239 | 0.413 | 0.428 | 0.420 | 0.373 | 0.832 | 0.515 | 0.455 | 192 |
| Random Forest | 0.403 | 0.551 | 0.240 | 0.419 | 0.434 | 0.426 | 0.366 | 0.832 | 0.509 | 0.357 | 135 |
| Gradient Boosting | 0.394 | 0.545 | 0.251 | 0.408 | 0.422 | 0.415 | 0.344 | 0.838 | 0.487 | 0.422 | 192 |
| SVM (RBF kernel) | 0.432 | 0.578 | 0.226 | 0.419 | 0.434 | 0.426 | 0.372 | 0.855 | 0.518 | 0.103 | 22 |
| Baseline: nobody changes | 0.352 | 0.500 | n/a | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 |
| Baseline: worst previous season | 0.358 | 0.494 | n/a | 0.352 | 0.364 | 0.358 | 0.352 | 0.364 | 0.358 | 0.358 | 179 |

## 95% bootstrap intervals (resampling seasons)

| model | average_precision | roc_auc | top_k_f1 | threshold_f1_f1 |
| --- | --- | --- | --- | --- |
| Logistic Regression | [0.375, 0.510] | [0.535, 0.628] | [0.364, 0.478] | [0.467, 0.562] |
| Random Forest | [0.356, 0.463] | [0.505, 0.603] | [0.356, 0.507] | [0.465, 0.555] |
| Gradient Boosting | [0.353, 0.451] | [0.508, 0.591] | [0.346, 0.492] | [0.434, 0.541] |
| SVM (RBF kernel) | [0.384, 0.492] | [0.548, 0.608] | [0.381, 0.472] | [0.485, 0.552] |
| Baseline: nobody changes | [0.319, 0.388] | [0.500, 0.500] | [0.000, 0.000] | [0.000, 0.000] |
| Baseline: worst previous season | [0.321, 0.412] | [0.432, 0.560] | [0.295, 0.429] | [0.295, 0.429] |

## Paired comparison against the best model by AP (SVM (RBF kernel))

| model | metric | mean_difference | ci_low | ci_high | p_better |
| --- | --- | --- | --- | --- | --- |
| Gradient Boosting | average_precision | -0.033 | -0.072 | 0.006 | 0.044 |
| Logistic Regression | average_precision | -0.003 | -0.045 | 0.044 | 0.450 |
| Baseline: nobody changes | average_precision | -0.082 | -0.119 | -0.052 | 0.000 |
| Random Forest | average_precision | -0.026 | -0.071 | 0.022 | 0.133 |
| Baseline: worst previous season | average_precision | -0.069 | -0.125 | -0.015 | 0.006 |
| Gradient Boosting | top_k_f1 | -0.011 | -0.080 | 0.059 | 0.340 |
| Logistic Regression | top_k_f1 | -0.007 | -0.061 | 0.049 | 0.369 |
| Baseline: nobody changes | top_k_f1 | -0.425 | -0.473 | -0.382 | 0.000 |
| Random Forest | top_k_f1 | 0.002 | -0.070 | 0.071 | 0.483 |
| Baseline: worst previous season | top_k_f1 | -0.066 | -0.143 | 0.006 | 0.036 |

Friedman test on per-season AP (18 seasons): statistic=6.98, p-value=0.137. Average rank (1 = best): Logistic Regression 2.33, SVM (RBF kernel) 2.67, Random Forest 3.11, Gradient Boosting 3.39, Baseline: worst previous season 3.50

## Per-season mean ± std

| model | ap_mean | ap_std | f1_mean | f1_std |
| --- | --- | --- | --- | --- |
| Logistic Regression | 0.492 | 0.115 | 0.417 | 0.134 |
| Random Forest | 0.480 | 0.133 | 0.426 | 0.166 |
| Gradient Boosting | 0.467 | 0.130 | 0.413 | 0.157 |
| SVM (RBF kernel) | 0.476 | 0.107 | 0.426 | 0.109 |
| Baseline: nobody changes | 0.355 | 0.081 | 0.000 | 0.000 |
| Baseline: worst previous season | 0.435 | 0.091 | 0.359 | 0.145 |

## Hyper-parameters chosen per season

| model | params |
| --- | --- |
| Gradient Boosting | learning_rate=0.03, max_depth=2, max_iter=100 (7x); learning_rate=0.1, max_depth=2, max_iter=250 (6x); learning_rate=0.03, max_depth=3, max_iter=100 (2x); learning_rate=0.1, max_depth=3, max_iter=100 (2x); learning_rate=0.03, max_depth=3, max_iter=250 (1x) |
| Logistic Regression | C=0.003 (6x); C=0.01 (4x); C=1.0 (3x); C=0.03 (2x); C=0.1 (2x); C=0.3 (1x) |
| Random Forest | max_depth=6, min_samples_leaf=5 (6x); max_depth=None, min_samples_leaf=5 (5x); max_depth=3, min_samples_leaf=5 (5x); max_depth=6, min_samples_leaf=20 (1x); max_depth=None, min_samples_leaf=20 (1x) |
| SVM (RBF kernel) | C=0.3, gamma=0.01 (8x); C=1.0, gamma=0.01 (6x); C=3.0, gamma=scale (3x); C=3.0, gamma=0.01 (1x) |

## Permutation importance of feature groups (drop in AP)

| name | Gradient Boosting | Logistic Regression | Random Forest | SVM (RBF kernel) |
| --- | --- | --- | --- | --- |
| coach | 0.015 | 0.009 | 0.027 | 0.019 |
| league | 0.000 | 0.000 | 0.000 | 0.000 |
| organisation | -0.007 | 0.030 | 0.001 | 0.019 |
| team | 0.022 | 0.042 | 0.007 | 0.029 |

Top features for SVM (RBF kernel):

| name | importance | std |
| --- | --- | --- |
| offseason_change | 0.018 | 0.004 |
| prev_playoff_series_won | 0.011 | 0.011 |
| coach_career_points_pct | 0.010 | 0.010 |
| coach_career_playoff_win_rate | 0.008 | 0.004 |
| coach_team_tenure | 0.007 | 0.010 |
| franchise_seasons | 0.006 | 0.002 |
| prev_div_rank_pct | 0.004 | 0.008 |
| points_z_change | 0.003 | 0.010 |
| prev_ga_z | 0.003 | 0.002 |
| prev_ga_pg | 0.002 | 0.005 |

## Figures

![calibration](../../../plots/coach_change/turnover/calibration.png)
![change_rate_by_feature](../../../plots/coach_change/turnover/change_rate_by_feature.png)
![change_rate_by_season](../../../plots/coach_change/turnover/change_rate_by_season.png)
![decision_rules](../../../plots/coach_change/turnover/decision_rules.png)
![f1_per_season](../../../plots/coach_change/turnover/f1_per_season.png)
![importance_gradient_boosting](../../../plots/coach_change/turnover/importance_gradient_boosting.png)
![importance_logistic_regression](../../../plots/coach_change/turnover/importance_logistic_regression.png)
![importance_random_forest](../../../plots/coach_change/turnover/importance_random_forest.png)
![importance_svm](../../../plots/coach_change/turnover/importance_svm.png)
![metrics_with_ci](../../../plots/coach_change/turnover/metrics_with_ci.png)
![pr_curves](../../../plots/coach_change/turnover/pr_curves.png)
![roc_curves](../../../plots/coach_change/turnover/roc_curves.png)
