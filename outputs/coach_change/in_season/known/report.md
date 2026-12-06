# Task (b) — coach changes: experiment report (`in_season`)

Label: No coach who started the season was coaching at the end.

Starting-coach scenario: **known**.

Walk-forward test seasons: 1990–2009 (19 seasons, 522 team-seasons, 89 changes). Training starts in 1967; tuning uses the last 5 training seasons.

## Pooled test metrics

| model | average_precision | roc_auc | brier | top_k_precision | top_k_recall | top_k_f1 | threshold_f1_precision | threshold_f1_recall | threshold_f1_f1 | p50_f1 | p50_predicted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.234 | 0.595 | 0.228 | 0.191 | 0.202 | 0.197 | 0.185 | 0.584 | 0.281 | 0.285 | 206 |
| Random Forest | 0.251 | 0.606 | 0.172 | 0.287 | 0.303 | 0.295 | 0.224 | 0.427 | 0.293 | 0.205 | 57 |
| Gradient Boosting | 0.315 | 0.631 | 0.187 | 0.319 | 0.337 | 0.328 | 0.249 | 0.506 | 0.333 | 0.341 | 134 |
| SVM (RBF kernel) | 0.270 | 0.589 | 0.140 | 0.255 | 0.270 | 0.262 | 0.215 | 0.506 | 0.302 | 0.000 | 0 |
| Baseline: nobody changes | 0.170 | 0.500 | n/a | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 |
| Baseline: worst previous season | 0.222 | 0.578 | n/a | 0.255 | 0.270 | 0.262 | 0.255 | 0.270 | 0.262 | 0.262 | 94 |

## Calibration

Raw scores are inflated by class weighting. A Platt calibration fitted on the inner validation predictions of each fold maps them to probabilities (the ranking is unchanged).

| model | mean_probability | brier | brier_calibrated | observed_rate |
| --- | --- | --- | --- | --- |
| Logistic Regression | 0.174 | 0.228 | 0.140 | 0.170 |
| Random Forest | 0.171 | 0.172 | 0.140 | 0.170 |
| Gradient Boosting | 0.173 | 0.187 | 0.137 | 0.170 |
| SVM (RBF kernel) | 0.166 | 0.140 | 0.140 | 0.170 |

## Decision rules

| model | rule | precision | recall | f1 | f0.5 | predicted | tp | fp | fn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic_regression | top_k | 0.191 | 0.202 | 0.197 | 0.194 | 94 | 18 | 76 | 71 |
| logistic_regression | threshold_f1 | 0.185 | 0.584 | 0.281 | 0.214 | 281 | 52 | 229 | 37 |
| logistic_regression | threshold_f05 | 0.216 | 0.236 | 0.226 | 0.220 | 97 | 21 | 76 | 68 |
| logistic_regression | p50 | 0.204 | 0.472 | 0.285 | 0.230 | 206 | 42 | 164 | 47 |
| logistic_regression | expected_count | 0.220 | 0.225 | 0.222 | 0.221 | 91 | 20 | 71 | 69 |
| random_forest | top_k | 0.287 | 0.303 | 0.295 | 0.290 | 94 | 27 | 67 | 62 |
| random_forest | threshold_f1 | 0.224 | 0.427 | 0.293 | 0.247 | 170 | 38 | 132 | 51 |
| random_forest | threshold_f05 | 0.250 | 0.191 | 0.217 | 0.235 | 68 | 17 | 51 | 72 |
| random_forest | p50 | 0.263 | 0.169 | 0.205 | 0.237 | 57 | 15 | 42 | 74 |
| random_forest | expected_count | 0.273 | 0.270 | 0.271 | 0.272 | 88 | 24 | 64 | 65 |
| gradient_boosting | top_k | 0.319 | 0.337 | 0.328 | 0.323 | 94 | 30 | 64 | 59 |
| gradient_boosting | threshold_f1 | 0.249 | 0.506 | 0.333 | 0.277 | 181 | 45 | 136 | 44 |
| gradient_boosting | threshold_f05 | 0.342 | 0.146 | 0.205 | 0.270 | 38 | 13 | 25 | 76 |
| gradient_boosting | p50 | 0.284 | 0.427 | 0.341 | 0.304 | 134 | 38 | 96 | 51 |
| gradient_boosting | expected_count | 0.330 | 0.337 | 0.333 | 0.331 | 91 | 30 | 61 | 59 |
| svm | top_k | 0.255 | 0.270 | 0.262 | 0.258 | 94 | 24 | 70 | 65 |
| svm | threshold_f1 | 0.215 | 0.506 | 0.302 | 0.243 | 209 | 45 | 164 | 44 |
| svm | threshold_f05 | 0.261 | 0.258 | 0.260 | 0.261 | 88 | 23 | 65 | 66 |
| svm | p50 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | 89 |
| svm | expected_count | 0.299 | 0.292 | 0.295 | 0.297 | 87 | 26 | 61 | 63 |
| no_change | top_k | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | 89 |
| worst_teams | top_k | 0.255 | 0.270 | 0.262 | 0.258 | 94 | 24 | 70 | 65 |

## 95% bootstrap intervals (resampling seasons)

| model | average_precision | roc_auc | top_k_f1 | threshold_f1_f1 |
| --- | --- | --- | --- | --- |
| Logistic Regression | [0.187, 0.292] | [0.545, 0.646] | [0.112, 0.271] | [0.221, 0.331] |
| Random Forest | [0.188, 0.338] | [0.541, 0.664] | [0.228, 0.367] | [0.220, 0.359] |
| Gradient Boosting | [0.222, 0.411] | [0.541, 0.723] | [0.223, 0.415] | [0.252, 0.407] |
| SVM (RBF kernel) | [0.212, 0.339] | [0.543, 0.638] | [0.168, 0.352] | [0.245, 0.351] |
| Baseline: nobody changes | [0.143, 0.198] | [0.500, 0.500] | [0.000, 0.000] | [0.000, 0.000] |
| Baseline: worst previous season | [0.168, 0.295] | [0.510, 0.641] | [0.176, 0.343] | [0.176, 0.343] |

## Paired comparison against the best model by AP (Gradient Boosting)

| model | metric | mean_difference | ci_low | ci_high | p_better |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | average_precision | -0.080 | -0.139 | -0.017 | 0.003 |
| Baseline: nobody changes | average_precision | -0.150 | -0.241 | -0.062 | 0.000 |
| Random Forest | average_precision | -0.061 | -0.107 | -0.016 | 0.003 |
| SVM (RBF kernel) | average_precision | -0.044 | -0.107 | 0.015 | 0.084 |
| Baseline: worst previous season | average_precision | -0.091 | -0.166 | -0.012 | 0.012 |
| Logistic Regression | top_k_f1 | -0.132 | -0.221 | -0.043 | 0.001 |
| Baseline: nobody changes | top_k_f1 | -0.329 | -0.415 | -0.227 | 0.000 |
| Random Forest | top_k_f1 | -0.035 | -0.102 | 0.034 | 0.124 |
| SVM (RBF kernel) | top_k_f1 | -0.067 | -0.160 | 0.011 | 0.045 |
| Baseline: worst previous season | top_k_f1 | -0.068 | -0.165 | 0.043 | 0.093 |

Friedman test on per-season AP (19 seasons): statistic=8.50, p-value=0.075. Average rank (1 = best): Gradient Boosting 2.40, Random Forest 2.68, SVM (RBF kernel) 2.84, Logistic Regression 3.40, Baseline: worst previous season 3.68

## Per-season mean ± std

| model | ap_mean | ap_std | f1_mean | f1_std |
| --- | --- | --- | --- | --- |
| Logistic Regression | 0.327 | 0.157 | 0.190 | 0.191 |
| Random Forest | 0.363 | 0.184 | 0.282 | 0.155 |
| Gradient Boosting | 0.405 | 0.212 | 0.311 | 0.228 |
| SVM (RBF kernel) | 0.365 | 0.180 | 0.256 | 0.224 |
| Baseline: nobody changes | 0.169 | 0.062 | 0.000 | 0.000 |
| Baseline: worst previous season | 0.320 | 0.157 | 0.256 | 0.188 |

## Hyper-parameters chosen per season

| model | params |
| --- | --- |
| Gradient Boosting | learning_rate=0.1, max_depth=2, max_iter=100 (5x); learning_rate=0.1, max_depth=2, max_iter=250 (4x); learning_rate=0.03, max_depth=3, max_iter=250 (4x); learning_rate=0.03, max_depth=3, max_iter=100 (4x); learning_rate=0.03, max_depth=2, max_iter=250 (2x) |
| Logistic Regression | C=0.003 (8x); C=0.3 (5x); C=1.0 (4x); C=0.01 (1x); C=0.03 (1x) |
| Random Forest | max_depth=None, min_samples_leaf=5 (12x); max_depth=6, min_samples_leaf=5 (3x); max_depth=6, min_samples_leaf=20 (2x); max_depth=3, min_samples_leaf=5 (2x) |
| SVM (RBF kernel) | C=3.0, gamma=scale (10x); C=0.3, gamma=scale (3x); C=1.0, gamma=0.01 (2x); C=0.1, gamma=0.01 (2x); C=3.0, gamma=0.01 (1x); C=0.3, gamma=0.01 (1x) |

## Permutation importance of feature groups (drop in AP)

| name | Gradient Boosting | Logistic Regression | Random Forest | SVM (RBF kernel) |
| --- | --- | --- | --- | --- |
| coach | 0.105 | 0.008 | 0.030 | 0.035 |
| organisation | -0.006 | 0.016 | -0.000 | 0.014 |
| team | 0.116 | 0.035 | 0.070 | 0.092 |

Top features for Gradient Boosting:

| name | importance | std |
| --- | --- | --- |
| coach_team_tenure | 0.067 | 0.020 |
| prev_win_rate | 0.043 | 0.014 |
| prev_ga_pg | 0.031 | 0.006 |
| points_z_change | 0.025 | 0.008 |
| prev_ga_z | 0.020 | 0.020 |
| prev_gd_pg | 0.017 | 0.009 |
| coach_awards | 0.013 | 0.010 |
| prev_points_pct | 0.008 | 0.005 |
| playoff_drought | 0.005 | 0.001 |
| franchise_seasons | 0.005 | 0.013 |

## Ablation: without coach features

| model | average_precision_all | roc_auc_all | top_k_f1_all | average_precision_no_coach | roc_auc_no_coach | top_k_f1_no_coach |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.234 | 0.595 | 0.197 | 0.221 | 0.559 | 0.251 |
| Random Forest | 0.251 | 0.606 | 0.295 | 0.220 | 0.557 | 0.197 |
| Gradient Boosting | 0.315 | 0.631 | 0.328 | 0.191 | 0.537 | 0.186 |
| SVM (RBF kernel) | 0.270 | 0.589 | 0.262 | 0.208 | 0.561 | 0.219 |

## Nested selection (unbiased estimate of the selection procedure)

For each season from 1995 on, the model and rule were chosen by f1 using only the validation seasons before it, then applied to that season. The best pair in hindsight (Gradient Boosting, p50) and the worst-teams baseline are scored on the same seasons. Differences are nested minus the row.

| variant | n_seasons | predicted | tp | positives | precision | recall | f1 | f1_ci_low | f1_ci_high | nested_minus_this | diff_ci_low | diff_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nested_selection | 14 | 144 | 31 | 74 | 0.215 | 0.419 | 0.284 | 0.212 | 0.355 | 0.000 | 0.000 | 0.000 |
| fixed_gradient_boosting_p50 | 14 | 100 | 28 | 74 | 0.280 | 0.378 | 0.322 | 0.221 | 0.422 | -0.037 | -0.097 | 0.021 |
| worst_teams_top_k | 14 | 70 | 18 | 74 | 0.257 | 0.243 | 0.250 | 0.163 | 0.340 | 0.034 | -0.058 | 0.120 |

Pairs chosen:

| model | rule | seasons |
| --- | --- | --- |
| Gradient Boosting | p50 | 5 |
| Gradient Boosting | threshold_f1 | 1 |
| Gradient Boosting | top_k | 2 |
| SVM (RBF kernel) | expected_count | 2 |
| SVM (RBF kernel) | threshold_f1 | 4 |

## Final prediction for 2010

Selected model: **Gradient Boosting**, rule **p50**, using **f1** from historical validation. The target season was excluded from selection.

| year | tmID | name | start_coachID | start_coach_source | start_coach_assumed | Logistic Regression | prob_logistic_regression | Random Forest | prob_random_forest | Gradient Boosting | prob_gradient_boosting | SVM (RBF kernel) | prob_svm | predicted_change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2010 | ATL | Atlanta Thrashers | ramsacr01c | known | 0 | 0.532 | 0.185 | 0.412 | 0.255 | 0.587 | 0.336 | 0.211 | 0.144 | 1 |
| 2010 | NYI | New York Islanders | gordosc01c | known | 0 | 0.539 | 0.189 | 0.435 | 0.284 | 0.579 | 0.322 | 0.242 | 0.204 | 1 |
| 2010 | FLO | Florida Panthers | deboepe01c | known | 0 | 0.520 | 0.178 | 0.401 | 0.241 | 0.576 | 0.318 | 0.212 | 0.146 | 1 |
| 2010 | AND | Anaheim Ducks | carlyra01c | known | 0 | 0.534 | 0.186 | 0.274 | 0.112 | 0.560 | 0.290 | 0.223 | 0.166 | 1 |
| 2010 | NAS | Nashville Predators | trotzba01c | known | 0 | 0.459 | 0.145 | 0.294 | 0.129 | 0.548 | 0.271 | 0.137 | 0.046 | 1 |
| 2010 | TOR | Toronto Maple Leafs | wilsoro02c | known | 0 | 0.526 | 0.181 | 0.405 | 0.246 | 0.533 | 0.248 | 0.191 | 0.111 | 1 |
| 2010 | NJD | New Jersey Devils | maclejo01c | known | 0 | 0.436 | 0.134 | 0.301 | 0.134 | 0.527 | 0.239 | 0.145 | 0.054 | 1 |
| 2010 | CAR | Carolina Hurricanes | mauripa01c | known | 0 | 0.595 | 0.226 | 0.372 | 0.207 | 0.502 | 0.206 | 0.279 | 0.290 | 1 |
| 2010 | OTT | Ottawa Senators | clousco01c | known | 0 | 0.517 | 0.176 | 0.329 | 0.162 | 0.501 | 0.205 | 0.220 | 0.161 | 1 |
| 2010 | PIT | Pittsburgh Penguins | bylsmda01c | known | 0 | 0.505 | 0.170 | 0.387 | 0.224 | 0.493 | 0.194 | 0.296 | 0.333 | 0 |
| 2010 | MIN | Minnesota Wild | richato01c | known | 0 | 0.523 | 0.180 | 0.250 | 0.093 | 0.447 | 0.144 | 0.180 | 0.094 | 0 |
| 2010 | CBS | Columbus Blue Jackets | arniesc01c | known | 0 | 0.474 | 0.153 | 0.260 | 0.101 | 0.428 | 0.126 | 0.130 | 0.040 | 0 |
| 2010 | DET | Detroit Red Wings | babcomi01c | known | 0 | 0.456 | 0.144 | 0.285 | 0.120 | 0.423 | 0.122 | 0.223 | 0.165 | 0 |
| 2010 | NYR | New York Rangers | tortojo01c | known | 0 | 0.460 | 0.146 | 0.327 | 0.159 | 0.396 | 0.100 | 0.254 | 0.232 | 0 |
| 2010 | EDM | Edmonton Oilers | renneto01c | known | 0 | 0.550 | 0.196 | 0.305 | 0.138 | 0.386 | 0.093 | 0.174 | 0.086 | 0 |
| 2010 | STL | St. Louis Blues | payneda01c | known | 0 | 0.389 | 0.113 | 0.254 | 0.096 | 0.346 | 0.068 | 0.168 | 0.079 | 0 |
| 2010 | SJS | San Jose Sharks | mclelto01c | known | 0 | 0.388 | 0.113 | 0.300 | 0.134 | 0.343 | 0.067 | 0.253 | 0.229 | 0 |
| 2010 | VAN | Vancouver Canucks | vigneal01c | known | 0 | 0.381 | 0.110 | 0.279 | 0.116 | 0.342 | 0.066 | 0.183 | 0.098 | 0 |
| 2010 | TBL | Tampa Bay Lightning | bouchgu01c | known | 0 | 0.468 | 0.150 | 0.341 | 0.174 | 0.339 | 0.064 | 0.252 | 0.226 | 0 |
| 2010 | PHI | Philadelphia Flyers | laviope01c | known | 0 | 0.346 | 0.096 | 0.204 | 0.063 | 0.299 | 0.046 | 0.130 | 0.040 | 0 |
| 2010 | CAL | Calgary Flames | suttebr02c | known | 0 | 0.453 | 0.142 | 0.215 | 0.070 | 0.259 | 0.032 | 0.161 | 0.070 | 0 |
| 2010 | BUF | Buffalo Sabres | ruffli01c | known | 0 | 0.390 | 0.114 | 0.169 | 0.044 | 0.238 | 0.025 | 0.152 | 0.060 | 0 |
| 2010 | DAL | Dallas Stars | crawfma01c | known | 0 | 0.390 | 0.114 | 0.177 | 0.048 | 0.232 | 0.024 | 0.133 | 0.043 | 0 |
| 2010 | BOS | Boston Bruins | juliecl01c | known | 0 | 0.349 | 0.097 | 0.225 | 0.076 | 0.177 | 0.012 | 0.177 | 0.091 | 0 |
| 2010 | CHI | Chicago Blackhawks | quennjo01c | known | 0 | 0.260 | 0.066 | 0.097 | 0.016 | 0.160 | 0.010 | 0.144 | 0.052 | 0 |
| 2010 | MTL | Montreal Canadiens | martija02c | known | 0 | 0.334 | 0.092 | 0.251 | 0.094 | 0.147 | 0.008 | 0.247 | 0.215 | 0 |
| 2010 | LAK | Los Angeles Kings | murrate01c | known | 0 | 0.376 | 0.108 | 0.165 | 0.042 | 0.109 | 0.004 | 0.177 | 0.090 | 0 |
| 2010 | WAS | Washington Capitals | boudrbr01c | known | 0 | 0.417 | 0.125 | 0.111 | 0.021 | 0.090 | 0.003 | 0.232 | 0.183 | 0 |
| 2010 | COL | Colorado Avalanche | saccojo01c | known | 0 | 0.443 | 0.137 | 0.186 | 0.053 | 0.070 | 0.002 | 0.133 | 0.043 | 0 |
| 2010 | PHO | Phoenix Coyotes | tippeda01c | known | 0 | 0.198 | 0.048 | 0.127 | 0.026 | 0.027 | 0.000 | 0.070 | 0.008 | 0 |

## Figures

![calibration](../../../../plots/coach_change/in_season/known/calibration.png)
![change_rate_by_feature](../../../../plots/coach_change/in_season/known/change_rate_by_feature.png)
![change_rate_by_season](../../../../plots/coach_change/in_season/known/change_rate_by_season.png)
![decision_rules](../../../../plots/coach_change/in_season/known/decision_rules.png)
![f1_per_season](../../../../plots/coach_change/in_season/known/f1_per_season.png)
![importance_gradient_boosting](../../../../plots/coach_change/in_season/known/importance_gradient_boosting.png)
![importance_logistic_regression](../../../../plots/coach_change/in_season/known/importance_logistic_regression.png)
![importance_random_forest](../../../../plots/coach_change/in_season/known/importance_random_forest.png)
![importance_svm](../../../../plots/coach_change/in_season/known/importance_svm.png)
![metrics_with_ci](../../../../plots/coach_change/in_season/known/metrics_with_ci.png)
![pr_curves](../../../../plots/coach_change/in_season/known/pr_curves.png)
![roc_curves](../../../../plots/coach_change/in_season/known/roc_curves.png)
