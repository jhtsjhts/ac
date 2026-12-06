"""Walk-forward (rolling-origin) evaluation, decision rules and metrics.

For every test season T:
  1. training rows = labelled seasons in [first_train_year, T-1];
  2. hyper-parameters are tuned on the *last `inner_seasons` training seasons*,
     each one predicted by a model trained on the seasons before it (an inner
     walk-forward, so tuning never sees the future either);
  3. decision thresholds and a Platt calibration are learned on those same
     inner out-of-fold predictions;
  4. the model is refitted on all training rows and predicts season T.
Season T is never used before step 4.

`score` is the raw model output (used to rank teams); `prob` is the calibrated
probability. Calibration is monotone, so it never changes the ranking.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import friedmanchisquare
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, fbeta_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)

from .models import BASELINES, MODELS, describe, predict_scores

RULES = {
    "top_k": "the k riskiest teams, k = recent historical rate x number of teams",
    "threshold_f1": "probability >= threshold that maximised F1 in the inner validation seasons",
    "threshold_f05": "probability >= threshold that maximised F0.5 in the inner validation seasons",
    "p50": "raw (uncalibrated) model score >= 0.5",
    "expected_count": "the n riskiest teams, n = sum of the calibrated probabilities of the season",
}
THRESHOLD_COLUMNS = {"threshold_f1": "threshold", "threshold_f05": "threshold_f05_value"}
DECISION_METRICS = ("precision", "recall", "f1", "f0.5", "predicted", "tp", "fp", "fn")


def best_threshold(y: np.ndarray, p: np.ndarray, beta: float) -> float:
    if not y.any():
        return float(np.nextafter(1.0, np.inf))
    precision, recall, thresholds = precision_recall_curve(y, p)
    precision, recall = precision[:-1], recall[:-1]
    denominator = beta ** 2 * precision + recall
    score = np.divide((1 + beta ** 2) * precision * recall, denominator,
                      out=np.zeros_like(precision), where=denominator > 0)
    # On a tie use the highest tested threshold, which issues fewer alerts.
    return float(thresholds[np.flatnonzero(np.isclose(score, score.max()))[-1]])


def expected_k(train: pd.DataFrame, n_teams: int, seasons: int = 10) -> int:
    recent = train.loc[train["year"].isin(sorted(train["year"].unique())[-seasons:])]
    return max(1, int(round(recent["target"].mean() * n_teams)))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_platt(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Platt scaling on the logit of the raw score: P(change) = sigmoid(slope * logit(score) + intercept).

    Returns (slope, intercept). A non-positive slope would invert the ranking, so in that
    case the calibrated probability is the constant base rate (slope 0).
    """
    y = np.asarray(y, dtype=int)
    if not 0 < y.sum() < len(y):
        rate = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
        return 0.0, float(np.log(rate / (1 - rate)))
    model = LogisticRegression(C=1e4, max_iter=1000).fit(_logit(p).reshape(-1, 1), y)
    slope, intercept = float(model.coef_[0, 0]), float(model.intercept_[0])
    if slope <= 0:
        rate = float(y.mean())
        return 0.0, float(np.log(rate / (1 - rate)))
    return slope, intercept


def apply_platt(score: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(slope * _logit(score) + intercept)))


def _inner_oof(spec, params, train, val_years, features) -> np.ndarray:
    probs = []
    for year in val_years:
        fit_rows, val_rows = train.loc[train["year"].lt(year)], train.loc[train["year"].eq(year)]
        model = spec.build(params).fit(fit_rows[features], fit_rows["target"].astype(int))
        probs.append(predict_scores(model, val_rows, features))
    return np.concatenate(probs)


def fit_season(dataset, model_key, year, features, first_train_year=1967, inner_seasons=5):
    """Tune, threshold and fit `model_key` with seasons < year; predict season `year`."""
    spec = MODELS[model_key]
    train = dataset.loc[dataset["year"].between(first_train_year, year - 1) & dataset["target"].notna()]
    test = dataset.loc[dataset["year"].eq(year)]
    train = train.sort_values("year", kind="stable")
    years = train["year"].unique()
    if not 0 < inner_seasons < len(years):
        raise ValueError(f"{year}: need at least one training season before the inner validation block.")
    val_years = years[-inner_seasons:]
    val_y = train.loc[train["year"].isin(val_years), "target"].astype(int).to_numpy()
    tuning = []
    for params in spec.grid:
        oof = _inner_oof(spec, params, train, val_years, features)
        tuning.append((average_precision_score(val_y, oof), -brier_score_loss(val_y, oof), params, oof))
    # Highest inner AP; ties -> better Brier; then first (simplest) grid entry.
    best_ap, _, params, oof = max(tuning, key=lambda item: (round(item[0], 6), item[1]))
    model = spec.build(params).fit(train[features], train["target"].astype(int))
    slope, intercept = fit_platt(val_y, oof)
    out = test[["year", "tmID", "name", "target"]].copy()
    out["model"] = model_key
    out["score"] = predict_scores(model, test, features)
    out["prob"] = apply_platt(out["score"].to_numpy(), slope, intercept)
    info = {
        "model": model_key, "year": int(year), "params": describe(params), "inner_ap": best_ap,
        "threshold": best_threshold(val_y, oof, beta=1),
        "threshold_f05_value": best_threshold(val_y, oof, beta=0.5),
        "calibration_slope": slope, "calibration_intercept": intercept,
        "k": expected_k(train, len(test)),
        "train_first": int(train["year"].min()), "train_last": int(train["year"].max()),
        "train_rows": len(train), "train_positive_rate": float(train["target"].mean()),
    }
    return out, info, model


def apply_rules(pred: pd.DataFrame, info: pd.DataFrame) -> pd.DataFrame:
    pred = pred.merge(info[["model", "year", *THRESHOLD_COLUMNS.values(), "k"]],
                      on=["model", "year"], how="left")
    rank = pred.groupby(["model", "year"])["score"].rank(ascending=False, method="first")
    pred["top_k"] = (rank <= pred["k"]).astype(int)
    for rule, column in THRESHOLD_COLUMNS.items():
        threshold = pred[column]
        decision = (pred["score"] >= threshold).astype(int)
        pred[rule] = decision.where(threshold.notna(), other=pred["top_k"])
    pred["p50"] = (pred["score"] >= 0.5).astype(int)
    if "prob" not in pred:
        pred["prob"] = np.nan
    expected = pred.groupby(["model", "year"])["prob"].transform("sum").round().clip(lower=1)
    pred["expected_count"] = (rank <= expected).astype(int).where(pred["prob"].notna(), other=pred["top_k"])
    baseline = pred["model"].isin(BASELINES)
    pred.loc[baseline, ["p50", "expected_count"]] = pred.loc[baseline, ["top_k", "top_k"]].to_numpy()
    pred.loc[pred["model"].eq("no_change"), list(RULES)] = 0
    return pred


def walk_forward(dataset, test_years, features, models=None, first_train_year=1967,
                 inner_seasons=5, n_jobs=-1):
    models = list(MODELS) if models is None else models
    jobs = Parallel(n_jobs=n_jobs, verbose=0)(
        delayed(fit_season)(dataset, key, year, features, first_train_year, inner_seasons)
        for key in models for year in test_years
    )
    predictions = [p for p, _, _ in jobs]
    infos = [i for _, i, _ in jobs]
    fitted = {(i["model"], i["year"]): m for _, i, m in jobs}
    for year in test_years:                                   # baselines
        train = dataset.loc[dataset["year"].between(first_train_year, year - 1) & dataset["target"].notna()]
        test = dataset.loc[dataset["year"].eq(year)]
        for key, (_, scorer) in BASELINES.items():
            out = test[["year", "tmID", "name", "target"]].copy()
            out["model"], out["score"], out["prob"] = key, scorer(test), np.nan
            predictions.append(out)
            infos.append({"model": key, "year": int(year), "params": "-", "threshold": np.nan,
                          "threshold_f05_value": np.nan, "calibration_slope": np.nan,
                          "calibration_intercept": np.nan, "k": expected_k(train, len(test))})
    info = pd.DataFrame(infos)
    pred = apply_rules(pd.concat(predictions, ignore_index=True), info)
    # Rank-based rules use the whole season; metrics only use rows whose label is known.
    return pred.loc[pred["target"].notna()].reset_index(drop=True), info, fitted


# ----------------------------------------------------------------- metrics
def score_block(frame: pd.DataFrame, probabilistic: bool) -> dict:
    y = frame["target"].astype(int).to_numpy()
    s = frame["score"].to_numpy()
    out = {
        "n": len(y), "positives": int(y.sum()),
        "average_precision": average_precision_score(y, s) if y.any() else np.nan,
        "roc_auc": roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan,
        "brier": brier_score_loss(y, s) if probabilistic else np.nan,
        "brier_calibrated": (brier_score_loss(y, frame["prob"].to_numpy())
                             if probabilistic and "prob" in frame and frame["prob"].notna().all() else np.nan),
        "mean_probability": frame["prob"].mean() if probabilistic and "prob" in frame else np.nan,
    }
    for rule in RULES:
        p = frame[rule].to_numpy()
        out[f"{rule}_precision"] = precision_score(y, p, zero_division=0)
        out[f"{rule}_recall"] = recall_score(y, p, zero_division=0)
        out[f"{rule}_f1"] = f1_score(y, p, zero_division=0)
        out[f"{rule}_f0.5"] = fbeta_score(y, p, beta=0.5, zero_division=0)
        out[f"{rule}_predicted"] = int(p.sum())
        out[f"{rule}_tp"] = int(((p == 1) & (y == 1)).sum())
        out[f"{rule}_fp"] = int(((p == 1) & (y == 0)).sum())
        out[f"{rule}_fn"] = int(((p == 0) & (y == 1)).sum())
    return out


def pooled_metrics(pred: pd.DataFrame) -> pd.DataFrame:
    rows = [{"model": key, **score_block(group, key in MODELS)} for key, group in pred.groupby("model", sort=False)]
    return pd.DataFrame(rows)


def per_season_metrics(pred: pd.DataFrame) -> pd.DataFrame:
    rows = [{"model": key, "year": year, **score_block(group, key in MODELS)}
            for (key, year), group in pred.groupby(["model", "year"], sort=False)]
    return pd.DataFrame(rows)


def decision_metrics(pooled: pd.DataFrame) -> pd.DataFrame:
    """One row per model and decision rule, including the errors in each list."""
    rows = []
    for result in pooled.to_dict("records"):
        rules = RULES if result["model"] in MODELS else ["top_k"]
        for rule in rules:
            rows.append({
                "model": result["model"], "rule": rule, "n": result["n"],
                "positives": result["positives"], "average_precision": result["average_precision"],
                **{metric: result[f"{rule}_{metric}"] for metric in DECISION_METRICS},
            })
    return pd.DataFrame(rows)


def select_decision(decisions: pd.DataFrame, metric: str, rule: str = "auto") -> pd.Series:
    """Best (model, rule) pair by `metric`; `rule` other than 'auto' restricts the candidates."""
    eligible = decisions.loc[decisions["model"].isin(MODELS)]
    if rule != "auto":
        eligible = eligible.loc[eligible["rule"].eq(rule)]
    return eligible.sort_values([metric, "precision", "average_precision"], ascending=False,
                                kind="stable").iloc[0]


def nested_selection(pred: pd.DataFrame, metric: str = "f1", rule: str = "auto",
                     burn_in: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Honest estimate of the *whole* procedure 'pick the best model and rule, then predict'.

    For every validation season T (after `burn_in` seasons) the pair is chosen with the
    pooled results of the validation seasons before T only, and then applied to T. These
    earlier predictions were themselves made without seeing T, so T is never used to choose.
    Returns the choice per season and the rows of the chosen decisions.
    """
    years = sorted(pred["year"].unique())
    choices, rows = [], []
    for i in range(burn_in, len(years)):
        year = years[i]
        history = pred.loc[pred["year"].isin(years[:i])]
        choice = select_decision(decision_metrics(pooled_metrics(history)), metric, rule)
        season = pred.loc[pred["model"].eq(choice["model"]) & pred["year"].eq(year)]
        choices.append({"year": int(year), "model": choice["model"], "rule": choice["rule"],
                        f"history_{metric}": float(choice[metric]), "history_seasons": i})
        rows.append(season[["year", "tmID", "model", "target", "score"]].assign(
            rule=choice["rule"], decision=season[choice["rule"]].to_numpy()))
    return pd.DataFrame(choices), pd.concat(rows, ignore_index=True)


def nested_summary(pred: pd.DataFrame, nested_rows: pd.DataFrame, fixed: pd.Series,
                   reps: int = 1000, seed: int = 11) -> pd.DataFrame:
    """Nested procedure vs. the fixed in-hindsight choice vs. the worst-teams baseline, same seasons.

    F1 intervals resample whole seasons; differences are paired (same seasons drawn).
    """
    years = sorted(nested_rows["year"].unique())
    fixed_rows = pred.loc[pred["model"].eq(fixed["model"]) & pred["year"].isin(years)]
    worst_rows = pred.loc[pred["model"].eq("worst_teams") & pred["year"].isin(years)]
    variants = {
        "nested_selection": nested_rows.assign(d=nested_rows["decision"]),
        f"fixed_{fixed['model']}_{fixed['rule']}": fixed_rows.assign(d=fixed_rows[fixed["rule"]]),
        "worst_teams_top_k": worst_rows.assign(d=worst_rows["top_k"]),
    }
    by_year = {name: {y: (g["target"].astype(int).to_numpy(), g["d"].to_numpy())
                      for y, g in frame.groupby("year")} for name, frame in variants.items()}

    def f1(name, draw):
        y = np.concatenate([by_year[name][d][0] for d in draw])
        p = np.concatenate([by_year[name][d][1] for d in draw])
        denominator = p.sum() + y.sum()
        return 2 * np.sum((p == 1) & (y == 1)) / denominator if denominator else 0.0

    rng = np.random.default_rng(seed)
    draws = [rng.choice(years, size=len(years), replace=True) for _ in range(reps)]
    boot = {name: np.array([f1(name, d) for d in draws]) for name in variants}
    rows = []
    for name, frame in variants.items():
        y, p = frame["target"].astype(int).to_numpy(), frame["d"].to_numpy()
        diff = boot["nested_selection"] - boot[name]
        rows.append({
            "variant": name, "seasons": f"{years[0]}-{years[-1]}", "n_seasons": len(years),
            "predicted": int(p.sum()), "tp": int(((p == 1) & (y == 1)).sum()), "positives": int(y.sum()),
            "precision": precision_score(y, p, zero_division=0), "recall": recall_score(y, p, zero_division=0),
            "f1": f1_score(y, p, zero_division=0),
            "f1_ci_low": float(np.percentile(boot[name], 2.5)), "f1_ci_high": float(np.percentile(boot[name], 97.5)),
            "nested_minus_this": float(f1_score(nested_rows["target"].astype(int), nested_rows["decision"],
                                                zero_division=0) - f1_score(y, p, zero_division=0)),
            "diff_ci_low": float(np.percentile(diff, 2.5)), "diff_ci_high": float(np.percentile(diff, 97.5)),
        })
    return pd.DataFrame(rows)


def _metric(y: np.ndarray, s: np.ndarray, decisions: dict, metric: str) -> float:
    """One metric, computed cheaply (used thousands of times by the bootstrap)."""
    if metric == "average_precision":
        return average_precision_score(y, s) if y.any() else np.nan
    if metric == "roc_auc":
        return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan
    p = decisions[metric.removesuffix("_f1")]
    tp = np.sum((p == 1) & (y == 1))
    denominator = p.sum() + y.sum()
    return 2 * tp / denominator if denominator else 0.0


def _season_arrays(pred: pd.DataFrame) -> dict:
    out = {}
    for (key, year), g in pred.groupby(["model", "year"]):
        out.setdefault(key, {})[year] = (g["target"].astype(int).to_numpy(), g["score"].to_numpy(),
                                        {r: g[r].to_numpy() for r in RULES})
    return out


def _resampled(arrays: dict, draw) -> tuple:
    parts = [arrays[y] for y in draw]
    return (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
            {r: np.concatenate([p[2][r] for p in parts]) for r in RULES})


def bootstrap_ci(pred: pd.DataFrame, metrics=("average_precision", "roc_auc", "top_k_f1", "threshold_f1_f1"),
                 reps: int = 1000, seed: int = 42) -> pd.DataFrame:
    """95% CI by resampling whole seasons (rows of one season are not independent)."""
    rng = np.random.default_rng(seed)
    arrays = _season_arrays(pred)
    years = sorted(pred["year"].unique())
    draws = [rng.choice(years, size=len(years), replace=True) for _ in range(reps)]
    rows = []
    for key, by_year in arrays.items():
        values = {m: [] for m in metrics}
        for draw in draws:
            y, s, d = _resampled(by_year, draw)
            for m in metrics:
                values[m].append(_metric(y, s, d, m))
        for m in metrics:
            low, high = np.nanpercentile(values[m], [2.5, 97.5])
            rows.append({"model": key, "metric": m, "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def paired_bootstrap(pred: pd.DataFrame, reference: str, metric="average_precision",
                     reps: int = 1000, seed: int = 7) -> pd.DataFrame:
    """Difference (model - reference) in a pooled metric; the same seasons are drawn for both."""
    rng = np.random.default_rng(seed)
    arrays = _season_arrays(pred)
    years = sorted(pred["year"].unique())
    draws = [rng.choice(years, size=len(years), replace=True) for _ in range(reps)]
    reference_values = np.array([_metric(*_resampled(arrays[reference], d), metric) for d in draws])
    rows = []
    for key in arrays:
        if key == reference:
            continue
        diffs = np.array([_metric(*_resampled(arrays[key], d), metric) for d in draws]) - reference_values
        rows.append({"model": key, "reference": reference, "metric": metric,
                     "mean_difference": float(np.nanmean(diffs)),
                     "ci_low": float(np.nanpercentile(diffs, 2.5)), "ci_high": float(np.nanpercentile(diffs, 97.5)),
                     "p_better": float(np.nanmean(diffs > 0))})
    return pd.DataFrame(rows)


def friedman(per_season: pd.DataFrame, models: list[str], metric="average_precision") -> dict:
    table = per_season.pivot(index="year", columns="model", values=metric)[models].dropna()
    stat, p_value = friedmanchisquare(*[table[m] for m in models])
    ranks = table.rank(axis=1, ascending=False).mean().sort_values()
    return {"metric": metric, "seasons": len(table), "statistic": float(stat), "p_value": float(p_value),
            "average_rank": ranks.round(3).to_dict()}


# ------------------------------------------------------- feature importance
def permutation_importance(dataset, pred, fitted, model_key, features, groups, repeats=5, seed=0):
    """Drop in pooled out-of-sample AP when a feature (or group) is shuffled within each test season."""
    rng = np.random.default_rng(seed)
    years = sorted(pred.loc[pred["model"].eq(model_key), "year"].unique())
    tests = {y: dataset.loc[dataset["year"].eq(y) & dataset["target"].notna()] for y in years}
    y_all = np.concatenate([tests[y]["target"].astype(int).to_numpy() for y in years])

    def pooled_ap(columns=None):
        scores = []
        for y in years:
            frame = tests[y]
            if columns:
                frame = frame.copy()
                for c in columns:
                    frame[c] = rng.permutation(frame[c].to_numpy())
            scores.append(predict_scores(fitted[(model_key, y)], frame, features))
        return average_precision_score(y_all, np.concatenate(scores))

    base = pooled_ap()
    rows = []
    for kind, items in [("feature", {f: [f] for f in features}), ("group", groups)]:
        for name, columns in items.items():
            drops = [base - pooled_ap(columns) for _ in range(repeats)]
            rows.append({"model": model_key, "kind": kind, "name": name,
                         "importance": float(np.mean(drops)), "std": float(np.std(drops))})
    return pd.DataFrame(rows)
