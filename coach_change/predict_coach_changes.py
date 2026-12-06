"""Task (b): which teams will change coaches during the target season?

Runs the whole experiment:
  1. builds pre-season features for every NHL team-season;
  2. walk-forward backtest of 4 models (+2 baselines) over the test seasons;
  3. comparison: pooled metrics, bootstrap CIs, Friedman test, decision rules,
     feature importance and an ablation without the coach features;
  4. refits everything with all labelled seasons and predicts the target season.

The target season can be any season after the data (or a past season, to
simulate a prediction). By default it is the season after the last one with
results. Seasons >= target are never used for training, tuning or evaluation.

Usage:
    python -m coach_change.predict_coach_changes                          # full run, predicts the next season
    python -m coach_change.predict_coach_changes --predict-year 2012      # any season
    python -m coach_change.predict_coach_changes --predict-year 2012 --predict-only   # fast: no backtest/report
    python -m coach_change.predict_coach_changes --start-coaches coaches.csv          # tmID,coachID starting the season
    python -m coach_change.predict_coach_changes --label turnover --no-final
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from coach_change import report as rp
from coach_change.data import (LABEL_COLUMNS, LABELS, ROOT, clean_coaches, coach_seasons,
                               load_raw, starting_coach_ids, team_seasons)
from coach_change.evaluation import (RULES, apply_rules, bootstrap_ci, decision_metrics, fit_season,
                                     friedman, nested_selection, nested_summary, paired_bootstrap,
                                     per_season_metrics, permutation_importance, pooled_metrics,
                                     select_decision, walk_forward)
from coach_change.features import (COACH_FEATURES, COACH_MODES, FEATURE_GROUPS, FEATURES, CoachHistory,
                                   build_dataset, build_features)
from coach_change.models import BASELINES, MODELS

warnings.filterwarnings("ignore", category=UserWarning)


def completed_seasons(seasons: pd.DataFrame) -> list[int]:
    """Seasons whose games were played (results present for most teams)."""
    played = seasons.assign(ok=seasons["G"].gt(0) & seasons["W"].notna()).groupby("year")["ok"].mean()
    return sorted(int(y) for y in played.index[played.ge(0.9)])


def prediction_rows(seasons, raw, year, league, roster_path, coaches_path, played=None):
    """Teams of the target season: a supplied roster, the season's rows if present, or the latest earlier teams."""
    if roster_path:
        rows = pd.read_csv(roster_path)
        if "franchID" not in rows:
            known = seasons.loc[seasons["year"].le(year)].drop_duplicates("tmID", keep="last")
            known = known.set_index("tmID")["franchID"]
            rows["franchID"] = rows["tmID"].map(known).fillna(rows["tmID"])
        if "name" not in rows:
            rows["name"] = rows["tmID"]
    elif seasons["year"].eq(year).any():
        rows = seasons.loc[seasons["year"].eq(year), ["tmID", "franchID", "name", "start_coachID"]]
    else:
        earlier = seasons.loc[seasons["year"].lt(year)]
        if played is not None:
            earlier = earlier.loc[earlier["year"].isin(played)]
        rows = earlier.loc[earlier["year"].eq(earlier["year"].max()), ["tmID", "franchID", "name"]].copy()
    rows = rows.assign(year=year, lgID=league)
    if "start_coachID" not in rows:
        rows["start_coachID"] = np.nan
    coaches = raw["Coaches"]
    known = starting_coach_ids(coaches.loc[coaches["year"].eq(year) & coaches["lgID"].eq(league)])
    rows["start_coachID"] = rows["start_coachID"].fillna(rows["tmID"].map(known.droplevel(["year", "lgID"])))
    if coaches_path:
        supplied = pd.read_csv(coaches_path).set_index("tmID", verify_integrity=True)["coachID"]
        rows["start_coachID"] = rows["tmID"].map(supplied).fillna(rows["start_coachID"])
    if rows.empty or rows["tmID"].duplicated().any() or rows["tmID"].isna().any():
        raise ValueError(f"{year}: expected a nonempty roster with unique team IDs.")
    return rows.sort_values("tmID", kind="stable").reset_index(drop=True)


def validation_years(dataset, first, last):
    share = dataset.groupby("year")["target"].apply(lambda values: values.notna().mean())
    return [int(year) for year in share.index[share.ge(0.9)] if first <= year <= last]


def compare_coach_modes(args, seasons, history, target_year, test_to, out):
    """Run the same chronological folds and models with each input assumption."""
    tables, fold_tables = [], []
    for mode in COACH_MODES:
        dataset = build_dataset(seasons, history, args.label, mode)
        years = validation_years(dataset, args.test_from, test_to)
        if not years:
            raise ValueError("No validation seasons in the requested range.")
        print(f"Comparing {mode} starters in seasons {years}", flush=True)
        pred, info, _ = walk_forward(dataset, years, FEATURES, first_train_year=args.first_train_season,
                                     inner_seasons=args.inner_seasons, n_jobs=args.n_jobs)
        tables.append(decision_metrics(pooled_metrics(pred)).assign(coach_mode=mode))
        fold_tables.append(info.assign(coach_mode=mode))
    comparison = pd.concat(tables, ignore_index=True)
    comparison.to_csv(out / "coach_modes.csv", index=False)
    pd.concat(fold_tables, ignore_index=True).to_csv(out / "coach_modes_folds.csv", index=False)
    choices = pd.DataFrame([
        {**select_decision(group, metric, args.rule).to_dict(), "selection_metric": metric}
        for _, group in comparison.groupby("coach_mode", sort=False) for metric in ("f1", "f0.5")
    ])
    choices.to_csv(out / "coach_mode_choices.csv", index=False)
    columns = ["coach_mode", "selection_metric", "model", "rule", "precision", "recall", "f1", "f0.5", "tp", "fp", "fn"]
    lines = [
        "# Comparison of starting-coach availability", "",
        f"Target label: {LABELS[args.label]}", "",
        f"Validation seasons: {', '.join(map(str, years))}. Reserved prediction season: {target_year}.", "",
        "Each model was trained and evaluated with the same assumption about what is known before the season. "
        "The formats use the same seasons, teams, labels, hyperparameter grids and temporal splits.", "",
        "The table gives the best model and rule per scenario and metric on these validation seasons. "
        "These scores were used for selection.", "",
        rp.table(choices[columns]), "",
    ]
    (out / "coach_modes_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(choices[columns].to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"Saved: {out / 'coach_modes_report.md'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--league", default="NHL")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "raw_data",
                        help="folder with the CSV tables (e.g. the data released for the test season)")
    parser.add_argument("--label", choices=list(LABELS), default="in_season")
    parser.add_argument("--first-train-season", type=int, default=1967)
    parser.add_argument("--test-from", type=int, default=1990)
    parser.add_argument("--test-to", type=int, help="last backtest season (default: the season before the target)")
    parser.add_argument("--inner-seasons", type=int, default=5)
    parser.add_argument("--predict-year", type=int,
                        help="target season, any year (default: the season after the last one with results)")
    parser.add_argument("--predict-only", action="store_true",
                        help="skip backtest/statistics/report; only fit and predict the target season")
    parser.add_argument("--model", choices=list(MODELS), default="gradient_boosting",
                        help="model used with --predict-only (default: gradient_boosting)")
    parser.add_argument("--roster", type=Path, help="CSV with tmID[,franchID,name] of the target season")
    parser.add_argument("--start-coaches", type=Path, help="CSV with tmID,coachID who start the target season")
    parser.add_argument("--coach-mode", choices=["auto", *COACH_MODES], default="auto",
                        help="auto uses known starters when provided, otherwise trains in unknown mode")
    parser.add_argument("--compare-coach-modes", action="store_true",
                        help="compare known and unknown starting coaches on the same historical seasons")
    parser.add_argument("--rule", choices=["auto", *RULES], default="auto",
                        help="auto selects among all rules on historical validation, or uses top_k with --predict-only")
    parser.add_argument("--selection-metric", choices=["f1", "f0.5"], default="f1",
                        help="metric used to select the model and rule in the full backtest")
    parser.add_argument("--nested-burn-in", type=int, default=5,
                        help="validation seasons used before the first nested-selection season")
    parser.add_argument("--no-final", action="store_true", help="skip the target-season prediction")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--figures-dir", type=Path)
    args = parser.parse_args()
    if args.compare_coach_modes and args.predict_only:
        parser.error("--compare-coach-modes and --predict-only are mutually exclusive.")
    start = time.time()

    # 1. data and features ------------------------------------------------------------
    raw = load_raw(args.data_dir)
    seasons = team_seasons(raw, args.league)
    coaches = clean_coaches(raw["Coaches"])
    history = CoachHistory(coaches, coach_seasons(coaches), raw["AwardsCoaches"], raw["Master"])
    played = completed_seasons(seasons)
    if not played:
        parser.error("No completed seasons in the supplied Teams.csv.")
    year = args.predict_year or played[-1] + 1
    earlier = [y for y in played if y < year]
    if len(earlier) < args.inner_seasons + 5:
        parser.error(f"Not enough completed seasons before {year}.")
    test_to = min(args.test_to if args.test_to is not None else year - 1, year - 1)
    past = seasons.loc[seasons["year"].isin(earlier)]
    gap = list(range(earlier[-1] + 1, year))
    print(f"[{time.time() - start:5.0f}s] target season {year}; last season with results before it: {earlier[-1]}")
    if gap:
        print(f"WARNING: no results for season(s) {gap}. Features use {earlier[-1]} as the 'previous season'.")

    out_root = ROOT / "coach_change" / "outputs" / args.label
    if args.compare_coach_modes:
        out = args.output_dir or out_root / "coach_modes" / str(year)
        out.mkdir(parents=True, exist_ok=True)
        compare_coach_modes(args, past, history, year, test_to, out)
        return

    rows = prediction_rows(seasons, raw, year, args.league, args.roster, args.start_coaches, played)
    mode = args.coach_mode
    if mode == "auto":
        mode = "known" if rows["start_coachID"].notna().any() else "unknown"
    out = args.output_dir or out_root / mode
    figs = args.figures_dir or ROOT / "coach_change" / "plots" / args.label / mode
    out.mkdir(parents=True, exist_ok=True)
    print(f"Starting-coach scenario: {mode}", flush=True)
    dataset = build_dataset(past, history, args.label, mode)
    actual = seasons.loc[seasons["year"].eq(year), ["tmID", LABEL_COLUMNS[args.label]]] if year in played else None
    if actual is not None:
        actual = actual.rename(columns={LABEL_COLUMNS[args.label]: "target"})
    if args.predict_only:
        rule = "top_k" if args.rule == "auto" else args.rule
        predict_target(args, past, rows, history, dataset, year, args.model, rule, mode, out, gap, actual)
        return

    dataset.to_csv(out / "dataset.csv", index=False)
    test_years = validation_years(dataset, args.test_from, test_to)
    if not test_years:
        parser.error("No validation seasons in the requested range.")
    print(f"[{time.time() - start:5.0f}s] dataset: {len(dataset)} team-seasons, {len(FEATURES)} features; "
          f"test seasons {test_years[0]}-{test_years[-1]} ({len(test_years)})")

    # 2. walk-forward backtest --------------------------------------------------------
    pred, info, fitted = walk_forward(dataset, test_years, FEATURES, first_train_year=args.first_train_season,
                                      inner_seasons=args.inner_seasons, n_jobs=args.n_jobs)
    pred.to_csv(out / "backtest_predictions.csv", index=False)
    info.to_csv(out / "fold_details.csv", index=False)
    pooled = pooled_metrics(pred)
    decisions = decision_metrics(pooled)
    decisions.to_csv(out / "decision_comparison.csv", index=False)
    selection = select_decision(decisions, args.selection_metric, args.rule)
    seasonal = per_season_metrics(pred)
    pooled.to_csv(out / "comparison.csv", index=False)
    seasonal.to_csv(out / "per_season.csv", index=False)
    print(f"[{time.time() - start:5.0f}s] backtest done")

    nested = None
    if len(test_years) > args.nested_burn_in:
        nested_choices, nested_rows = nested_selection(pred, args.selection_metric, args.rule, args.nested_burn_in)
        nested = (nested_choices, nested_summary(pred, nested_rows, selection, reps=args.bootstrap))
        nested_choices.to_csv(out / "nested_selection.csv", index=False)
        nested[1].to_csv(out / "nested_summary.csv", index=False)
        print(nested[1][["variant", "predicted", "tp", "precision", "recall", "f1", "f1_ci_low", "f1_ci_high"]]
              .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # 3. statistics ---------------------------------------------------------------------
    ci = bootstrap_ci(pred, reps=args.bootstrap)
    ci.to_csv(out / "bootstrap_ci.csv", index=False)
    model_keys = list(MODELS)
    best_ap = pooled.loc[pooled["model"].isin(model_keys)].sort_values("average_precision", ascending=False)["model"].iloc[0]
    paired = pd.concat([paired_bootstrap(pred, best_ap, "average_precision", reps=args.bootstrap),
                        paired_bootstrap(pred, best_ap, "top_k_f1", reps=args.bootstrap)])
    paired.to_csv(out / "paired_vs_best.csv", index=False)
    fried = friedman(seasonal, model_keys + ["worst_teams"], "average_precision")
    importance = pd.concat([permutation_importance(dataset, pred, fitted, key, FEATURES, FEATURE_GROUPS)
                            for key in model_keys])
    importance.to_csv(out / "permutation_importance.csv", index=False)
    print(f"[{time.time() - start:5.0f}s] statistics done (best by AP: {best_ap})")

    ablation = None
    if not args.skip_ablation:
        reduced = [f for f in FEATURES if f not in COACH_FEATURES + ["offseason_change"]]
        abl_pred, _, _ = walk_forward(dataset, test_years, reduced, first_train_year=args.first_train_season,
                                      inner_seasons=args.inner_seasons, n_jobs=args.n_jobs)
        ablation = pooled_metrics(abl_pred.loc[abl_pred["model"].isin(model_keys)])
        ablation.to_csv(out / "ablation_no_coach_features.csv", index=False)
        print(f"[{time.time() - start:5.0f}s] ablation done")

    # 4. figures ------------------------------------------------------------------------
    labelled_seasons = dataset.loc[dataset["year"].isin(test_years) | dataset["year"].lt(test_years[0])]
    rp.plot_label_history(labelled_seasons, figs / "change_rate_by_season.png", args.first_train_season)
    rp.plot_rate_by_feature(dataset, figs / "change_rate_by_feature.png", args.first_train_season)
    rp.plot_curves(pred, figs / "roc_curves.png", figs / "pr_curves.png")
    rp.plot_metric_ci(pooled, ci, figs / "metrics_with_ci.png")
    rp.plot_per_season(seasonal, figs / "f1_per_season.png")
    rp.plot_calibration(pred, figs / "calibration.png")
    rp.plot_rules(pooled, figs / "decision_rules.png")
    for key in model_keys:
        rp.plot_importance(importance, key, figs / f"importance_{key}.png")

    # 5. final prediction ---------------------------------------------------------------
    final = None
    if not args.no_final:
        final = predict_target(args, past, rows, history, dataset, year,
                               selection["model"], selection["rule"], mode, out, gap, actual)

    write_report(out, figs, args, test_years, pooled, decisions, ci, paired, fried, importance,
                 ablation, info, seasonal, best_ap, selection, mode, final, nested)
    print(f"[{time.time() - start:5.0f}s] report: {out / 'report.md'}")
    cols = ["model", "average_precision", "roc_auc", "brier", "brier_calibrated", "top_k_f1", "threshold_f1_f1",
            "p50_f1", "expected_count_f1"]
    print(pooled[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def predict_target(args, seasons, rows, history, dataset, year, best, rule, mode, out, gap, actual):
    """Fit with every labelled season < year (tuning on the last ones) and predict the target season."""
    target_rows = build_features(seasons, rows, history, args.label, mode).assign(target=np.nan)
    full = pd.concat([dataset.loc[dataset["year"].lt(year)], target_rows], ignore_index=True)
    final = target_rows[["year", "tmID", "name", "start_coachID", "start_coach_source", "start_coach_assumed"]].copy()
    keys = [best] if args.predict_only else list(MODELS)
    selected_fold = None
    for key in keys:
        scores, fold, model = fit_season(full, key, year, FEATURES, args.first_train_season, args.inner_seasons)
        final[f"p_{key}"] = scores["score"].to_numpy()
        final[f"prob_{key}"] = scores["prob"].to_numpy()
        if key == best:
            selected_fold = fold
            selected_flags = apply_rules(scores, pd.DataFrame([fold]))[rule].to_numpy()
            joblib.dump({"pipeline": model, "features": FEATURES, "fold": fold, "rule": rule, "coach_mode": mode},
                        out / f"final_model_{year}.joblib")
    final["predicted_change"] = selected_flags
    if actual is not None:   # simulated past season: show the real outcome next to the prediction
        final = final.merge(actual.rename(columns={"target": "actual_change"}), on="tmID", how="left")
    final = final.sort_values(f"p_{best}", ascending=False)
    final.to_csv(out / f"final_predictions_{year}.csv", index=False)

    teams = final.loc[final["predicted_change"].eq(1), "tmID"].tolist()
    summary = {"year": year, "model": best, "rule": rule, "coach_mode": mode, "seasons_without_data": gap,
               "start_coaches_assumed": int(final["start_coach_assumed"].sum()),
               "start_coaches_missing": int(final["start_coach_source"].eq("missing").sum()),
               "expected_changes": float(final[f"prob_{best}"].sum()),
               **{k: v for k, v in selected_fold.items() if k not in ("model", "year")}, "teams": teams}
    if actual is not None:
        summary["actual_changes"] = final.loc[final["actual_change"].eq(1), "tmID"].tolist()
        summary["hits"] = int(final.loc[final["predicted_change"].eq(1), "actual_change"].sum())
    with open(out / f"final_selection_{year}.json", "w") as handle:
        json.dump(summary, handle, indent=2, default=str)

    print(f"\n{MODELS[best].label}, rule '{rule}', trained on "
          f"{selected_fold['train_first']}-{selected_fold['train_last']}. "
          f"Teams predicted to change coach in {year}: {teams}")
    print(f"  Expected number of changes (sum of calibrated probabilities): {summary['expected_changes']:.1f}")
    if summary["start_coaches_assumed"]:
        print(f"  Used the previous final coach for {summary['start_coaches_assumed']} teams.")
    if summary["start_coaches_missing"]:
        print(f"  No coach identity was available for {summary['start_coaches_missing']} teams.")
    if actual is not None:
        print(f"  Actual changes in {year}: {summary['actual_changes']} -> "
              f"{summary['hits']} of {len(teams)} predictions correct")
    print(f"  Saved: {out / f'final_predictions_{year}.csv'}")
    return final


def write_report(out, figs, args, test_years, pooled, decisions, ci, paired, fried, importance,
                 ablation, info, seasonal, best_ap, selection, mode, final, nested=None):
    rel = lambda p: Path(os.path.relpath(p, out)).as_posix()
    labels = {**{k: v.label for k, v in MODELS.items()}, **{k: v[0] for k, v in BASELINES.items()}}
    show = pooled.assign(model=pooled["model"].map(labels))
    ci_wide = ci.pivot(index="model", columns="metric", values=["ci_low", "ci_high"])
    lines = [
        f"# Task (b) — coach changes: experiment report (`{args.label}`)", "",
        f"Label: {LABELS[args.label]}", "",
        f"Starting-coach scenario: **{mode}**.", "",
        f"Walk-forward test seasons: {test_years[0]}–{test_years[-1]} ({len(test_years)} seasons, "
        f"{int(pooled['n'].iloc[0])} team-seasons, {int(pooled['positives'].iloc[0])} changes). "
        f"Training starts in {args.first_train_season}; tuning uses the last {args.inner_seasons} training seasons.", "",
        "## Pooled test metrics", "",
        rp.table(show[["model", "average_precision", "roc_auc", "brier", "top_k_precision", "top_k_recall", "top_k_f1",
                       "threshold_f1_precision", "threshold_f1_recall", "threshold_f1_f1", "p50_f1", "p50_predicted"]]), "",
        "## Calibration", "",
        "Raw scores are inflated by class weighting. A Platt calibration fitted on the inner validation "
        "predictions of each fold maps them to probabilities (the ranking is unchanged).", "",
        rp.table(show.loc[show["brier_calibrated"].notna(),
                          ["model", "positives", "mean_probability", "brier", "brier_calibrated"]].assign(
            observed_rate=lambda f: f["positives"] / pooled["n"].iloc[0]).drop(columns="positives")), "",
        "## Decision rules", "",
        rp.table(decisions[["model", "rule", "precision", "recall", "f1", "f0.5", "predicted", "tp", "fp", "fn"]]), "",
        "## 95% bootstrap intervals (resampling seasons)", "",
    ]
    rows = []
    for key in pooled["model"]:
        row = {"model": labels[key]}
        for m in ["average_precision", "roc_auc", "top_k_f1", "threshold_f1_f1"]:
            row[m] = f"[{ci_wide.loc[key, ('ci_low', m)]:.3f}, {ci_wide.loc[key, ('ci_high', m)]:.3f}]"
        rows.append(row)
    lines += [rp.table(pd.DataFrame(rows)), "",
              f"## Paired comparison against the best model by AP ({labels[best_ap]})", "",
              rp.table(paired.assign(model=paired["model"].map(labels))[
                  ["model", "metric", "mean_difference", "ci_low", "ci_high", "p_better"]]), "",
              f"Friedman test on per-season AP ({fried['seasons']} seasons): statistic={fried['statistic']:.2f}, "
              f"p-value={fried['p_value']:.3f}. Average rank (1 = best): "
              + ", ".join(f"{labels[k]} {v:.2f}" for k, v in fried["average_rank"].items()), "",
              "## Per-season mean ± std", ""]
    agg = seasonal.groupby("model", sort=False).agg(ap_mean=("average_precision", "mean"), ap_std=("average_precision", "std"),
                                                    f1_mean=("top_k_f1", "mean"), f1_std=("top_k_f1", "std"))
    lines += [rp.table(agg.reset_index().assign(model=lambda f: f["model"].map(labels))), "",
              "## Hyper-parameters chosen per season", ""]
    chosen = info.loc[info["model"].isin(MODELS)].groupby("model")["params"].agg(lambda s: "; ".join(
        f"{p} ({n}x)" for p, n in s.value_counts().items()))
    lines += [rp.table(chosen.reset_index().assign(model=lambda f: f["model"].map(labels))), ""]
    groups = importance.loc[importance["kind"].eq("group")].pivot(index="name", columns="model", values="importance")
    lines += ["## Permutation importance of feature groups (drop in AP)", "",
              rp.table(groups.rename(columns=labels).reset_index()), ""]
    top = importance.loc[importance["kind"].eq("feature") & importance["model"].eq(best_ap)].nlargest(10, "importance")
    lines += [f"Top features for {labels[best_ap]}:", "", rp.table(top[["name", "importance", "std"]]), ""]
    if ablation is not None:
        merged = pooled.loc[pooled["model"].isin(MODELS), ["model", "average_precision", "roc_auc", "top_k_f1"]].merge(
            ablation[["model", "average_precision", "roc_auc", "top_k_f1"]], on="model", suffixes=("_all", "_no_coach"))
        lines += ["## Ablation: without coach features", "", rp.table(merged.assign(model=merged["model"].map(labels))), ""]
    if nested is not None:
        choices, summary = nested
        counts = choices.groupby(["model", "rule"]).size().rename("seasons").reset_index()
        lines += ["## Nested selection (unbiased estimate of the selection procedure)", "",
                  f"For each season from {choices['year'].min()} on, the model and rule were chosen by "
                  f"{args.selection_metric} using only the validation seasons before it, then applied to that season. "
                  f"The best pair in hindsight ({labels[selection['model']]}, {selection['rule']}) and the "
                  "worst-teams baseline are scored on the same seasons. Differences are nested minus the row.", "",
                  rp.table(summary.drop(columns=["seasons"])), "",
                  "Pairs chosen:", "", rp.table(counts.assign(model=counts["model"].map(labels))), ""]
    if final is not None:
        year = int(final["year"].iloc[0])
        lines += [f"## Final prediction for {year}", "",
                  f"Selected model: **{labels[selection['model']]}**, rule **{selection['rule']}**, "
                  f"using **{args.selection_metric}** from historical validation. "
                  "The target season was excluded from selection.", "",
                  rp.table(final.rename(columns={f"p_{k}": labels[k] for k in MODELS})), ""]
    lines += ["## Figures", ""] + [f"![{p.stem}]({rel(p)})" for p in sorted(figs.glob("*.png"))]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
