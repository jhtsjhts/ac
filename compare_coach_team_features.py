"""Compare Gradient Boosting with and without the starter's record at the club."""

import argparse
from pathlib import Path

import pandas as pd
from joblib import parallel_config

from coach_change.data import ROOT, clean_coaches, coach_seasons, load_raw, team_seasons
from coach_change.evaluation import paired_bootstrap, per_season_metrics, pooled_metrics, walk_forward
from coach_change.features import (
    COACH_TEAM_FEATURES, FEATURES, CoachHistory, add_coach_team_features, build_dataset,
)
from predict_coach_changes import completed_seasons, validation_years


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-jobs", type=int, default=5)
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "outputs/coach_change/in_season" / f"coach_team_experiment_{len(FEATURES)}",
    )
    args = parser.parse_args()

    raw = load_raw()
    seasons = team_seasons(raw, "NHL")
    past = seasons.loc[seasons["year"].lt(2010) & seasons["year"].isin(completed_seasons(seasons))]
    coaches = clean_coaches(raw["Coaches"])
    history = CoachHistory(coaches, coach_seasons(coaches), raw["AwardsCoaches"], raw["Master"])
    dataset = build_dataset(past, history, "in_season", "known")
    dataset = add_coach_team_features(dataset, past, coaches)
    years = validation_years(dataset, 1990, 2009)

    predictions, fold_details = [], []
    with parallel_config(backend="loky", inner_max_num_threads=1):
        for variant, columns in [("base", FEATURES), ("coach_team", FEATURES + COACH_TEAM_FEATURES)]:
            print(f"{variant}: {len(columns)} features, validation in {len(years)} seasons", flush=True)
            pred, folds, _ = walk_forward(
                dataset, years, columns, models=["gradient_boosting"], n_jobs=args.n_jobs,
            )
            predictions.append(pred.loc[pred["model"].eq("gradient_boosting")].assign(model=variant))
            fold_details.append(folds.loc[folds["model"].eq("gradient_boosting")].assign(model=variant))

    baseline, extended = predictions
    same_rows = ["year", "tmID", "target", "k"]
    pd.testing.assert_frame_equal(
        baseline[same_rows].reset_index(drop=True), extended[same_rows].reset_index(drop=True),
    )
    all_predictions = pd.concat(predictions, ignore_index=True)
    periods = [("1990-2009", all_predictions), ("2005-2009", all_predictions.loc[all_predictions["year"].ge(2005)])]
    metrics = ["model", "n", "positives", "average_precision", "roc_auc", "top_k_precision",
               "top_k_recall", "top_k_f1", "top_k_tp", "top_k_fp", "top_k_predicted"]
    comparison = pd.concat(
        [pooled_metrics(pred)[metrics].assign(period=period) for period, pred in periods],
        ignore_index=True,
    )
    intervals = pd.concat(
        [paired_bootstrap(pred, "base", metric).assign(period=period)
         for period, pred in periods for metric in ("average_precision", "top_k_f1")],
        ignore_index=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(args.output_dir / "comparison.csv", index=False)
    intervals.to_csv(args.output_dir / "paired_intervals.csv", index=False)
    per_season_metrics(all_predictions)[["year", *metrics]].to_csv(args.output_dir / "per_season.csv", index=False)
    pd.concat(fold_details, ignore_index=True).to_csv(args.output_dir / "fold_details.csv", index=False)
    print(comparison[["period", *metrics]].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nPaired differences (coach_team minus base)")
    print(intervals[["period", "metric", "mean_difference", "ci_low", "ci_high"]]
          .to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved: {args.output_dir}")


if __name__ == "__main__":
    main()
