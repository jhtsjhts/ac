from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFE, SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor, export_text

dp_dir = Path(__file__).resolve().parents[1] / "dp"
ev_dir = Path(__file__).resolve().parents[1] / "evaluation"
ev_dir.mkdir(exist_ok=True)

df = pd.read_csv(dp_dir / "team_features.csv").sort_values(["year", "divID", "tmID"]).reset_index(drop=True)
test_2010 = pd.read_csv(dp_dir / "test_2010_features.csv").sort_values(["divID", "tmID"]).reset_index(drop=True)

team_only = ["prev_rank", "prev_pts_c", "prev_pp_pk", "avg3_pts_c"]
feats = [
    "prev_rank", "prev_pts_c", "prev_pp_pk", "prev_luck",
    "prev_late_w_pct", "prev_post_g", "avg3_pts_c", "div_prev_pts_c",
    "roster_prev_pts", "roster_prev_pm", "roster_avg_age",
    "goalie_prev_sv", "coach_win_pct", "new_coach",
]
val_years = [2005, 2006, 2007, 2008, 2009]


def score_ranks(frame, score_col):
    # convert predicted strength score to division rank 1 to 5
    tmp = frame.copy()
    tmp["pred_rank"] = tmp.groupby(["year", "divID"])[score_col].rank(ascending=False, method="first")
    rhos = [spearmanr(g["rank"], g["pred_rank"]).statistic for _, g in tmp.groupby(["year", "divID"])]
    mae = (tmp["rank"] - tmp["pred_rank"]).abs().mean()
    return float(np.mean(rhos)), float(mae), tmp


def eval_expanding(pipe, grid, cols, is_clf=False, use_rfe=False):
    # run expanding window temporal validation with inner time series grid search
    val_parts, train_rhos, train_maes = [], [], []
    for vy in val_years:
        tr = df[(df["year"] < vy) & (df["rank"] <= 5)] if is_clf else df[df["year"] < vy]
        te = df[df["year"] == vy].copy()
        est = clone(pipe)
        if use_rfe:
            # run wrapper selection inside training fold without leakage
            imp = SimpleImputer(strategy="median").fit(tr[cols])
            sc = StandardScaler().fit(imp.transform(tr[cols]))
            rfe = RFE(Ridge(alpha=10.0), n_features_to_select=8).fit(sc.transform(imp.transform(tr[cols])), tr["pts_c"])
            use_cols = [c for c, keep in zip(cols, rfe.support_) if keep]
        else:
            use_cols = cols
        target = tr["rank"] if is_clf else tr["pts_c"]
        if grid:
            gs = GridSearchCV(est, grid, cv=TimeSeriesSplit(n_splits=3), scoring="neg_log_loss" if is_clf else "neg_mean_squared_error")
            gs.fit(tr[use_cols], target)
            best = gs.best_estimator_
        else:
            best = est.fit(tr[use_cols], target)
        tr_out = tr.copy()
        if is_clf:
            tr_out["score"] = -(best.predict_proba(tr[use_cols]) @ best.classes_)
            te["score"] = -(best.predict_proba(te[use_cols]) @ best.classes_)
        else:
            tr_out["score"] = best.predict(tr[use_cols])
            te["score"] = best.predict(te[use_cols])
        tr_rho, tr_mae, _ = score_ranks(tr_out, "score")
        train_rhos.append(tr_rho)
        train_maes.append(tr_mae)
        val_parts.append(te)
    val_all = pd.concat(val_parts, ignore_index=True)
    v_rho, v_mae, val_scored = score_ranks(val_all, "score")
    return float(np.mean(train_rhos)), float(np.mean(train_maes)), v_rho, v_mae, val_scored


# run small development sample check on 2006 to 2008 predicting 2009
dev_tr = df[(df["year"] >= 2006) & (df["year"] < 2009)]
dev_te = df[df["year"] == 2009].copy()
dev_m = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", Ridge(alpha=30.0))]).fit(dev_tr[feats], dev_tr["pts_c"])
dev_te["score"] = dev_m.predict(dev_te[feats])
print("dev sample (90 rows -> 2009):", round(score_ranks(dev_te, "score")[0], 3), round(score_ranks(dev_te, "score")[1], 3))

# evaluate baselines and stepwise improvement plus five distinct models
results = []
val_store = df[df["year"].isin(val_years)][["year", "tmID", "divID", "rank"]].copy()

for name, col_val in [("Baseline prev_rank", -df["prev_rank"]), ("Baseline avg3_pts_c", df["avg3_pts_c"])]:
    sub = df[df["year"].isin(val_years)].copy()
    sub["score"] = col_val.loc[sub.index]
    v_rho, v_mae, scored = score_ranks(sub, "score")
    results.append({"model": name, "train_rho": np.nan, "train_mae": np.nan, "val_rho": v_rho, "val_mae": v_mae})
    val_store[name] = scored["pred_rank"].values

configs = [
    ("Ridge (team only)", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", Ridge())]), {"m__alpha": [10.0, 30.0, 60.0]}, team_only, False, False),
    ("Ridge (all + SelectKBest)", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("sel", SelectKBest(f_regression)), ("m", Ridge())]), {"sel__k": [8, 11, 14], "m__alpha": [10.0, 30.0, 60.0]}, feats, False, False),
    ("Ridge (all + RFE)", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", Ridge())]), {"m__alpha": [10.0, 30.0, 60.0]}, feats, False, True),
    ("DecisionTree", Pipeline([("imp", SimpleImputer(strategy="median")), ("m", DecisionTreeRegressor(random_state=42))]), {"m__max_depth": [2, 3, 4], "m__min_samples_leaf": [10, 20]}, feats, False, False),
    ("RandomForest", Pipeline([("imp", SimpleImputer(strategy="median")), ("m", RandomForestRegressor(n_estimators=150, random_state=42))]), {"m__max_depth": [3, 4, 5], "m__min_samples_leaf": [8, 15]}, feats, False, False),
    ("KNN", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", KNeighborsRegressor())]), {"m__n_neighbors": [10, 20, 30]}, feats, False, False),
    ("LogReg_rank (clf)", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", LogisticRegression(max_iter=1000))]), {"m__C": [0.1, 0.5, 1.0]}, feats, True, False),
]

for name, pipe, grid, cols, is_clf, use_rfe in configs:
    tr_rho, tr_mae, v_rho, v_mae, scored = eval_expanding(pipe, grid, cols, is_clf, use_rfe)
    results.append({"model": name, "train_rho": tr_rho, "train_mae": tr_mae, "val_rho": v_rho, "val_mae": v_mae})
    val_store[name] = scored["pred_rank"].values

res_df = pd.DataFrame(results)
print("\nmodel results:\n", res_df.round(3).to_string(index=False))
res_df.to_csv(ev_dir / "metrics.csv", index=False)
val_store.to_csv(ev_dir / "val_preds.csv", index=False)

# fit final models on full 1996 to 2009 history for interpretation and 2010 prediction
full_ridge = GridSearchCV(
    Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("sel", SelectKBest(f_regression)), ("m", Ridge())]),
    {"sel__k": [8, 11, 14], "m__alpha": [10.0, 30.0, 60.0]},
    cv=TimeSeriesSplit(n_splits=3),
    scoring="neg_mean_squared_error",
).fit(df[feats], df["pts_c"]).best_estimator_

sel_mask = full_ridge.named_steps["sel"].get_support()
sel_feats = [f for f, k in zip(feats, sel_mask) if k]
ridge_imp = pd.DataFrame({"feature": sel_feats, "ridge_coef": full_ridge.named_steps["m"].coef_}).sort_values("ridge_coef", key=abs, ascending=False)

full_rf = Pipeline([("imp", SimpleImputer(strategy="median")), ("m", RandomForestRegressor(n_estimators=150, max_depth=4, min_samples_leaf=8, random_state=42))]).fit(df[feats], df["pts_c"])
rf_imp = pd.DataFrame({"feature": feats, "rf_importance": full_rf.named_steps["m"].feature_importances_})
imp_df = rf_imp.merge(ridge_imp, on="feature", how="left").sort_values("rf_importance", ascending=False)
imp_df.to_csv(ev_dir / "feature_importance.csv", index=False)
print("\nfeature importance:\n", imp_df.round(4).to_string(index=False))

# extract white box decision tree rules for interpretability
full_dt = Pipeline([("imp", SimpleImputer(strategy="median")), ("m", DecisionTreeRegressor(max_depth=3, min_samples_leaf=15, random_state=42))]).fit(df[feats], df["pts_c"])
print("\nwhite box decision tree rules:\n", export_text(full_dt.named_steps["m"], feature_names=feats))

# predict 2010 division rankings using best tuned model
test_2010["pred_pts_c"] = full_ridge.predict(test_2010[feats])
test_2010["pred_rank"] = test_2010.groupby("divID")["pred_pts_c"].rank(ascending=False, method="first").astype(int)
test_2010[["year", "divID", "tmID", "name", "prev_rank", "pred_pts_c", "pred_rank"]].sort_values(["divID", "pred_rank"]).to_csv(ev_dir / "pred_2010.csv", index=False)
print("\nsaved metrics and 2010 predictions to", ev_dir)
