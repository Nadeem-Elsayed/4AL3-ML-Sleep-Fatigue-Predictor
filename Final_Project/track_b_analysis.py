"""
CS/SE 4AL3 Final Project — Track B (Nadeem Elsayed)
Iterative Non-Linear Tree/Boosting Models & Systematic Error Analysis

Uses the exact same cleaned dataset (dataset_clean_english.csv), 80/20 split
(random_state=42: 1,996 train / 500 test), and 5-fold training-set CV protocol
established in baseline.py. All hyperparameter selection happens strictly on the
training set via 5-fold CV; the 500-student test set is evaluated once at the end.

Run (from inside Final_Project/):
    python track_b_analysis.py
Outputs:
    results/track_b_*.csv, results/track_b_summary.json
    figures/fig_*.png
"""
import datetime
import json
import os
import pickle
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict, train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

SEED = 42
TARGETS = ["sleep_loss_weekday", "sleep_loss_weekend"]
GROUPS = {
    "demographics": ["age", "sex", "bmi"],
    "screen_hours": [
        "screen_total_hrs", "screen_social_media_hrs", "screen_gaming_hrs",
        "screen_mobile_gaming_hrs", "screen_tv_streaming_hrs",
    ],
    "device_days": [
        "days_cellphone_per_week", "days_computer_per_week", "days_tablet_per_week",
        "days_console_per_week", "days_tv_per_week",
    ],
    "bedtime_use": ["screen_prebed_weekday_hrs", "bedtime_tv_7d", "bedtime_computer_any"],
    "lifestyle": ["dinner_hour", "nap_weekday_hrs", "commute_min"],
}
BASE = GROUPS["demographics"] + GROUPS["screen_hours"] + GROUPS["device_days"]
EXTENDED = BASE + GROUPS["bedtime_use"] + GROUPS["lifestyle"]

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)


def calc_metrics(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def load_data():
    df_clean = pd.read_csv("dataset_clean_english.csv")
    idx = np.arange(len(df_clean))
    tr_idx, te_idx = train_test_split(idx, test_size=0.20, random_state=SEED)
    train = df_clean.iloc[tr_idx].reset_index(drop=True)
    test = df_clean.iloc[te_idx].reset_index(drop=True)
    return df_clean, train, test, tr_idx, te_idx


def to_hours(val):
    if pd.isna(val):
        return np.nan
    if isinstance(val, datetime.time):
        return val.hour + val.minute / 60.0 + val.second / 3600.0
    try:
        return float(val)
    except (TypeError, ValueError):
        return np.nan


def load_raw_diagnostics(df_clean, te_idx):
    """Load non-feature survey context (bed/wake time, sleep latency, school) strictly for error diagnosis."""
    raw = pd.read_excel("repositorio.xlsx")
    mapping = {}
    for c in raw.columns:
        cl = c.lower()
        if c == "edad":
            mapping[c] = "age"
        elif c == "sexonum":
            mapping[c] = "sex"
        elif c == "imc":
            mapping[c] = "bmi"
        elif "tposue" in cl and "fsem" not in cl and "trimmed" not in cl and "cat" not in cl:
            mapping[c] = "sleep_weekday_hrs"
        elif "tposue" in cl and "fsemtrimmed" in cl:
            mapping[c] = "sleep_weekend_hrs"
        elif cl == "tpopantallatotalhs":
            mapping[c] = "screen_total_hrs"
        elif c == "Colegio":
            mapping[c] = "school_id"
        elif cl == "horasueñosemanahr":
            mapping[c] = "bed_weekday"
        elif cl == "horalevantarsesemanahr":
            mapping[c] = "wake_weekday"
        elif cl == "horaacostarfsemanahr":
            mapping[c] = "bed_weekend"
        elif cl == "horalevantarsefsemanahr-proc":
            mapping[c] = "wake_weekend"
        elif "minutos tardas en dormirte" in cl:
            mapping[c] = "sleep_latency_min"
        elif "siesta los fines de semana" in cl:
            mapping[c] = "nap_weekend_hrs"
    raw_sub = raw[list(mapping.keys())].rename(columns=mapping).copy()
    core = ["sleep_weekday_hrs", "sleep_weekend_hrs", "screen_total_hrs", "age", "sex", "bmi"]
    raw_clean = raw_sub.dropna(subset=core).copy()
    raw_clean = raw_clean[
        raw_clean["sleep_weekday_hrs"].between(3.0, 14.0)
        & raw_clean["sleep_weekend_hrs"].between(3.0, 16.0)
        & raw_clean["screen_total_hrs"].between(0.0, 24.0)
        & raw_clean["age"].between(11, 20)
    ].copy().reset_index(drop=True)
    assert len(raw_clean) == len(df_clean), f"Mismatch: {len(raw_clean)} vs {len(df_clean)}"
    raw_clean["nap_weekend_hrs"] = raw_clean["nap_weekend_hrs"].apply(to_hours)
    return raw_clean, raw_clean.iloc[te_idx].reset_index(drop=True)


def build_track_b_models():
    """Iterative Track B model progression + reused Progress Report baselines."""
    pre_linear = [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]
    pre_tree = [("imp", SimpleImputer(strategy="median"))]
    return {
        "Mean Regressor (Dummy)": (
            DummyRegressor(strategy="mean"),
            None,
        ),
        "OLS Linear (deg 1)": (
            Pipeline(pre_linear + [("m", LinearRegression())]),
            None,
        ),
        "Poly-2 Ridge (alpha=100)": (
            Pipeline(pre_linear + [("poly", PolynomialFeatures(degree=2, include_bias=False)),
                                   ("m", Ridge(alpha=100.0))]),
            None,
        ),
        "Iter 1a: Decision Tree (Unpruned)": (
            Pipeline(pre_tree + [("m", DecisionTreeRegressor(random_state=SEED))]),
            None,
        ),
        "Iter 1b: Decision Tree (CV Pruned)": (
            Pipeline(pre_tree + [("m", DecisionTreeRegressor(random_state=SEED))]),
            {
                "m__max_depth": [2, 3, 4, 5, 7],
                "m__min_samples_leaf": [15, 30, 50, 80],
                "m__ccp_alpha": [0.0, 0.005, 0.02],
            },
        ),
        "Iter 2: Random Forest (CV Tuned)": (
            Pipeline(pre_tree + [("m", RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=1))]),
            {
                "m__max_depth": [5, 8, 12, None],
                "m__min_samples_leaf": [10, 25, 45],
                "m__max_features": [0.33, 0.6],
            },
        ),
        "Iter 3a: HistGBR (L2 Loss, CV Tuned)": (
            HistGradientBoostingRegressor(loss="squared_error", random_state=SEED),
            {
                "learning_rate": [0.02, 0.05],
                "max_iter": [60, 120, 200],
                "max_depth": [2, 3, 4],
                "min_samples_leaf": [25, 45],
                "l2_regularization": [1.0, 10.0, 25.0],
            },
        ),
        "Iter 3b: XGBoost (L2 Loss, CV Tuned)": (
            XGBRegressor(objective="reg:squarederror", random_state=SEED, n_jobs=1, verbosity=0),
            {
                "learning_rate": [0.02, 0.05],
                "n_estimators": [80, 160],
                "max_depth": [2, 3],
                "min_child_weight": [15, 35],
                "subsample": [0.8],
                "colsample_bytree": [0.7, 1.0],
                "reg_lambda": [5.0, 20.0],
            },
        ),
        "Iter 3c: HistGBR (L1 Loss, CV Tuned)": (
            HistGradientBoostingRegressor(loss="absolute_error", random_state=SEED),
            {
                "learning_rate": [0.02, 0.05],
                "max_iter": [60, 120, 200],
                "max_depth": [2, 3, 4],
                "min_samples_leaf": [25, 45],
                "l2_regularization": [1.0, 10.0],
            },
        ),
    }


def fit_and_eval_suite(train, test, feats, feat_label, cv):
    models = build_track_b_models()
    rows = []
    fitted = {}
    oof_preds = {}
    test_preds = {}

    for name, (est, grid) in models.items():
        for target in TARGETS:
            short = target.replace("sleep_loss_", "")
            X_tr, y_tr = train[feats], train[target].values
            X_te, y_te = test[feats], test[target].values

            if grid is None:
                best_est = clone(est)
                best_est.fit(X_tr, y_tr)
                best_params = {}
            else:
                gs = GridSearchCV(
                    clone(est), grid, cv=cv, scoring="neg_mean_squared_error", n_jobs=-1
                )
                gs.fit(X_tr, y_tr)
                best_est = gs.best_estimator_
                best_params = gs.best_params_

            cv_p = cross_val_predict(clone(best_est), X_tr, y_tr, cv=cv)
            te_p = best_est.predict(X_te)
            tr_p = best_est.predict(X_tr)

            cvm = calc_metrics(y_tr, cv_p)
            tem = calc_metrics(y_te, te_p)
            trm = calc_metrics(y_tr, tr_p)

            fitted[(name, short)] = best_est
            oof_preds[(name, short)] = cv_p
            test_preds[(name, short)] = te_p

            rows.append({
                "feature_set": feat_label,
                "model": name,
                "target": short,
                "best_params": json.dumps(best_params),
                "train_R2": trm["R2"],
                "train_RMSE": trm["RMSE"],
                "cv_MAE": cvm["MAE"],
                "cv_RMSE": cvm["RMSE"],
                "cv_R2": cvm["R2"],
                "test_MAE": tem["MAE"],
                "test_RMSE": tem["RMSE"],
                "test_R2": tem["R2"],
                "overfit_gap_R2": trm["R2"] - cvm["R2"],
            })
        print(f"  [{feat_label}] {name} finished", flush=True)

    return pd.DataFrame(rows), fitted, oof_preds, test_preds


def evaluate_joint_vs_decoupled_and_jetlag(train, test, cv):
    """Compare joint MultiOutputRegressor vs decoupled target-specific tuning, and test social_jetlag."""
    rows = []
    # Joint multi-output (same hyperparameters forced across both targets)
    joint_rf = MultiOutputRegressor(
        Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("m", RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=25,
                                        max_features=0.33, random_state=SEED, n_jobs=-1)),
        ])
    )
    joint_hgbr = MultiOutputRegressor(
        HistGradientBoostingRegressor(loss="squared_error", max_depth=3, learning_rate=0.05,
                                      max_iter=60, min_samples_leaf=45, l2_regularization=10.0,
                                      random_state=SEED)
    )
    for label, est in [("Joint MultiOutput RF", joint_rf), ("Joint MultiOutput HistGBR", joint_hgbr)]:
        X_tr, Y_tr = train[EXTENDED], train[TARGETS].values
        X_te, Y_te = test[EXTENDED], test[TARGETS].values
        cv_p = cross_val_predict(clone(est), X_tr, Y_tr, cv=cv)
        fitted = clone(est).fit(X_tr, Y_tr)
        te_p = fitted.predict(X_te)
        for j, short in enumerate(["weekday", "weekend"]):
            cvm = calc_metrics(Y_tr[:, j], cv_p[:, j])
            tem = calc_metrics(Y_te[:, j], te_p[:, j])
            rows.append({
                "approach": label, "target": short,
                "cv_MAE": cvm["MAE"], "cv_RMSE": cvm["RMSE"], "cv_R2": cvm["R2"],
                "test_MAE": tem["MAE"], "test_RMSE": tem["RMSE"], "test_R2": tem["R2"],
            })

    # Social jetlag diagnostic target (weekend sleep - weekday sleep)
    y_jl_tr = train["social_jetlag"].values
    y_jl_te = test["social_jetlag"].values
    for label, est, grid in [
        ("Mean Regressor", DummyRegressor(strategy="mean"), None),
        ("OLS Linear", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", LinearRegression())]), None),
        ("HistGBR (CV Tuned)", HistGradientBoostingRegressor(random_state=SEED),
         {"learning_rate": [0.02, 0.05], "max_iter": [60, 120], "max_depth": [2, 3], "min_samples_leaf": [30, 45], "l2_regularization": [1.0, 10.0]}),
        ("Random Forest (CV Tuned)", Pipeline([("imp", SimpleImputer(strategy="median")), ("m", RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=1))]),
         {"m__max_depth": [5, 8, None], "m__min_samples_leaf": [15, 30], "m__max_features": [0.33, 0.6]}),
    ]:
        if grid is None:
            best = clone(est).fit(train[EXTENDED], y_jl_tr)
        else:
            best = GridSearchCV(clone(est), grid, cv=cv, scoring="neg_mean_squared_error", n_jobs=-1).fit(train[EXTENDED], y_jl_tr).best_estimator_
        cv_p = cross_val_predict(clone(best), train[EXTENDED], y_jl_tr, cv=cv)
        te_p = best.predict(test[EXTENDED])
        cvm = calc_metrics(y_jl_tr, cv_p)
        tem = calc_metrics(y_jl_te, te_p)
        rows.append({
            "approach": f"SocialJetlag::{label}", "target": "social_jetlag",
            "cv_MAE": cvm["MAE"], "cv_RMSE": cvm["RMSE"], "cv_R2": cvm["R2"],
            "test_MAE": tem["MAE"], "test_RMSE": tem["RMSE"], "test_R2": tem["R2"],
        })
    return pd.DataFrame(rows)


def run_residual_diagnostics(df_ext, fitted_ext, test_preds_ext, train, test, raw_test):
    """Comprehensive quantitative + qualitative error analysis across model iterations."""
    models_for_diag = [
        "Mean Regressor (Dummy)",
        "OLS Linear (deg 1)",
        "Poly-2 Ridge (alpha=100)",
        "Iter 1a: Decision Tree (Unpruned)",
        "Iter 1b: Decision Tree (CV Pruned)",
        "Iter 2: Random Forest (CV Tuned)",
        "Iter 3a: HistGBR (L2 Loss, CV Tuned)",
        "Iter 3b: XGBoost (L2 Loss, CV Tuned)",
        "Iter 3c: HistGBR (L1 Loss, CV Tuned)",
    ]

    # 1. Residual summary statistics across all models
    res_stats = []
    for short in ["weekday", "weekend"]:
        y_true = test[f"sleep_loss_{short}"].values
        for m in models_for_diag:
            p = test_preds_ext[(m, short)]
            r = y_true - p  # positive = underestimated sleep debt
            abs_r = np.abs(r)
            res_stats.append({
                "target": short,
                "model": m,
                "mean_bias": float(np.mean(r)),
                "resid_std": float(np.std(r)),
                "pred_std": float(np.std(p)),
                "true_std": float(np.std(y_true)),
                "spread_ratio": float(np.std(p) / np.std(y_true)),
                "skewness": float(stats.skew(r)),
                "kurtosis_excess": float(stats.kurtosis(r)),
                "median_abs_err": float(np.median(abs_r)),
                "p90_abs_err": float(np.percentile(abs_r, 90)),
                "p95_abs_err": float(np.percentile(abs_r, 95)),
                "max_abs_err": float(np.max(abs_r)),
                "within_1h": float(np.mean(abs_r <= 1.0)),
                "within_2h": float(np.mean(abs_r <= 2.0)),
                "gt_2h": float(np.mean(abs_r > 2.0)),
                "gt_3h": float(np.mean(abs_r > 3.0)),
            })
    res_stats_df = pd.DataFrame(res_stats)
    res_stats_df.to_csv("results/track_b_residual_stats.csv", index=False)

    # 2. Identify best CV tree/boosting model per target (on Extended 19)
    best_by_target = {}
    for short in ["weekday", "weekend"]:
        sub = df_ext[(df_ext.target == short) & (~df_ext.model.str.contains("Dummy"))].sort_values("cv_RMSE")
        best_by_target[short] = sub.iloc[0]["model"]

    # 3. Train vs Held-Out Test Permutation Importance (exposes in-sample overfitting of RF)
    perm_rows = []
    for short in ["weekday", "weekend"]:
        target = f"sleep_loss_{short}"
        best_name = best_by_target[short]
        est_best = fitted_ext[(best_name, short)]
        pi_tr = permutation_importance(est_best, train[EXTENDED], train[target], n_repeats=15, random_state=SEED, scoring="neg_mean_squared_error")
        pi_te = permutation_importance(est_best, test[EXTENDED], test[target], n_repeats=15, random_state=SEED, scoring="neg_mean_squared_error")
        for i, feat in enumerate(EXTENDED):
            perm_rows.append({
                "target": short,
                "model": best_name,
                "feature": feat,
                "train_imp_mse": float(pi_tr.importances_mean[i]),
                "train_imp_std": float(pi_tr.importances_std[i]),
                "test_imp_mse": float(pi_te.importances_mean[i]),
                "test_imp_std": float(pi_te.importances_std[i]),
            })
    perm_df = pd.DataFrame(perm_rows).sort_values(["target", "test_imp_mse"], ascending=[True, False])
    perm_df.to_csv("results/track_b_perm_importance_train_vs_test.csv", index=False)

    # 4. Model-vs-Model subgroup breakdown (comparing OLS, Pruned DT, Tuned RF, Best GBDT)
    comp_models = [
        "OLS Linear (deg 1)",
        "Iter 1b: Decision Tree (CV Pruned)",
        "Iter 2: Random Forest (CV Tuned)",
        "Iter 3a: HistGBR (L2 Loss, CV Tuned)",
        "Iter 3b: XGBoost (L2 Loss, CV Tuned)",
    ]
    test_diag = test.copy()
    test_diag["bed_weekday"] = raw_test["bed_weekday"]
    test_diag["wake_weekday"] = raw_test["wake_weekday"]
    test_diag["bed_weekend"] = raw_test["bed_weekend"]
    test_diag["wake_weekend"] = raw_test["wake_weekend"]
    test_diag["sleep_latency_min"] = raw_test["sleep_latency_min"]
    test_diag["nap_weekend_hrs"] = raw_test["nap_weekend_hrs"]

    test_diag["age_group"] = pd.cut(test_diag["age"], [10.9, 13, 15, 17, 20], labels=["11-13", "14-15", "16-17", "18-20"])
    test_diag["screen_tier"] = pd.cut(test_diag["screen_total_hrs"], [-0.1, 4, 8, 12, 24], labels=["0-4h", "4-8h", "8-12h", ">12h"])
    test_diag["dinner_tier"] = np.where(
        test_diag["dinner_hour"].isna(), "Missing",
        np.where(test_diag["dinner_hour"] >= 22.0, "Late (>=22:00)", "Earlier (<22:00)")
    )
    test_diag["nap_status"] = np.where(test_diag["nap_weekday_hrs"] > 0, "Naps (>0h)", "No nap (0h)")
    test_diag["wake_shift"] = np.where(
        test_diag["wake_weekday"].isna(), "Unknown",
        np.where(test_diag["wake_weekday"] >= 9.0, "Late wake (>=09:00)", "Morning (<09:00)")
    )

    sub_rows = []
    for short in ["weekday", "weekend"]:
        y_true = test_diag[f"sleep_loss_{short}"].values
        for grp_col in ["age_group", "screen_tier", "dinner_tier", "nap_status", "wake_shift", "sex"]:
            for m in comp_models:
                p = test_preds_ext[(m, short)]
                err = y_true - p
                tmp = pd.DataFrame({"grp": test_diag[grp_col], "abs_err": np.abs(err), "err": err})
                agg = tmp.groupby("grp", observed=True).agg(
                    n=("abs_err", "size"), MAE=("abs_err", "mean"), RMSE=("err", lambda s: np.sqrt(np.mean(s ** 2))), bias=("err", "mean")
                ).reset_index()
                agg["subgroup_type"] = grp_col
                agg["target"] = short
                agg["model"] = m
                sub_rows.append(agg)
    sub_df = pd.concat(sub_rows, ignore_index=True)
    sub_df.to_csv("results/track_b_subgroup_errors.csv", index=False)

    # 5. Worst-case qualitative inspection with raw survey diagnostics
    worst_rows = []
    for short in ["weekday", "weekend"]:
        best_m = best_by_target[short]
        y_true = test_diag[f"sleep_loss_{short}"].values
        p_best = test_preds_ext[(best_m, short)]
        p_ols = test_preds_ext[("OLS Linear (deg 1)", short)]
        err = y_true - p_best
        order = np.argsort(np.abs(err))[::-1][:10]
        for rank, i in enumerate(order, 1):
            r = test_diag.iloc[i]
            worst_rows.append({
                "target": short,
                "rank": rank,
                "test_idx": int(i),
                "model": best_m,
                "school_id": int(r["school_id"]) if pd.notna(r["school_id"]) else -1,
                "age": float(r["age"]),
                "sex": int(r["sex"]),
                "screen_total_hrs": round(float(r["screen_total_hrs"]), 2),
                "screen_social_media_hrs": round(float(r["screen_social_media_hrs"]), 2),
                "dinner_hour": round(float(r["dinner_hour"]), 2) if pd.notna(r["dinner_hour"]) else np.nan,
                "nap_weekday_hrs": round(float(r["nap_weekday_hrs"]), 2),
                "nap_weekend_hrs": round(float(r["nap_weekend_hrs"]), 2) if pd.notna(r["nap_weekend_hrs"]) else np.nan,
                "bed_time": round(float(r[f"bed_{short}"]), 2) if pd.notna(r[f"bed_{short}"]) else np.nan,
                "wake_time": round(float(r[f"wake_{short}"]), 2) if pd.notna(r[f"wake_{short}"]) else np.nan,
                "sleep_latency_min": round(float(r["sleep_latency_min"]), 1) if pd.notna(r["sleep_latency_min"]) else np.nan,
                "actual_sleep_hrs": round(float(r[f"sleep_{short}_hrs"]), 2),
                "true_loss": round(float(y_true[i]), 2),
                "pred_best": round(float(p_best[i]), 2),
                "pred_ols": round(float(p_ols[i]), 2),
                "err_best": round(float(err[i]), 2),
                "abs_err_best": round(float(np.abs(err[i])), 2),
            })
    worst_df = pd.DataFrame(worst_rows)
    worst_df.to_csv("results/track_b_worst_cases_detailed.csv", index=False)

    # 6. Paired bootstrap comparison between best tree/boosting model and baselines (1,000 resamples)
    rng = np.random.default_rng(SEED)
    boot_rows = []
    for short in ["weekday", "weekend"]:
        y = test[f"sleep_loss_{short}"].values
        best_m = best_by_target[short]
        p_best = test_preds_ext[(best_m, short)]
        for ref_m in ["Mean Regressor (Dummy)", "Poly-2 Ridge (alpha=100)", "Iter 1a: Decision Tree (Unpruned)", "OLS Linear (deg 1)"]:
            p_ref = test_preds_ext[(ref_m, short)]
            diffs_rmse, diffs_mae = [], []
            for _ in range(1000):
                b = rng.integers(0, len(y), len(y))
                rmse_b = np.sqrt(mean_squared_error(y[b], p_best[b]))
                rmse_r = np.sqrt(mean_squared_error(y[b], p_ref[b]))
                diffs_rmse.append(rmse_r - rmse_b)  # positive => best_m improves over ref_m
                diffs_mae.append(mean_absolute_error(y[b], p_ref[b]) - mean_absolute_error(y[b], p_best[b]))
            boot_rows.append({
                "target": short,
                "best_model": best_m,
                "reference_model": ref_m,
                "dRMSE_mean": float(np.mean(diffs_rmse)),
                "dRMSE_lo95": float(np.percentile(diffs_rmse, 2.5)),
                "dRMSE_hi95": float(np.percentile(diffs_rmse, 97.5)),
                "dMAE_mean": float(np.mean(diffs_mae)),
                "dMAE_lo95": float(np.percentile(diffs_mae, 2.5)),
                "dMAE_hi95": float(np.percentile(diffs_mae, 97.5)),
            })
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv("results/track_b_paired_bootstrap.csv", index=False)

    return best_by_target, res_stats_df, perm_df, sub_df, worst_df, boot_df, test_diag


def make_figures(df_base, df_ext, test_preds_ext, best_by_target, perm_df, sub_df, test_diag):
    """Generate publication-ready figures formatted cleanly for 2-column ACL layout."""
    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # Fig 1: Iterative Model Progression (CV RMSE and Test RMSE across model versions)
    order = [
        ("Mean Regressor (Dummy)", "Mean Baseline"),
        ("Poly-2 Ridge (alpha=100)", "Poly-2 Ridge"),
        ("OLS Linear (deg 1)", "OLS (Deg 1)"),
        ("Iter 1a: Decision Tree (Unpruned)", "Tree (Unpruned)"),
        ("Iter 1b: Decision Tree (CV Pruned)", "Tree (Pruned)"),
        ("Iter 2: Random Forest (CV Tuned)", "Random Forest"),
        ("Iter 3a: HistGBR (L2 Loss, CV Tuned)", "HistGBR (L2)"),
        ("Iter 3b: XGBoost (L2 Loss, CV Tuned)", "XGBoost (L2)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.1), sharey=False)
    for ax, short in zip(axes, ["weekday", "weekend"]):
        sub = df_ext[df_ext.target == short].set_index("model")
        labels = [lbl for _, lbl in order]
        cv_vals = [sub.loc[m, "cv_RMSE"] for m, _ in order]
        te_vals = [sub.loc[m, "test_RMSE"] for m, _ in order]
        x = np.arange(len(order))
        w = 0.36
        ax.bar(x - w / 2, cv_vals, width=w, color="#2b6cb0", label="5-Fold CV RMSE")
        ax.bar(x + w / 2, te_vals, width=w, color="#dd6b20", label="Test RMSE")
        ax.axhline(sub.loc["Mean Regressor (Dummy)", "cv_RMSE"], color="#718096", ls="--", lw=0.8, label="Mean CV")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6.8, rotation=28, ha="right")
        ax.set_ylabel("RMSE (hours)")
        ax.set_title(f"{short.capitalize()} Sleep Loss: Model Iterations (Ext-19)", pad=6)
        ymin = min(min(cv_vals), min(te_vals)) - 0.08
        ymax = max(max(cv_vals), max(te_vals)) + 0.08
        ax.set_ylim(ymin, ymax)
        ax.legend(frameon=False, loc="upper right", fontsize=6.8)
    plt.tight_layout()
    plt.savefig("figures/fig_model_progression.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Fig 2: Residual Distribution & Boxplots across key model versions
    diag_models = [
        ("Mean Regressor (Dummy)", "Mean", "#a0aec0"),
        ("OLS Linear (deg 1)", "OLS", "#3182ce"),
        ("Iter 1b: Decision Tree (CV Pruned)", "Pruned\nDT", "#d69e2e"),
        ("Iter 2: Random Forest (CV Tuned)", "Random\nForest", "#38a169"),
        ("Iter 3a: HistGBR (L2 Loss, CV Tuned)", "HistGBR\n(L2)", "#c53030"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6))
    for col, short in enumerate(["weekday", "weekend"]):
        y_true = test_diag[f"sleep_loss_{short}"].values
        # Top row: Residual histogram (Mean vs Best)
        ax_hist = axes[0, col]
        best_m = best_by_target[short]
        best_lbl = "HistGBR (L2)" if "HistGBR" in best_m else "Random Forest"
        r_mean = y_true - test_preds_ext[("Mean Regressor (Dummy)", short)]
        r_best = y_true - test_preds_ext[(best_m, short)]
        bins = np.linspace(-6, 6.5, 26)
        ax_hist.hist(r_mean, bins=bins, alpha=0.40, color="#718096", label="Mean Baseline", density=True)
        ax_hist.hist(r_best, bins=bins, alpha=0.60, color="#2b6cb0", label=best_lbl, density=True)
        ax_hist.axvline(0, color="k", ls="--", lw=0.8)
        ax_hist.set_title(f"{short.capitalize()}: Residual Distribution (Actual - Pred)")
        ax_hist.set_xlabel("Residual error (hours)")
        if col == 0:
            ax_hist.set_ylabel("Density")
        ax_hist.legend(frameon=False, fontsize=7.0)

        # Bottom row: Absolute error boxplots across model versions
        ax_box = axes[1, col]
        abs_errs = [np.abs(y_true - test_preds_ext[(m, short)]) for m, _, _ in diag_models]
        bp = ax_box.boxplot(abs_errs, tick_labels=[lbl for _, lbl, _ in diag_models], patch_artist=True, showfliers=False)
        for patch, (_, _, c) in zip(bp["boxes"], diag_models):
            patch.set_facecolor(c)
            patch.set_alpha(0.65)
        for med in bp["medians"]:
            med.set_color("black")
            med.set_linewidth(1.1)
        ax_box.set_title(f"{short.capitalize()}: |Error| Spread Across Models")
        ax_box.set_ylabel("Absolute error (hours)")
        ax_box.tick_params(axis="x", labelsize=7.0)
    plt.tight_layout()
    plt.savefig("figures/fig_residual_distributions.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Fig 3: Predicted vs Actual & Target Compression (Weekday Best vs Weekend Best)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for ax, short in zip(axes, ["weekday", "weekend"]):
        best_m = best_by_target[short]
        y_true = test_diag[f"sleep_loss_{short}"].values
        y_pred = test_preds_ext[(best_m, short)]
        late_wake = test_diag["wake_weekday"] >= 9.0
        ax.scatter(y_true[~late_wake], y_pred[~late_wake], s=10, alpha=0.42, color="#2b6cb0", label="Morning wake (<09:00)")
        ax.scatter(y_true[late_wake], y_pred[late_wake], s=18, alpha=0.85, color="#e53e3e", marker="^", label="Late wake (>=09:00)")
        lim = [-5.2, 6.2]
        ax.plot(lim, lim, "k--", lw=0.9, label="Ideal (y = x)")
        # Binned mean calibration line
        tb = pd.cut(y_true, np.arange(-5, 7, 1))
        cal = pd.DataFrame({"x": y_true, "y": y_pred, "b": tb}).groupby("b", observed=True).mean()
        ax.plot(cal["x"], cal["y"], "o-", color="#dd6b20", ms=3.5, lw=1.3, label="Binned mean pred")
        ax.set_xlim(-5.2, 6.4)
        ax.set_ylim(-2.5, 4.2)
        ax.set_xlabel(f"Actual {short} sleep loss (h)")
        ax.set_ylabel("Predicted sleep loss (h)")
        short_name = best_m.split(": ")[1].split(" (")[0] if ": " in best_m else best_m
        ax.set_title(f"{short.capitalize()}: {short_name} (pred SD={np.std(y_pred):.2f}h vs true {np.std(y_true):.2f}h)", fontsize=8.0)
        ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    plt.tight_layout()
    plt.savefig("figures/fig_pred_vs_actual_annotated.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Fig 4: Subgroup Error Breakdown (Screen-Time Tiers and Age Groups)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    target_models = [
        ("OLS Linear (deg 1)", "OLS", "#3182ce"),
        ("Iter 2: Random Forest (CV Tuned)", "Random Forest", "#38a169"),
        ("Iter 3a: HistGBR (L2 Loss, CV Tuned)", "HistGBR (L2)", "#c53030"),
    ]
    for ax, (grp_col, title_lbl) in zip(axes, [("screen_tier", "Weekday MAE by Screen-Time Tier"), ("age_group", "Weekday MAE by Age Group")]):
        sub = sub_df[(sub_df.target == "weekday") & (sub_df.subgroup_type == grp_col)]
        groups = list(sub[sub.model == target_models[0][0]]["grp"])
        x = np.arange(len(groups))
        w = 0.25
        for k, (m_full, m_lbl, col) in enumerate(target_models):
            vals = [sub[(sub.model == m_full) & (sub.grp == g)]["MAE"].values[0] for g in groups]
            ax.bar(x + (k - 1) * w, vals, width=w, color=col, label=m_lbl)
        ax.set_xticks(x)
        ax.set_xticklabels(groups)
        ax.set_ylabel("Test MAE (hours)")
        ax.set_title(title_lbl, pad=8)
        ax.set_ylim(0, 1.22)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.03))
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig("figures/fig_subgroup_errors.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Fig 5: Out-of-Sample (Test) vs In-Sample (Train) Permutation Importance
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    for ax, short in zip(axes, ["weekday", "weekend"]):
        d = perm_df[perm_df.target == short].sort_values("test_imp_mse", ascending=False).head(8).iloc[::-1]
        y = np.arange(len(d))
        h = 0.35
        ax.barh(y + h / 2, d["train_imp_mse"], height=h, color="#a0aec0", label="In-sample (Train)")
        ax.barh(y - h / 2, d["test_imp_mse"], height=h, xerr=d["test_imp_std"], color="#2f855a", label="Held-out (Test)")
        ax.axvline(0, color="k", lw=0.6)
        ax.set_yticks(y)
        ax.set_yticklabels(d["feature"], fontsize=7.0)
        ax.set_xlabel("MSE increase when permuted")
        short_name = best_by_target[short].split(": ")[1].split(" (")[0]
        ax.set_title(f"{short.capitalize()} ({short_name}): Train vs. Test Imp.", fontsize=8.0)
        ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    plt.tight_layout()
    plt.savefig("figures/fig_perm_importance_honest.png", dpi=300, bbox_inches="tight")
    plt.close()


def main():
    print("Loading dataset and replicating 80/20 split (SEED=42)...")
    df_clean, train, test, tr_idx, te_idx = load_data()
    raw_clean, raw_test = load_raw_diagnostics(df_clean, te_idx)
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

    print("\n=== Running Track B Suite on Base (13) Features ===")
    df_base, fit_base, oof_base, pred_base = fit_and_eval_suite(train, test, BASE, "Base (13)", cv)
    df_base.to_csv("results/track_b_models_base13.csv", index=False)

    print("\n=== Running Track B Suite on Extended (19) Features ===")
    df_ext, fit_ext, oof_ext, pred_ext = fit_and_eval_suite(train, test, EXTENDED, "Extended (19)", cv)
    df_ext.to_csv("results/track_b_models_ext19.csv", index=False)

    print("\n=== Running Joint MultiOutput vs Decoupled & Social Jetlag Diagnostic ===")
    joint_df = evaluate_joint_vs_decoupled_and_jetlag(train, test, cv)
    joint_df.to_csv("results/track_b_joint_and_jetlag.csv", index=False)

    print("\n=== Running Systematic Error Analysis ===")
    best_by_target, res_stats_df, perm_df, sub_df, worst_df, boot_df, test_diag = run_residual_diagnostics(
        df_ext, fit_ext, pred_ext, train, test, raw_test
    )

    print("\n=== Generating Publication-Ready Figures ===")
    make_figures(df_base, df_ext, pred_ext, best_by_target, perm_df, sub_df, test_diag)

    # Save concise JSON summary
    best_wd = best_by_target["weekday"]
    wd_err = test_diag["sleep_loss_weekday"].values - pred_ext[(best_wd, "weekday")]
    late_mask = (test_diag["wake_weekday"] >= 9.0).values
    late_sse = float(np.sum((wd_err[late_mask]) ** 2))
    total_sse = float(np.sum(wd_err ** 2))
    summary = {
        "best_by_target_ext19_cv": best_by_target,
        "wake_shift_test_counts": {
            "morning_lt_9": int((test_diag["wake_weekday"] < 9.0).sum()),
            "late_ge_9": int((test_diag["wake_weekday"] >= 9.0).sum()),
            "unknown": int(test_diag["wake_weekday"].isna().sum()),
        },
        "late_wake_mean_weekday_loss": float(test_diag.loc[test_diag["wake_weekday"] >= 9.0, "sleep_loss_weekday"].mean()),
        "morning_wake_mean_weekday_loss": float(test_diag.loc[test_diag["wake_weekday"] < 9.0, "sleep_loss_weekday"].mean()),
        "late_wake_mean_pred_weekday": float(np.mean(pred_ext[(best_wd, "weekday")][late_mask])),
        "late_wake_sse_share_weekday": float(late_sse / total_sse),
    }
    with open("results/track_b_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    pd.set_option("display.width", 240)
    print("\n--- Track B Extended (19) Model Progression ---")
    cols = ["model", "target", "train_R2", "cv_MAE", "cv_RMSE", "cv_R2", "test_MAE", "test_RMSE", "test_R2", "overfit_gap_R2"]
    print(df_ext[cols].round(3).to_string(index=False))

    print("\n--- Joint MultiOutput & Social Jetlag Diagnostic ---")
    print(joint_df.round(3).to_string(index=False))

    print("\n--- Paired Bootstrap (Best vs Baselines) ---")
    print(boot_df.round(3).to_string(index=False))

    print("\n--- Top Weekday Worst Cases ---")
    print(worst_df[worst_df.target == "weekday"][["rank", "school_id", "age", "screen_total_hrs", "dinner_hour", "nap_weekday_hrs", "bed_time", "wake_time", "true_loss", "pred_best", "err_best"]].to_string(index=False))

    print("\nTrack B pipeline complete!")


if __name__ == "__main__":
    main()
