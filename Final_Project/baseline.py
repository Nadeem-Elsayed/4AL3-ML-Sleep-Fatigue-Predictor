"""
CS/SE 4AL3 Final Project - Sleep debt vs. screen time (Group 90)

Final pipeline (extends the progress-report baseline.py):
  1. Load + clean the Mendeley survey (same filters / same 2,496 students).
  2. Build the 13 progress-report features plus 6 optional "extended" features.
  3. Evaluate with an 80/20 split (seed 42, identical to the progress report) where ALL
     model selection / hyper-parameter tuning uses 5-fold CV on the training set only.
     The 500 test students were also used in the progress report, so the test numbers
     are reported once, at the end, and are treated as a final check, not a tuning set.
  4. Models: mean, OLS, Ridge/Lasso (degree 1 and 2), Random Forest, Gradient Boosting.
  5. Feature-set comparison, one-feature-at-a-time and drop-one ablations.
  6. Error analysis (residuals, subgroups, worst cases, bootstrap CIs, school diagnostic).

Run:  python baseline.py            (needs repositorio.xlsx in the same folder)
Out:  dataset_clean_english.csv, results/*.csv, results/results.json, figures/*.png
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, KFold, GridSearchCV, cross_val_predict
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             roc_auc_score)

warnings.filterwarnings("ignore")
SEED = 42
REC_SLEEP = 9.0                       # AASM recommendation for 13-18 y (Paruthi et al., 2016)
WEEKDAY_SLEEP_RANGE = (3.0, 14.0)     # plausibility limits (hours) - weekday
WEEKEND_SLEEP_RANGE = (3.0, 16.0)     # plausibility limits (hours) - weekend
TARGETS = ["sleep_loss_weekday", "sleep_loss_weekend"]
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)
RES = {}                              # everything the report needs ends up in here

# Optional on-disk cache for the slow sections (set USE_CACHE=1 to resume an interrupted run).
import pickle
USE_CACHE = os.environ.get("USE_CACHE") == "1"
os.makedirs(".cache", exist_ok=True)


def cached(key, fn):
    path = f".cache/{key}.pkl"
    if USE_CACHE and os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    out = fn()
    if USE_CACHE:
        with open(path, "wb") as fh:
            pickle.dump(out, fh)
    return out

# ----------------------------------------------------------------------------------------
# 1. Load raw dataset and translate columns
# ----------------------------------------------------------------------------------------
print("Reading raw Mendeley dataset...")
df = pd.read_excel("repositorio.xlsx")

mapping = {}
for c in df.columns:
    cl = c.lower()
    if c == "edad":
        mapping[c] = "age"
    elif c == "sexonum":
        mapping[c] = "sex"                               # 0 = female, 1 = male
    elif c == "imc":
        mapping[c] = "bmi"
    elif "tposue" in cl and "fsem" not in cl and "trimmed" not in cl and "cat" not in cl:
        mapping[c] = "sleep_weekday_hrs"
    elif "tposue" in cl and "fsemtrimmed" in cl:
        mapping[c] = "sleep_weekend_hrs"
    elif cl == "tpopantallatotalhs":
        mapping[c] = "screen_total_hrs"
    elif cl == "tporedeshs":
        mapping[c] = "screen_social_media_hrs"
    elif cl == "tpovideojuegoshs":
        mapping[c] = "screen_gaming_hrs"
    elif cl == "tpotvonlinehs":
        mapping[c] = "screen_tv_streaming_hrs"
    elif cl == "tpojuegotabletcelhs":
        mapping[c] = "screen_mobile_gaming_hrs"
    elif cl == "cantdiascelulartrimmed":
        mapping[c] = "days_cellphone_per_week"
    elif cl == "cantdiascompustrimmed":
        mapping[c] = "days_computer_per_week"
    elif cl == "cantdiastablettrimmed":
        mapping[c] = "days_tablet_per_week"
    elif cl == "cantdiasconsolajuegostrimmed":
        mapping[c] = "days_console_per_week"
    elif cl == "cantdiastvtrimmed":
        mapping[c] = "days_tv_per_week"
    # --- extended features added after the progress report ---
    elif "antes de dormirte" in cl and "pantalla" in cl:
        mapping[c] = "screen_prebed_weekday_hrs"          # screen time right before sleep
    elif cl == "watchtvbedtime7d01":
        mapping[c] = "bedtime_tv_7d"                      # TV in the bedroom at bedtime (0/1)
    elif cl == "compubedtime1d01":
        mapping[c] = "bedtime_computer_1d"
    elif cl == "compubedtime2d01":
        mapping[c] = "bedtime_computer_2d"
    elif cl == "horacenahr":
        mapping[c] = "dinner_hour"
    elif cl == "dursiestasemanahs":
        mapping[c] = "nap_weekday_hrs"
    elif cl == "tpoviajemin":
        mapping[c] = "commute_min"
    elif c == "Colegio":
        mapping[c] = "school_id"                          # diagnostics only, never a feature

df_sub = df[list(mapping.keys())].rename(columns=mapping).copy()
n_raw = len(df_sub)

core = ["sleep_weekday_hrs", "sleep_weekend_hrs", "screen_total_hrs", "age", "sex", "bmi"]
df_clean = df_sub.dropna(subset=core).copy()
n_after_missing = len(df_clean)

df_clean = df_clean[
    df_clean["sleep_weekday_hrs"].between(*WEEKDAY_SLEEP_RANGE)
    & df_clean["sleep_weekend_hrs"].between(*WEEKEND_SLEEP_RANGE)
    & df_clean["screen_total_hrs"].between(0.0, 24.0)
    & df_clean["age"].between(11, 20)
].copy()

zero_fill = ["screen_gaming_hrs", "screen_mobile_gaming_hrs", "screen_social_media_hrs",
             "screen_tv_streaming_hrs", "days_cellphone_per_week", "days_computer_per_week",
             "days_tablet_per_week", "days_console_per_week", "days_tv_per_week"]
df_clean[zero_fill] = df_clean[zero_fill].fillna(0.0)

# extended features: cleaning rules
df_clean["bedtime_computer_any"] = ((df_clean["bedtime_computer_1d"].fillna(0) +
                                     df_clean["bedtime_computer_2d"].fillna(0)) > 0).astype(int)
df_clean["bedtime_tv_7d"] = df_clean["bedtime_tv_7d"].fillna(0)
df_clean["screen_prebed_weekday_hrs"] = df_clean["screen_prebed_weekday_hrs"].clip(0, 24)
df_clean["commute_min"] = df_clean["commute_min"].clip(0, 120)     # survey typos up to 5,400 min
df_clean["nap_weekday_hrs"] = df_clean["nap_weekday_hrs"].clip(0, 6)
df_clean = df_clean.drop(columns=["bedtime_computer_1d", "bedtime_computer_2d"])

# targets (sleep debt relative to 9 h) + a diagnostic, never used as a feature
df_clean["sleep_loss_weekday"] = REC_SLEEP - df_clean["sleep_weekday_hrs"]
df_clean["sleep_loss_weekend"] = REC_SLEEP - df_clean["sleep_weekend_hrs"]
df_clean["social_jetlag"] = df_clean["sleep_weekend_hrs"] - df_clean["sleep_weekday_hrs"]
df_clean.to_csv("dataset_clean_english.csv", index=False)

RES["data"] = dict(
    n_raw=int(n_raw), n_after_missing=int(n_after_missing), n_clean=int(len(df_clean)),
    weekday_loss_mean=float(df_clean.sleep_loss_weekday.mean()),
    weekday_loss_std=float(df_clean.sleep_loss_weekday.std()),
    weekend_loss_mean=float(df_clean.sleep_loss_weekend.mean()),
    weekend_loss_std=float(df_clean.sleep_loss_weekend.std()),
    jetlag_mean=float(df_clean.social_jetlag.mean()),
    frac_weekday_ge2=float((df_clean.sleep_loss_weekday >= 2).mean()),
    frac_weekday_ge1=float((df_clean.sleep_loss_weekday >= 1).mean()),
    frac_sex_male=float(df_clean.sex.mean()),
    n_schools=int(df_clean.school_id.nunique()),
    n_dinner_missing=int(df_clean.dinner_hour.isna().sum()),
    frac_weekend_surplus_gt1=float((df_clean.sleep_loss_weekend < -1).mean()),
    weekday_sleep_max=float(df_clean.sleep_weekday_hrs.max()),
    weekend_sleep_max=float(df_clean.sleep_weekend_hrs.max()),
)
print(f"Cleaned dataset: {len(df_clean)} adolescents (raw {n_raw}, after missing {n_after_missing})")

# ----------------------------------------------------------------------------------------
# 2. Feature sets
# ----------------------------------------------------------------------------------------
GROUPS = {
    "demographics": ["age", "sex", "bmi"],
    "screen_hours": ["screen_total_hrs", "screen_social_media_hrs", "screen_gaming_hrs",
                     "screen_mobile_gaming_hrs", "screen_tv_streaming_hrs"],
    "device_days": ["days_cellphone_per_week", "days_computer_per_week", "days_tablet_per_week",
                    "days_console_per_week", "days_tv_per_week"],
    "bedtime_use": ["screen_prebed_weekday_hrs", "bedtime_tv_7d", "bedtime_computer_any"],
    "lifestyle": ["dinner_hour", "nap_weekday_hrs", "commute_min"],
}
BASE = GROUPS["demographics"] + GROUPS["screen_hours"] + GROUPS["device_days"]       # 13
EXTENDED = BASE + GROUPS["bedtime_use"] + GROUPS["lifestyle"]                         # 19
FEATURE_SETS = {
    "Demographics only (3)": GROUPS["demographics"],
    "Screen hours only (5)": GROUPS["screen_hours"],
    "Device days only (5)": GROUPS["device_days"],
    "Screen only: hours + days (10)": GROUPS["screen_hours"] + GROUPS["device_days"],
    "Base (13, progress report)": BASE,
    "Base + bedtime use (16)": BASE + GROUPS["bedtime_use"],
    "Base + lifestyle (16)": BASE + GROUPS["lifestyle"],
    "Extended (19)": EXTENDED,
}

# ----------------------------------------------------------------------------------------
# 3. Split (identical to progress report) + CV protocol
# ----------------------------------------------------------------------------------------
idx = np.arange(len(df_clean))
tr_idx, te_idx = train_test_split(idx, test_size=0.20, random_state=SEED)
train, test = df_clean.iloc[tr_idx].reset_index(drop=True), df_clean.iloc[te_idx].reset_index(drop=True)
CV = KFold(n_splits=5, shuffle=True, random_state=SEED)
print(f"Split: {len(train)} train / {len(test)} test")
RES["split"] = dict(
    n_train=len(train), n_test=len(test),
    train_wd_mean=float(train.sleep_loss_weekday.mean()), train_wd_std=float(train.sleep_loss_weekday.std()),
    test_wd_mean=float(test.sleep_loss_weekday.mean()), test_wd_std=float(test.sleep_loss_weekday.std()),
    train_we_mean=float(train.sleep_loss_weekend.mean()), train_we_std=float(train.sleep_loss_weekend.std()),
    test_we_mean=float(test.sleep_loss_weekend.mean()), test_we_std=float(test.sleep_loss_weekend.std()),
)


def metrics(y, p):
    return dict(MAE=mean_absolute_error(y, p), RMSE=float(np.sqrt(mean_squared_error(y, p))),
                R2=r2_score(y, p))


def pre(extra=None):
    steps = [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]
    if extra:
        steps.append(extra)
    return steps


def make_models():
    """name -> (estimator, param_grid or None).  Grids are small on purpose (1-core machine)."""
    alphas_r = [1, 10, 30, 100, 300, 1000, 3000]
    alphas_l = [0.003, 0.01, 0.03, 0.1, 0.3]
    poly = ("poly", PolynomialFeatures(degree=2, include_bias=False))
    return {
        "Mean regressor": (DummyRegressor(strategy="mean"), None),
        "OLS (deg 1)": (Pipeline(pre() + [("m", LinearRegression())]), None),
        "Poly-2 OLS (no penalty)":
            (Pipeline(pre(poly) + [("m", LinearRegression())]), None),
        "Poly-2 Ridge, alpha=100 (progress report)":
            (Pipeline(pre(poly) + [("m", Ridge(alpha=100.0))]), None),
        "Ridge (deg 1, CV alpha)":
            (Pipeline(pre() + [("m", Ridge())]), {"m__alpha": alphas_r}),
        "Lasso (deg 1, CV alpha)":
            (Pipeline(pre() + [("m", Lasso(max_iter=20000))]), {"m__alpha": alphas_l}),
        "Poly-2 Ridge (CV alpha)":
            (Pipeline(pre(poly) + [("m", Ridge())]), {"m__alpha": [100, 300, 1000, 3000, 10000]}),
        "Poly-2 Lasso (CV alpha)":
            (Pipeline(pre(poly) + [("m", Lasso(max_iter=20000))]), {"m__alpha": alphas_l}),
        "Random forest":
            (Pipeline([("imp", SimpleImputer(strategy="median")),
                       ("m", RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1))]),
             {"m__min_samples_leaf": [10, 25, 50], "m__max_features": [0.33, 0.6]}),
        "Gradient boosting":
            (Pipeline([("imp", SimpleImputer(strategy="median")),
                       ("m", HistGradientBoostingRegressor(random_state=SEED, max_depth=3,
                                                           min_samples_leaf=40))]),
             {"m__learning_rate": [0.02, 0.05], "m__max_iter": [60, 150], "m__l2_regularization": [1.0, 10.0]}),
    }


def fit_one(name, est, grid, X_tr, y_tr):
    """Fit one model for one target; tune on the TRAINING set only (5-fold CV)."""
    if grid is None:
        est.fit(X_tr, y_tr)
        return est, {}
    gs = GridSearchCV(est, grid, cv=CV, scoring="neg_mean_squared_error", n_jobs=1)
    gs.fit(X_tr, y_tr)
    return gs.best_estimator_, gs.best_params_


def evaluate_models(feats, label):
    rows, fitted, preds = [], {}, {}
    models = make_models()
    for name, (est, grid) in models.items():
        for t in TARGETS:
            X_tr, y_tr = train[feats], train[t].values
            from sklearn.base import clone
            best, params = fit_one(name, clone(est), grid, X_tr, y_tr)
            cv_pred = cross_val_predict(clone(best), X_tr, y_tr, cv=CV)
            cvm = metrics(y_tr, cv_pred)
            p_te = best.predict(test[feats])
            tm = metrics(test[t].values, p_te)
            fitted[(name, t)] = best
            preds[(name, t)] = p_te
            rows.append(dict(features=label, model=name, target=t.replace("sleep_loss_", ""),
                             best_params=json.dumps({k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                                                     for k, v in params.items()}),
                             cv_MAE=cvm["MAE"], cv_RMSE=cvm["RMSE"], cv_R2=cvm["R2"],
                             test_MAE=tm["MAE"], test_RMSE=tm["RMSE"], test_R2=tm["R2"]))
        print(f"  [{label}] {name} done", flush=True)
    return pd.DataFrame(rows), fitted, preds


# ----------------------------------------------------------------------------------------
# 4. Model comparison on the BASE features (same inputs as the progress report)
# ----------------------------------------------------------------------------------------
print("\n=== Model comparison on the 13 base features ===")
res_base, fit_base, pred_base = cached("base", lambda: evaluate_models(BASE, "Base (13)"))
res_base.to_csv("results/model_comparison_base.csv", index=False)

# ----------------------------------------------------------------------------------------
# 5. Feature-set comparison (Ridge deg-1 and Random forest, tuned on train CV)
# ----------------------------------------------------------------------------------------
print("\n=== Feature-set comparison ===")
from sklearn.base import clone
m_all = make_models()


def run_feature_sets():
    rows = []
    for fs_name, feats in FEATURE_SETS.items():
        for mname in ["Ridge (deg 1, CV alpha)", "Random forest", "Gradient boosting"]:
            est, grid = m_all[mname]
            for t in TARGETS:
                best, params = fit_one(mname, clone(est), grid, train[feats], train[t].values)
                cvp = cross_val_predict(clone(best), train[feats], train[t].values, cv=CV)
                cvm = metrics(train[t].values, cvp)
                tm = metrics(test[t].values, best.predict(test[feats]))
                rows.append(dict(feature_set=fs_name, n_features=len(feats), model=mname,
                                 target=t.replace("sleep_loss_", ""), cv_R2=cvm["R2"], cv_RMSE=cvm["RMSE"],
                                 test_R2=tm["R2"], test_RMSE=tm["RMSE"], test_MAE=tm["MAE"]))
        print(f"  {fs_name} done", flush=True)
    return pd.DataFrame(rows)


fs_df = cached("fs", run_feature_sets)
fs_df.to_csv("results/feature_set_comparison.csv", index=False)

# ----------------------------------------------------------------------------------------
# 6. Ablations (training-set CV only; test set untouched): single feature / drop one feature
# ----------------------------------------------------------------------------------------
print("\n=== Ablations ===")
ridge_est, ridge_grid = m_all["Ridge (deg 1, CV alpha)"]
rows = []
for t in TARGETS:
    y_tr = train[t].values

    def cv_r2(feats):
        gs = GridSearchCV(clone(ridge_est), ridge_grid, cv=CV, scoring="r2")
        gs.fit(train[feats], y_tr)
        return gs.best_score_

    full = cv_r2(EXTENDED)
    for f in EXTENDED:
        rows.append(dict(target=t.replace("sleep_loss_", ""), feature=f, only_R2=cv_r2([f]),
                         drop_R2=cv_r2([g for g in EXTENDED if g != f]), full_R2=full))
abl = pd.DataFrame(rows)
abl["drop_delta"] = abl["drop_R2"] - abl["full_R2"]
abl.to_csv("results/ablation_single_feature.csv", index=False)

# ----------------------------------------------------------------------------------------
# 7. Final model selection (by training-set CV only) and test evaluation
# ----------------------------------------------------------------------------------------
print("\n=== Final models on the extended features ===")
res_ext, fit_ext, pred_ext = cached("ext", lambda: evaluate_models(EXTENDED, "Extended (19)"))
res_ext.to_csv("results/model_comparison_extended.csv", index=False)
res_all = pd.concat([res_base, res_ext])
res_all.to_csv("results/model_comparison_all.csv", index=False)

# select the final model per target by lowest CV RMSE across every (model, feature set) combo
final = {}
for t in TARGETS:
    s = res_all[res_all.target == t.replace("sleep_loss_", "")]
    s = s[s.model != "Mean regressor"].sort_values("cv_RMSE")
    r = s.iloc[0]
    final[t] = (r.model, r.features)
    print(f"  selected for {t}: {r.model} on {r.features} (CV RMSE {r.cv_RMSE:.3f})")
RES["final_selection"] = {t: dict(model=m, features=f) for t, (m, f) in final.items()}


def get_pred(t):
    m, f = final[t]
    return (pred_base if f.startswith("Base") else pred_ext)[(m, t)]


def get_model(t):
    m, f = final[t]
    return (fit_base if f.startswith("Base") else fit_ext)[(m, t)], (BASE if f.startswith("Base") else EXTENDED)


# Bootstrap CIs on the 500-student test set (test set reused -> interpret as a final check)
rng = np.random.default_rng(SEED)
boot = []
for t in TARGETS:
    y = test[t].values
    p = get_pred(t)
    p0 = pred_base[("Mean regressor", t)]
    p_ols = pred_base[("OLS (deg 1)", t)]
    r2s, d_rmse_mean, d_rmse_ols = [], [], []
    for _ in range(1000):
        b = rng.integers(0, len(y), len(y))
        r2s.append(r2_score(y[b], p[b]))
        rm = lambda q: np.sqrt(mean_squared_error(y[b], q[b]))
        d_rmse_mean.append(rm(p0) - rm(p))
        d_rmse_ols.append(rm(p_ols) - rm(p))
    boot.append(dict(target=t.replace("sleep_loss_", ""), model=final[t][0], features=final[t][1],
                     R2=r2_score(y, p), R2_lo=np.percentile(r2s, 2.5), R2_hi=np.percentile(r2s, 97.5),
                     dRMSE_vs_mean=np.mean(d_rmse_mean), dRMSE_vs_mean_lo=np.percentile(d_rmse_mean, 2.5),
                     dRMSE_vs_mean_hi=np.percentile(d_rmse_mean, 97.5),
                     dRMSE_vs_ols=np.mean(d_rmse_ols), dRMSE_vs_ols_lo=np.percentile(d_rmse_ols, 2.5),
                     dRMSE_vs_ols_hi=np.percentile(d_rmse_ols, 97.5)))
boot = pd.DataFrame(boot)
boot.to_csv("results/final_model_bootstrap.csv", index=False)

# ----------------------------------------------------------------------------------------
# 8. Error analysis of the final models
# ----------------------------------------------------------------------------------------
print("\n=== Error analysis ===")
test = test.copy()
EA = {}
for t in TARGETS:
    short = t.replace("sleep_loss_", "")
    p = get_pred(t)
    test[f"pred_{short}"] = p
    test[f"err_{short}"] = test[t] - p
    test[f"pred_ols_{short}"] = pred_base[("OLS (deg 1)", t)]

# 8a. subgroup errors
def subgroup(col, bins=None, labels=None):
    g = test[col] if bins is None else pd.cut(test[col], bins=bins, labels=labels, include_lowest=True)
    out = []
    for short in ["weekday", "weekend"]:
        tmp = pd.DataFrame({"g": g, "e": test[f"err_{short}"].abs(), "r": test[f"err_{short}"]})
        agg = tmp.groupby("g", observed=True).agg(n=("e", "size"), MAE=("e", "mean"), bias=("r", "mean"))
        agg["target"] = short
        out.append(agg.reset_index().rename(columns={"g": "group"}))
    return pd.concat(out)

sub = {}
sub["age"] = subgroup("age", [11, 13, 15, 17, 20], ["11-13", "14-15", "16-17", "18-20"])
sub["sex"] = subgroup("sex")
sub["screen_total"] = subgroup("screen_total_hrs", [-0.1, 4, 8, 12, 24], ["0-4h", "4-8h", "8-12h", ">12h"])
for k, v in sub.items():
    v.to_csv(f"results/error_by_{k}.csv", index=False)

# errors by true sleep-loss bin (regression-to-the-mean check)
bins_t = [-10, -1, 0, 1, 2, 3, 10]
lab_t = ["<-1", "-1 to 0", "0-1", "1-2", "2-3", ">3"]
bin_rows = []
for short in ["weekday", "weekend"]:
    tb = pd.cut(test[f"sleep_loss_{short}"], bins_t, labels=lab_t)
    tmp = pd.DataFrame({"bin": tb, "e": test[f"err_{short}"], "pred": test[f"pred_{short}"], "true": test[f"sleep_loss_{short}"]})
    agg = tmp.groupby("bin", observed=True).agg(n=("e", "size"), MAE=("e", lambda s: s.abs().mean()),
                                                 mean_err=("e", "mean"), mean_pred=("pred", "mean"),
                                                 mean_true=("true", "mean")).reset_index()
    agg["target"] = short
    bin_rows.append(agg)
bin_df = pd.concat(bin_rows)
bin_df.to_csv("results/error_by_true_bin.csv", index=False)

# 8b. worst cases
worst = []
for short in ["weekday", "weekend"]:
    w = test.reindex(test[f"err_{short}"].abs().sort_values(ascending=False).index).head(8)
    w = w[["age", "sex", "bmi", "screen_total_hrs", "screen_social_media_hrs", "days_cellphone_per_week",
           f"sleep_loss_{short}", f"pred_{short}", f"err_{short}"]].copy()
    w.columns = ["age", "sex", "bmi", "screen_total", "social", "phone_days", "true", "pred", "err"]
    w["target"] = short
    worst.append(w)
pd.concat(worst).round(2).to_csv("results/worst_cases.csv", index=False)

# 8c. spread of predictions vs. truth, coverage, flagging task
spread = {}
for short in ["weekday", "weekend"]:
    spread[short] = dict(
        pred_std=float(test[f"pred_{short}"].std()), true_std=float(test[f"sleep_loss_{short}"].std()),
        within_1h=float((test[f"err_{short}"].abs() <= 1).mean()),
        within_1h_mean_model=float(((test[f"sleep_loss_{short}"] - pred_base[("Mean regressor", "sleep_loss_" + short)]).abs() <= 1).mean()),
        resid_std=float(test[f"err_{short}"].std()),
    )
flag = {}
for thr in [1.0, 2.0]:
    yb = (test.sleep_loss_weekday >= thr).astype(int)
    flag[f">={thr:g}h"] = dict(
        prevalence=float(yb.mean()), auc_final=float(roc_auc_score(yb, test.pred_weekday)),
        auc_ols=float(roc_auc_score(yb, test.pred_ols_weekday)))
RES["spread"], RES["flag"] = spread, flag

# 8d. feature importance for the final models (permutation on the training set, 5 repeats)
imp_rows = []
for t in TARGETS:
    mdl, feats = get_model(t)
    pi = permutation_importance(mdl, train[feats], train[t], n_repeats=5, random_state=SEED,
                                scoring="neg_mean_squared_error")
    for f, m_, s_ in zip(feats, pi.importances_mean, pi.importances_std):
        imp_rows.append(dict(target=t.replace("sleep_loss_", ""), feature=f, importance_mse=m_, std=s_))
imp = pd.DataFrame(imp_rows).sort_values(["target", "importance_mse"], ascending=[True, False])
imp.to_csv("results/permutation_importance.csv", index=False)

# 8e. Lasso (deg 1) coefficients on extended features -> which inputs are shrunk to zero
lasso_rows = []
for t in TARGETS:
    est, grid = m_all["Lasso (deg 1, CV alpha)"]
    best, params = fit_one("lasso", clone(est), grid, train[EXTENDED], train[t].values)
    for f, c in zip(EXTENDED, best.named_steps["m"].coef_):
        lasso_rows.append(dict(target=t.replace("sleep_loss_", ""), feature=f, coef=c, alpha=params["m__alpha"]))
lasso = pd.DataFrame(lasso_rows)
lasso.to_csv("results/lasso_coefficients.csv", index=False)
# Poly-2 Lasso sparsity on base features
for t in TARGETS:
    m = fit_base[("Poly-2 Lasso (CV alpha)", t)]
    coef = m.named_steps["m"].coef_
    RES.setdefault("poly_lasso", {})[t.replace("sleep_loss_", "")] = dict(
        nonzero=int((coef != 0).sum()), total=int(len(coef)), alpha=float(m.named_steps["m"].alpha))

# 8f. diagnostic: how much variance is between schools? (NOT a feature in any reported model)
from sklearn.linear_model import RidgeCV
diag = {}
for t in TARGETS:
    short = t.replace("sleep_loss_", "")
    grp = df_clean.groupby("school_id")[t].transform("mean")
    diag[f"school_eta2_{short}"] = float(1 - ((df_clean[t] - grp) ** 2).sum() / ((df_clean[t] - df_clean[t].mean()) ** 2).sum())
    ct = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), EXTENDED),
                            ("sch", OneHotEncoder(handle_unknown="ignore"), ["school_id"])])
    pipe = Pipeline([("ct", ct), ("m", Ridge())])
    gs = GridSearchCV(pipe, {"m__alpha": [10, 30, 100, 300]}, cv=CV, scoring="r2").fit(train[EXTENDED + ["school_id"]], train[t])
    diag[f"ridge_plus_school_test_R2_{short}"] = float(r2_score(test[t], gs.predict(test[EXTENDED + ["school_id"]])))
    diag[f"ridge_plus_school_cv_R2_{short}"] = float(gs.best_score_)
RES["school_diagnostic"] = diag

# ----------------------------------------------------------------------------------------
# 9. Figures
# ----------------------------------------------------------------------------------------
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})

# Fig 1: predicted vs actual
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.9))
for a, short in zip(ax, ["weekday", "weekend"]):
    a.scatter(test[f"sleep_loss_{short}"], test[f"pred_{short}"], s=7, alpha=0.4, color="#2b6cb0")
    lim = [-5, 6]
    a.plot(lim, lim, "k--", lw=0.8, label="perfect")
    tb = pd.cut(test[f"sleep_loss_{short}"], np.arange(-5, 7, 1))
    m_ = test.groupby(tb, observed=True).agg(x=(f"sleep_loss_{short}", "mean"), y=(f"pred_{short}", "mean"))
    a.plot(m_.x, m_.y, "o-", color="#c53030", ms=3, lw=1, label="binned mean")
    a.set_xlabel(f"actual {short} sleep loss (h)")
    a.set_ylabel("predicted (h)")
    a.set_title(f"{short.capitalize()}: {final['sleep_loss_' + short][0]}", fontsize=7.5)
    a.legend(frameon=False, fontsize=6.5)
plt.tight_layout()
plt.savefig("figures/pred_vs_actual.png", dpi=220)
plt.close()

# Fig 2: error by true sleep-loss bin
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.5), sharey=True)
for a, short in zip(ax, ["weekday", "weekend"]):
    d = bin_df[bin_df.target == short]
    a.bar(d.bin.astype(str), d.mean_err, color="#dd6b20")
    a.axhline(0, color="k", lw=0.6)
    for x_, (n_, v_) in enumerate(zip(d.n, d.mean_err)):
        a.text(x_, v_ + (0.08 if v_ >= 0 else -0.25), f"n={n_}", ha="center", fontsize=5.5)
    a.set_title(f"{short.capitalize()}: mean residual by true loss", fontsize=7.5)
    a.set_xlabel("true sleep loss bin (h)")
ax[0].set_ylabel("mean (actual - predicted), h")
plt.tight_layout()
plt.savefig("figures/residual_by_bin.png", dpi=220)
plt.close()

# Fig 3: permutation importance (top 8)
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6))
for a, short in zip(ax, ["weekday", "weekend"]):
    d = imp[imp.target == short].head(8).iloc[::-1]
    a.barh(d.feature, d.importance_mse, xerr=d["std"], color="#38a169")
    a.set_title(f"{short.capitalize()}: permutation importance", fontsize=7.5)
    a.set_xlabel("increase in MSE when shuffled")
plt.tight_layout()
plt.savefig("figures/importance.png", dpi=220)
plt.close()

# ----------------------------------------------------------------------------------------
# 10. Console summary + JSON dump
# ----------------------------------------------------------------------------------------
pd.set_option("display.width", 220)
print("\n--- Base features: CV (train) and test results ---")
print(res_base[["model", "target", "cv_RMSE", "cv_R2", "test_MAE", "test_RMSE", "test_R2"]].round(3).to_string(index=False))
print("\n--- Extended features ---")
print(res_ext[["model", "target", "cv_RMSE", "cv_R2", "test_MAE", "test_RMSE", "test_R2"]].round(3).to_string(index=False))
print("\n--- Bootstrap (final models) ---")
print(boot.round(3).to_string(index=False))
print("\n--- School diagnostic ---", diag)
print("--- Flagging AUC ---", flag)
RES["bootstrap"] = boot.to_dict(orient="records")
with open("results/results.json", "w") as f:
    json.dump(RES, f, indent=2, default=float)
print("\nDone. Results in ./results, figures in ./figures")
