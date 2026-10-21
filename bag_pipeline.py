#!/usr/bin/env python3
"""Brain-age gap (BAG) three-arm pipeline -- Chalmeti & Habeck,
"Information Loss in Brain-Age Gap Estimation". See README.md for usage."""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# =============================================================================
# CONFIG 
# =============================================================================
CONFIG = {
    # .mat (RANN export: uStruct, uAge, uSex, uEdu, uID, uNP) or .csv
    "data_path": "data/Amit_red.mat",            # private data; not in the repository
    "out_dir": "results",
    "id_col": "subject_id",
    "age_col": "age",
    "covariate_cols": ["sex", "education"],
    "include_covariates": False,      # True -> sex + education added to all arms
    "domains": ["memory", "reasoning", "speed", "vocabulary"],
    "feature_cols": None,             # None -> every column not listed above
    # Fixed (fit-free) feature transforms
    "log_wmh": True,                  # log1p on WMH columns (right-skewed)
    "wmh_regex": r"(?i)wmh|hyperintens",
    "icv_col": None,                  # e.g. "ICV"; if set, volumes are divided by it
    "volume_regex": r"(?i)vol",
    # Cross-validation
    "n_repeats": 20,
    "n_outer": 10,
    "n_inner": 5,
    "base_seed": 2026,
    # Models
    "age_models": ["ridge", "enet", "rf", "gb"],
    "bag_model": "rf",                # model used to derive BAG (pre-specified)
    "cog_models": ["ridge", "rf", "gb"],
    # Inference
    "equivalence_margin": 0.01,       # SESOI for TOST on Delta R^2
    "n_boot": 2000,
    "alpha": 0.05,
    # Explainability
    "compute_shap": True,
    "compute_permutation": True,
    "perm_repeats": 10,
    "group_corr_threshold": 0.7,      # |Spearman rho| above which features are grouped
    # Compute
    "n_jobs": -1,                     # -1 = every core; jobs are (repeat, outer fold) pairs
    "quick": False,                   # tiny grids + 2 repeats, for smoke tests
}

ARMS = ["mri", "mri_age", "mri_bag"]
COMPARISONS = [  # (arm A, arm B, family name): Delta = A - B
    ("mri_age", "mri_bag", "Age_vs_BAG"),
    ("mri_age", "mri", "Age_vs_MRI"),
    ("mri_bag", "mri", "BAG_vs_MRI"),
]


# =============================================================================
# Models
# =============================================================================
def model_spec(name: str, seed: int, quick: bool = False):
    """Return (pipeline, param_grid). Scaler is always inside the pipeline."""
    sc = ("sc", StandardScaler())
    if name == "ridge":
        return Pipeline([sc, ("m", RidgeCV(alphas=np.logspace(-3, 5, 40)))]), None
    if name == "enet":
        grid = ({"m__alpha": [1, 10], "m__l1_ratio": [0.5]} if quick else
                {"m__alpha": [0.1, 1, 10, 100], "m__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]})
        return Pipeline([sc, ("m", ElasticNet(max_iter=50000))]), grid
    if name == "rf":
        grid = ({"m__n_estimators": [50], "m__max_depth": [5, None], "m__min_samples_leaf": [5]}
                if quick else
                {"m__n_estimators": [200, 300], "m__max_depth": [3, 5, None],
                 "m__min_samples_leaf": [1, 5]})
        return Pipeline([sc, ("m", RandomForestRegressor(random_state=seed, n_jobs=1))]), grid
    if name == "gb":
        grid = ({"m__n_estimators": [50], "m__max_depth": [2], "m__learning_rate": [0.1]}
                if quick else
                {"m__n_estimators": [100, 200], "m__max_depth": [2, 3],
                 "m__learning_rate": [0.01, 0.05, 0.1]})
        return Pipeline([sc, ("m", GradientBoostingRegressor(random_state=seed))]), grid
    raise ValueError(f"Unknown model {name}")


def fit_tuned(name, X, y, seed, inner_cv, quick):
    """Tune on (X, y) with inner CV if the model has a grid; return fitted pipeline."""
    est, grid = model_spec(name, seed, quick)
    if grid is None:
        return est.fit(X, y)
    gs = GridSearchCV(est, grid, cv=inner_cv, scoring="r2", n_jobs=1, refit=True)
    gs.fit(X, y)
    return gs.best_estimator_


# =============================================================================
# Data
# =============================================================================
def read_mat(path):
    """RANN .mat export -> DataFrame. uNP columns follow task_label order:
    memory (LM, WO, PA), reasoning (MR, LS, PF), speed (DS, LC, PC), vocabulary."""
    from scipy.io import loadmat
    m = loadmat(path, squeeze_me=True)
    labels = [str(l).strip() for l in m["uStruct_label"]]
    df = pd.DataFrame(m["uStruct"].astype(float), columns=labels)
    NP = np.asarray(m["uNP"], float)
    meta = pd.DataFrame({
        "subject_id": np.asarray(m["uID"]).astype(int),
        "age": np.asarray(m["uAge"], float),
        "sex": np.asarray(m["uSex"]).astype(int),        # coded 1/2 in source
        "education": np.asarray(m["uEdu"], float),
        "memory": NP[:, 0], "reasoning": NP[:, 1], "speed": NP[:, 2], "vocabulary": NP[:, 3],
    })
    return pd.concat([meta, df], axis=1)


def load_data(cfg):
    path = cfg["data_path"]
    df = read_mat(path) if path.lower().endswith(".mat") else pd.read_csv(path)
    reserved = {cfg["id_col"], cfg["age_col"], *cfg["covariate_cols"], *cfg["domains"]}
    feats = cfg["feature_cols"] or [c for c in df.columns if c not in reserved]

    n0 = len(df)
    need = feats + [cfg["age_col"]]
    if cfg["include_covariates"]:
        need += cfg["covariate_cols"]
    df = df.dropna(subset=need).reset_index(drop=True)
    print(f"[data] excluded {n0 - len(df)} subjects with incomplete MRI/age/covariates; N = {len(df)}")

    # Exact-duplicate feature columns (the earlier duplicated-feature bug)
    dup = df[feats].T.duplicated().values
    if dup.any():
        print("[data] dropping duplicate feature columns:", [f for f, d in zip(feats, dup) if d])
        feats = [f for f, d in zip(feats, dup) if not d]

    F = df[feats].astype(float).copy()
    if cfg["icv_col"]:
        vol = [c for c in feats if re.search(cfg["volume_regex"], c) and c != cfg["icv_col"]]
        F[vol] = F[vol].div(F[cfg["icv_col"]], axis=0)
        print(f"[data] ICV-normalised {len(vol)} volume columns")
    if cfg["log_wmh"]:
        wmh = [c for c in feats if re.search(cfg["wmh_regex"], c)]
        if (F[wmh] < 0).any().any():
            raise ValueError("Negative WMH values; cannot log-transform. Set log_wmh=False.")
        F[wmh] = np.log1p(F[wmh])
        print(f"[data] log1p-transformed {len(wmh)} WMH columns: {wmh}")

    C = None
    if cfg["include_covariates"]:
        cov = df[cfg["covariate_cols"]].copy()
        if "sex" in cov:
            cov["sex"] = cov["sex"].astype(str)
        C = pd.get_dummies(cov, drop_first=True).astype(float).values

    return {
        "ids": df[cfg["id_col"]].values if cfg["id_col"] in df else np.arange(len(df)),
        "X": F.values,
        "feats": feats,
        "age": df[cfg["age_col"]].astype(float).values,
        "cog": df[cfg["domains"]].astype(float),
        "C": C,
    }


# =============================================================================]
# One (repeat, outer fold) = one parallel job, checkpointed to disk
# =============================================================================
def fold_ckpt(cfg, r, k):
    return os.path.join(cfg["out_dir"], "folds", f"r{r:03d}_k{k:02d}.pkl")


def outer_folds(r, D, cfg):
    outer = KFold(cfg["n_outer"], shuffle=True, random_state=cfg["base_seed"] + r)
    return list(outer.split(D["X"]))


def run_fold(r, k, D, cfg):
    """Everything for outer fold k of repeat r. Returns test-fold results only."""
    ckpt = fold_ckpt(cfg, r, k)
    if os.path.exists(ckpt):
        return
    t0 = time.time()
    seed = cfg["base_seed"] + r
    quick = cfg["quick"]
    X, age, C = D["X"], D["age"], D["C"]
    n = len(age)
    bm = cfg["bag_model"]
    tr, te = outer_folds(r, D, cfg)[k]
    inner = KFold(cfg["n_inner"], shuffle=True, random_state=seed * 100 + k)
    out = dict(te=te, age_pred={}, cog_pred={}, fold_rows=[], shap=None, perm=None)

    # ---- Stage 1: age-model comparison (all models except the BAG model)
    for m in cfg["age_models"]:
        if m != bm:
            out["age_pred"][m] = fit_tuned(m, X[tr], age[tr], seed, inner, quick).predict(X[te])

    # ---- Stage 2: fully nested BAG with in-fold bias correction
    est = fit_tuned(bm, X[tr], age[tr], seed, inner, quick)
    out["age_pred"][bm] = est.predict(X[te])   # full-training-fold model: reported accuracy
    # Training-subject BAG must come from models that never saw those subjects, so we
    # refit the tuned model on each inner training split. Test-subject BAG is the average
    # prediction of the SAME inner models, so train and test predictions share the same
    # regression-to-the-mean shrinkage and the bias-correction slope transfers. (Using the
    # full-training-fold model for test subjects leaves a residual BAG-age correlation.)
    pred_tr = np.empty(len(tr))
    pred_te_bag = np.zeros(len(te))
    for itr, ite in inner.split(tr):
        mdl = clone(est).fit(X[tr[itr]], age[tr[itr]])
        pred_tr[ite] = mdl.predict(X[tr[ite]])
        pred_te_bag += mdl.predict(X[te]) / cfg["n_inner"]
    raw_tr, raw_te = pred_tr - age[tr], pred_te_bag - age[te]
    lr = LinearRegression().fit(age[tr, None], raw_tr)
    btr = raw_tr - lr.predict(age[tr, None])
    bte = raw_te - lr.predict(age[te, None])
    out["bag_raw"], out["bag_corr"] = raw_te, bte
    btr_full = np.full(n, np.nan)
    btr_full[tr] = btr
    bte_full = np.full(n, np.nan)
    bte_full[te] = bte

    if cfg["compute_shap"]:
        import shap
        expl = shap.TreeExplainer(est.named_steps["m"], feature_perturbation="tree_path_dependent")
        out["shap"] = expl.shap_values(est.named_steps["sc"].transform(X[te]), check_additivity=False)
    if cfg["compute_permutation"]:
        out["perm"] = permutation_importance(est, X[te], age[te], n_repeats=cfg["perm_repeats"],
                                             random_state=seed, scoring="r2", n_jobs=1).importances_mean

    # ---- Stage 3: three-arm comparison on identical splits
    for d in cfg["domains"]:
        y = D["cog"][d].values
        ok = ~np.isnan(y)
        trd, ted = tr[ok[tr]], te[ok[te]]
        if len(ted) == 0:
            continue
        extras = {"mri": (None, None),
                  "mri_age": (age[trd], age[ted]),
                  "mri_bag": (btr_full[trd], bte_full[ted])}
        for a, (etr, ete) in extras.items():
            Xtr, Xte = X[trd], X[ted]
            if etr is not None:
                Xtr, Xte = np.column_stack([Xtr, etr]), np.column_stack([Xte, ete])
            if C is not None:
                Xtr, Xte = np.column_stack([Xtr, C[trd]]), np.column_stack([Xte, C[ted]])
            for m in cfg["cog_models"]:
                yp = fit_tuned(m, Xtr, y[trd], seed, inner, quick).predict(Xte)
                out["cog_pred"][(d, m, a)] = (ted, yp)
                out["fold_rows"].append(dict(repeat=r, fold=k, domain=d, model=m, arm=a,
                                             r2=r2_score(y[ted], yp),
                                             n_train=len(trd), n_test=len(ted)))

    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    tmp = ckpt + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(out, f)
    os.replace(tmp, ckpt)   # atomic: an interrupted job never leaves a half-written checkpoint
    print(f"[repeat {r:03d} fold {k:02d}] done in {(time.time() - t0) / 60:.1f} min", flush=True)


def assemble_repeat(r, D, cfg):
    """Stitch the K fold checkpoints of repeat r into full-sample arrays."""
    n, p = D["X"].shape
    res = dict(repeat=r,
               age_pred={m: np.full(n, np.nan) for m in cfg["age_models"]},
               bag_raw=np.full(n, np.nan), bag_corr=np.full(n, np.nan),
               shap_vals=np.full((n, p), np.nan) if cfg["compute_shap"] else None,
               perm=[] if cfg["compute_permutation"] else None,
               cog_pred={(d, m, a): np.full(n, np.nan)
                         for d in cfg["domains"] for m in cfg["cog_models"] for a in ARMS},
               fold_rows=[])
    for k in range(cfg["n_outer"]):
        with open(fold_ckpt(cfg, r, k), "rb") as f:
            o = pickle.load(f)
        te = o["te"]
        for m, v in o["age_pred"].items():
            res["age_pred"][m][te] = v
        res["bag_raw"][te], res["bag_corr"][te] = o["bag_raw"], o["bag_corr"]
        if res["shap_vals"] is not None:
            res["shap_vals"][te] = o["shap"]
        if res["perm"] is not None:
            res["perm"].append(o["perm"])
        for key, (idx, v) in o["cog_pred"].items():
            res["cog_pred"][key][idx] = v
        res["fold_rows"].extend(o["fold_rows"])
    if res["perm"] is not None:
        res["perm"] = np.array(res["perm"])
    return res


def run_all(repeats, D, cfg):
    """Run every unfinished (repeat, fold) job in parallel across all cores."""
    jobs = [(r, k) for r in repeats for k in range(cfg["n_outer"])
            if not os.path.exists(fold_ckpt(cfg, r, k))]
    n_cores = os.cpu_count() or 1
    workers = n_cores if cfg["n_jobs"] in (-1, None) else cfg["n_jobs"]
    print(f"[run] {len(jobs)} fold jobs to run ({len(repeats) * cfg['n_outer'] - len(jobs)} "
          f"already done) on {min(workers, max(len(jobs), 1))} of {n_cores} cores", flush=True)
    if jobs:
        t0 = time.time()
        Parallel(n_jobs=workers, verbose=0)(delayed(run_fold)(r, k, D, cfg) for r, k in jobs)
        print(f"[run] all fold jobs finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    return [assemble_repeat(r, D, cfg) for r in repeats]


# =============================================================================
# Statistics
# =============================================================================
def corrected_ttest(diffs, n_train, n_test, margin, alpha=0.05):
    """Nadeau & Bengio (2003) / Bouckaert & Frank (2004) corrected repeated k-fold
    t-test on fold-level differences, plus TOST equivalence test with the same SE."""
    d = np.asarray(diffs, float)
    J = len(d)
    m, s2 = d.mean(), d.var(ddof=1)
    se = np.sqrt((1.0 / J + n_test / n_train) * s2)
    df = J - 1
    t = m / se if se > 0 else np.inf * np.sign(m)
    p = 2 * stats.t.sf(abs(t), df)
    h = stats.t.ppf(1 - alpha / 2, df) * se
    p_lo = stats.t.sf((m + margin) / se, df)    # H0: Delta <= -margin
    p_hi = stats.t.cdf((m - margin) / se, df)   # H0: Delta >= +margin
    return dict(fold_mean_delta=m, se_corrected=se, t=t, df=df, p=p,
                ci_lo=m - h, ci_hi=m + h, p_tost=max(p_lo, p_hi))


def bh(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def bootstrap_delta(y, pa, pb, n_boot, seed):
    """Subject-level bootstrap CI for Delta R^2 on repeat-averaged OOF predictions.
    Conditions on the fitted models (does not capture training variability)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    out = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        out[b] = r2_score(y[i], pa[i]) - r2_score(y[i], pb[i])
    return np.percentile(out, [2.5, 97.5])


# =============================================================================
# Aggregation
# =============================================================================
def aggregate(results, D, cfg):
    out = cfg["out_dir"]
    age, X, feats = D["age"], D["X"], D["feats"]
    R = len(results)

    # ---- Age-model comparison
    rows = []
    for res in results:
        for m, p in res["age_pred"].items():
            rows.append(dict(repeat=res["repeat"], model=m, r2=r2_score(age, p),
                             mae=mean_absolute_error(age, p), r=stats.pearsonr(age, p)[0]))
    age_df = pd.DataFrame(rows)
    age_df.to_csv(f"{out}/age_prediction_by_repeat.csv", index=False)
    age_sum = age_df.groupby("model").agg(
        r2_mean=("r2", "mean"), r2_sd=("r2", "std"), r2_min=("r2", "min"), r2_max=("r2", "max"),
        mae_mean=("mae", "mean"), mae_sd=("mae", "std"), r_mean=("r", "mean"),
    ).sort_values("r2_mean", ascending=False)
    age_sum.to_csv(f"{out}/age_prediction_summary.csv")
    print("\n=== Age prediction ===\n", age_sum.round(3))

    # ---- Bias correction + final repeat-averaged BAG (for external validation only)
    bias = pd.DataFrame([dict(repeat=res["repeat"],
                              r_raw=stats.pearsonr(res["bag_raw"], age)[0],
                              r_corrected=stats.pearsonr(res["bag_corr"], age)[0])
                         for res in results])
    bias.to_csv(f"{out}/bag_age_correlation_by_repeat.csv", index=False)
    # ---- BAG export for external anchors (fMRI de-differentiation, longitudinal change)
    # Each subject gets exactly one out-of-fold predicted age per repeat (the repeat in
    # which they sat in a held-out outer fold), i.e. R predictions in total.
    Br = np.stack([res["bag_raw"] for res in results])                       # R x n
    Bc = np.stack([res["bag_corr"] for res in results])
    Pm = Br + age                     # the predicted ages BAG was computed from
    bag_final = Bc.mean(0)                                # primary: mean of in-fold-corrected BAG
    pred_mean = Pm.mean(0)
    raw_from_mean = pred_mean - age                       # alternative: average predictions first,
    lr_all = LinearRegression().fit(age[:, None], raw_from_mean)   # then de-bias once
    bag_alt = raw_from_mean - lr_all.predict(age[:, None])
    export = pd.DataFrame({
        "subject_id": D["ids"], "age": age, "n_predictions": Pm.shape[0],
        "predicted_age_mean": pred_mean, "predicted_age_sd": Pm.std(0),
        "bag_raw_mean": Br.mean(0),
        "bag_corrected": bag_final,                       # <- recommended single BAG estimate
        "bag_corrected_sd": Bc.std(0),
        "bag_corrected_alt_avg_then_debias": bag_alt,
    })
    export.to_csv(f"{out}/bag_for_external_validation.csv", index=False)
    long = pd.DataFrame({
        "subject_id": np.tile(D["ids"], Pm.shape[0]),
        "repeat": np.repeat([res["repeat"] for res in results], len(age)),
        "predicted_age": Pm.ravel(), "bag_raw": Br.ravel(), "bag_corrected": Bc.ravel(),
    })
    long.to_csv(f"{out}/bag_per_repeat_long.csv", index=False)
    print(f"\n=== BAG export ===\nr(bag_corrected, alt) = {stats.pearsonr(bag_final, bag_alt)[0]:.4f}; "
          f"r(bag_corrected, age) = {stats.pearsonr(bag_final, age)[0]:.4f}; "
          f"mean within-subject SD across repeats = {Bc.std(0).mean():.2f} y")
    print(f"\n=== BAG-age correlation ===\nraw r = {bias.r_raw.mean():.3f} "
          f"(SD {bias.r_raw.std():.3f}); corrected r = {bias.r_corrected.mean():.4f} "
          f"(SD {bias.r_corrected.std():.4f}); repeat-averaged BAG r = "
          f"{stats.pearsonr(bag_final, age)[0]:.4f}")

    # ---- Three-arm: per-repeat concatenated OOF R^2
    rep_rows = []
    for res in results:
        for (d, m, a), p in res["cog_pred"].items():
            y = D["cog"][d].values
            ok = ~np.isnan(y) & ~np.isnan(p)
            rep_rows.append(dict(repeat=res["repeat"], domain=d, model=m, arm=a,
                                 r2_oof=r2_score(y[ok], p[ok])))
    rep = pd.DataFrame(rep_rows)
    rep.to_csv(f"{out}/three_arm_r2_by_repeat.csv", index=False)
    arm_tab = rep.pivot_table(index=["domain", "model"], columns="arm", values="r2_oof",
                              aggfunc="mean")[ARMS]
    arm_tab.to_csv(f"{out}/three_arm_mean_r2.csv")
    print("\n=== Mean OOF R^2 per arm ===\n", arm_tab.round(3))

    fold = pd.DataFrame([row for res in results for row in res["fold_rows"]])
    fold.to_csv(f"{out}/three_arm_r2_by_fold.csv", index=False)

    # ---- Comparisons
    comp = []
    for d in cfg["domains"]:
        y_full = D["cog"][d].values
        for m in cfg["cog_models"]:
            for A, B, fam in COMPARISONS:
                fa = fold[(fold.domain == d) & (fold.model == m) & (fold.arm == A)].set_index(["repeat", "fold"])
                fb = fold[(fold.domain == d) & (fold.model == m) & (fold.arm == B)].set_index(["repeat", "fold"])
                diffs = (fa.r2 - fb.r2).dropna()
                tt = corrected_ttest(diffs.values, fa.n_train.mean(), fa.n_test.mean(),
                                     cfg["equivalence_margin"], cfg["alpha"])
                ra = rep[(rep.domain == d) & (rep.model == m) & (rep.arm == A)].set_index("repeat").r2_oof
                rb = rep[(rep.domain == d) & (rep.model == m) & (rep.arm == B)].set_index("repeat").r2_oof
                rd = ra - rb
                n_pos = int((rd > 0).sum())
                sign_p = stats.binomtest(n_pos, len(rd), 0.5).pvalue
                with warnings.catch_warnings():  # subjects missing this domain are all-NaN
                    warnings.simplefilter("ignore", RuntimeWarning)
                    pa = np.nanmean([res["cog_pred"][(d, m, A)] for res in results], axis=0)
                    pb = np.nanmean([res["cog_pred"][(d, m, B)] for res in results], axis=0)
                ok = ~np.isnan(y_full) & ~np.isnan(pa) & ~np.isnan(pb)
                bci = bootstrap_delta(y_full[ok], pa[ok], pb[ok], cfg["n_boot"], cfg["base_seed"])
                comp.append(dict(family=fam, domain=d, model=m,
                                 delta_r2_oof=rd.mean(), delta_r2_oof_sd=rd.std(),
                                 boot_ci_lo=bci[0], boot_ci_hi=bci[1],
                                 repeats_favor_A=n_pos, n_repeats=len(rd), sign_p=sign_p, **tt))
    comp = pd.DataFrame(comp)
    comp["q"] = np.nan
    comp["q_tost"] = np.nan
    for fam in comp.family.unique():
        idx = comp.family == fam
        comp.loc[idx, "q"] = bh(comp.loc[idx, "p"])
        comp.loc[idx, "q_tost"] = bh(comp.loc[idx, "p_tost"])
    comp["significant"] = comp.q < cfg["alpha"]
    comp["equivalent"] = comp.q_tost < cfg["alpha"]
    comp.to_csv(f"{out}/three_arm_comparisons.csv", index=False)
    print("\n=== Comparisons (corrected t-test, BH within family) ===")
    print(comp.groupby("family").agg(n_sig=("significant", "sum"), n_equiv=("equivalent", "sum"),
                                     n=("significant", "size")))

    forest_plots(comp, out, cfg)

    # ---- Explainability
    if cfg["compute_shap"]:
        S = np.stack([res["shap_vals"] for res in results])          # R x n x p
        absS = np.abs(S)
        per_rep = absS.mean(axis=1)                                   # R x p
        shap_df = pd.DataFrame({"feature": feats, "mean_abs_shap": absS.mean(axis=(0, 1)),
                                "sd_across_repeats": per_rep.std(axis=0)}
                               ).sort_values("mean_abs_shap", ascending=False)
        shap_df.to_csv(f"{out}/shap_importance.csv", index=False)
        top = shap_df.mean_abs_shap.values
        print(f"\n=== SHAP (all repeats, all subjects) ===\n{shap_df.head(15).round(3).to_string(index=False)}"
              f"\ntop1/top2 ratio = {top[0] / top[1]:.2f}")

        groups = correlation_groups(X, cfg["group_corr_threshold"])
        g_rows = []
        for g in np.unique(groups):
            members = [f for f, gg in zip(feats, groups) if gg == g]
            idx = groups == g
            g_imp = np.abs(S[:, :, idx].sum(axis=2)).mean()            # SHAP is additive
            g_rows.append(dict(group=g, n_features=idx.sum(), mean_abs_group_shap=g_imp,
                               members="; ".join(members)))
        gdf = pd.DataFrame(g_rows).sort_values("mean_abs_group_shap", ascending=False)
        gdf.to_csv(f"{out}/shap_grouped_importance.csv", index=False)
        gt = gdf.mean_abs_group_shap.values
        print(f"\n=== Grouped SHAP (|rho| > {cfg['group_corr_threshold']}) ===\n"
              f"{gdf.head(10)[['n_features', 'mean_abs_group_shap', 'members']].to_string(index=False, max_colwidth=80)}"
              f"\ntop1/top2 group ratio = {gt[0] / gt[1]:.2f}")

    if cfg["compute_permutation"]:
        P = np.concatenate([res["perm"] for res in results])          # (R*k) x p
        pdf = pd.DataFrame({"feature": feats, "perm_importance_mean": P.mean(0),
                            "perm_importance_sd": P.std(0)}
                           ).sort_values("perm_importance_mean", ascending=False)
        pdf.to_csv(f"{out}/permutation_importance.csv", index=False)
        print(f"\n=== Permutation importance (held-out folds) ===\n{pdf.head(10).round(4).to_string(index=False)}")


def correlation_groups(X, thr):
    rho = stats.spearmanr(X).correlation
    rho = np.nan_to_num(rho)
    dist = 1 - np.abs(rho)
    np.fill_diagonal(dist, 0)
    Z = hierarchy.linkage(squareform(dist, checks=False), method="average")
    return hierarchy.fcluster(Z, t=1 - thr, criterion="distance")


def forest_plots(comp, out, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for fam, sub in comp.groupby("family", sort=False):
        sub = sub.reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(4.2, 0.32 * len(sub) + 1.0))
        ypos = np.arange(len(sub))[::-1]
        for yy, (_, row) in zip(ypos, sub.iterrows()):
            col = "black" if row.significant else "0.6"
            ax.errorbar(row.fold_mean_delta, yy,
                        xerr=[[row.fold_mean_delta - row.ci_lo], [row.ci_hi - row.fold_mean_delta]],
                        fmt="o", color=col, ms=4, capsize=2, lw=1)
        m = cfg["equivalence_margin"]
        ax.axvspan(-m, m, color="0.9", zorder=0)
        ax.axvline(0, color="k", lw=0.6)
        ax.set_yticks(ypos)
        ax.set_yticklabels([f"{r.domain} / {r.model}" for r in sub.itertuples()], fontsize=7)
        ax.set_xlabel(r"$\Delta R^2$ (corrected 95% CI)", fontsize=8)
        ax.set_title(fam.replace("_", " "), fontsize=9)
        ax.tick_params(axis="x", labelsize=7)
        fig.tight_layout()
        fig.savefig(f"{out}/forest_{fam}.pdf")
        plt.close(fig)


# =============================================================================
# Main
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="JSON file overriding CONFIG keys")
    ap.add_argument("--data")
    ap.add_argument("--out")
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--n-jobs", type=int)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--repeat", type=int,
                    help="run only this repeat index and exit (for SLURM job arrays)")
    ap.add_argument("--aggregate-only", action="store_true",
                    help="skip fitting; aggregate all checkpointed repeats in out_dir")
    ap.add_argument("--bag-model", choices=["rf", "gb", "ridge", "enet"],
                    help="age model used to derive BAG (sensitivity analysis); "
                         "non-rf runs go to bag_results_<model>BAG/ by default")
    a = ap.parse_args()

    cfg = dict(CONFIG)
    if a.config:
        with open(a.config) as f:
            cfg.update(json.load(f))
    if a.data: cfg["data_path"] = a.data
    if a.out: cfg["out_dir"] = a.out
    if a.repeats: cfg["n_repeats"] = a.repeats
    if a.n_jobs: cfg["n_jobs"] = a.n_jobs
    if a.bag_model:
        cfg["bag_model"] = a.bag_model
        if a.bag_model != "rf" and not a.out:   # keep sensitivity runs out of the main results
            cfg["out_dir"] = f"results_{a.bag_model}BAG"
    if cfg["bag_model"] not in ("rf", "gb") and cfg["compute_shap"]:
        print(f"[run] BAG model '{cfg['bag_model']}' is not tree-based: SHAP skipped "
              "(permutation importance still computed)")
        cfg["compute_shap"] = False
    if a.quick:
        cfg["quick"] = True
        cfg["n_repeats"] = a.repeats or 2
        cfg["n_boot"] = 200
        cfg["perm_repeats"] = 2

    if not os.path.exists(cfg["data_path"]):
        raise SystemExit(f"Data file not found: {cfg['data_path']}\n"
                         "Edit CONFIG['data_path'] or pass --data /path/to/Amit_red.mat")
    if cfg["out_dir"] is None:
        cfg["out_dir"] = os.path.join(os.path.dirname(os.path.abspath(cfg["data_path"])), "bag_results")
    if cfg["compute_shap"]:
        try:
            import shap  # noqa: F401
        except ImportError:
            raise SystemExit("Missing package: run  pip install shap  (or set compute_shap False)")
    os.makedirs(cfg["out_dir"], exist_ok=True)
    print(f"[run] outputs -> {cfg['out_dir']}")
    with open(f"{cfg['out_dir']}/config_used.json", "w") as f:
        json.dump(cfg, f, indent=2)

    D = load_data(cfg)
    if a.repeat is not None:                     # one repeat (e.g. SLURM array task)
        run_all([a.repeat], D, cfg)
        return
    if a.aggregate_only:
        done = sorted({int(f[1:4]) for f in os.listdir(os.path.join(cfg["out_dir"], "folds"))
                       if f.endswith(".pkl")})
        repeats = [r for r in done
                   if all(os.path.exists(fold_ckpt(cfg, r, k)) for k in range(cfg["n_outer"]))]
        print(f"[aggregate] {len(repeats)} complete repeats")
        results = [assemble_repeat(r, D, cfg) for r in repeats]
    else:
        print(f"[run] {cfg['n_repeats']} repeats x {cfg['n_outer']}-fold outer / "
              f"{cfg['n_inner']}-fold inner; {len(D['feats'])} features")
        results = run_all(range(cfg["n_repeats"]), D, cfg)
    aggregate(results, D, cfg)
    print(f"\nAll outputs in {cfg['out_dir']}")


if __name__ == "__main__":
    main()
