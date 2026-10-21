"""One (repeat, outer fold) = one parallel job, checkpointed to disk.

For outer fold k of repeat r this module fits the age models, derives in-fold
bias-corrected BAG, and fits the three cognitive arms on identical splits.
"""
import os
import pickle
import time

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

from .config import ARMS
from .models import fit_tuned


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


def completed_repeats(cfg):
    """Repeats for which every outer-fold checkpoint exists."""
    done = sorted({int(f[1:4]) for f in os.listdir(os.path.join(cfg["out_dir"], "folds"))
                   if f.endswith(".pkl")})
    return [r for r in done
            if all(os.path.exists(fold_ckpt(cfg, r, k)) for k in range(cfg["n_outer"]))]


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
