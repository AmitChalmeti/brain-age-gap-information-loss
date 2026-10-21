"""Aggregation across repeats: summary CSVs, forest plots, importance summaries."""
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

from .config import ARMS, COMPARISONS
from .stats import bh, bootstrap_delta, correlation_groups, corrected_ttest


def aggregate(results, D, cfg):
    """Write every summary output for a set of assembled repeats."""
    summarize_age_prediction(results, D, cfg)
    summarize_bag(results, D, cfg)
    rep, fold = summarize_three_arms(results, D, cfg)
    comp = compare_arms(results, D, cfg, rep, fold)
    forest_plots(comp, cfg["out_dir"], cfg)
    summarize_importance(results, D, cfg)


def summarize_age_prediction(results, D, cfg):
    """Age-model accuracy (R^2, MAE, r) per repeat and averaged."""
    out, age = cfg["out_dir"], D["age"]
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


def summarize_bag(results, D, cfg):
    """Bias-correction diagnostics and the per-subject BAG export."""
    out, age = cfg["out_dir"], D["age"]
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


def summarize_three_arms(results, D, cfg):
    """Per-repeat concatenated OOF R^2 and fold-level R^2 for every arm."""
    out = cfg["out_dir"]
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
    return rep, fold


def compare_arms(results, D, cfg, rep, fold):
    """All 36 pairwise comparisons: corrected t-test, TOST, sign test, bootstrap, BH-FDR."""
    out = cfg["out_dir"]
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
    return comp


def summarize_importance(results, D, cfg):
    """SHAP (single and correlation-grouped) and permutation importance of the BAG model."""
    out, X, feats = cfg["out_dir"], D["X"], D["feats"]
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


def forest_plots(comp, out, cfg):
    """Quick per-family forest plots (the paper's Figure 2 is figures/make_forest_fig.py)."""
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
