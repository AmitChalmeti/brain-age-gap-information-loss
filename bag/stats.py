"""Statistical tests and feature grouping."""
import numpy as np
from scipy import stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from sklearn.metrics import r2_score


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
    """Benjamini-Hochberg adjusted p-values (q-values)."""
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


def correlation_groups(X, thr):
    """Cluster features with |Spearman rho| above thr (average linkage)."""
    rho = stats.spearmanr(X).correlation
    rho = np.nan_to_num(rho)
    dist = 1 - np.abs(rho)
    np.fill_diagonal(dist, 0)
    Z = hierarchy.linkage(squareform(dist, checks=False), method="average")
    return hierarchy.fcluster(Z, t=1 - thr, criterion="distance")
