"""Figure 2: three-panel forest plot of all 36 comparisons, on a shared x-axis.

Usage:  python figures/make_forest_fig.py --results results --out figures/output
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results", help="pipeline output folder")
ap.add_argument("--out", default="figures/output")
a = ap.parse_args()

c = pd.read_csv(os.path.join(a.results, "three_arm_comparisons.csv"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
fams = [("Age_vs_MRI", "MRI+Age vs. MRI"), ("BAG_vs_MRI", "MRI+BAG vs. MRI"),
        ("Age_vs_BAG", "MRI+Age vs. MRI+BAG")]
mlab = {"ridge": "Ridge", "rf": "RF", "gb": "GB"}
fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.6), sharey=True, sharex=True)
for ax, (fam, title) in zip(axes, fams):
    sub = c[c.family == fam].reset_index(drop=True)
    y = np.arange(len(sub))[::-1]
    ax.axvspan(-0.01, 0.01, color="0.92", zorder=0)       # equivalence margin
    ax.axvline(0, color="k", lw=0.6, zorder=1)
    for yy, r in zip(y, sub.itertuples()):
        sig = r.q < 0.05
        col = "black" if sig else "0.55"
        ax.plot([r.ci_lo, r.ci_hi], [yy, yy], color=col, lw=1, zorder=2)
        ax.plot(r.fold_mean_delta, yy, "o", ms=3.8, color=col, mfc=col if sig else "white", zorder=3)
    for b in (2.5, 5.5, 8.5):
        ax.axhline(b, color="0.85", lw=0.5, zorder=0)
    ax.set_title(title, fontsize=8.5)
    ax.set_xlabel(r"$\Delta R^2$ (corrected 95% CI)")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_yticks(y)
axes[0].set_yticklabels([f"{d.capitalize()} / {mlab[m]}" for d, m in zip(sub.domain, sub.model)])
fig.tight_layout()
os.makedirs(a.out, exist_ok=True)
fig.savefig(os.path.join(a.out, "figure_forest.pdf"))
fig.savefig(os.path.join(a.out, "figure_forest.png"), dpi=150)
