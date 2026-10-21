"""Figure 3: SHAP beeswarm for the random-forest age model, from the per-fold checkpoints.

Each participant's SHAP vector is averaged over the R out-of-fold estimates.
Usage:  python figures/make_shap_fig.py --data data/Amit_red.mat --results results \
                                       --repeats 20 --folds 10 --out figures/output
"""
import argparse
import os
import pickle
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bag.config import CONFIG  # noqa: E402
from bag.data import load_data  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/Amit_red.mat")
ap.add_argument("--results", default="results")
ap.add_argument("--repeats", type=int, default=20)
ap.add_argument("--folds", type=int, default=10)
ap.add_argument("--out", default="figures/output")
a = ap.parse_args()

cfg = dict(CONFIG)
cfg["data_path"] = a.data
D = load_data(cfg)                       # same feature set and transforms as the pipeline
X, feats = D["X"], D["feats"]
n, p = X.shape
S = np.zeros((a.repeats, n, p))
for r in range(a.repeats):
    for k in range(a.folds):
        with open(os.path.join(a.results, "folds", f"r{r:03d}_k{k:02d}.pkl"), "rb") as f:
            o = pickle.load(f)
        S[r, o["te"]] = o["shap"]


def pretty(f):
    m = re.match(r"(lh|rh)_(\w+)_(thickness|volume)$", f)
    if m:
        return f"{'Left' if m[1] == 'lh' else 'Right'} {m[2]} {m[3]}"
    return {"WM_Hyperintensity_vox": "WMH volume (whole brain, log)",
            "Left-Hippocampus": "Left hippocampus volume",
            "Right-Hippocampus": "Right hippocampus volume",
            "SubCortGrayVol": "Subcortical gray matter volume"}.get(f, f)


plt.figure()
shap.summary_plot(S.mean(0), X, feature_names=[pretty(f) for f in feats],
                  max_display=15, show=False, plot_size=(7.5, 6.2),
                  rng=np.random.default_rng(0))   # fixed seed: SHAP shuffles point order
plt.gca().set_xlabel("SHAP value (effect on predicted age, years)", fontsize=10)
plt.tight_layout()
os.makedirs(a.out, exist_ok=True)
plt.savefig(os.path.join(a.out, "figure2_shap_beeswarm.pdf"))
plt.savefig(os.path.join(a.out, "figure2_shap_beeswarm.png"), dpi=130)
