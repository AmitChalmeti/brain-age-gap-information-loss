"""Draws cv_bag_schematic.pdf: nested CV for brain-age prediction, in-fold
de-biasing, and how R repeats combine into one BAG per subject."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

TEST, TRAIN, VAL, INK, MUTED = "#D9534F", "#5B8DB8", "#F0AD4E", "#222222", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "mathtext.fontset": "dejavusans"})

fig = plt.figure(figsize=(10, 7.6))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100); ax.set_ylim(0, 76); ax.axis("off")


def box(x, y, w, h, fc, ec="white", lw=0.8, alpha=1, z=2):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, alpha=alpha, zorder=z))


def panel(x, y, w, h, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc="#F7F7F7", ec="#BBBBBB", lw=0.8, zorder=0))
    ax.text(x + 0.6, y + h - 1.6, title, fontsize=10, fontweight="bold", color=INK, va="top")


def arrow(x0, y0, x1, y1, txt=None, tx=None, ty=None):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10,
                                 color=MUTED, lw=1, zorder=3))
    if txt:
        ax.text(tx, ty, txt, fontsize=7.5, color=MUTED, ha="center")


# ------------------------------------------------------------------ Panel A
panel(1.5, 26, 97, 48.5, r"A   One repeat $r$ (seed $r$): outer 10-fold split generates predictions")

# outer folds
ox, oy, ow, oh = 6, 64, 6.2, 3.6
ax.text(ox, oy + oh + 1.0, r"Outer split: $\mathcal{F}_1,\dots,\mathcal{F}_{10}$ (each subject in exactly one held-out fold)",
        fontsize=8, color=INK)
for j in range(10):
    box(ox + j * ow, oy, ow - 0.4, oh, TEST if j == 3 else TRAIN)
    ax.text(ox + j * ow + (ow - 0.4) / 2, oy + oh / 2, rf"$\mathcal{{F}}_{{{j + 1}}}$", ha="center",
            va="center", color="white", fontsize=8)
ax.text(ox + 3 * ow + 2.9, oy - 1.6, r"test fold $k$", ha="center", color=TEST, fontsize=7.5)
ax.text(ox + 8 * ow, oy - 1.6, r"training set $\mathcal{T}_k$ (9 folds)", ha="center", color=TRAIN, fontsize=7.5)
ax.text(70, 65.8, "repeated for $k = 1,\\dots,10$", fontsize=8, color=MUTED, style="italic")

# inner split on training set
ix, iy, iw, ih = 6, 47, 9.6, 3.2
ax.text(ix, iy + ih + 1.4, r"Inner 5-fold split of $\mathcal{T}_k$ only (test fold never enters)", fontsize=8, color=INK)
for j in range(5):
    box(ix + j * iw, iy, iw - 0.4, ih, VAL if j == 1 else TRAIN, alpha=0.85)
ax.text(ix + 1.5 * iw - 0.2, iy - 1.6, "inner validation", ha="center", color="#B07400", fontsize=7.5)
arrow(15.1, 63.3, 15.1, 56.6)
ax.text(16.2, 59.6, r"$\mathcal{T}_k$ only", fontsize=7.5, color=TRAIN)

steps = [
    (r"$\mathbf{1}$  Hyper-parameters: grid search over $\theta$, scored by inner-CV $R^2$  $\rightarrow\ \hat\theta_k$",),
    (r"$\mathbf{2}$  Refit $f_{\hat\theta_k}$ on each inner training split $\rightarrow$ out-of-fold $\hat y_i$ for every $i\in\mathcal{T}_k$",),
    (r"$\mathbf{3}$  De-bias on training subjects only:  $\hat y_i - y_i = \hat\alpha_k + \hat\beta_k\,y_i + e_i$",),
]
for s, yy in zip(steps, [42.5, 39.0, 35.5]):
    ax.text(6, yy, s[0], fontsize=8.3, color=INK)

# test-fold box
tx0 = 62
ax.add_patch(FancyBboxPatch((tx0, 30.5), 34, 14.3, boxstyle="round,pad=0.3,rounding_size=0.8",
                            fc="white", ec=TEST, lw=1.1, zorder=1))
ax.text(tx0 + 1, 43.0, r"$\mathbf{4}$  Held-out subjects $i\in\mathcal{F}_k$", fontsize=8.3, color=TEST)
ax.text(tx0 + 1, 39.6, r"$\hat y_i^{(r)} = \frac{1}{5}\sum_{j=1}^{5} f_{\hat\theta_k}^{(j)}(\mathbf{x}_i)$", fontsize=9)
ax.text(tx0 + 1, 35.8, r"$\mathrm{BAG}^{(r)}_i = \hat y_i^{(r)} - y_i - (\hat\alpha_k + \hat\beta_k\,y_i)$", fontsize=9)
ax.text(tx0 + 1, 32.2, "same inner models as step 2, so train and\ntest share the same shrinkage toward the mean",
        fontsize=7, color=MUTED, linespacing=1.15)
arrow(ox + 3 * ow + 2.9, 63.5, tx0 + 10, 45.2)

ax.text(6, 30.3, r"Three-arm comparison on the same $\mathcal{F}_k$:  cognition $\sim\ \mathbf{x}$   |   $\mathbf{x}+y$   |   $\mathbf{x}+\mathrm{BAG}$"
        "\n(training BAG from steps 2–3, test BAG from step 4; models tuned in the same inner split)",
        fontsize=8, color=INK, linespacing=1.4)

# ------------------------------------------------------------------ Panel B
panel(1.5, 1.5, 97, 22.5, r"B   $R$ repeats: one out-of-fold estimate per subject per repeat")
gx, gy, cw, chh = 8, 5.5, 2.2, 1.9
nsub, nrep = 14, 6
import numpy as np
cmap = plt.get_cmap("tab10")
rng = np.random.default_rng(3)
for r in range(nrep):
    folds = rng.permutation(np.arange(nsub) % 10)
    for i in range(nsub):
        box(gx + i * cw, gy + (nrep - 1 - r) * chh, cw - 0.2, chh - 0.2, cmap(folds[i]),
            ec="white", lw=0.4, alpha=0.75)
ax.text(gx - 1, gy + nrep * chh / 2, "repeat\n$r=1..R$", ha="right", va="center", fontsize=7.5, color=MUTED)
ax.text(gx + nsub * cw / 2, gy - 2.6, r"subjects $i = 1,\dots,N$;  colour = outer fold that held subject $i$ out in repeat $r$",
        ha="center", fontsize=7.5, color=MUTED)
arrow(gx + nsub * cw + 1.5, gy + nrep * chh / 2, 47, gy + nrep * chh / 2)
ax.text(48, 13.6, r"$\mathrm{BAG}_i = \frac{1}{R}\sum_{r=1}^{R}\mathrm{BAG}_i^{(r)}$", fontsize=11, color=INK)
ax.text(48, 9.6, r"$R$ = 20 repeats; SD across repeats reported per subject", fontsize=7.5, color=MUTED)
arrow(73, 14.5, 77.5, 14.5)
ax.text(78.5, 16.6, "Exported per subject", fontsize=8.3, fontweight="bold", color=INK)
ax.text(78.5, 9.0, "for external anchors:\n- fMRI de-differentiation\n- longitudinal structural\n  change",
        fontsize=7.8, color=INK, linespacing=1.3)

import argparse, os
_ap = argparse.ArgumentParser(description="Draw the nested-CV / BAG schematic (Figure 1).")
_ap.add_argument("--out", default="figures/output", help="output folder")
_a = _ap.parse_args()
os.makedirs(_a.out, exist_ok=True)
fig.savefig(os.path.join(_a.out, "cv_bag_schematic.pdf"))
fig.savefig(os.path.join(_a.out, "cv_bag_schematic.png"), dpi=170)
