# Information Loss in Brain-Age Gap Estimation

Analysis code for **Chalmeti & Habeck, "Information Loss in Brain-Age Gap Estimation"**
(Taub Institute, Columbia University; manuscript in preparation).

The study asks whether the bias-corrected **brain-age gap (BAG)** adds information about
cognition beyond **chronological age**, or beyond the **structural MRI** it is derived from.
For four cognitive domains and three model classes, it compares three arms on identical
cross-validation folds:

| Arm | Predictors of cognition |
|---|---|
| 1. MRI | 157 structural MRI features |
| 2. MRI + Age | structural features + chronological age |
| 3. MRI + BAG | structural features + bias-corrected BAG |

> **Data are not included.** The analysis uses baseline data from the Reference Ability
> Neural Network (RANN) study (Stern et al., 2014, *NeuroImage* 103:139–151), which are
> available from the Stern laboratory at Columbia University under a Data Use Agreement.
> This repository contains code only; no participant-level data or results are stored here.

---

## Repository contents

```
run_analysis.py            command-line entry point (all options below)
bag/
  config.py                default settings; arm and comparison definitions
  data.py                  loading the .mat/.csv data; fixed feature transforms
  models.py                model specifications, hyperparameter grids, tuning
  folds.py                 one (repeat, outer fold) job: age models, in-fold BAG, three arms
  stats.py                 corrected repeated k-fold t-test, TOST, BH-FDR, bootstrap, grouping
  report.py                aggregation across repeats, CSV outputs, importance summaries
configs/
  covariates.json          sensitivity analysis: sex and education added to all arms
figures/
  make_cv_schematic.py     Figure 1 – nested cross-validation / BAG schematic
  make_forest_fig.py       Figure 2 – forest plot of all 36 comparisons
  make_shap_fig.py         Figure 3 – SHAP beeswarm of the random-forest age model
requirements.txt           package versions used for the reported results
```

## Setup

```bash
python3 -m venv bag_env
source bag_env/bin/activate
pip install -r requirements.txt
```

Place the data file at `data/Amit_red.mat` (or pass `--data /path/to/file.mat`).
CSV input is also supported (`--data file.csv`; edit the column names in `CONFIG`).

The cognitive outcomes are the four out-of-scanner neuropsychological domain scores
(`uNP`: memory, reasoning, speed, vocabulary), computed as in Stern, Varangis & Habeck
(2021, *NeuroImage* 232:117875). They are not the in-scanner RANN task scores.

## Running the analysis

```bash
python run_analysis.py                      # primary analysis: 20 repeats, BAG from random forest
python run_analysis.py --repeats 5          # quicker run
python run_analysis.py --bag-model ridge    # sensitivity analysis: BAG from ridge regression
python run_analysis.py --config configs/covariates.json --out results_covariates   # sensitivity analysis: adjust for sex and education
python run_analysis.py --quick              # smoke test (tiny grids, 2 repeats)
python run_analysis.py --aggregate-only     # rebuild summaries from saved fold checkpoints
```

- Work is split into one job per (repeat × outer fold) and spread over all CPU cores.
  Each finished fold is saved to `results/folds/`, and re-running **resumes** from them.
- **Delete `results/folds/` before re-running with changed settings** — checkpoints do not
  record the settings that produced them.
- Runtime: ~23 min per fold per core; 20 repeats (200 folds) take ~5 h on a 12-core laptop.
  `caffeinate -i python run_analysis.py` keeps a Mac awake.
- Results are exactly reproducible (seed = 2026 + repeat index).
- Cluster use: `--repeat $SLURM_ARRAY_TASK_ID` runs one repeat; then `--aggregate-only`.

## Versions

The tag `v1.0-analysis` marks the single-file script (`bag_pipeline.py`) that produced the
reported results. The current package layout was refactored from it and verified to reproduce
those results exactly: rebuilding all summaries from the original 200 fold checkpoints gives
byte-identical output files, and fresh runs give identical fold checkpoints.

## Method summary

1. **Repeated nested cross-validation** – 20 repeats × 10 outer folds × 5 inner folds. Inner
   folds tune hyperparameters and provide bias-correction data; outer folds produce every
   reported prediction. Feature scaling is fit inside each training fold.
2. **Age models** – ridge, elastic net, random forest, gradient boosting. Random forest derives
   BAG in the primary analysis (fixed in advance); ridge in the sensitivity analysis.
3. **In-fold bias correction** – training-subject BAG comes from inner-fold predictions; the
   BAG ~ age regression is fit on training subjects only and applied to test subjects, who are
   predicted by the same inner models so that both share the same shrinkage.
4. **Three-arm comparison** – ridge, random forest, and gradient boosting cognitive models,
   tuned separately per arm and fold.
5. **Inference** – corrected repeated *k*-fold *t*-test (Nadeau & Bengio, 2003; Bouckaert &
   Frank, 2004), Benjamini–Hochberg FDR within each family of 12 comparisons, TOST equivalence
   at |ΔR²| < 0.01, participant-level bootstrap CIs, and repeat-level counts.
6. **Explainability** – SHAP (TreeExplainer, path-dependent) on every fold of every repeat,
   correlation-grouped SHAP (|ρ| > 0.7), and held-out permutation importance.

## Outputs (`results/`)

| File | Contents |
|---|---|
| `age_prediction_summary.csv` | R², MAE, *r* per age model |
| `bag_age_correlation_by_repeat.csv` | raw vs corrected BAG–age correlation |
| `three_arm_mean_r2.csv` | mean out-of-fold R² per arm |
| `three_arm_comparisons.csv` | all 36 comparisons: ΔR², CIs, p, q, TOST, repeat counts |
| `bag_for_external_validation.csv` | one corrected BAG per subject (mean over repeats) |
| `shap_*.csv`, `permutation_importance.csv` | feature importance for the age model |
| `config_used.json` | exact settings of the run |

These files contain participant-level information and are excluded by `.gitignore`.

## Figures

```bash
python figures/make_cv_schematic.py
python figures/make_forest_fig.py --results results
python figures/make_shap_fig.py --data data/Amit_red.mat --results results
```

Figures are written to `figures/output/`.

## Citation

If you use this code, please cite it using the metadata in `CITATION.cff` (GitHub's
"Cite this repository" button) and the accompanying manuscript once published.

## License

MIT License. See `LICENSE`.

## Contact

Amit Chalmeti — ac6258@columbia.edu
