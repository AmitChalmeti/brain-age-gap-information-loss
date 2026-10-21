"""Brain-age gap (BAG) three-arm analysis -- Chalmeti & Habeck,
"Information Loss in Brain-Age Gap Estimation".

Modules
-------
config   default settings, arm and comparison definitions
data     loading the .mat / .csv data and fixed feature transforms
models   model specifications, hyperparameter grids, tuning
folds    one (repeat, outer fold) job: age models, in-fold BAG, three arms; checkpointing
stats    corrected repeated k-fold t-test, TOST, BH-FDR, bootstrap, feature grouping
report   aggregation across repeats, CSV outputs, forest plots, importance summaries

Run the analysis with ``python run_analysis.py`` (see README.md).
"""
