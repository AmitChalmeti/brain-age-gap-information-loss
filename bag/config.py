"""Default settings. Every key can be overridden with --config my.json or CLI flags."""

CONFIG = {
    # .mat export (uStruct, uAge, uSex, uEdu, uID, uNP) or .csv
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
