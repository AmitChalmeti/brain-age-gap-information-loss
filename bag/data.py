"""Data loading and fixed (fit-free) feature transforms."""
import re

import numpy as np
import pandas as pd


def read_mat(path):
    """.mat export -> DataFrame.

    uNP holds the four out-of-scanner neuropsychological domain scores, in the
    order [memory, reasoning, speed, vocabulary], computed as in Stern, Varangis &
    Habeck (2021, NeuroImage 232:117875). They are not the in-scanner RANN task
    scores, which the export stores separately as uZ (not used here)."""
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
    """Return dict with ids, feature matrix X, feature names, age, cognition, covariates."""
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
