#!/usr/bin/env python3
"""Run the BAG three-arm analysis. See README.md for usage.

    python run_analysis.py                    # primary analysis (20 repeats, BAG from random forest)
    python run_analysis.py --bag-model ridge  # sensitivity analysis
    python run_analysis.py --aggregate-only   # rebuild summaries from saved fold checkpoints
"""
import argparse
import json
import os

from bag.config import CONFIG
from bag.data import load_data
from bag.folds import assemble_repeat, completed_repeats, run_all
from bag.report import aggregate


def build_config(a):
    """Defaults, then --config JSON, then command-line flags."""
    cfg = dict(CONFIG)
    if a.config:
        with open(a.config) as f:
            cfg.update(json.load(f))
    if a.data: cfg["data_path"] = a.data
    if a.out: cfg["out_dir"] = a.out
    if a.repeats: cfg["n_repeats"] = a.repeats
    if a.n_jobs: cfg["n_jobs"] = a.n_jobs
    if a.bag_model:
        cfg["bag_model"] = a.bag_model
        if a.bag_model != "rf" and not a.out:   # keep sensitivity runs out of the main results
            cfg["out_dir"] = f"results_{a.bag_model}BAG"
    if cfg["bag_model"] not in ("rf", "gb") and cfg["compute_shap"]:
        print(f"[run] BAG model '{cfg['bag_model']}' is not tree-based: SHAP skipped "
              "(permutation importance still computed)")
        cfg["compute_shap"] = False
    if a.quick:
        cfg["quick"] = True
        cfg["n_repeats"] = a.repeats or 2
        cfg["n_boot"] = 200
        cfg["perm_repeats"] = 2
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="JSON file overriding CONFIG keys")
    ap.add_argument("--data")
    ap.add_argument("--out")
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--n-jobs", type=int)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--repeat", type=int,
                    help="run only this repeat index and exit (for SLURM job arrays)")
    ap.add_argument("--aggregate-only", action="store_true",
                    help="skip fitting; aggregate all checkpointed repeats in out_dir")
    ap.add_argument("--bag-model", choices=["rf", "gb", "ridge", "enet"],
                    help="age model used to derive BAG (sensitivity analysis); "
                         "non-rf runs go to results_<model>BAG/ by default")
    a = ap.parse_args()
    cfg = build_config(a)

    if not os.path.exists(cfg["data_path"]):
        raise SystemExit(f"Data file not found: {cfg['data_path']}\n"
                         "Edit CONFIG['data_path'] or pass --data /path/to/Amit_red.mat")
    if cfg["out_dir"] is None:
        cfg["out_dir"] = os.path.join(os.path.dirname(os.path.abspath(cfg["data_path"])), "bag_results")
    if cfg["compute_shap"]:
        try:
            import shap  # noqa: F401
        except ImportError:
            raise SystemExit("Missing package: run  pip install shap  (or set compute_shap False)")
    os.makedirs(cfg["out_dir"], exist_ok=True)
    print(f"[run] outputs -> {cfg['out_dir']}")
    with open(f"{cfg['out_dir']}/config_used.json", "w") as f:
        json.dump(cfg, f, indent=2)

    D = load_data(cfg)
    if a.repeat is not None:                     # one repeat (e.g. SLURM array task)
        run_all([a.repeat], D, cfg)
        return
    if a.aggregate_only:
        repeats = completed_repeats(cfg)
        print(f"[aggregate] {len(repeats)} complete repeats")
        results = [assemble_repeat(r, D, cfg) for r in repeats]
    else:
        print(f"[run] {cfg['n_repeats']} repeats x {cfg['n_outer']}-fold outer / "
              f"{cfg['n_inner']}-fold inner; {len(D['feats'])} features")
        results = run_all(range(cfg["n_repeats"]), D, cfg)
    aggregate(results, D, cfg)
    print(f"\nAll outputs in {cfg['out_dir']}")


if __name__ == "__main__":
    main()
