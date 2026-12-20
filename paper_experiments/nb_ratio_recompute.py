"""Recompute every stored corrected resampled t-test with the test/training ratio 1/(k-2).

The fold-level tests (Nadeau and Bengio, 2003) were first stored with se = sd * sqrt(1/k + 1/(k-1)), i.e. a ratio of 1/4
for five folds, which counts the validation fold as training data.  Each model is trained on k-2 folds (fold f tests,
fold f+1 validates), so the ratio is 1/(k-2) = 1/3; this is the primary value from now on.  Every stored test keeps its
full-precision mean and standard deviation, so p and ci95 are recomputed exactly from them; the analysis scripts now
use the same formula, so re-running them gives the same values.  Idempotent.

  python paper_experiments/nb_ratio_recompute.py     # rewrites the five JSON files below in place, prints changes
"""
import json
import os

import numpy as np
from scipy import stats

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper_results")
FILES = ["comm_vfl_analysis.json", "fold_level_tests.json", "milk_unsup_analysis.json", "vb_site_faug_analysis.json",
         "ws_par_faug_analysis.json"]
KEYS = {"per_fold", "mean", "sd", "p", "ci95"}


def recompute(o, path, changes):
    if isinstance(o, dict):
        if KEYS <= set(o):
            k = len(o["per_fold"])
            se = o["sd"] * np.sqrt(1.0 / k + 1.0 / (k - 2))
            p_old = o["p"]
            if se > 0:
                o["p"] = float(2 * stats.t.sf(abs(o["mean"]) / se, k - 1))
                h = float(stats.t.ppf(0.975, k - 1) * se)
                o["ci95"] = [o["mean"] - h, o["mean"] + h]
            o["nb_ratio"] = f"1/{k - 2}"
            changes.append((path, p_old, o["p"]))
        for key, v in o.items():
            recompute(v, f"{path}/{key}", changes)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            recompute(v, f"{path}[{i}]", changes)


def main():
    for f in FILES:
        fp = os.path.join(R, f)
        d = json.load(open(fp))
        changes = []
        recompute(d, "", changes)
        if f == "fold_level_tests.json":
            d["test"] = d["test"].replace("1/5+1/4", "1/5+1/3")
        json.dump(d, open(fp, "w"), indent=1)
        for path, a, b in changes:
            if (a < 0.05) != (b < 0.05):
                print(f"{f}{path}: p {a:.4f} -> {b:.4f}  (crosses 0.05)")
        print(f"{f}: {len(changes)} tests")


if __name__ == "__main__":
    main()
