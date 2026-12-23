"""Write the fold files of the three natural benchmarks (benchmarks/*.csv) and check them against the paper's results.

    python benchmarks/make_folds.py MILK_DIR

MILK_DIR holds MILK10k_Training_Metadata.csv and MILK10k_Training_GroundTruth.csv, from
https://isic-archive.s3.amazonaws.com/challenges/milk10k/.  VertiBench and WorldStrat folds are read from the files the
experiments used (paper_results/); the MILK10k folds are rebuilt with the rule of paper_experiments/s11_milk10k.py and
checked against the per-fold accuracies stored with the published predictions.  Use scikit-learn 1.6 or 1.7: with 1.10,
StratifiedGroupKFold(shuffle=True) returns other folds for the same input, and the check fails.
"""

import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "paper_results")
CLASSES7 = ["BCC", "NV", "BKL", "SCCKA", "MEL", "AKIEC"]  # the five other diagnoses form class 6, "other"


def vertibench():
    z = np.load(os.path.join(RES, "vb_site_folds.npz"))
    parts = [
        pd.DataFrame(
            {
                "split": s,
                "index": np.arange(len(z[f"fold_{s}"])),
                "fold": z[f"fold_{s}"],
                "site_group": z[f"group_{s}"],
                "site_matched": z[f"matched_{s}"].astype(int),
            }
        )
        for s in ("train", "test")
    ]
    return pd.concat(parts, ignore_index=True)


def worldstrat():
    aoi = pd.read_csv(os.path.join(RES, "ws_aoi.csv"))["AOI"].astype(str)
    site = [re.sub(r"-\d+-\d+$", "", a) if re.match(r"Amnesty|ASMSpotter", a) else a for a in aoi]
    df = pd.DataFrame({"aoi": aoi, "site_group": np.unique(site, return_inverse=True)[1]})
    z = np.load(os.path.join(RES, "ws_sensors_oof_grouped.npz"))
    for task in ("ipcc", "smod", "lccs"):
        fold = np.full(len(df), -1)
        fold[z[f"{task}__sel"]] = z[f"{task}__fold"]
        df[f"fold_{task}"] = fold
    return df


def milk10k(d):
    meta = pd.read_csv(os.path.join(d, "MILK10k_Training_Metadata.csv"))
    gt = pd.read_csv(os.path.join(d, "MILK10k_Training_GroundTruth.csv")).set_index("lesion_id")
    derm = meta["image_type"].str.startswith("derm")
    les = meta.groupby("lesion_id").first()  # sorted by lesion_id, as in stage 11
    les["clinical"] = meta[~derm].set_index("lesion_id")["isic_id"]
    les["dermoscopic"] = meta[derm].set_index("lesion_id")["isic_id"]
    dx = gt.loc[les.index].idxmax(axis=1)
    y = np.array([CLASSES7.index(c) if c in CLASSES7 else 6 for c in dx])
    # a missing value is written as in stage 11, where age is a float
    cols = les[["age_approx", "sex", "skin_tone_class"]].astype(object)
    key = cols.where(cols.notna(), "NA").astype(str).agg("|".join, axis=1)
    demo = np.unique(key.to_numpy(dtype=str), return_inverse=True)[1]
    fold, fold_demo = np.zeros(len(y), int), np.zeros(len(y), int)
    for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(y, y)):
        fold[te] = f
    for f, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(y, y, demo)):
        fold_demo[te] = f
    for name, f in (("", fold), ("_demo", fold_demo)):  # same folds as the experiments?
        z = np.load(os.path.join(RES, f"milk_fedonce_oof_nat{name}.npz"))
        ref = json.load(open(os.path.join(RES, f"milk_fedonce{name}.json")))["nat"]["accs"]
        assert (z["y"] == y).all(), "labels differ"
        acc = [100 * (z["proba"][f == k].argmax(1) == y[f == k]).mean() for k in range(5)]
        assert np.allclose(acc, ref, atol=1e-6), (name, acc, ref)
    print("MILK10k: labels and per-fold accuracies match the published predictions;", demo.max() + 1, "groups")
    return pd.DataFrame(
        {
            "lesion_id": les.index,
            "clinical": les["clinical"].to_numpy(),
            "dermoscopic": les["dermoscopic"].to_numpy(),
            "fold": fold,
            "fold_demographic": fold_demo,
        }
    )


if __name__ == "__main__":
    out = {
        "vertibench_satellite": vertibench(),
        "worldstrat_two_sensors": worldstrat(),
        "milk10k": milk10k(sys.argv[1]),
    }
    for name, df in out.items():
        df.to_csv(os.path.join(HERE, f"{name}.csv"), index=False)
        print(name, df.shape, {c: np.bincount(df[c][df[c] >= 0]).tolist() for c in df if c.startswith("fold")})
