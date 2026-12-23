"""The published fold files are the folds of the paper's results, and no group is split across folds."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BENCH, RESULTS = ROOT / "benchmarks", ROOT / "paper_results"


def assert_groups_kept(df: pd.DataFrame, group: str, fold: str) -> None:
    used = df[df[fold] >= 0]
    assert (used.groupby(group)[fold].nunique() == 1).all()
    assert set(used[fold]) == set(range(5))


def test_vertibench_folds() -> None:
    df = pd.read_csv(BENCH / "vertibench_satellite.csv")
    assert len(df) == 3927 and df["site_group"].nunique() == 3463 and (df["site_matched"] == 0).sum() == 78
    assert_groups_kept(df, "site_group", "fold")
    with np.load(RESULTS / "vb_site_frozen_probs.npz") as z:
        assert (z["fold"] == df["fold"]).all()


def test_worldstrat_folds() -> None:
    df = pd.read_csv(BENCH / "worldstrat_two_sensors.csv")
    assert len(df) == 3925 and df["site_group"].nunique() == 3446 and (df["fold_lccs"] >= 0).sum() == 3664
    for task in ("ipcc", "smod", "lccs"):
        assert_groups_kept(df, "site_group", f"fold_{task}")
    with np.load(RESULTS / "ws_par_onepass_probs.npz") as z:
        assert (z["fold"] == df["fold_ipcc"]).all()


def test_milk10k_folds() -> None:
    df = pd.read_csv(BENCH / "milk10k.csv")
    assert len(df) == 5240 and df["lesion_id"].is_unique
    assert df[["clinical", "dermoscopic"]].notna().all().all()
    for fold in ("fold", "fold_demographic"):
        assert set(df[fold]) == set(range(5))
