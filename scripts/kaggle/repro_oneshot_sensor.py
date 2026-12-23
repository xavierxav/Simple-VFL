"""One-shot two-sensor VFL on a Kaggle T4: SPOT + averaged Sentinel embedding.

Each party uploads one 1536-d feature per sample (the Sentinel party averages its
16 revisits locally), then the coordinator trains a 2x1000 -> 4/7 head. This is
the two-party, single-upload counterpart of the late-fusion model.
"""

import os
import subprocess
import sys

REPO = "/kaggle/working/Simple-VFL"
if not os.path.isdir(REPO):
    url = "https://github.com/xavierxav/Simple-VFL.git"
    subprocess.run(["git", "clone", "--depth", "1", "--branch", "main", url, REPO], check=True)
print(subprocess.run(["git", "-C", REPO, "log", "--oneline", "-1"], capture_output=True, text=True).stdout, flush=True)
sys.path.insert(0, os.path.join(REPO, "scripts", "kaggle"))
from sweeps import install_dependencies, prepare_worldstrat_features, run_sweeps  # noqa: E402

install_dependencies()
prepare_worldstrat_features()
run_sweeps(
    {
        f"oneshot_sensor_{label}": [
            "+experiment_satellite_features=spot_and_sentinel_mean_embedding",
            f"dataset.label_type={label}",
            f"dataset.num_classes={num_classes}",
        ]
        for label, num_classes in [("ipcc", 7), ("simplified_ipcc", 4), ("sources", 4)]
    }
)
