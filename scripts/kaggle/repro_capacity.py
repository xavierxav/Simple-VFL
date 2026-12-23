"""Capacity-matched one-view control for the 16-view Sentinel experiment.

One random Sentinel view per sample, but the central head is widened to 15,932
hidden units so it has ~24.58M parameters, matching the 16-view model's
(24,576 -> 1000 -> 4) head. Runs on sources and IPCC.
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
        f"capacity_1view_{label}": [
            "+experiment_satellite_features=sentinel_horizontal_capacity",
            f"dataset.label_type={label}",
            f"dataset.num_classes={num_classes}",
        ]
        for label, num_classes in [("sources", 4), ("ipcc", 7)]
    }
)
