"""Feature-level SplitNN baseline on the WorldStrat IPCC partition.

Same 16 Sentinel views and the same features as the one-shot concatenation
model, but each party trains a 1536 -> 1000 encoder end-to-end instead of using
an identity layer. This is the splitNN-style counterpart of the one-shot model.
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
        f"splitnn_{label}": [
            "+experiment_satellite_features=sentinel_splitnn",
            f"dataset.label_type={label}",
            f"dataset.num_classes={num_classes}",
        ]
        for label, num_classes in [("ipcc", 7), ("sources", 4)]
    }
)
