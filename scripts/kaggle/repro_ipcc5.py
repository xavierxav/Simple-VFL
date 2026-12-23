"""IPCC + simplified-IPCC benchmark on a Kaggle GPU (4 settings x 5 seeds each)."""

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
        f"{label}_{config}": [
            f"+experiment_satellite_features={config}",
            f"dataset.label_type={label}",
            f"dataset.num_classes={num_classes}",
        ]
        for label, num_classes in [("ipcc", 7), ("simplified_ipcc", 4)]
        for config in ["sentinel", "sentinel_horizontal", "spot", "spot_and_sentinel"]
    }
)
