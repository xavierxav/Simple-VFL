"""How many epochs does the four-logit late-fusion model need?

Runs the IPCC SPOT + Sentinel late-fusion model at 5, 10, 20 and 50 epochs,
five seeds each. Only four logits per party are exchanged, so this measures how
quickly the cheap iterative protocol converges.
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
        f"epochs_{epochs}": [
            "+experiment_satellite_features=spot_and_sentinel",
            "dataset.label_type=ipcc",
            "dataset.num_classes=7",
            f"epochs={epochs}",
        ]
        for epochs in [5, 10, 20, 50]
    }
)
