"""Shared part of the repro_*.py kernels: five-seed Hydra sweeps of simple_vfl on a Kaggle GPU.

Each kernel clones the repository, then imports this module from the clone.
"""

import glob
import os
import re
import statistics
import subprocess
import sys

REPO = "/kaggle/working/Simple-VFL"
DATA = "/kaggle/temp/data"
CANDIDATES = [
    "/kaggle/input/simple-vfl-ipcc-data-bin/satellite_dataset.bin",
    "/kaggle/input/datasets/xavierdesprez/simple-vfl-ipcc-data-bin/satellite_dataset.bin",
]
SEEDS = "0,1,2,3,4"
RESULT = re.compile(r"Test accuracy:\s*([0-9.]+),\s*Test AUC:\s*([0-9.]+)")


def install_dependencies():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "hydra-core", "addict"], check=True)


def prepare_worldstrat_features():
    """Extract the feature archive and let the dataset cache every feature file.

    The archive is a single tar in the mounted dataset: one file is copied and extracted locally instead of walking
    70k files on the FUSE mount.
    """
    archive = next((path for path in CANDIDATES if os.path.exists(path)), None)
    if archive is None:
        raise FileNotFoundError(f"feature archive not found in {CANDIDATES}")
    if not os.path.isdir(f"{DATA}/satellite_dataset"):
        os.makedirs(DATA, exist_ok=True)
        print(f"extracting {archive}", flush=True)
        subprocess.run(["tar", "-xf", archive, "-C", DATA], check=True)

    datasets_py = f"{REPO}/simple_vfl/dataset/datasets.py"
    with open(datasets_py, encoding="utf-8") as handle:
        source = handle.read()
    with open(datasets_py, "w", encoding="utf-8") as handle:
        handle.write(source.replace("@lru_cache(maxsize=8192)", "@lru_cache(maxsize=None)"))


def run_sweeps(runs, data_root=DATA):
    """``runs``: name -> Hydra overrides. Runs the five seeds of each one, then prints mean and standard deviation."""
    import torch

    print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        print(torch.cuda.get_device_name(0), flush=True)

    env = dict(os.environ, DATA_ROOT=data_root, PYTHONPATH=REPO, PYTHONUNBUFFERED="1", HYDRA_FULL_ERROR="1")
    for name, overrides in runs.items():
        print(f"\n===== START {name} =====", flush=True)
        command = [sys.executable, "-m", "simple_vfl", "-m", "--config-name=satellite", *overrides]
        command += ["runtime.device=auto", "runtime.num_workers=0"]
        command += [f"hydra.sweep.dir=outputs/sweeps/{name}", f"runtime.seed={SEEDS}"]
        subprocess.run(command, cwd=REPO, env=env, check=True)
        print(f"===== END {name} =====", flush=True)

    print("\n===== RESULTS =====", flush=True)
    for name in runs:
        results = []
        for log_path in glob.glob(f"{REPO}/outputs/sweeps/{name}/**/*.log", recursive=True):
            with open(log_path, encoding="utf-8", errors="ignore") as handle:
                results += [(100 * float(acc), 100 * float(auc)) for acc, auc in RESULT.findall(handle.read())]
        if len(results) != 5:
            raise RuntimeError(f"{name}: expected 5 results, found {len(results)}")
        acc, auc = (f"{statistics.mean(v):.2f} +/- {statistics.pstdev(v):.2f}" for v in zip(*results, strict=True))
        print(f"{name}: n=5 acc={acc} auc={auc}", flush=True)
