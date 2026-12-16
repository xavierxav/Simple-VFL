"""Kaggle GPU kernel for WorldStrat Scenario 1 frozen experiments (0 Colab CU):
  1. Stage 32: same-recipe frozen augmented-view extraction & runs (CLIP-B/16 seed 0; CLIP-L/14 seeds 0,1).
  2. Stage 31: frozen communication-efficient VFL baselines (central bottleneck, SplitNN, FedPBCD, C-VFL, Compressed SplitNN).
Results written to /kaggle/working/results, logs to /kaggle/working/logs.  Always exits 0 so outputs are preserved.
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import time

BR = "claude/simple-vfl-paper-publication-qx73nw"
REPO = "/tmp/repo"
OUT, LOGS = "/kaggle/working/results", "/kaggle/working/logs"
for d in (OUT, LOGS):
    os.makedirs(d, exist_ok=True)
T0 = time.time()


def run(cmd, **kw):
    kw.setdefault("check", True)
    print(f"[{time.time() - T0:.0f}s] +", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    return subprocess.run(cmd, **kw)


if not os.path.isdir(os.path.join(REPO, ".git")):
    run(["git", "clone", "-q", "--depth", "1", "--branch", BR, "https://github.com/xavierxav/Simple-VFL.git", REPO])
print(run(["git", "-C", REPO, "log", "--oneline", "-1"], capture_output=True, text=True).stdout, flush=True)
run([sys.executable, "-m", "pip", "install", "-q", "peft"])
run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
run("nvidia-smi --query-gpu=name,memory.total --format=csv; df -h /tmp /kaggle/working | tail -2", shell=True)

WS3 = "/tmp/ws3"
os.makedirs(WS3, exist_ok=True)
for name in ["spot448.npy", "s2_0.npy", "s2_1.npy", "spot_seen.npy", "s2_0_seen.npy", "s2_1_seen.npy", "spot_stretch.npz"]:
    src = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    assert src, f"missing input {name}"
    shutil.copy(src[0], os.path.join(WS3, name))

CWD = os.path.join(REPO, "paper_experiments")
ENV = dict(os.environ, PE_OUT=OUT, PE_WS3=WS3, PYTHONUNBUFFERED="1")
run([sys.executable, "-c", "import s28_ws_parity as s; s.Data()"], cwd=CWD, env=ENV)

tasks = [
    ("ws_faug_extract_b", [sys.executable, "-u", "s32_frozen_aug_split.py", "ws-extract", "--encoders", "clip_b16", "--aug-seeds", "0"]),
    ("ws_faug_extract_l", [sys.executable, "-u", "s32_frozen_aug_split.py", "ws-extract", "--encoders", "clip_l14", "--aug-seeds", "0,1"]),
    ("ws_faug_run", [sys.executable, "-u", "s32_frozen_aug_split.py", "ws-run", "--folds", "0,1,2,3,4"]),
    ("ws_comm_frozen", [sys.executable, "-u", "s31_comm_vfl.py", "frozen-ws", "--folds", "0,1,2,3,4"]),
]
status = {}
for tname, cmd in tasks:
    t = time.time()
    try:
        with open(os.path.join(LOGS, f"{tname}.log"), "w") as fh:
            code = subprocess.run(cmd, cwd=CWD, env=ENV, stdout=fh, stderr=subprocess.STDOUT).returncode
        status[tname] = f"exit {code} in {time.time() - t:.0f}s"
    except Exception as e:  # noqa: BLE001
        status[tname] = f"driver error {e!r}"
    print(f"[{time.time() - T0:.0f}s] {tname}: {status[tname]}", flush=True)
    json.dump(status, open(os.path.join(LOGS, "status.json"), "w"), indent=1)

print("RESULTS:", sorted(os.listdir(OUT)), flush=True)
sys.exit(0)
