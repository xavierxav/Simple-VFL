"""Kaggle GPU kernel for WorldStrat Scenario 1 frozen experiments (0 Colab CU):
  1. Stage 32: same-recipe frozen augmented-view extraction & runs (CLIP-B/16 seed 0; CLIP-L/14 seeds 0,1).
  2. Stage 31: frozen communication-efficient VFL baselines (central bottleneck, SplitNN, FedPBCD, C-VFL, Compressed SplitNN).
Results written to /kaggle/working/results, logs to /kaggle/working/logs.  Always exits 0 so outputs are preserved.
"""

import glob
import json
import os
import subprocess
import sys
import time

BR = "claude/simple-vfl-paper-publication-qx73nw"
PIN_SHA = "a478d738de490b0c1f72245aaaee425a42198570"  # Pinned to verified commit SHA
REPO = "/tmp/repo"
OUT, LOGS = "/kaggle/working/results", "/kaggle/working/logs"
LIMIT_H = 11.0
for d in (OUT, LOGS):
    os.makedirs(d, exist_ok=True)
T0 = time.time()


def _atomic_json(path, obj):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def run(cmd, **kw):
    kw.setdefault("check", True)
    print(f"[{time.time() - T0:.0f}s] +", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    return subprocess.run(cmd, **kw)


if not os.path.isdir(os.path.join(REPO, ".git")):
    run(["git", "clone", "-q", "--branch", BR, "https://github.com/xavierxav/Simple-VFL.git", REPO])
if PIN_SHA:
    run(["git", "-C", REPO, "checkout", "-q", PIN_SHA])
print("HEAD:", run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(), flush=True)
run([sys.executable, "-m", "pip", "install", "-q", "peft"])
run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
run("nvidia-smi --query-gpu=name,memory.total --format=csv; df -h /tmp /kaggle/working | tail -2", shell=True)

WS3 = "/tmp/ws3"
os.makedirs(WS3, exist_ok=True)
for name in ["spot448.npy", "s2_0.npy", "s2_1.npy", "spot_seen.npy", "s2_0_seen.npy", "s2_1_seen.npy", "spot_stretch.npz"]:
    src = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    assert src, f"missing input {name}"
    dst = os.path.join(WS3, name)
    if os.path.lexists(dst):
        os.unlink(dst)
    os.symlink(src[0], dst)

CWD = os.path.join(REPO, "paper_experiments")
ENV = dict(os.environ, PE_OUT=OUT, PE_WS3=WS3, PYTHONUNBUFFERED="1")
run([sys.executable, "-c", "import s28_ws_parity as s; s.Data()"], cwd=CWD, env=ENV)

tasks = [
    ("ws_faug_extract_b", [sys.executable, "-u", "s32_frozen_aug_split.py", "ws-extract", "--encoders", "clip_b16", "--aug-seeds", "0"]),
    ("ws_faug_extract_l", [sys.executable, "-u", "s32_frozen_aug_split.py", "ws-extract", "--encoders", "clip_l14", "--aug-seeds", "0,1"]),
    ("ws_faug_run", [sys.executable, "-u", "s32_frozen_aug_split.py", "ws-run", "--folds", "0,1,2,3,4"]),
    ("ws_comm_frozen", [sys.executable, "-u", "s31_comm_vfl.py", "frozen-ws", "--folds", "0,1,2,3,4"]),
]
status = {"commit": run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(), "tasks": {}}
for tname, cmd in tasks:
    rem_s = LIMIT_H * 3600.0 - (time.time() - T0)
    if rem_s <= 60:
        status["tasks"][tname] = f"skipped (wall-clock {(time.time() - T0) / 3600.0:.2f}h >= {LIMIT_H}h)"
        print(f"[{time.time() - T0:.0f}s] {tname}: {status['tasks'][tname]}", flush=True)
        _atomic_json(os.path.join(LOGS, "status.json"), status)
        continue
    t = time.time()
    try:
        with open(os.path.join(LOGS, f"{tname}.log"), "w") as fh:
            code = subprocess.run(cmd, cwd=CWD, env=ENV, stdout=fh, stderr=subprocess.STDOUT, timeout=int(rem_s)).returncode
        status["tasks"][tname] = f"exit {code} in {time.time() - t:.0f}s"
    except subprocess.TimeoutExpired:
        status["tasks"][tname] = f"timeout after {time.time() - t:.0f}s"
    except Exception as e:  # noqa: BLE001
        status["tasks"][tname] = f"driver error {e!r}"
    print(f"[{time.time() - T0:.0f}s] {tname}: {status['tasks'][tname]}", flush=True)
    _atomic_json(os.path.join(LOGS, "status.json"), status)

expected = [
    f"ws_par_faug_{tag}_f{f}_{ext}".replace("_json", ".json")
    for tag in ("clip_b16", "clip_l14", "clip_l14_s1")
    for f in range(5)
    for ext in ("json", "probs.npz")
] + ["comm_frozen_ws.json", "comm_frozen_ws_probs.npz"]
present = sorted(os.listdir(OUT))
missing = [f for f in expected if f not in present]
incomplete = []
for f in expected:
    if not f.endswith(".json") or f in missing:
        continue
    try:
        d = json.load(open(os.path.join(OUT, f)))
        if f == "comm_frozen_ws.json":
            ms = d.get("methods", {})
            if len(ms) < 14 or any(len(v.get("folds", {})) < 5 or "summary" not in v for v in ms.values()):
                incomplete.append(f)
        elif not d.get("done"):
            incomplete.append(f)
    except (OSError, ValueError):
        incomplete.append(f)
status["inventory"] = {"expected_count": len(expected), "present_count": len(present), "missing": missing, "incomplete_jsons": incomplete}
_atomic_json(os.path.join(LOGS, "status.json"), status)
print("RESULTS:", len(present), "missing:", missing, "incomplete:", incomplete, flush=True)
sys.exit(0)
