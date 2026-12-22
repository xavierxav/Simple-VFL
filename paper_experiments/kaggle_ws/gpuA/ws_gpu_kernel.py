"""Kaggle T4 x2 kernel: stage 28 runs on the packed WorldStrat arrays (kernel outputs of simple-vfl-ws-pack0/1).
PLAN A: GPU 0 frozen features -> one-upload heads -> SplitNN (VB recipe) folds 0-2; GPU 1 CLIP-B LoRA split folds 0-4 ->
SplitNN fold 3.  PLAN C: CLIP-B LoRA split folds 0-2 (GPU 0) and 3-4 (GPU 1).  PLAN B: GPU 0 ResNet-18 scratch split folds 0-4 -> SplitNN fold 4; GPU 1 ImageNet ResNet-18 split folds
0-4 -> FedOnce NAT -> FedOnce SimCLR.  Results and logs in /kaggle/working (features too, plan A)."""

import glob
import os
import shutil
import subprocess
import sys
import time

PLAN = os.environ.get("WS_PLAN", "A")
BR = "claude/simple-vfl-paper-publication-qx73nw"
REPO, WS3 = "/tmp/repo", "/tmp/ws3"
OUT, LOGS = "/kaggle/working/results", "/kaggle/working/logs"
for d in (OUT, LOGS, WS3):
    os.makedirs(d, exist_ok=True)
T0 = time.time()


def run(cmd, **kw):
    kw.setdefault("check", True)
    print(f"[{time.time() - T0:.0f}s] +", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    return subprocess.run(cmd, **kw)


run(["git", "clone", "-q", "--depth", "1", "--branch", BR, "https://github.com/xavierxav/Simple-VFL.git", REPO])
print(run(["git", "-C", REPO, "log", "--oneline", "-1"], capture_output=True, text=True).stdout, flush=True)
run([sys.executable, "-m", "pip", "install", "-q", "peft"])
run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)  # peft refuses Kaggle's old torchao; not needed
run("nvidia-smi --query-gpu=name,memory.total --format=csv; free -g | head -2; df -h /tmp | tail -1", shell=True)
need = ["spot448.npy", "s2_0.npy", "s2_1.npy", "spot_seen.npy", "s2_0_seen.npy", "s2_1_seen.npy", "spot_stretch.npz"]
for name in need:
    src = [p for p in glob.glob(f"/kaggle/input/**/{name}", recursive=True)]
    assert src, f"missing input {name}"
    t = time.time()
    shutil.copy(src[0], os.path.join(WS3, name))
    print(f"copied {src[0]} ({os.path.getsize(src[0]) / 1e9:.2f} GB, {time.time() - t:.0f}s)", flush=True)
import numpy as np  # noqa: E402

print("seen: SPOT", int(np.load(f"{WS3}/spot_seen.npy").sum()), "S2", [int(np.load(f"{WS3}/s2_{h}_seen.npy").sum()) for h in (0, 1)], flush=True)
CWD = os.path.join(REPO, "paper_experiments")
ENV = dict(os.environ, PE_WS3=WS3, PE_OUT=OUT, PYTHONUNBUFFERED="1")
run([sys.executable, "-c", "import s28_ws_parity as s; s.Data()"], cwd=CWD, env=ENV)  # band statistics, once
S28 = "s28_ws_parity.py"
F5 = ["--folds", "0,1,2,3,4"]
if PLAN == "A":
    plans = {0: [("feats", ["feats"]), ("onepass", ["onepass"]), ("vb_012", ["split", "--recipe", "vb", "--folds", "0,1,2"])],
             1: [("lora", ["split", "--recipe", "clipb_lora"] + F5), ("vb_3", ["split", "--recipe", "vb", "--folds", "3"])]}
elif PLAN == "C":  # rerun of the LoRA split alone (plan A's failed on Kaggle's torchao)
    plans = {0: [("lora_012", ["split", "--recipe", "clipb_lora", "--folds", "0,1,2"])],
             1: [("lora_34", ["split", "--recipe", "clipb_lora", "--folds", "3,4"])]}
else:
    plans = {0: [("r18", ["split", "--recipe", "r18"] + F5), ("vb_4", ["split", "--recipe", "vb", "--folds", "4"])],
             1: [("r18in", ["split", "--recipe", "r18in"] + F5), ("fedonce_nat", ["fedonce", "--method", "nat"]),
                 ("fedonce_simclr", ["fedonce", "--method", "simclr"])]}
import torch  # noqa: E402

n_gpu = torch.cuda.device_count()
print("GPUs:", n_gpu, flush=True)
if n_gpu < 2:
    plans = {0: plans[0] + plans[1]}


def chain(stages, gpu):
    cmd = " ; ".join(f"{sys.executable} -u {S28} {' '.join(a)} > {LOGS}/{n}.log 2>&1 || echo FAILED {n} >> {LOGS}/failed.txt" for n, a in stages)
    return subprocess.Popen(["bash", "-c", cmd], cwd=CWD, env=dict(ENV, CUDA_VISIBLE_DEVICES=str(gpu)))


procs = [chain(st, g) for g, st in plans.items()]
while any(q.poll() is None for q in procs):
    time.sleep(300)
    for lg in sorted(glob.glob(os.path.join(LOGS, "*.log"))):
        lines = open(lg, errors="ignore").read().strip().splitlines()
        print(f"[{time.time() - T0:.0f}s] {os.path.basename(lg)}: {lines[-1][:160] if lines else ''}", flush=True)
if PLAN == "A":
    os.makedirs("/kaggle/working/features", exist_ok=True)
    for p in glob.glob(f"{WS3}/f_*") + glob.glob(f"{WS3}/band_stats.npz"):
        shutil.copy(p, "/kaggle/working/features/")
failed = open(f"{LOGS}/failed.txt").read() if os.path.exists(f"{LOGS}/failed.txt") else ""
print(("ALL DONE" if not failed else "FAILED: " + failed) + f" in {time.time() - T0:.0f}s", flush=True)
sys.exit(1 if failed else 0)
