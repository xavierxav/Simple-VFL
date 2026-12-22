"""Kaggle T4 kernel: MILK10k on demographic-grouped folds (PE_MILK_GROUPS=demo, s11.demo_groups), a sensitivity check
for lesions of one patient (MILK10k publishes no patient identifier).

prepare (s11) -> GPU 0: frozen features (DINOv2-g, DINOv2-B) -> one-upload heads -> split learning with ResNet-18
(ImageNet, then scratch; s11 recipe);  GPU 1: logged DINOv2-B LoRA split learning (s27 split, all folds).
Version 2 (MILK_DEMO_PART=lora, the default) runs the LoRA split (GPU 0; version 1 failed on torchao) and FedOnce NAT and
SimCLR on the lesion folds, then on the demographic folds (GPU 1).
Results: milk_heads_demo.json, milk_split_demo.json, milk_rounds_split_demo.json (+ probabilities) in /kaggle/working.
"""

import glob
import os
import subprocess
import sys
import time

BR = "claude/simple-vfl-paper-publication-qx73nw"
REPO = "/tmp/repo"
OUT = "/kaggle/working/results"
LOGS = "/kaggle/working/logs"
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
run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)  # peft refuses Kaggle's old torchao; not needed
run("nvidia-smi --query-gpu=name,memory.total --format=csv; free -g | head -2; df -h /tmp | tail -1", shell=True)

CWD = os.path.join(REPO, "paper_experiments")
ENV = dict(os.environ, PE_MILK="/tmp/milk", PE_OUT=OUT, PE_MILK_GROUPS="demo", PE_MILK_SPLIT_OUT="milk_split_demo", PYTHONUNBUFFERED="1")
S11, S27 = "s11_milk10k.py", "s27_milk_rounds.py"
with open(os.path.join(LOGS, "prepare.log"), "w") as f:
    assert subprocess.run([sys.executable, "-u", S11, "prepare"], cwd=CWD, env=ENV, stdout=f, stderr=subprocess.STDOUT).returncode == 0, "prepare failed"
print(f"[{time.time() - T0:.0f}s] prepared", flush=True)

import torch  # noqa: E402

n_gpu = torch.cuda.device_count()
print("GPUs:", n_gpu, [torch.cuda.get_device_name(i) for i in range(n_gpu)], flush=True)


def chain(name, stages, gpu):
    cmd = " && ".join(f"{sys.executable} -u {s} {' '.join(a)} > {LOGS}/{n}.log 2>&1" for n, s, a in stages)
    return subprocess.Popen(["bash", "-c", cmd], cwd=CWD, env=dict(ENV, CUDA_VISIBLE_DEVICES=str(gpu)))


A = [("features", S11, ["features", "--encoders", "dinov2_g,dinov2_b"]), ("heads", S11, ["heads", "--encoders", "dinov2_g,dinov2_b"]),
     ("split_resnet", S11, ["split", "--kinds", "resnet18_in,resnet18"])]
B = [("lora_split", S27, ["split", "--folds", "0,1,2,3,4"])]
if os.environ.get("MILK_DEMO_PART", "lora") == "lora":  # version 2: heads and ResNet splits came from version 1
    # FedOnce (ResNet-18 trained by each party; NAT then SimCLR) on the lesion folds (main), then on the demographic folds
    # every step is attempted; the chain fails if any step failed
    fed = [f"env -u PE_MILK_GROUPS -u PE_MILK_SPLIT_OUT {sys.executable} -u {S11} fedonce --method nat,simclr > {LOGS}/fedonce_lesion.log 2>&1",
           f"{sys.executable} -u {S11} fedonce --method nat,simclr > {LOGS}/fedonce_demo.log 2>&1"]
    lora = [f"{sys.executable} -u {S27} split --folds 0,1,2,3,4 > {LOGS}/lora_split.log 2>&1"]

    def steps(cmds):
        return "e=0; " + " ".join(f"{c} || {{ e=1; echo FAILED: {c.split('>')[0]}; }};" for c in cmds) + " exit $e"

    jobs = [(steps(lora), 0), (steps(fed), 1)] if n_gpu >= 2 else [(steps(lora + fed), 0)]
    procs = [subprocess.Popen(["bash", "-c", c], cwd=CWD, env=dict(ENV, CUDA_VISIBLE_DEVICES=str(g))) for c, g in jobs]
else:
    procs = [chain("gpu0", A, 0), chain("gpu1", B, 1 if n_gpu >= 2 else 0)] if n_gpu >= 2 else [chain("gpu0", A + B, 0)]
while any(q.poll() is None for q in procs):
    time.sleep(300)
    for lg in sorted(glob.glob(os.path.join(LOGS, "*.log"))):
        lines = open(lg, errors="ignore").read().strip().splitlines()
        print(f"[{time.time() - T0:.0f}s] {os.path.basename(lg)}: {lines[-1][:160] if lines else ''}", flush=True)
codes = [q.returncode for q in procs]
print("exit codes", codes, flush=True)
r = subprocess.run([sys.executable, "-u", S27, "analysis", OUT], cwd=CWD, env=ENV, capture_output=True, text=True)
open(os.path.join(LOGS, "analysis.log"), "w").write(r.stdout + r.stderr)
print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
ok = all(c == 0 for c in codes) and r.returncode == 0
print(("ALL DONE" if ok else "FAILED") + f" in {time.time() - T0:.0f}s", flush=True)
sys.exit(0 if ok else 1)
