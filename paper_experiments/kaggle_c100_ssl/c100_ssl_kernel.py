"""Kaggle GPU kernel for stage 35: local SimCLR adaptation of CLIP-B/16 by each CIFAR-100 quadrant party, then one upload.
  1. Download CIFAR-100 once.
  2. Adapt the four parties in parallel on 2x T4 (GPU0: q3 then q0; GPU1: q1 then q2), each on its own training quadrants.
  3. Train stage-34 one-upload heads (seeds 0,1,2) on the adapted features and run the pre-specified analysis.
Results in /kaggle/working/results, logs in /kaggle/working/logs (status.json). Always exits 0.
"""

import json
import os
import shutil
import subprocess
import sys
import time

BR = "claude/simple-vfl-paper-publication-qx73nw"
PIN_SHA = "ced4ba803a1c3d28dc3e54c576c4d570e6d4cc72"
REPO = "/tmp/repo"
OUT, LOGS = "/kaggle/working/results", "/kaggle/working/logs"
CACHE = "/kaggle/working/ssl_cache"  # adapted features survive the session (not matched by the download pattern)
CLASSIC = "/tmp/classic"
LIMIT_H = 10.8
RESERVE_S = 1200  # kept for the heads and the analysis
for d in (OUT, LOGS, CLASSIC, CACHE):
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


def remaining():
    return max(60, int(LIMIT_H * 3600.0 - (time.time() - T0)))


if not os.path.isdir(os.path.join(REPO, ".git")):
    run(["git", "clone", "-q", "--branch", BR, "https://github.com/xavierxav/Simple-VFL.git", REPO])
run(["git", "-C", REPO, "checkout", "-q", PIN_SHA])
run([sys.executable, "-m", "pip", "install", "-q", "peft"])
run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
gpu_info = run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
print("GPUs:\n" + gpu_info, flush=True)
n_gpus = max(1, len([ln for ln in gpu_info.splitlines() if ln.strip()]))

CWD = os.path.join(REPO, "paper_experiments")
ENV = dict(os.environ, PE_OUT=OUT, PE_CLASSIC=CLASSIC, PE_SSL_CACHE=CACHE, PYTHONUNBUFFERED="1")
status = {"commit": run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(), "n_gpus": n_gpus, "tasks": {}}


def finish(reason=None):
    if reason:
        status["aborted"] = reason
    status["present"] = sorted(os.listdir(OUT))
    status["cache"] = sorted(os.listdir(CACHE))
    _atomic_json(os.path.join(LOGS, "status.json"), status)
    print("STATUS:", json.dumps(status), flush=True)
    sys.exit(0)


def task(name, args, env=None):
    t, code = time.time(), None
    try:
        with open(os.path.join(LOGS, f"{name}.log"), "w") as fh:
            code = subprocess.run([sys.executable, "-u", *args], cwd=CWD, env=env or ENV, stdout=fh, stderr=subprocess.STDOUT, timeout=remaining()).returncode
        status["tasks"][name] = f"exit {code} in {time.time() - t:.0f}s"
    except subprocess.TimeoutExpired:
        status["tasks"][name] = f"timeout after {time.time() - t:.0f}s"
    _atomic_json(os.path.join(LOGS, "status.json"), status)
    return code == 0


vers = run([sys.executable, "-c", "import torch, transformers, peft; print(torch.__version__, transformers.__version__, peft.__version__)"], capture_output=True, text=True).stdout.strip()
status["versions"] = vers
if not task("download", ["-c", "from s34_cifar100_quadrants import load_quadrants; q, y, n = load_quadrants(); print(q['q3'].shape, n)"]):
    finish("download failed")
if not task("smoke", ["s35_cifar100_local_ssl.py", "smoke"], env=dict(ENV, CUDA_VISIBLE_DEVICES="0")):
    finish("smoke failed")

groups = [("gpu0", "0", "q3,q0"), ("gpu1", "1", "q1,q2")] if n_gpus >= 2 else [("gpu0", "0", "q3,q0,q1,q2")]
t, procs = time.time(), []
for name, dev, parties in groups:
    od = f"/tmp/out_{name}"
    os.makedirs(od, exist_ok=True)
    fh = open(os.path.join(LOGS, f"adapt_{name}.log"), "w")
    pr = subprocess.Popen([sys.executable, "-u", "s35_cifar100_local_ssl.py", "adapt", "--parties", parties], cwd=CWD,
                          env=dict(ENV, CUDA_VISIBLE_DEVICES=dev, PE_OUT=od), stdout=fh, stderr=subprocess.STDOUT)
    procs.append((name, od, pr, fh))
diags = {}
for name, od, pr, fh in procs:
    try:
        code = pr.wait(timeout=max(30, int(T0 + LIMIT_H * 3600.0 - RESERVE_S - time.time())))
        status["tasks"][f"adapt_{name}"] = f"exit {code} in {time.time() - t:.0f}s"
    except subprocess.TimeoutExpired:
        pr.terminate()
        try:
            pr.wait(timeout=60)
        except subprocess.TimeoutExpired:
            pr.kill()
            pr.wait()
        status["tasks"][f"adapt_{name}"] = f"timeout after {time.time() - t:.0f}s"
    finally:
        fh.close()
    dp = os.path.join(od, "cifar100_ssl_adapt_logs.json")
    if os.path.exists(dp):
        diags.update(json.load(open(dp)))
_atomic_json(os.path.join(OUT, "cifar100_ssl_adapt_logs.json"), diags)
_atomic_json(os.path.join(LOGS, "status.json"), status)

if sorted(diags) != ["q0", "q1", "q2", "q3"] or not all(v.startswith("exit 0") for k, v in status["tasks"].items() if k.startswith("adapt_")):
    finish("adaptation incomplete")
if not task("heads", ["s35_cifar100_local_ssl.py", "heads", "--seeds", "0,1,2"], env=dict(ENV, CUDA_VISIBLE_DEVICES="0")):
    finish("heads failed")
ref = os.path.join(OUT, "cifar100_comp_analysis.json")
shutil.copy2(os.path.join(REPO, "paper_results", "cifar100_comp_analysis.json"), ref)
task("analysis", ["s35_cifar100_local_ssl.py", "analysis", OUT])
os.remove(ref)
finish()
