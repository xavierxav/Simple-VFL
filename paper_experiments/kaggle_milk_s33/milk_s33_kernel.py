"""Kaggle GPU kernel for Stage 33 MILK10k unsupervised local adaptation (0 Colab CU):
  1. Prepares MILK10k in /tmp/milk.
  2. Runs s33 inductive (simclr_anchored, simclr_plain; 5 folds) & transductive (simclr_anchored)
     in parallel across 2 GPUs (--parties clin on GPU 0, --parties derm on GPU 1) when 2 GPUs exist.
  3. Merges adapt logs and runs s33 eval-heads.
Results written to /kaggle/working/results, logs to /kaggle/working/logs. Always exits 0.
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import time

BR = "claude/simple-vfl-paper-publication-qx73nw"
PIN_SHA = "2ea7508f49af7cb2911f10bc234f74c058edaa3f"
REPO = "/tmp/repo"
OUT, LOGS = "/kaggle/working/results", "/kaggle/working/logs"
MILK = "/tmp/milk"
LIMIT_H = 10.8
for d in (OUT, LOGS, MILK):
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
gpu_info = run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
print("GPUs:\n" + gpu_info, flush=True)
n_gpus = max(1, len([ln for ln in gpu_info.splitlines() if ln.strip()]))
run("df -h /tmp /kaggle/working | tail -2", shell=True)

CWD = os.path.join(REPO, "paper_experiments")
ENV = dict(os.environ, PE_OUT=OUT, PE_MILK=MILK, PYTHONUNBUFFERED="1")
status = {"commit": run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(), "n_gpus": n_gpus, "tasks": {}}

t = time.time()
with open(os.path.join(LOGS, "prepare.log"), "w") as fh:
    rc = subprocess.run([sys.executable, "-u", "s11_milk10k.py", "prepare"], cwd=CWD, env=ENV, stdout=fh, stderr=subprocess.STDOUT).returncode
status["tasks"]["prepare"] = f"exit {rc} in {time.time() - t:.0f}s"
for zp in glob.glob(os.path.join(MILK, "*.zip")):
    os.remove(zp)
for d in glob.glob(os.path.join(MILK, "*")):
    if os.path.isdir(d) and os.path.basename(d) != "unsup_cache":
        shutil.rmtree(d, ignore_errors=True)
_atomic_json(os.path.join(LOGS, "status.json"), status)


def run_party_worker(gpu_id, party):
    env = dict(ENV, CUDA_VISIBLE_DEVICES=str(gpu_id))
    rem_s = max(60, int(LIMIT_H * 3600.0 - (time.time() - T0)))
    script = (
        f"set -e; "
        f"python3 -u s33_milk_unsup_adapt.py inductive --methods simclr_anchored,simclr_plain --folds 0,1,2,3,4 --parties {party}; "
        f"python3 -u s33_milk_unsup_adapt.py transductive --methods simclr_anchored --parties {party}"
    )
    log_p = os.path.join(LOGS, f"adapt_{party}.log")
    fh = open(log_p, "w")
    p = subprocess.Popen(["bash", "-c", script], cwd=CWD, env=env, stdout=fh, stderr=subprocess.STDOUT)
    return p, fh, rem_s


if n_gpus >= 2:
    t = time.time()
    p0, f0, r0 = run_party_worker(0, "clin")
    p1, f1, r1 = run_party_worker(1, "derm")
    deadline = T0 + LIMIT_H * 3600.0
    for pname, proc, fh in [("clin", p0, f0), ("derm", p1, f1)]:
        rem = max(30, int(deadline - time.time()))
        try:
            code = proc.wait(timeout=rem)
            status["tasks"][f"adapt_{pname}"] = f"exit {code} in {time.time() - t:.0f}s"
        except subprocess.TimeoutExpired:
            proc.terminate()
            status["tasks"][f"adapt_{pname}"] = f"timeout after {time.time() - t:.0f}s"
        finally:
            fh.close()
        _atomic_json(os.path.join(LOGS, "status.json"), status)
else:
    for stage, extra in [
        ("inductive", ["--methods", "simclr_anchored,simclr_plain", "--folds", "0,1,2,3,4"]),
        ("transductive", ["--methods", "simclr_anchored"]),
    ]:
        rem = max(60, int(LIMIT_H * 3600.0 - (time.time() - T0)))
        t = time.time()
        try:
            with open(os.path.join(LOGS, f"adapt_{stage}.log"), "w") as fh:
                code = subprocess.run([sys.executable, "-u", "s33_milk_unsup_adapt.py", stage, *extra], cwd=CWD, env=ENV, stdout=fh, stderr=subprocess.STDOUT, timeout=rem).returncode
            status["tasks"][f"adapt_{stage}"] = f"exit {code} in {time.time() - t:.0f}s"
        except subprocess.TimeoutExpired:
            status["tasks"][f"adapt_{stage}"] = f"timeout after {time.time() - t:.0f}s"
        _atomic_json(os.path.join(LOGS, "status.json"), status)

# Merge per-party adapt logs into canonical milk_unsup_{regime}_adapt_logs.json
for reg in ("inductive", "transductive"):
    merged = {}
    for p in ("clin", "derm"):
        pp = os.path.join(OUT, f"milk_unsup_{reg}_adapt_logs_{p}.json")
        if os.path.exists(pp):
            merged.update(json.load(open(pp)))
            os.remove(pp)
    if merged:
        cp = os.path.join(OUT, f"milk_unsup_{reg}_adapt_logs.json")
        if os.path.exists(cp):
            old = json.load(open(cp))
            old.update(merged)
            merged = old
        _atomic_json(cp, merged)

rem = max(60, int(LIMIT_H * 3600.0 - (time.time() - T0)))
t = time.time()
try:
    with open(os.path.join(LOGS, "eval_heads.log"), "w") as fh:
        code = subprocess.run([sys.executable, "-u", "s33_milk_unsup_adapt.py", "eval-heads"], cwd=CWD, env=ENV, stdout=fh, stderr=subprocess.STDOUT, timeout=rem).returncode
    status["tasks"]["eval_heads"] = f"exit {code} in {time.time() - t:.0f}s"
except subprocess.TimeoutExpired:
    status["tasks"]["eval_heads"] = f"timeout after {time.time() - t:.0f}s"

expected = [
    "milk_unsup_inductive.json",
    "milk_unsup_inductive_probs.npz",
    "milk_unsup_transductive.json",
    "milk_unsup_transductive_probs.npz",
    "milk_unsup_inductive_adapt_logs.json",
    "milk_unsup_transductive_adapt_logs.json",
]
present = sorted(os.listdir(OUT))
missing = [f for f in expected if f not in present]
incomplete = []
try:
    di = json.load(open(os.path.join(OUT, "milk_unsup_inductive.json")))
    for m in ("simclr_anchored", "simclr_plain"):
        if len(di.get("methods", {}).get(m, {}).get("folds", {})) < 5:
            incomplete.append(f"milk_unsup_inductive.json:{m}")
except (OSError, ValueError):
    incomplete.append("milk_unsup_inductive.json")
try:
    dt = json.load(open(os.path.join(OUT, "milk_unsup_transductive.json")))
    if len(dt.get("methods", {}).get("simclr_anchored", {}).get("folds", {})) < 5:
        incomplete.append("milk_unsup_transductive.json:simclr_anchored")
except (OSError, ValueError):
    incomplete.append("milk_unsup_transductive.json")

status["inventory"] = {"expected_count": len(expected), "present_count": len(present), "missing": missing, "incomplete_jsons": incomplete}
_atomic_json(os.path.join(LOGS, "status.json"), status)
print("RESULTS:", len(present), "missing:", missing, "incomplete:", incomplete, flush=True)
sys.exit(0)
