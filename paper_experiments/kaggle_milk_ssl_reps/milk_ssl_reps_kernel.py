"""Kaggle GPU kernel: two extra adaptation seeds (reps 1 and 2) of unanchored local SimCLR on MILK10k (s33).
  1. Prepares MILK10k in /tmp/milk.
  2. GPU 0 adapts the clinical party, GPU 1 the dermoscopic party: simclr_plain, inductive, 5 folds, reps 1 then 2.
  3. Merges adapt logs, runs eval-heads for each rep, and the fixed-weight late fusion of rep 0 from the repo's probs.
Results in /kaggle/working/results, logs in /kaggle/working/logs (status.json). Always exits 0.
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import time

BR = "claude/simple-vfl-paper-publication-qx73nw"
PIN_SHA = "cad656fa9d9c880f8216e0a45d296b786837f4f1"
REPO = "/tmp/repo"
OUT, LOGS = "/kaggle/working/results", "/kaggle/working/logs"
MILK = "/tmp/milk"
LIMIT_H = 11.2
RESERVE_S = 1500  # kept for eval-heads after adaptation
REPS = (1, 2)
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


status = {"tasks": {}}


def save():
    _atomic_json(os.path.join(LOGS, "status.json"), status)


try:
    if not os.path.isdir(os.path.join(REPO, ".git")):
        run(["git", "clone", "-q", "--branch", BR, "https://github.com/xavierxav/Simple-VFL.git", REPO])
    run(["git", "-C", REPO, "checkout", "-q", PIN_SHA])
    status["commit"] = run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    run([sys.executable, "-m", "pip", "install", "-q", "peft"])
    run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    gpu_info = run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
    n_gpus = max(1, len([ln for ln in gpu_info.splitlines() if ln.strip()]))
    status["n_gpus"] = n_gpus
    save()

    CWD = os.path.join(REPO, "paper_experiments")
    ENV = dict(os.environ, PE_OUT=OUT, PE_MILK=MILK, PYTHONUNBUFFERED="1")

    t = time.time()
    with open(os.path.join(LOGS, "prepare.log"), "w") as fh:
        rc = subprocess.run([sys.executable, "-u", "s11_milk10k.py", "prepare"], cwd=CWD, env=ENV, stdout=fh, stderr=subprocess.STDOUT).returncode
    status["tasks"]["prepare"] = f"exit {rc} in {time.time() - t:.0f}s"
    save()
    if rc != 0:
        raise RuntimeError("prepare failed")
    for zp in glob.glob(os.path.join(MILK, "*.zip")):
        os.remove(zp)
    for d in glob.glob(os.path.join(MILK, "*")):
        if os.path.isdir(d) and os.path.basename(d) != "unsup_cache":
            shutil.rmtree(d, ignore_errors=True)

    def worker(gpu_id, parties):
        env = dict(ENV, CUDA_VISIBLE_DEVICES=str(gpu_id))
        script = "set -e; " + " ".join(
            f"PE_SSL_REP={r} python3 -u s33_milk_unsup_adapt.py inductive --methods simclr_plain --folds 0,1,2,3,4 --parties {parties};"
            for r in REPS
        )
        fh = open(os.path.join(LOGS, f"adapt_gpu{gpu_id}.log"), "w")
        return subprocess.Popen(["bash", "-c", script], cwd=CWD, env=env, stdout=fh, stderr=subprocess.STDOUT), fh

    jobs = [("gpu0", *worker(0, "clin")), ("gpu1", *worker(1, "derm"))] if n_gpus >= 2 else [("gpu0", *worker(0, "clin,derm"))]
    t = time.time()
    deadline = T0 + LIMIT_H * 3600.0 - RESERVE_S
    for name, proc, fh in jobs:
        try:
            code = proc.wait(timeout=max(30, int(deadline - time.time())))
            status["tasks"][f"adapt_{name}"] = f"exit {code} in {time.time() - t:.0f}s"
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
            status["tasks"][f"adapt_{name}"] = f"timeout after {time.time() - t:.0f}s"
        finally:
            fh.close()
        save()

    for r in REPS:
        merged = {}
        for pp in glob.glob(os.path.join(OUT, f"milk_unsup_inductive_adapt_logs_rep{r}_*.json")):
            merged.update(json.load(open(pp)))
            os.remove(pp)
        if merged:
            _atomic_json(os.path.join(OUT, f"milk_unsup_inductive_adapt_logs_rep{r}.json"), merged)

    for r in REPS:
        t = time.time()
        with open(os.path.join(LOGS, f"eval_heads_rep{r}.log"), "w") as fh:
            code = subprocess.run([sys.executable, "-u", "s33_milk_unsup_adapt.py", "eval-heads"], cwd=CWD, env=dict(ENV, PE_SSL_REP=str(r)), stdout=fh, stderr=subprocess.STDOUT).returncode
        status["tasks"][f"eval_heads_rep{r}"] = f"exit {code} in {time.time() - t:.0f}s"
        save()

    t = time.time()
    with open(os.path.join(LOGS, "fixed_weight_rep0.log"), "w") as fh:
        code = subprocess.run(
            [sys.executable, "-u", "s33_milk_unsup_adapt.py", "fixed-weight", os.path.join(REPO, "paper_results", "milk_unsup_inductive_probs.npz")],
            cwd=CWD, env=ENV, stdout=fh, stderr=subprocess.STDOUT,
        ).returncode
    status["tasks"]["fixed_weight_rep0"] = f"exit {code} in {time.time() - t:.0f}s"

    for f in glob.glob(os.path.join(OUT, "milk_unsup_transductive_rep*")):
        os.remove(f)
    status["present"] = sorted(os.listdir(OUT))
    done = []
    for r in REPS:
        try:
            d = json.load(open(os.path.join(OUT, f"milk_unsup_inductive_rep{r}.json")))
            if d["methods"]["simclr_plain"]["clin+derm|8view|late"]["n"] == 5:
                done.append(r)
        except (OSError, ValueError, KeyError):
            pass
    status["reps_complete"] = done
except Exception as e:  # noqa: BLE001
    status["error"] = repr(e)
save()
print("STATUS:", json.dumps(status), flush=True)
sys.exit(0)
