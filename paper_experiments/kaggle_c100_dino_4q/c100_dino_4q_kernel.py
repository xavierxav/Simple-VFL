"""Kaggle GPU kernel for Stage 34 CIFAR-100 quadrants DINOv2-B/14 (4q completion, 0 Colab CU):
  Pre-download CIFAR-100 + HF weights in a single process to avoid races.
  Run lora_split|4q seed 1 (GPU 0) and seed 2 (GPU 1) in parallel at selected lr=0.0005.
  Merge caches and finalize cifar100_comp.json / _preds.npz in /kaggle/working/results.
Always exits 0.
"""

import json
import os
import subprocess
import sys
import time
import numpy as np

BR = "claude/simple-vfl-paper-publication-qx73nw"
PIN_SHA = "b64522a"
REPO = "/tmp/repo"
OUT, LOGS = "/kaggle/working/results", "/kaggle/working/logs"
CLASSIC = "/tmp/classic"
LIMIT_H = 11.3
BEST_LR = 0.0005
for d in (OUT, LOGS, CLASSIC):
    os.makedirs(d, exist_ok=True)
T0 = time.time()


def _atomic_json(path, obj):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def _atomic_npz(path, **arrays):
    tmp = f"{path}.tmp{os.getpid()}.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _merge_seed_caches(src_dirs, dst_dir):
    cj = os.path.join(dst_dir, "cifar100_comp_lora_seeds.json")
    cn = os.path.join(dst_dir, "cifar100_comp_lora_seeds_probs.npz")
    sc = json.load(open(cj)) if os.path.exists(cj) else {}
    sp = dict(np.load(cn)) if os.path.exists(cn) else {}
    for sd in src_dirs:
        sj = os.path.join(sd, "cifar100_comp_lora_seeds.json")
        sn = os.path.join(sd, "cifar100_comp_lora_seeds_probs.npz")
        if os.path.exists(sj):
            sc.update(json.load(open(sj)))
        if os.path.exists(sn):
            with np.load(sn) as z:
                for k in z.files:
                    sp[k] = z[k]
    if sc:
        _atomic_json(cj, sc)
    if sp:
        _atomic_npz(cn, **sp)
    return sc, sp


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
ENV = dict(os.environ, PE_OUT=OUT, PE_CLASSIC=CLASSIC, PYTHONUNBUFFERED="1")
ENV.pop("PE_NO_RECOMPUTE", None)
ENV.pop("PE_COMPILE", None)
status = {
    "commit": run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    "n_gpus": n_gpus,
    "tasks": {},
    "selected_lr_dinov2_b": BEST_LR,
}

# Single-process pre-download of CIFAR-100 and HF weights
t = time.time()
run(
    [
        sys.executable,
        "-u",
        "-c",
        "import sys; sys.path.insert(0, '.'); from s34_cifar100_quadrants import load_quadrants; load_quadrants(); from pe_encoders import HF; from transformers import AutoModel; AutoModel.from_pretrained(HF['dinov2_b'])",
    ],
    cwd=CWD,
    env=ENV,
)
status["tasks"]["predownload"] = f"exit 0 in {time.time() - t:.0f}s"
_atomic_json(os.path.join(LOGS, "status.json"), status)

t = time.time()
if n_gpus >= 2:
    d_s1, d_s2 = "/tmp/out_s1", "/tmp/out_s2"
    for d in (d_s1, d_s2):
        os.makedirs(d, exist_ok=True)
    f1 = open(os.path.join(LOGS, "lora_4q_s1.log"), "w")
    f2 = open(os.path.join(LOGS, "lora_4q_s2.log"), "w")
    p1 = subprocess.Popen(
        [sys.executable, "-u", "s34_cifar100_quadrants.py", "run", "--encoders", "dinov2_b", "--seeds", "1", "--configs", "4q", "--lora-only", "--lr-dino", str(BEST_LR)],
        cwd=CWD,
        env=dict(ENV, CUDA_VISIBLE_DEVICES="0", PE_OUT=d_s1),
        stdout=f1,
        stderr=subprocess.STDOUT,
    )
    p2 = subprocess.Popen(
        [sys.executable, "-u", "s34_cifar100_quadrants.py", "run", "--encoders", "dinov2_b", "--seeds", "2", "--configs", "4q", "--lora-only", "--lr-dino", str(BEST_LR)],
        cwd=CWD,
        env=dict(ENV, CUDA_VISIBLE_DEVICES="1", PE_OUT=d_s2),
        stdout=f2,
        stderr=subprocess.STDOUT,
    )
    for nm, pr, fh in [("lora_4q_s1", p1, f1), ("lora_4q_s2", p2, f2)]:
        try:
            code = pr.wait(timeout=max(30, int(T0 + LIMIT_H * 3600.0 - time.time())))
            status["tasks"][nm] = f"exit {code} in {time.time() - t:.0f}s"
        except subprocess.TimeoutExpired:
            pr.terminate()
            status["tasks"][nm] = f"timeout after {time.time() - t:.0f}s"
        finally:
            fh.close()
    sc, _ = _merge_seed_caches([d_s1, d_s2], OUT)
else:
    rem = max(60, int(T0 + LIMIT_H * 3600.0 - time.time()))
    try:
        with open(os.path.join(LOGS, "lora_4q_seq.log"), "w") as fh:
            code = subprocess.run(
                [sys.executable, "-u", "s34_cifar100_quadrants.py", "run", "--encoders", "dinov2_b", "--seeds", "1,2", "--configs", "4q", "--lora-only", "--lr-dino", str(BEST_LR)],
                cwd=CWD,
                env=ENV,
                stdout=fh,
                stderr=subprocess.STDOUT,
                timeout=rem,
            ).returncode
        status["tasks"]["lora_4q_seq"] = f"exit {code} in {time.time() - t:.0f}s"
    except subprocess.TimeoutExpired:
        status["tasks"]["lora_4q_seq"] = f"timeout after {time.time() - t:.0f}s"
    cj = os.path.join(OUT, "cifar100_comp_lora_seeds.json")
    sc = json.load(open(cj)) if os.path.exists(cj) else {}

lr_tag = f"{float(BEST_LR):g}"
avail = [s for s in (1, 2) if f"dinov2_b|4q|lr{lr_tag}|s{s}" in sc]
if avail:
    s_str = ",".join(str(s) for s in avail)
    with open(os.path.join(LOGS, "finalize_4q.log"), "w") as fh:
        code = subprocess.run(
            [sys.executable, "-u", "s34_cifar100_quadrants.py", "run", "--encoders", "dinov2_b", "--seeds", s_str, "--configs", "4q", "--lora-only", "--lr-dino", str(BEST_LR)],
            cwd=CWD,
            env=ENV,
            stdout=fh,
            stderr=subprocess.STDOUT,
        ).returncode
    status["tasks"]["finalize_4q"] = f"exit {code} seeds={avail}"

present = sorted(os.listdir(OUT))
comp = json.load(open(os.path.join(OUT, "cifar100_comp.json"))) if os.path.exists(os.path.join(OUT, "cifar100_comp.json")) else {}
d_enc = comp.get("encoders", {}).get("dinov2_b", {})
status["inventory"] = {
    "present": present,
    "dinov2_b_cells": {k: v.get("seeds", []) for k, v in d_enc.items() if isinstance(v, dict)},
    "cached_lora_keys": sorted(sc.keys()),
}
_atomic_json(os.path.join(LOGS, "status.json"), status)
print("RESULTS:", status["inventory"], flush=True)
sys.exit(0)
