"""Kaggle GPU kernel for Stage 34 CIFAR-100 quadrants DINOv2-B/14 (0 Colab CU):
  Phase 0: oneupload for dinov2_b (seeds 0,1,2) in single process to pre-download
           CIFAR-100 and HF weights cleanly with no race condition.
  Phase 1: 2-LR 4q val-only pilot (1e-4 and 5e-4) in parallel on 2x T4 GPUs, selecting best_lr.
  Phase 2: remaining 4q (seeds 1,2) and 1q (seeds 0,1,2) plus extract + frozen split
           split cleanly across 2x T4 GPUs, merged and finalized into cifar100_comp.json / _preds.npz.
Results written to /kaggle/working/results, logs to /kaggle/working/logs. Always exits 0.
"""

import json
import os
import shutil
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
# Explicitly unset PE_NO_RECOMPUTE and PE_COMPILE for T4-safe default CHUNK=32, CHUNK_NG=128
ENV.pop("PE_NO_RECOMPUTE", None)
ENV.pop("PE_COMPILE", None)
status = {
    "commit": run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    "n_gpus": n_gpus,
    "tasks": {},
}

# Phase 0: clean single-process oneupload (pre-downloads CIFAR-100 + HF weights with no race)
rem = max(60, int(LIMIT_H * 3600.0 - (time.time() - T0)))
t = time.time()
try:
    with open(os.path.join(LOGS, "oneupload.log"), "w") as fh:
        code = subprocess.run(
            [sys.executable, "-u", "s34_cifar100_quadrants.py", "oneupload", "--encoders", "dinov2_b", "--seeds", "0,1,2"],
            cwd=CWD,
            env=ENV,
            stdout=fh,
            stderr=subprocess.STDOUT,
            timeout=rem,
        ).returncode
    status["tasks"]["oneupload"] = f"exit {code} in {time.time() - t:.0f}s"
except subprocess.TimeoutExpired:
    status["tasks"]["oneupload"] = f"timeout after {time.time() - t:.0f}s"
_atomic_json(os.path.join(LOGS, "status.json"), status)

# Phase 1: parallel 2-LR 4q val-only pilot on 2x T4
d_lr1, d_lr5 = "/tmp/out_lr1", "/tmp/out_lr5"
for d in (d_lr1, d_lr5):
    os.makedirs(d, exist_ok=True)

t = time.time()
if n_gpus >= 2:
    f1 = open(os.path.join(LOGS, "pilot_lr1e4.log"), "w")
    f5 = open(os.path.join(LOGS, "pilot_lr5e4.log"), "w")
    p1 = subprocess.Popen(
        [sys.executable, "-u", "s34_cifar100_quadrants.py", "pilot", "--encoders", "dinov2_b", "--lrs", "1e-4"],
        cwd=CWD,
        env=dict(ENV, CUDA_VISIBLE_DEVICES="0", PE_OUT=d_lr1),
        stdout=f1,
        stderr=subprocess.STDOUT,
    )
    p5 = subprocess.Popen(
        [sys.executable, "-u", "s34_cifar100_quadrants.py", "pilot", "--encoders", "dinov2_b", "--lrs", "5e-4"],
        cwd=CWD,
        env=dict(ENV, CUDA_VISIBLE_DEVICES="1", PE_OUT=d_lr5),
        stdout=f5,
        stderr=subprocess.STDOUT,
    )
    for nm, pr, fh in [("pilot_1e4", p1, f1), ("pilot_5e4", p5, f5)]:
        try:
            code = pr.wait(timeout=max(30, int(T0 + LIMIT_H * 3600.0 - time.time())))
            status["tasks"][nm] = f"exit {code} in {time.time() - t:.0f}s"
        except subprocess.TimeoutExpired:
            pr.terminate()
            status["tasks"][nm] = f"timeout after {time.time() - t:.0f}s"
        finally:
            fh.close()
    pilot_merged = {"runs": {}, "selected": {}}
    for d in (d_lr1, d_lr5):
        pj = os.path.join(d, "cifar100_pilot.json")
        if os.path.exists(pj):
            pilot_merged["runs"].update(json.load(open(pj)).get("runs", {}))
    cands = {k: v for k, v in pilot_merged["runs"].items() if k.startswith("dinov2_b|4q|")}
    if cands:
        bk = min(cands, key=lambda k: cands[k]["best_val_loss"])
        pilot_merged["selected"]["dinov2_b"] = {
            "lr_lora": cands[bk]["lr_lora"],
            "best_val_loss": cands[bk]["best_val_loss"],
            "best_val_acc": cands[bk]["best_val_acc"],
            "secs": cands[bk]["secs"],
            "peak_mem_gb": cands[bk]["peak_mem_gb"],
        }
    _atomic_json(os.path.join(OUT, "cifar100_pilot.json"), pilot_merged)
    _merge_seed_caches([d_lr1, d_lr5], OUT)
else:
    rem = max(60, int(LIMIT_H * 3600.0 - (time.time() - T0)))
    try:
        with open(os.path.join(LOGS, "pilot.log"), "w") as fh:
            code = subprocess.run(
                [sys.executable, "-u", "s34_cifar100_quadrants.py", "pilot", "--encoders", "dinov2_b", "--lrs", "1e-4,5e-4"],
                cwd=CWD,
                env=ENV,
                stdout=fh,
                stderr=subprocess.STDOUT,
                timeout=rem,
            ).returncode
        status["tasks"]["pilot"] = f"exit {code} in {time.time() - t:.0f}s"
    except subprocess.TimeoutExpired:
        status["tasks"]["pilot"] = f"timeout after {time.time() - t:.0f}s"
    pj = os.path.join(OUT, "cifar100_pilot.json")
    pilot_merged = json.load(open(pj)) if os.path.exists(pj) else {"runs": {}, "selected": {}}

best_lr = pilot_merged.get("selected", {}).get("dinov2_b", {}).get("lr_lora", 1e-4)
status["selected_lr_dinov2_b"] = best_lr
_atomic_json(os.path.join(LOGS, "status.json"), status)

# Phase 2: remaining LoRA seeds + extract + frozen split across 2x T4
d_g0, d_g1 = "/tmp/out_g0", "/tmp/out_g1"
for d in (d_g0, d_g1):
    os.makedirs(d, exist_ok=True)
    for fn in (
        "cifar100_pilot.json",
        "cifar100_comp_lora_seeds.json",
        "cifar100_comp_lora_seeds_probs.npz",
        "cifar100_comp.json",
        "cifar100_comp_preds.npz",
    ):
        sp = os.path.join(OUT, fn)
        if os.path.exists(sp):
            shutil.copy2(sp, os.path.join(d, fn))

t = time.time()
if n_gpus >= 2:
    # GPU 0 runs 4q seed 1, then 1q seeds 0,1
    # GPU 1 runs 4q seed 2, then 1q seed 2, then extract + frozen
    cmd0 = (
        f"set -e; "
        f"python3 -u s34_cifar100_quadrants.py run --encoders dinov2_b --seeds 1 --configs 4q --lora-only --lr-dino {best_lr}; "
        f"python3 -u s34_cifar100_quadrants.py run --encoders dinov2_b --seeds 0,1 --configs 1q --lora-only --lr-dino {best_lr}"
    )
    cmd1 = (
        f"set -e; "
        f"python3 -u s34_cifar100_quadrants.py run --encoders dinov2_b --seeds 2 --configs 4q --lora-only --lr-dino {best_lr}; "
        f"python3 -u s34_cifar100_quadrants.py run --encoders dinov2_b --seeds 2 --configs 1q --lora-only --lr-dino {best_lr}; "
        f"python3 -u s34_cifar100_quadrants.py extract --encoders dinov2_b; "
        f"python3 -u s34_cifar100_quadrants.py frozen --encoders dinov2_b --seeds 0,1,2"
    )
    f0 = open(os.path.join(LOGS, "lora_gpu0.log"), "w")
    f1 = open(os.path.join(LOGS, "lora_gpu1.log"), "w")
    p0 = subprocess.Popen(["bash", "-c", cmd0], cwd=CWD, env=dict(ENV, CUDA_VISIBLE_DEVICES="0", PE_OUT=d_g0), stdout=f0, stderr=subprocess.STDOUT)
    p1 = subprocess.Popen(["bash", "-c", cmd1], cwd=CWD, env=dict(ENV, CUDA_VISIBLE_DEVICES="1", PE_OUT=d_g1), stdout=f1, stderr=subprocess.STDOUT)
    for nm, pr, fh in [("lora_gpu0", p0, f0), ("lora_gpu1", p1, f1)]:
        try:
            code = pr.wait(timeout=max(30, int(T0 + LIMIT_H * 3600.0 - time.time())))
            status["tasks"][nm] = f"exit {code} in {time.time() - t:.0f}s"
        except subprocess.TimeoutExpired:
            pr.terminate()
            status["tasks"][nm] = f"timeout after {time.time() - t:.0f}s"
        finally:
            fh.close()
    sc, sp = _merge_seed_caches([d_g0, d_g1], OUT)
    g1_comp = os.path.join(d_g1, "cifar100_comp.json")
    g1_preds = os.path.join(d_g1, "cifar100_comp_preds.npz")
    if os.path.exists(g1_comp):
        shutil.copy2(g1_comp, os.path.join(OUT, "cifar100_comp.json"))
    if os.path.exists(g1_preds):
        shutil.copy2(g1_preds, os.path.join(OUT, "cifar100_comp_preds.npz"))
else:
    rem = max(60, int(LIMIT_H * 3600.0 - (time.time() - T0)))
    try:
        with open(os.path.join(LOGS, "lora_all.log"), "w") as fh:
            code = subprocess.run(
                [sys.executable, "-u", "s34_cifar100_quadrants.py", "run", "--encoders", "dinov2_b", "--seeds", "0,1,2", "--configs", "1q,4q", "--lora-only", "--lr-dino", str(best_lr)],
                cwd=CWD,
                env=ENV,
                stdout=fh,
                stderr=subprocess.STDOUT,
                timeout=rem,
            ).returncode
        status["tasks"]["lora_all"] = f"exit {code} in {time.time() - t:.0f}s"
    except subprocess.TimeoutExpired:
        status["tasks"]["lora_all"] = f"timeout after {time.time() - t:.0f}s"
    for st, args in [
        ("extract", ["extract", "--encoders", "dinov2_b"]),
        ("frozen", ["frozen", "--encoders", "dinov2_b", "--seeds", "0,1,2"]),
    ]:
        rem = max(60, int(LIMIT_H * 3600.0 - (time.time() - T0)))
        ts = time.time()
        try:
            with open(os.path.join(LOGS, f"{st}.log"), "w") as fh:
                code = subprocess.run([sys.executable, "-u", "s34_cifar100_quadrants.py", *args], cwd=CWD, env=ENV, stdout=fh, stderr=subprocess.STDOUT, timeout=rem).returncode
            status["tasks"][st] = f"exit {code} in {time.time() - ts:.0f}s"
        except subprocess.TimeoutExpired:
            status["tasks"][st] = f"timeout after {time.time() - ts:.0f}s"
    cj = os.path.join(OUT, "cifar100_comp_lora_seeds.json")
    sc = json.load(open(cj)) if os.path.exists(cj) else {}

# Phase 3: finalize cifar100_comp.json / _preds.npz from all available cached seeds
lr_tag = f"{float(best_lr):g}"
for cname in ("1q", "4q"):
    avail = [s for s in (0, 1, 2) if f"dinov2_b|{cname}|lr{lr_tag}|s{s}" in sc]
    if avail:
        s_str = ",".join(str(s) for s in avail)
        with open(os.path.join(LOGS, f"finalize_{cname}.log"), "w") as fh:
            code = subprocess.run(
                [sys.executable, "-u", "s34_cifar100_quadrants.py", "run", "--encoders", "dinov2_b", "--seeds", s_str, "--configs", cname, "--lora-only", "--lr-dino", str(best_lr)],
                cwd=CWD,
                env=ENV,
                stdout=fh,
                stderr=subprocess.STDOUT,
            ).returncode
        status["tasks"][f"finalize_{cname}"] = f"exit {code} seeds={avail}"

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
