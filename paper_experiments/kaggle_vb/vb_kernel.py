"""Kaggle T4 x2 kernel: VertiBench Satellite on the site-grouped folds (stage 26 data, stage 29 methods), for the cells
of the same-fold comparison that the Colab runs did not cover.  GPU 0: split learning with ImageNet ResNet-18 bottoms,
folds 0-4.  GPU 1: FedOnce SimCLR, then any CLIP-B LoRA fold not already in the repository.  Data: the public archive of
stage 1 (Hugging Face), unpacked under /tmp and packed by stage 26; the raw files are deleted once packed.
Results and logs in /kaggle/working."""

import glob
import json
import os
import shutil
import subprocess
import sys
import time

BR = "claude/simple-vfl-paper-publication-qx73nw"
REPO, RAWW, CACHE = "/tmp/repo", "/tmp/vb_raw", "/tmp/cache/vb"
OUT, LOGS = "/kaggle/working/results", "/kaggle/working/logs"
for d in (OUT, LOGS, CACHE):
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
RAW = os.path.join(RAWW, "data", "Vertibench")
ENV = dict(os.environ, PE_WORK=RAWW, PE_RAW=RAW, PE_CACHE=CACHE, PE_OUT=OUT, PYTHONUNBUFFERED="1")
packed = all(os.path.exists(f"{CACHE}/full13_{s}.npy.ok") and os.path.exists(f"{CACHE}/labels_{s}.npy") for s in ("train", "test"))
with open(os.path.join(LOGS, "data.log"), "a") as f:  # download + unpack (stage 1), then pack the 16 parties (stage 26)
    if not packed:
        run([sys.executable, "-u", "-c", "import s1_vertibench_features as s; print(s.ensure_data())"], cwd=CWD, env=ENV, stdout=f, stderr=subprocess.STDOUT)
        for a in glob.glob(os.path.join(RAWW, "*.7z")):  # the archive is no longer needed once unpacked and counted
            os.remove(a)
        run("df -h /tmp | tail -1; du -sh /tmp/vb_raw 2>/dev/null", shell=True)
        run([sys.executable, "-u", "s26_vb_sitefolds.py", "data"], cwd=CWD, env=ENV, stdout=f, stderr=subprocess.STDOUT)
        run("df -h /tmp | tail -1; du -sh /tmp/cache 2>/dev/null", shell=True)
shutil.rmtree(RAWW, ignore_errors=True)  # raw files: the packed arrays are all the stages need
print(f"[{time.time() - T0:.0f}s] data ready", flush=True)

def fold_done(f):  # same criterion as stage 29: finished JSON and its probabilities
    p = os.path.join(REPO, "paper_results", f"vb_site_lora_f{f}.json")
    return os.path.exists(p) and json.load(open(p)).get("done") and os.path.exists(p.replace(".json", "_probs.npz"))


done = [f for f in range(5) if fold_done(f)]
missing = [f for f in range(5) if f not in done]
print("CLIP-B LoRA folds in the repository:", done, "-> run here:", missing, flush=True)

import torch  # noqa: E402

n_gpu = torch.cuda.device_count()
S29 = f"{sys.executable} -u s29_vb_site_extras.py"
gpu0 = [f"{S29} lora --kind resnet18_in --folds 0,1,2,3,4 > {LOGS}/r18in.log 2>&1"]
gpu1 = [f"{S29} fedonce --method simclr > {LOGS}/simclr.log 2>&1"]
if missing:
    gpu1.append(f"{S29} lora --kind clip_b16_lora --folds {','.join(map(str, missing))} > {LOGS}/lora.log 2>&1")


def steps(cmds):  # every step is attempted; the chain fails if any step failed
    return "e=0; " + " ".join(f"{c} || {{ e=1; echo FAILED: {c.split('>')[0]}; }};" for c in cmds) + " exit $e"


jobs = [(steps(gpu0), 0), (steps(gpu1), 1)] if n_gpu >= 2 else [(steps(gpu0 + gpu1), 0)]
procs = [subprocess.Popen(["bash", "-c", c], cwd=CWD, env=dict(ENV, CUDA_VISIBLE_DEVICES=str(g))) for c, g in jobs]
while any(q.poll() is None for q in procs):
    time.sleep(300)
    for lg in sorted(glob.glob(os.path.join(LOGS, "*.log"))):
        lines = open(lg, errors="ignore").read().strip().splitlines()
        print(f"[{time.time() - T0:.0f}s] {os.path.basename(lg)}: {lines[-1][:160] if lines else ''}", flush=True)
codes = [q.returncode for q in procs]
ok = all(c == 0 for c in codes)
print("exit codes", codes, ("ALL DONE" if ok else "FAILED") + f" in {time.time() - T0:.0f}s", flush=True)
sys.exit(0 if ok else 1)
