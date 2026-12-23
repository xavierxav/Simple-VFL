"""Kaggle T4 x2 driver for the CLIP-L LoRA runs (stage 30) and the MILK10k single-party LoRA runs (stage 27), called by the
kernels kaggle_m1*/ (they clone the repository, then run main).

job "ws": WorldStrat (packed arrays: kernel outputs of simple-vfl-ws-pack0/1).  GPU 1 first runs the MILK10k LoRA split
           with one image party alone (dermoscopy, then clinical; lesion folds); then both GPUs take WorldStrat CLIP-L
           LoRA folds from a shared queue.
job "vb": VertiBench Satellite site folds (public archive of stage 1, packed by stage 26); both GPUs take CLIP-L LoRA
           folds from a shared queue.
A task starts only if, at the slowest duration of its kind seen so far (or a prior), it ends before LIMIT_H hours, and
is stopped at LIMIT_H in any case; deferred tasks are listed in logs/status.json (written after every task) and run in a
later version of the kernel.  The kernel always exits 0 so that its outputs are kept.  Results and logs in /kaggle/working."""

import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time

LIMIT_H = 11.4  # hours of the session by which every fold must have finished
CWD = os.path.dirname(os.path.abspath(__file__))
OUT, LOGS = "/kaggle/working/results", "/kaggle/working/logs"
for d in (OUT, LOGS):
    os.makedirs(d, exist_ok=True)
T0 = time.time()


def run(cmd, **kw):
    kw.setdefault("check", True)
    print(f"[{time.time() - T0:.0f}s] +", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    return subprocess.run(cmd, **kw)


def main(job, folds, vb_fold_h=4.5, vb_options=""):
    """vb_fold_h: hours assumed for a VertiBench fold until one is measured; vb_options: added to the stage-30 command."""
    prior_h = {"ws": 3.0, "vb": vb_fold_h, "milk": 1.0}
    run([sys.executable, "-m", "pip", "install", "-q", "peft"])
    run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)  # peft refuses Kaggle's old torchao; not needed
    run("nvidia-smi --query-gpu=name,memory.total --format=csv; free -g | head -2; df -h /tmp | tail -1", shell=True)
    ENV = dict(os.environ, PE_OUT=OUT, PYTHONUNBUFFERED="1")
    run([sys.executable, "-c", "from transformers import CLIPVisionModel as M; M.from_pretrained('openai/clip-vit-large-patch14')"], cwd=CWD, env=ENV)

    if job == "ws":
        WS3 = "/tmp/ws3"
        os.makedirs(WS3, exist_ok=True)
        for name in ["spot448.npy", "s2_0.npy", "s2_1.npy", "spot_seen.npy", "s2_0_seen.npy", "s2_1_seen.npy", "spot_stretch.npz"]:
            src = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
            assert src, f"missing input {name}"
            shutil.copy(src[0], os.path.join(WS3, name))
        ENV.update(PE_WS3=WS3, PE_MILK="/tmp/milk")
        run([sys.executable, "-c", "import s28_ws_parity as s; s.Data()"], cwd=CWD, env=ENV)  # band statistics, once
        S27 = f"{sys.executable} -u s27_milk_rounds.py split --folds 0,1,2,3,4"
        prefix = {1: [("milk_prepare", "milk", f"{sys.executable} -u s11_milk10k.py prepare"),
                      ("milk_derm", "milk", f"{S27} --parties derm"), ("milk_clin", "milk", f"{S27} --parties clin")]}
        queue = [(f"ws_f{k}", "ws", f"{sys.executable} -u s30_clipl_lora.py ws --folds {k}") for k in folds]
    else:
        RAWW, CACHE = "/tmp/vb_raw", "/tmp/cache/vb"
        os.makedirs(CACHE, exist_ok=True)
        ENV.update(PE_WORK=RAWW, PE_RAW=os.path.join(RAWW, "data", "Vertibench"), PE_CACHE=CACHE)
        with open(os.path.join(LOGS, "data.log"), "a") as f:  # download + unpack (stage 1), then pack the 16 parties (stage 26)
            run([sys.executable, "-u", "-c", "import s1_vertibench_features as s; print(s.ensure_data())"], cwd=CWD, env=ENV, stdout=f, stderr=subprocess.STDOUT)
            for a in glob.glob(os.path.join(RAWW, "*.7z")):
                os.remove(a)
            run([sys.executable, "-u", "s26_vb_sitefolds.py", "data"], cwd=CWD, env=ENV, stdout=f, stderr=subprocess.STDOUT)
        shutil.rmtree(RAWW, ignore_errors=True)
        prefix = {}
        queue = [(f"vb_f{k}", "vb", f"{sys.executable} -u s30_clipl_lora.py vb --folds {k}{vb_options}") for k in folds]
    print(f"[{time.time() - T0:.0f}s] data ready", flush=True)

    import torch

    n_gpu = max(1, torch.cuda.device_count())
    print("GPUs:", n_gpu, flush=True)
    lock = threading.Lock()
    seen = {}  # kind -> slowest successful duration (s)
    status = {}
    expected = [t[0] for g in prefix for t in prefix[g]] + [t[0] for t in queue]

    def fits(kind):
        est = seen.get(kind, prior_h[kind] * 3600)
        return time.time() - T0 + 1.05 * est <= LIMIT_H * 3600

    def worker(gpu):
        tasks = list(prefix.get(gpu, [])) if n_gpu > 1 else [t for g in sorted(prefix) for t in prefix[g]]
        while True:
            with lock:
                if tasks:
                    name, kind, cmd = tasks.pop(0)
                elif queue:
                    name, kind, cmd = queue.pop(0)
                else:
                    return
                if not fits(kind):
                    status[name] = "not started: would end after the session limit"
                    continue
            t = time.time()
            try:
                with open(os.path.join(LOGS, f"{name}.log"), "w") as fh:
                    left = max(60, LIMIT_H * 3600 - (time.time() - T0))  # hard stop: the session limit is never crossed
                    code = subprocess.run(["bash", "-c", cmd], cwd=CWD, env=dict(ENV, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=fh,
                                          stderr=subprocess.STDOUT, timeout=left).returncode
                msg = f"exit {code}"
            except subprocess.TimeoutExpired:
                code, msg = -1, "stopped at the session limit"
            except Exception as e:  # noqa: BLE001  (recorded, never silent)
                code, msg = -2, f"driver error {e!r}"
            dur = time.time() - t
            with lock:
                if code == 0 and kind in ("ws", "vb"):
                    seen[kind] = max(seen.get(kind, 0), dur)
                status[name] = f"{msg} after {dur / 3600:.2f} h on GPU {gpu}"
                json.dump(status, open(os.path.join(LOGS, "status.json"), "w"), indent=1)
            print(f"[{time.time() - T0:.0f}s] {name}: {status[name]}", flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(n_gpu)]
    for th in threads:
        th.start()
    while any(th.is_alive() for th in threads):
        time.sleep(300)
        for lg in sorted(glob.glob(os.path.join(LOGS, "*.log"))):
            lines = open(lg, errors="ignore").read().strip().splitlines()
            print(f"[{time.time() - T0:.0f}s] {os.path.basename(lg)}: {lines[-1][:160] if lines else ''}", flush=True)
    for name in expected:
        status.setdefault(name, "no status: driver thread died")
    json.dump(status, open(os.path.join(LOGS, "status.json"), "w"), indent=1)
    print(json.dumps(status, indent=1), flush=True)
    done = [n for n in expected if status[n].startswith("exit 0")]
    left = [n for n in expected if status[n].startswith("not started")]
    failed = [n for n in expected if n not in done and n not in left]
    print(("ALL DONE" if len(done) == len(expected) else f"PARTIAL: deferred {left}, failed {failed}") + f" in {time.time() - T0:.0f}s", flush=True)
    sys.exit(0)  # the kernel always ends normally so that its outputs are kept; logs/status.json is the verdict
