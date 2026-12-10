"""Kaggle CPU kernel: stage 28 pack (WorldStrat compact arrays).  HALF is set per kernel (0: SPOT + L1C revisits 1-8,
1: L1C revisits 9-16); arrays go to /kaggle/working/ws3, the kernel output, read by the GPU kernels (kernel_sources)."""

import os
import subprocess
import sys
import time

HALF = int(os.environ.get("WS_HALF", "0"))
BR = "claude/simple-vfl-paper-publication-qx73nw"
REPO = "/tmp/repo"
T0 = time.time()
subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", BR, "https://github.com/xavierxav/Simple-VFL.git", REPO], check=True)
print(subprocess.run(["git", "-C", REPO, "log", "--oneline", "-1"], capture_output=True, text=True).stdout, flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tifffile"], check=True)
subprocess.run("nproc; free -g | head -2; df -h /kaggle/working /tmp | tail -2", shell=True)
env = dict(os.environ, PE_WS3="/kaggle/working/ws3", PE_OUT="/tmp/results", PYTHONUNBUFFERED="1")
r = subprocess.run([sys.executable, "-u", "s28_ws_parity.py", "pack", "--half", str(HALF)], cwd=os.path.join(REPO, "paper_experiments"), env=env)
subprocess.run("ls -la /kaggle/working/ws3; du -sh /kaggle/working/ws3", shell=True)
print(("ALL DONE" if r.returncode == 0 else "FAILED") + f" in {time.time() - T0:.0f}s", flush=True)
sys.exit(r.returncode)
