"""Kaggle T4 x2 kernel (driver: ../kaggle_m1.py): CLIP-L LoRA on the VertiBench site folds."""

import os
import subprocess
import sys

BR = "claude/simple-vfl-paper-publication-qx73nw"
REPO = "/tmp/repo"
if not os.path.isdir(os.path.join(REPO, ".git")):
    subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", BR, "https://github.com/xavierxav/Simple-VFL.git", REPO], check=True)
subprocess.run(["git", "-C", REPO, "log", "--oneline", "-1"], check=True)
sys.path.insert(0, os.path.join(REPO, "paper_experiments"))
import kaggle_m1  # noqa: E402

kaggle_m1.main("vb", folds=[2, 3], vb_fold_h=5.6)  # folds 0 and 1: version 2 of this kernel; fold 4: kaggle_m1vb4
