"""Kaggle T4 x2 kernel (driver: ../kaggle_m1.py): CLIP-L LoRA on the VertiBench site folds with the
lower-rate recipe (peak LoRA rate 1e-4, 5 epochs); outputs vb_site_lora_l14_lr1e-4_e5_f{k}."""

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

kaggle_m1.main("vb", folds=[0, 1, 2, 3, 4], vb_fold_h=3.2, vb_options=" --lr-lora 1e-4 --epochs 5")
