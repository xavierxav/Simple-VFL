"""Shared by the make_*.py scripts: result loading, number formats, cost formulas, macro files, figure style.  No torch."""

import json
import os

import numpy as np

# figure style of the paper
RC = {"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.25}
C = {"teal": "#1a9e9e", "blue": "#2a6fbb", "orange": "#d9772b", "green": "#3a9a5b", "red": "#c0392b", "grey": "#7f8c8d", "purple": "#8e5bb5"}
KiB, MiB = 1024, 1024 * 1024
K, N_TR = 16, 3142  # VertiBench Satellite: parties, official training set
N_TR_H, N_VA_H, N_TE = int(N_TR * 0.85), N_TR - int(N_TR * 0.85), 785  # training, validation and test areas with a validation split
DIGITS = dict(zip("0123456789", ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"], strict=True))


def load(res, name):
    """The result JSON res/name, or None if it does not exist yet."""
    p = os.path.join(res, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def sd(s, key):
    """Sample standard deviation (ddof=1) of the per-seed / per-fold values s[key + "s"], else the stored one."""
    vals = s.get(key + "s")
    if vals is not None and len(vals) > 1:
        return float(np.std(vals, ddof=1))
    return s.get(key + "_std", 0.0)


def pm(s, key="acc", d=1):
    """Table cell 'mean ± sd'."""
    if s is None or key not in s:
        return "--"
    return f"{s[key]:.{d}f}\\,{{\\scriptsize$\\pm${sd(s, key):.{d}f}}}"


def size(b):
    return f"{b / MiB:.2f}\\,MiB" if b >= MiB else (f"{b / KiB:.0f}\\,KiB" if b >= KiB else f"{b:.0f}\\,B")


def commas(v, spec=","):
    """Number with LaTeX-safe thousands separators."""
    return f"{v:{spec}}".replace(",", "{,}")


def spell(name):
    """LaTeX macro names cannot contain digits or punctuation: spell digits out, drop the rest."""
    return "".join(DIGITS.get(c, c) for c in name if c.isalnum())


def write_macros(path, macros, command="newcommand", header=""):
    with open(path, "w") as f:
        f.write(header)
        for k, v in sorted(macros.items()):
            f.write(f"\\{command}{{\\{k}}}{{{v}}}\n")


def load_controls_g(res):
    """DINOv2-g controls of VertiBench (224 px)."""
    out = load(res, "vb224_controls_dinov2_g.json") or {}
    dp = (load(res, "vb224_controls_dinov2_g_dp.json") or {}).get("E4_dp")  # third review: clipping norm per party
    if dp:
        out["E4_dp"] = dp
    return out


def load_he(res):
    """All he_heads*.json merged."""
    he = {}
    for f in sorted(os.listdir(res)) if os.path.isdir(res) else []:
        if not (f.startswith("he_heads") and f.endswith(".json")):
            continue
        if f == "he_heads_ws.json" and os.path.exists(os.path.join(res, "he_heads_ws_grouped.json")):
            continue
        d = load(res, f)
        he.setdefault("he_cost", {}).update(d.pop("he_cost", {}))
        for task, v in d.items():  # deep merge: the he_heads_r_* re-runs only add heads (ridge_sel) to existing tasks
            if not (isinstance(v, dict) and isinstance(he.get(task), dict)):
                he[task] = v
                continue
            for cfg, heads in v.items():
                if isinstance(heads, dict) and isinstance(he[task].get(cfg), dict):
                    he[task][cfg].update(heads)
                elif heads or cfg not in he[task]:
                    he[task][cfg] = heads
    return he


def load_baselines(res):
    return {k: load(res, f"baseline_{k}.json") for k in ["splitnn_all", "splitnn_rgb", "splitnn_rgb_pt", "ssl_all", "ssl_rgb", "nat_all"]}


def clipb_train_bytes(s, frozen):
    """Training traffic per sample of split learning with CLIP-B bottoms (vb_split_clipb.json): training passes only."""
    E = s["infos"][0]["epochs"]
    tr_bytes = np.mean([i["bytes_per_train_sample"] for i in s["infos"]]) * 2 * E * N_TR_H / (2 * E * N_TR_H + E * N_VA_H + N_TE)
    if frozen:  # frozen bottoms need no gradients: one augmented upload per epoch
        tr_bytes /= 2
    return tr_bytes


def milk_train_bytes(s):
    """Training traffic per sample of MILK10k split learning: training passes only (activations up, gradients down), as in
    Table 1: 3,144 training, 1,048 val. and test lesions."""
    E = s["epochs"]
    return s["bytes_per_train_sample"] * 2 * E * 3144 / (2 * E * 3144 + E * 1048 + 1048)
