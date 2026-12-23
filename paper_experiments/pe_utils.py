"""Small helpers shared by the stages.  Importing this module has no side effect and does not need torch."""

import json
import math
import os

import numpy as np


def atomic_json(path, obj):
    """Written to a temporary file, then renamed: a kill mid-write keeps the old file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(tmp, path)


def read_json(path):
    """The stored object, {} if the file does not exist."""
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        return json.load(fh)


def atomic_npz(path, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def atomic_npy(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


def nb_test(d):
    """Corrected resampled t-test (Nadeau and Bengio, 2003) on the k per-fold differences d.

    Test/training ratio 1/(k-2): one test fold, one validation fold, k-2 training folds."""
    from scipy import stats

    d = np.asarray(d, dtype=float)
    k = len(d)
    se = d.std(ddof=1) * np.sqrt(1.0 / k + 1.0 / (k - 2))
    t = d.mean() / se if se > 0 else 0.0
    h = stats.t.ppf(0.975, k - 1) * se
    return {
        "per_fold": [round(float(x), 3) for x in d],
        "mean": float(d.mean()),
        "sd": float(d.std(ddof=1)),
        "wins": int((d > 0).sum()),
        "p": float(2 * stats.t.sf(abs(t), k - 1)) if se > 0 else 1.0,
        "ci95": [float(d.mean() - h), float(d.mean() + h)],
    }


def amp():
    """pe_split.amp on GPU, no autocast on CPU (check modes)."""
    import torch

    if not torch.cuda.is_available():
        return torch.autocast("cpu", enabled=False)
    from pe_split import amp as gpu_amp

    return gpu_amp()


def amp_scaler():
    """pe_split.scaler on GPU, a disabled GradScaler on CPU (check modes)."""
    import torch

    if not torch.cuda.is_available():
        return torch.amp.GradScaler("cpu", enabled=False)
    from pe_split import scaler

    return scaler()


def color_jitter(x, brightness, contrast, saturation, angle):
    """RGB batch [B, 3, H, W] in [0, 1]: brightness, contrast and saturation factors [B, 1, 1, 1], then hue angle [B]."""
    import torch

    x = (x * brightness).clamp(0.0, 1.0)
    luma = (0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]).mean(dim=(-2, -1), keepdim=True)
    x = (luma + contrast * (x - luma)).clamp(0.0, 1.0)
    gray = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
    x = (gray + saturation * (x - gray)).clamp(0.0, 1.0)
    ca, sa = torch.cos(angle)[:, None, None], torch.sin(angle)[:, None, None]
    # Rodrigues rotation around [1,1,1]/sqrt(3) in RGB space (preserves luminance sum)
    r0, g0, b0 = x[:, 0], x[:, 1], x[:, 2]
    k = 1.0 / 3.0
    s3 = math.sqrt(1.0 / 3.0)
    r1 = (ca + k * (1 - ca)) * r0 + (k * (1 - ca) - s3 * sa) * g0 + (k * (1 - ca) + s3 * sa) * b0
    g1 = (k * (1 - ca) + s3 * sa) * r0 + (ca + k * (1 - ca)) * g0 + (k * (1 - ca) - s3 * sa) * b0
    b1 = (k * (1 - ca) - s3 * sa) * r0 + (k * (1 - ca) + s3 * sa) * g0 + (ca + k * (1 - ca)) * b0
    return torch.stack([r1, g1, b1], 1).clamp(0.0, 1.0)


def scaler_step(sc, opt, sched):
    """Optimiser step under a GradScaler; the schedule only advances if the step was not skipped (inf/nan gradients)."""
    old_scale = sc.get_scale() if sc.is_enabled() else None
    sc.step(opt)
    sc.update()
    skipped = old_scale is not None and sc.get_scale() < old_scale
    if not skipped:
        sched.step()
    return skipped
