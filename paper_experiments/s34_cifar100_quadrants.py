"""Stage 34 - Controlled complementarity benchmark: CIFAR-100 K=4 quadrants (2x3 design).

Tests whether adapting foundation encoders with LoRA yields a larger gain when parties are strongly complementary
(CIFAR-100 cut into 16x16 quadrants upsampled to 224x224, where 4 quadrants beat 1 quadrant by ~20+ points), via a
2x3 comparison (solo q3 vs K=4 quadrants) x (one upload frozen, distributional-parity split frozen, split LoRA)
for CLIP-B/16 and DINOv2-B (3 seeds, s14_classic 45k/5k/10k split), reporting the interaction term:
  Delta_inter = (LoRA_4 - Frozen_4) - (LoRA_1 - Frozen_1).

  python s34_cifar100_quadrants.py oneupload [--encoders clip_b16,dinov2_b]
  python s34_cifar100_quadrants.py extract   [--encoders clip_b16,dinov2_b]   (E=10 aug views on train)
  python s34_cifar100_quadrants.py pilot     [--encoders clip_b16,dinov2_b]   (seed 0 lr sweep 1e-4 vs 5e-4, val-only)
  python s34_cifar100_quadrants.py run       [--encoders clip_b16,dinov2_b] [--seeds 0,1,2] [--lr-clip 1e-4] [--lr-dino 1e-4]
  python s34_cifar100_quadrants.py analysis  [RESULTS_DIR]
  python s34_cifar100_quadrants.py check     (CPU unit tests for both CLIP and DINOv2 + resume checks)
"""

import argparse
import copy
import json
import math
import os
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = os.path.join(HERE, "..", "paper_results")
ROOT = os.environ.get("PE_CLASSIC", "/content/classic")
OUTD = os.environ.get("PE_OUT", "/content/results")

RANK, ALPHA = 16, 16
LR_TOP, WD, BS, EPOCHS = 1e-3, 1e-4, 64, 10
E_VIEWS = 10
CHUNK = int(os.environ.get("PE_CHUNK", "64"))
CHUNK_NG = int(os.environ.get("PE_CHUNK_NG", "128"))
ENCODERS = ("clip_b16", "dinov2_b")
NCLS = 100


def _atomic_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(tmp, path)


def _atomic_npy(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


def _atomic_npz(path, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _load_probs(path, expected_y_te):
    if not os.path.exists(path):
        return {}
    d = dict(np.load(path))
    if "y_te" in d:
        y_saved = d.pop("y_te")
        assert np.array_equal(y_saved, expected_y_te), f"y_te mismatch in {path}"
    return d


def _renorm_proba(p):
    p64 = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    return p64 / np.clip(p64.sum(axis=1, keepdims=True), 1e-12, None)


def _n_steps(n, bs):
    return n // bs + (1 if n % bs >= 2 else 0)


def _lr_tag(lr):
    return f"{float(lr):g}"


def _scaler_step(sc, opt, sched):
    if sc.is_enabled():
        old_scale = sc.get_scale()
        sc.step(opt)
        sc.update()
        skipped = sc.get_scale() < old_scale
    else:
        sc.step(opt)
        sc.update()
        skipped = False
    if not skipped:
        sched.step()
    return skipped


def _merge_seed_summary(cell_dict, new_runs_by_seed, extra_meta=None):
    from pe_common import summarize

    by_seed = cell_dict.setdefault("by_seed", {})
    for s, ev in new_runs_by_seed.items():
        by_seed[str(int(s))] = {k: float(v) * 100.0 for k, v in ev.items()}
    sorted_seeds = sorted(int(k) for k in by_seed)
    runs_01 = [{k: v / 100.0 for k, v in by_seed[str(s)].items()} for s in sorted_seeds]
    cell_dict.update(summarize(runs_01))
    cell_dict["seeds"] = sorted_seeds
    if extra_meta:
        cell_dict.update(extra_meta)
    return cell_dict


def _amp():
    if not torch.cuda.is_available():
        return torch.autocast("cpu", enabled=False)
    from pe_split import amp

    return amp()


def _scaler():
    if not torch.cuda.is_available():
        return torch.amp.GradScaler("cpu", enabled=False)
    from pe_split import scaler

    return scaler()


def _f32(t):
    return t.float() if t.dtype in (torch.float16, torch.bfloat16) else t


def load_quadrants():
    """Load CIFAR-100 and slice 16x16 quadrants BEFORE any augmentation (exact s14_classic PIECES)."""
    from s14_classic import cifar

    os.makedirs(ROOT, exist_ok=True)
    X, y, ntr = cifar("cifar100")
    quads = {
        "full": X,
        "q0": np.ascontiguousarray(X[:, :, 0:16, 0:16]),
        "q1": np.ascontiguousarray(X[:, :, 0:16, 16:32]),
        "q2": np.ascontiguousarray(X[:, :, 16:32, 0:16]),
        "q3": np.ascontiguousarray(X[:, :, 16:32, 16:32]),
    }
    return quads, y, ntr


def _aug_quad(x, g):
    """Per-party horizontal flip + random resized crop (scale 0.85-1.0); zero cross-party pixel movement."""
    B = x.shape[0]
    flip = torch.rand(B, generator=g) < 0.5
    x = torch.where(flip.to(x.device)[:, None, None, None], x.flip(-1), x)
    s = torch.empty(B).uniform_(0.85, 1.0, generator=g).sqrt()
    cx = (torch.rand(B, generator=g) * 2 - 1) * (1 - s)
    cy = (torch.rand(B, generator=g) * 2 - 1) * (1 - s)
    theta = torch.zeros(B, 2, 3)
    theta[:, 0, 0], theta[:, 1, 1], theta[:, 0, 2], theta[:, 1, 2] = s, s, cx, cy
    grid = F.affine_grid(theta.to(x.device), list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def _batch_quad(parties, idx, size=(224, 224)):
    from pe_common import DEV

    xs = []
    for P in parties:
        x = torch.from_numpy(np.ascontiguousarray(P[idx])).to(DEV, non_blocking=True).float() / 255.0
        if tuple(x.shape[-2:]) != tuple(size):
            x = F.interpolate(x, size=size, mode="bilinear", antialias=True, align_corners=False)
        xs.append(x)
    return xs


# ------------------------------------------------------------------ Shared frozen tower + per-party LoRA
def build(enc_name, K, n_cls=NCLS, config=None):
    """K parties sharing one frozen CLIP-B/16 or DINOv2-B tower, each with its own LoRA (r=16, alpha=16)."""
    from pe_encoders import CLIPN, HF, IMAGENET

    is_clip = enc_name.startswith("clip")
    stats = CLIPN if is_clip else IMAGENET

    class LoRALinear(nn.Module):
        def __init__(self, base, cur):
            super().__init__()
            self.base, self.cur = base, cur
            self.A = nn.Parameter(torch.empty(K, RANK, base.in_features))
            self.B = nn.Parameter(torch.zeros(K, base.out_features, RANK))
            for k in range(K):
                nn.init.kaiming_uniform_(self.A.data[k], a=math.sqrt(5))

        def forward(self, x):
            k = self.cur[0]
            return self.base(x) + F.linear(F.linear(x, self.A[k]), self.B[k]) * (ALPHA / RANK)

    class Bottoms(nn.Module):
        def __init__(self):
            super().__init__()
            self.cur = [0]
            if config is not None:
                from transformers import AutoModel, CLIPVisionModel

                net = CLIPVisionModel(config) if is_clip else AutoModel.from_config(config)
            else:
                from transformers import AutoModel, CLIPVisionModel

                if is_clip:
                    try:
                        net = CLIPVisionModel.from_pretrained(HF[enc_name], attn_implementation="sdpa")
                    except (ValueError, TypeError, ImportError):
                        net = CLIPVisionModel.from_pretrained(HF[enc_name])
                else:
                    try:
                        net = AutoModel.from_pretrained(HF[enc_name], attn_implementation="sdpa")
                    except (ValueError, TypeError, ImportError):
                        net = AutoModel.from_pretrained(HF[enc_name])
            for p in net.parameters():
                p.requires_grad_(False)
            attn_qv = [m for m in net.modules() if isinstance(getattr(m, "q_proj", None), nn.Linear) and isinstance(getattr(m, "v_proj", None), nn.Linear)]
            if attn_qv:
                assert len(attn_qv) == net.config.num_hidden_layers
                for a in attn_qv:
                    a.q_proj = LoRALinear(a.q_proj, self.cur)
                    a.v_proj = LoRALinear(a.v_proj, self.cur)
            else:
                attn_qkv = [m for m in net.modules() if isinstance(getattr(m, "query", None), nn.Linear) and isinstance(getattr(m, "value", None), nn.Linear)]
                assert len(attn_qkv) == net.config.num_hidden_layers
                for a in attn_qkv:
                    a.query = LoRALinear(a.query, self.cur)
                    a.value = LoRALinear(a.value, self.cur)
            self.net, self.dim = net, net.config.hidden_size
            self._compiled = None
            self.register_buffer("m", torch.tensor(stats[0], dtype=torch.float32)[None, :, None, None])
            self.register_buffer("s", torch.tensor(stats[1], dtype=torch.float32)[None, :, None, None])

        def enable_compile(self):
            if self._compiled is None and torch.cuda.is_available():
                # Stored inside a list so nn.Module does not register duplicate params or _orig_mod state_dict keys.
                if hasattr(torch, "_dynamo"):
                    torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
                self._compiled = [torch.compile(self.net)]

        def forward(self, x, k):
            self.cur[0] = k
            px = (x - self.m) / self.s
            if self._compiled is not None and self.training and x.shape[0] == BS:
                return self._compiled[0](pixel_values=px).pooler_output
            return self.net(pixel_values=px).pooler_output

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.K = K
            self.bottoms = Bottoms()
            d = K * self.bottoms.dim
            self.top = nn.Sequential(nn.Linear(d, 1000), nn.BatchNorm1d(1000), nn.ReLU(), nn.Linear(1000, n_cls))

    return Net()


def _embed(model, k, x, chunk):
    out = [_f32(model.bottoms(x[i : i + chunk], k)) for i in range(0, len(x), chunk)]
    return torch.cat(out, 0)


def _step(model, xs, yb, opt, sched, sc):
    if os.environ.get("PE_NO_RECOMPUTE") == "1":
        opt.zero_grad(set_to_none=True)
        with _amp():
            z = torch.cat([_f32(model.bottoms(x, k)) for k, x in enumerate(xs)], 1)
            loss = F.cross_entropy(_f32(model.top(z)), yb)
        sc.scale(loss).backward()
        skipped = _scaler_step(sc, opt, sched)
        return float(loss.item()), skipped
    with torch.no_grad(), _amp():
        z = torch.cat([_embed(model, k, x, CHUNK_NG) for k, x in enumerate(xs)], 1)
    z.requires_grad_(True)
    with _amp():
        loss = F.cross_entropy(_f32(model.top(z)), yb)
    opt.zero_grad(set_to_none=True)
    sc.scale(loss).backward()
    gz = z.grad.split(model.bottoms.dim, 1)
    B = len(yb)
    for k, x in enumerate(xs):
        for i in range(0, B, CHUNK):
            with _amp():
                e = _embed(model, k, x[i : i + CHUNK], CHUNK)
            e.backward(gz[k][i : i + CHUNK])
    skipped = _scaler_step(sc, opt, sched)
    return float(loss.item()), skipped


@torch.no_grad()
def _predict_lora(model, parties, idx, size=(224, 224), bs=None):
    if bs is None:
        bs = int(os.environ.get("PE_EVAL_BS", "128"))
    was = model.training
    model.eval()
    outs = []
    with _amp():
        for i in range(0, len(idx), bs):
            xs = _batch_quad(parties, idx[i : i + bs], size=size)
            z = torch.cat([_embed(model, k, x, CHUNK_NG) for k, x in enumerate(xs)], 1)
            outs.append(model.top(z).float())
    model.train(was)
    return torch.cat(outs, 0)


# ------------------------------------------------------------------ Stage 1: Clean features + one-upload heads
def _feat_path(enc, piece):
    return os.path.join(ROOT, f"f_cifar100_c_{enc}_{piece}.npy")


def _aug_path(enc):
    return os.path.join(ROOT, f"faug10_cifar100_{enc}_train.npy")


def run_oneupload(encoders, seeds=(0, 1, 2)):
    from pe_common import DEV, evaluate_all, fmt, predict_proba, split_val, train_head
    from pe_encoders import encoder, extract

    quads, y, ntr = load_quadrants()
    pieces = ("full", "q0", "q1", "q2", "q3")
    for enc in encoders:
        todo = [p for p in pieces if not os.path.exists(_feat_path(enc, p))]
        if todo:
            fn, _ = encoder(enc)
            for p in todo:
                t0 = time.time()
                a = extract(fn, quads[p], 224, bs=256)
                assert np.isfinite(a.astype(np.float32)).all(), (enc, p)
                _atomic_npy(_feat_path(enc, p), a)
                print(f"extract {enc} {p} {a.shape} ({time.time() - t0:.1f}s)", flush=True)
            del fn
            torch.cuda.empty_cache() if DEV.type == "cuda" else None

    yt = torch.as_tensor(y, device=DEV)
    te = np.arange(ntr, len(y))
    out_json = os.path.join(OUTD, "cifar100_comp.json")
    out_npz = out_json.replace(".json", "_preds.npz")
    res = json.load(open(out_json)) if os.path.exists(out_json) else {"encoders": {}}
    preds = _load_probs(out_npz, y[te])

    for enc in encoders:
        eres = res["encoders"].setdefault(enc, {})
        F_map = {p: torch.as_tensor(np.load(_feat_path(enc, p)), device=DEV).float() for p in pieces}
        cfgs = {
            "oneupload|full": ["full"],
            "oneupload|q0": ["q0"],
            "oneupload|q1": ["q1"],
            "oneupload|q2": ["q2"],
            "oneupload|1q": ["q3"],
            "oneupload|4q": ["q0", "q1", "q2", "q3"],
        }
        for cname, parts in cfgs.items():
            cell = eres.setdefault(cname, {})
            existing = cell.get("by_seed", {})
            X = torch.stack([F_map[p] for p in parts], 1)
            new_runs = {}
            tr_n = None
            for s in seeds:
                pk = f"{enc}|{cname}_s{s}"
                if str(s) in existing and pk in preds:
                    continue
                tr, va = split_val(ntr, s, 0.1, y[:ntr])
                tr_n = len(tr)
                m = train_head(X[tr], yt[tr], X[va], yt[va], NCLS, arch="mlp2", seed=s)
                new_runs[s] = evaluate_all(m, X[te], yt[te])
                preds[pk] = predict_proba(m, X[te]).argmax(1).cpu().numpy().astype(np.int16)
            if new_runs or "accs" not in cell:
                if tr_n is None:
                    tr0, _ = split_val(ntr, seeds[0], 0.1, y[:ntr])
                    tr_n = len(tr0)
                _merge_seed_summary(
                    cell,
                    new_runs,
                    extra_meta={
                        "messages_seq": 1,
                        "bytes_per_train_sample": float((len(parts) * F_map["q3"].shape[1] * 2) * (ntr / tr_n)),
                    },
                )
                print(f"{enc:10s} {cname:20s} {fmt(cell)}", flush=True)
                _atomic_npz(out_npz, y_te=y[te], **preds)
                _atomic_json(out_json, res)


# ------------------------------------------------------------------ Stage 2: Extract E=10 augmented train views + frozen split
def extract_aug(encoders):
    from pe_common import DEV
    from pe_encoders import encoder

    quads, _, ntr = load_quadrants()
    q_names = ("q0", "q1", "q2", "q3")
    for enc in encoders:
        ap = _aug_path(enc)
        if os.path.exists(ap):
            continue
        fn, dim = encoder(enc)
        tmp = f"{ap}.tmp{os.getpid()}.npy"
        os.makedirs(os.path.dirname(ap), exist_ok=True)
        aug = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(E_VIEWS, ntr, 4, dim))
        t0 = time.time()
        g = torch.Generator().manual_seed(0)
        for ep in range(E_VIEWS):
            for k, qn in enumerate(q_names):
                P = quads[qn][:ntr]
                for i in range(0, ntr, 256):
                    b = np.arange(i, min(ntr, i + 256))
                    x = _aug_quad(_batch_quad([P], b, (224, 224))[0], g)
                    with torch.no_grad(), _amp():
                        z = fn(x).float()
                    z_np = z.cpu().numpy().astype(np.float16)
                    assert np.isfinite(z_np).all(), (enc, ep, qn, i)
                    aug[ep, b, k] = z_np
            aug.flush()
            print(f"aug extract {enc} ep {ep + 1}/{E_VIEWS} ({time.time() - t0:.0f}s)", flush=True)
        del aug
        os.replace(tmp, ap)
        del fn
        torch.cuda.empty_cache() if DEV.type == "cuda" else None


def run_frozen_split(encoders, seeds=(0, 1, 2)):
    from pe_common import DEV, fmt, metrics_from_proba, seed_all, split_val

    _, y, ntr = load_quadrants()
    yt = torch.as_tensor(y, device=DEV)
    te = np.arange(ntr, len(y))
    out_json = os.path.join(OUTD, "cifar100_comp.json")
    out_npz = out_json.replace(".json", "_preds.npz")
    res = json.load(open(out_json)) if os.path.exists(out_json) else {"encoders": {}}
    preds = _load_probs(out_npz, y[te])

    for enc in encoders:
        aug = np.load(_aug_path(enc), mmap_mode="r")
        clean_qs = [np.load(_feat_path(enc, q)) for q in ("q0", "q1", "q2", "q3")]
        clean_all = np.stack(clean_qs, 1)  # [60000, 4, d]
        d = clean_all.shape[-1]
        eres = res["encoders"].setdefault(enc, {})
        for cname, q_idx in (("frozen_split|1q", [3]), ("frozen_split|4q", [0, 1, 2, 3])):
            cell = eres.setdefault(cname, {})
            existing = cell.get("by_seed", {})
            secs_by_seed = dict(cell.get("secs_by_seed", {}))
            K = len(q_idx)
            new_runs = {}
            tr_len, va_len = None, None
            for s in seeds:
                pk = f"{enc}|{cname}_s{s}"
                if str(s) in existing and pk in preds:
                    continue
                tr, va = split_val(ntr, s, 0.1, y[:ntr])
                tr_len, va_len = len(tr), len(va)
                seed_all(s)
                top = nn.Sequential(nn.Linear(K * d, 1000), nn.BatchNorm1d(1000), nn.ReLU(), nn.Linear(1000, NCLS)).to(DEV)
                opt = torch.optim.AdamW(top.parameters(), lr=LR_TOP, weight_decay=WD)
                spe = _n_steps(len(tr), BS)
                sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR_TOP, total_steps=EPOCHS * spe, pct_start=0.15)
                g_perm = torch.Generator().manual_seed(s)
                X_va = torch.as_tensor(clean_all[va][:, q_idx], device=DEV).float().flatten(1)
                X_te = torch.as_tensor(clean_all[te][:, q_idx], device=DEV).float().flatten(1)
                best, best_state, t0 = float("inf"), None, time.time()
                for ep in range(EPOCHS):
                    top.train()
                    perm = tr[torch.randperm(len(tr), generator=g_perm).numpy()]
                    ep_arr = np.asarray(aug[ep % E_VIEWS][:, q_idx])
                    for i in range(0, len(perm), BS):
                        idx = perm[i : i + BS]
                        if len(idx) < 2:
                            continue
                        xb = torch.as_tensor(ep_arr[idx], device=DEV).float().flatten(1)
                        loss = F.cross_entropy(top(xb), yt[idx])
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                        sched.step()
                    top.eval()
                    with torch.no_grad():
                        lv = [top(X_va[i : i + 1024]) for i in range(0, len(X_va), 1024)]
                        vl = F.cross_entropy(torch.cat(lv), yt[va]).item()
                    if vl < best:
                        best = vl
                        best_state = copy.deepcopy(top.state_dict())
                top.load_state_dict(best_state)
                top.eval()
                with torch.no_grad():
                    lt = [top(X_te[i : i + 1024]) for i in range(0, len(X_te), 1024)]
                    p = F.softmax(torch.cat(lt), 1).cpu().numpy()
                ev = metrics_from_proba(y[te], p)
                secs = time.time() - t0
                new_runs[s] = ev
                secs_by_seed[str(s)] = secs
                preds[pk] = p.argmax(1).astype(np.int16)
                print(f"{enc:10s} {cname:18s} s{s}: acc={ev['acc']*100:.2f} ({secs:.1f}s)", flush=True)
            if new_runs or "accs" not in cell:
                if tr_len is None:
                    tr0, va0 = split_val(ntr, seeds[0], 0.1, y[:ntr])
                    tr_len, va_len = len(tr0), len(va0)
                _merge_seed_summary(
                    cell,
                    new_runs,
                    extra_meta={
                        "secs_by_seed": secs_by_seed,
                        "messages_seq": 1,
                        "bytes_per_train_sample": float((E_VIEWS * tr_len + va_len) * K * d * 2 / tr_len),
                    },
                )
                cell["secs_per_seed"] = [secs_by_seed.get(str(s), 0.0) for s in cell["seeds"]]
                _atomic_npz(out_npz, y_te=y[te], **preds)
                _atomic_json(out_json, res)


# ------------------------------------------------------------------ Stage 3: LoRA split learning (pilot & full)
def _run_lora_one(enc, parties, y, tr, va, te, lr_lora, seed, epochs=EPOCHS, score_test=True):
    from pe_common import DEV, metrics_from_proba, seed_all

    K = len(parties)
    seed_all(seed)
    torch.cuda.reset_peak_memory_stats() if DEV.type == "cuda" else None
    model = build(enc, K, NCLS).to(DEV)
    if os.environ.get("PE_COMPILE") == "1":
        model.bottoms.enable_compile()
    spe = _n_steps(len(tr), BS)
    lora_p = [p for p in model.bottoms.parameters() if p.requires_grad]
    groups = [{"params": lora_p, "lr": lr_lora}, {"params": list(model.top.parameters()), "lr": LR_TOP}]
    opt = torch.optim.AdamW(groups, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=epochs * spe, pct_start=0.15)
    sc = _scaler()
    yt = torch.as_tensor(y, device=DEV)
    g_perm = torch.Generator().manual_seed(seed)
    g_aug = torch.Generator().manual_seed(seed + 10000)

    keep = {n for n, p in model.named_parameters() if p.requires_grad}
    best, best_val_acc, best_state, log, t0 = float("inf"), 0.0, None, [], time.time()
    skipped_steps = 0
    for ep in range(epochs):
        model.train()
        perm = tr[torch.randperm(len(tr), generator=g_perm).numpy()]
        tot, n = 0.0, 0
        for i in range(0, len(perm), BS):
            idx = perm[i : i + BS]
            if len(idx) < 2:
                continue
            xs = [_aug_quad(x, g_aug) for x in _batch_quad(parties, idx, (224, 224))]
            loss, skipped = _step(model, xs, yt[idx], opt, sched, sc)
            skipped_steps += int(skipped)
            tot += loss * len(idx)
            n += len(idx)
        lv = _predict_lora(model, parties, va)
        vl = F.cross_entropy(lv, yt[va]).item()
        va_acc = float((lv.argmax(1) == yt[va]).float().mean().item() * 100.0)
        rec = {"epoch": ep + 1, "train_loss": tot / max(1, n), "val_loss": vl, "val_acc": va_acc, "secs": time.time() - t0}
        if vl < best:
            best = vl
            best_val_acc = va_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items() if k in keep or "running" in k or "num_batches" in k}
            rec["best"] = True
        log.append(rec)
        print(f"lora {enc} K={K} lr={lr_lora} s{seed} ep {ep + 1}/{epochs} tr={rec['train_loss']:.3f} vl={vl:.3f} va={va_acc:.2f}% ({rec['secs']:.0f}s)", flush=True)

    model.load_state_dict(best_state, strict=False)
    p = F.softmax(_predict_lora(model, parties, te), 1).cpu().numpy()
    m = metrics_from_proba(y[te], p) if score_test else None
    d = K * model.bottoms.dim
    msgs = 2 * epochs * spe + epochs
    b_tr = (2 * epochs * len(tr) + epochs * len(va)) * d * 2
    info = {
        "seed": seed,
        "lr_lora": lr_lora,
        "epochs": epochs,
        "secs": time.time() - t0,
        "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if DEV.type == "cuda" else 0.0,
        "skipped_steps": int(skipped_steps),
        "messages_seq": int(msgs),
        "bytes_per_train_sample": float(b_tr / len(tr)),
        "bytes_test_inference": int(len(te) * d * 2),
        "log": log,
        "best_val_loss": float(best),
        "best_val_acc": float(best_val_acc),
    }
    if m is not None:
        info["metrics"] = {k: float(v) * 100 for k, v in m.items()}
    del model, opt
    if os.environ.get("PE_COMPILE") == "1" and hasattr(torch, "_dynamo"):
        torch._dynamo.reset()
    torch.cuda.empty_cache() if DEV.type == "cuda" else None
    return m, p, info


def run_pilot(encoders, lrs=(1e-4, 5e-4)):
    from s14_classic import split_val

    quads, y, ntr = load_quadrants()
    tr, va = split_val(ntr, 0, 0.1, y[:ntr])
    te = np.arange(ntr, len(y))
    out_json = os.path.join(OUTD, "cifar100_pilot.json")
    res = json.load(open(out_json)) if os.path.exists(out_json) else {"runs": {}}

    # Cache seed-0 float32 probabilities + run metadata so run_lora_full reuses matching LR without re-running seed 0.
    # Strictly val-only reporting: pilot never computes, logs, or saves test metrics.
    cache_json = os.path.join(OUTD, "cifar100_comp_lora_seeds.json")
    cache_npz = cache_json.replace(".json", "_probs.npz")
    scache = json.load(open(cache_json)) if os.path.exists(cache_json) else {}
    sprobs = _load_probs(cache_npz, y[te])

    for enc in encoders:
        for cname, q_keys in (("4q", ["q0", "q1", "q2", "q3"]),):
            parties = [quads[q] for q in q_keys]
            for lr_l in lrs:
                rkey = f"{enc}|{cname}|lr{_lr_tag(lr_l)}|s0"
                if rkey in res["runs"] and rkey in sprobs:
                    continue
                _, p, info = _run_lora_one(enc, parties, y, tr, va, te, lr_lora=lr_l, seed=0, epochs=EPOCHS, score_test=False)
                res["runs"][rkey] = info
                scache[rkey] = info
                sprobs[rkey] = p.astype(np.float32)
                _atomic_npz(cache_npz, y_te=y[te], **sprobs)
                _atomic_json(cache_json, scache)
                _atomic_json(out_json, res)
    # Pick best lr_lora per encoder strictly on 4q validation loss, merging across partial invocations
    sel = {}
    for enc in encoders:
        cands = {k: v for k, v in res["runs"].items() if k.startswith(f"{enc}|4q|")}
        if cands:
            best_k = min(cands, key=lambda k: cands[k]["best_val_loss"])
            sel[enc] = {
                "lr_lora": cands[best_k]["lr_lora"],
                "best_val_loss": cands[best_k]["best_val_loss"],
                "best_val_acc": cands[best_k]["best_val_acc"],
                "secs": cands[best_k]["secs"],
                "peak_mem_gb": cands[best_k]["peak_mem_gb"],
            }
    res.setdefault("selected", {}).update(sel)
    _atomic_json(out_json, res)
    print("CIFAR100 PILOT SELECTED (val-only):", res["selected"], flush=True)


def run_lora_full(encoders, seeds=(0, 1, 2), lr_map=None, configs=("1q", "4q")):
    from pe_common import fmt, metrics_from_proba
    from s14_classic import split_val

    quads, y, ntr = load_quadrants()
    te = np.arange(ntr, len(y))
    pilot_p = os.path.join(OUTD, "cifar100_pilot.json")
    pilot_sel = json.load(open(pilot_p)).get("selected", {}) if os.path.exists(pilot_p) else {}
    lr_map = lr_map or {}

    cache_json = os.path.join(OUTD, "cifar100_comp_lora_seeds.json")
    cache_npz = cache_json.replace(".json", "_probs.npz")
    scache = json.load(open(cache_json)) if os.path.exists(cache_json) else {}
    sprobs = _load_probs(cache_npz, y[te])

    out_json = os.path.join(OUTD, "cifar100_comp.json")
    out_npz = out_json.replace(".json", "_preds.npz")
    res = json.load(open(out_json)) if os.path.exists(out_json) else {"encoders": {}}
    preds = _load_probs(out_npz, y[te])

    cfg_pairs = [pair for pair in (("lora_split|1q", ["q3"]), ("lora_split|4q", ["q0", "q1", "q2", "q3"])) if pair[0].split("|")[1] in configs]
    for enc in encoders:
        lr_l = lr_map.get(enc) or pilot_sel.get(enc, {}).get("lr_lora") or 1e-4
        eres = res["encoders"].setdefault(enc, {})
        for cname, q_keys in cfg_pairs:
            if eres.get(cname, {}).get("lr_lora") not in (None, lr_l):
                eres[cname] = {}
            cell = eres.setdefault(cname, {})
            existing = cell.get("by_seed", {})
            secs_by_seed = dict(cell.get("secs_by_seed", {}))
            parties = [quads[q] for q in q_keys]
            short = cname.split("|")[1]
            new_runs = {}
            meta_info = None
            for s in seeds:
                pk = f"{enc}|{cname}_s{s}"
                if str(s) in existing and pk in preds:
                    continue
                rkey = f"{enc}|{short}|lr{_lr_tag(lr_l)}|s{s}"
                if rkey in scache and rkey in sprobs:
                    info = scache[rkey]
                    p = _renorm_proba(sprobs[rkey])
                    m = metrics_from_proba(y[te], p)
                    info["metrics"] = {k: float(v) * 100 for k, v in m.items()}
                    scache[rkey] = info
                    _atomic_json(cache_json, scache)
                else:
                    tr, va = split_val(ntr, s, 0.1, y[:ntr])
                    m, p, info = _run_lora_one(enc, parties, y, tr, va, te, lr_lora=lr_l, seed=s, epochs=EPOCHS, score_test=True)
                    scache[rkey] = info
                    sprobs[rkey] = p.astype(np.float32)
                    _atomic_npz(cache_npz, y_te=y[te], **sprobs)
                    _atomic_json(cache_json, scache)
                new_runs[s] = m
                secs_by_seed[str(s)] = info["secs"]
                meta_info = info
                preds[pk] = p.argmax(1).astype(np.int16)
            if new_runs or "accs" not in cell:
                if meta_info is None:
                    rkey0 = f"{enc}|{short}|lr{_lr_tag(lr_l)}|s{seeds[0]}"
                    meta_info = scache.get(rkey0, cell)
                _merge_seed_summary(
                    cell,
                    new_runs,
                    extra_meta={
                        "lr_lora": lr_l,
                        "secs_by_seed": secs_by_seed,
                        "messages_seq": meta_info.get("messages_seq", cell.get("messages_seq")),
                        "bytes_per_train_sample": meta_info.get("bytes_per_train_sample", cell.get("bytes_per_train_sample")),
                    },
                )
                cell["secs_per_seed"] = [secs_by_seed.get(str(s), 0.0) for s in cell["seeds"]]
                print(f"{enc:10s} {cname:18s} {fmt(cell)}", flush=True)
                _atomic_npz(out_npz, y_te=y[te], **preds)
                _atomic_json(out_json, res)


# ------------------------------------------------------------------ analysis (CPU)
def analysis(rdir):
    jp = os.path.join(rdir, "cifar100_comp.json")
    if not os.path.exists(jp):
        return
    d = json.load(open(jp))
    out = {"encoders": {}}
    for enc, ed in d.get("encoders", {}).items():
        eout = {"cells": ed, "contrasts": {}}
        needed = ("frozen_split|1q", "frozen_split|4q", "lora_split|1q", "lora_split|4q")
        if all(k in ed and ed[k].get("by_seed") for k in needed):
            common = sorted(set.intersection(*(set(ed[k]["by_seed"]) for k in needed)), key=int)
            if common:
                f1 = np.array([ed["frozen_split|1q"]["by_seed"][s]["acc"] for s in common])
                f4 = np.array([ed["frozen_split|4q"]["by_seed"][s]["acc"] for s in common])
                l1 = np.array([ed["lora_split|1q"]["by_seed"][s]["acc"] for s in common])
                l4 = np.array([ed["lora_split|4q"]["by_seed"][s]["acc"] for s in common])
                comp_fz = f4 - f1
                comp_lo = l4 - l1
                adapt_1 = l1 - f1
                adapt_4 = l4 - f4
                inter = (l4 - f4) - (l1 - f1)

                def stat(a):
                    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "per_seed": [round(float(x), 3) for x in a]}

                eout["contrasts"] = {
                    "seeds": [int(s) for s in common],
                    "comp_gain_frozen": stat(comp_fz),
                    "comp_gain_lora": stat(comp_lo),
                    "adapt_gain_1q": stat(adapt_1),
                    "adapt_gain_4q": stat(adapt_4),
                    "interaction_delta": stat(inter),
                }
                if "oneupload|1q" in ed and "oneupload|4q" in ed and ed["oneupload|1q"].get("by_seed") and ed["oneupload|4q"].get("by_seed"):
                    common_u = sorted(set(common) & set(ed["oneupload|1q"]["by_seed"]) & set(ed["oneupload|4q"]["by_seed"]), key=int)
                    if common_u:
                        u1 = np.array([ed["oneupload|1q"]["by_seed"][s]["acc"] for s in common_u])
                        u4 = np.array([ed["oneupload|4q"]["by_seed"][s]["acc"] for s in common_u])
                        f1_u = np.array([ed["frozen_split|1q"]["by_seed"][s]["acc"] for s in common_u])
                        f4_u = np.array([ed["frozen_split|4q"]["by_seed"][s]["acc"] for s in common_u])
                        eout["contrasts"]["comp_gain_oneupload"] = stat(u4 - u1)
                        eout["contrasts"]["recipe_shift_1q"] = stat(f1_u - u1)
                        eout["contrasts"]["recipe_shift_4q"] = stat(f4_u - u4)
        out["encoders"][enc] = eout
    _atomic_json(os.path.join(rdir, "cifar100_comp_analysis.json"), out)
    print("wrote cifar100_comp_analysis.json", {e: list(v["contrasts"]) for e, v in out["encoders"].items()}, flush=True)


# ------------------------------------------------------------------ check (CPU)
def check():
    """Verify chunked shared-tower gradient equivalence + NPZ resume + 100-class metrics_from_proba + analysis alignment."""
    from pe_common import metrics_from_proba
    from transformers import CLIPVisionConfig, Dinov2Config

    global CHUNK, CHUNK_NG
    CHUNK, CHUNK_NG = 3, 5

    configs = [
        ("clip_b16", CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, image_size=32, patch_size=8)),
        ("dinov2_b", Dinov2Config(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, image_size=32, patch_size=8)),
    ]
    for enc_name, cfg in configs:
        torch.manual_seed(0)
        model = build(enc_name, 3, n_cls=5, config=cfg).double()
        for mod in model.modules():
            if hasattr(mod, "B") and isinstance(mod.B, nn.Parameter):
                nn.init.normal_(mod.B, std=0.1)
        ref = copy.deepcopy(model)
        xs = [torch.rand(6, 3, 32, 32, dtype=torch.float64) for _ in range(3)]
        yb = torch.randint(0, 5, (6,))

        class NoScale:
            def is_enabled(self):
                return False

            def scale(self, x):
                return x

            def step(self, o):
                pass

            def update(self):
                pass

        class Nop:
            def step(self):
                pass

            def zero_grad(self, set_to_none=True):
                model.zero_grad(set_to_none=set_to_none)

        z = torch.cat([ref.bottoms(x, k) for k, x in enumerate(xs)], 1)
        F.cross_entropy(ref.top(z), yb).backward()
        prev_nr = os.environ.get("PE_NO_RECOMPUTE")
        try:
            for mode_val, mode_name in (("0", "chunked"), ("1", "single-pass")):
                os.environ["PE_NO_RECOMPUTE"] = mode_val
                _step(model, xs, yb, Nop(), Nop(), NoScale())
                worst_rel, worst_abs = 0.0, 0.0
                lora_max = 0.0
                for (n, p), (_, q) in zip(model.named_parameters(), ref.named_parameters()):
                    if p.requires_grad:
                        assert p.grad is not None and q.grad is not None, (enc_name, mode_name, n)
                        abs_diff = (p.grad - q.grad).abs().max().item()
                        q_max = q.grad.abs().max().item()
                        worst_abs = max(worst_abs, abs_diff)
                        if n.endswith((".A", ".B")):
                            lora_max = max(lora_max, q_max)
                        if q_max < 1e-12:
                            assert abs_diff < 1e-12, (enc_name, mode_name, n, abs_diff, q_max)
                        else:
                            worst_rel = max(worst_rel, abs_diff / q_max)
                assert lora_max > 1e-6, (enc_name, mode_name, lora_max)
                print(f"{enc_name:10s} {mode_name:11s} vs plain max rel={worst_rel:.2e} max abs={worst_abs:.2e}")
                assert worst_rel < 1e-9, (enc_name, mode_name, worst_rel)
        finally:
            if prev_nr is None:
                os.environ.pop("PE_NO_RECOMPUTE", None)
            else:
                os.environ["PE_NO_RECOMPUTE"] = prev_nr

    # LR formatting & _n_steps check
    assert _lr_tag(1e-4) != _lr_tag(1.5e-4)
    assert _n_steps(65, 64) == 1 and _n_steps(66, 64) == 2

    # Temp-dir test: NPZ y_te round-trip, 100-class metrics_from_proba (fp32 & renormalized fp16), partial-seed merge
    with tempfile.TemporaryDirectory() as td:
        pz = os.path.join(td, "test_probs.npz")
        y_100 = np.arange(200) % 100
        rng100 = np.random.default_rng(3)
        p_rand = rng100.dirichlet(np.ones(100), size=200)
        p_rand[0] = np.full(100, 0.01)  # exact uniform 0.01 row whose fp16 cast drifts sum to 1.0002136
        _atomic_npz(pz, y_te=y_100, p32=p_rand.astype(np.float32), p16=p_rand.astype(np.float16))
        loaded = _load_probs(pz, y_100)
        assert "y_te" not in loaded
        m32 = metrics_from_proba(y_100, _renorm_proba(loaded["p32"]))
        m16 = metrics_from_proba(y_100, _renorm_proba(loaded["p16"]))
        assert np.isfinite(m32["auc"]) and np.isfinite(m16["auc"]) and abs(m32["auc"] - m16["auc"]) < 1e-3

        c_f1, c_f4, c_l1, c_l4 = {}, {}, {}, {}
        _merge_seed_summary(c_f1, {0: {"acc": 0.40}, 2: {"acc": 0.44}})
        _merge_seed_summary(c_f1, {1: {"acc": 0.42}})
        _merge_seed_summary(c_f4, {0: {"acc": 0.60}, 1: {"acc": 0.64}, 2: {"acc": 0.68}})
        _merge_seed_summary(c_l1, {0: {"acc": 0.45}, 2: {"acc": 0.49}})  # deliberately omits seed 1
        _merge_seed_summary(c_l4, {0: {"acc": 0.70}, 1: {"acc": 0.99}, 2: {"acc": 0.78}})
        comp = {"encoders": {"clip_b16": {"frozen_split|1q": c_f1, "frozen_split|4q": c_f4, "lora_split|1q": c_l1, "lora_split|4q": c_l4}}}
        _atomic_json(os.path.join(td, "cifar100_comp.json"), comp)
        analysis(td)
        an = json.load(open(os.path.join(td, "cifar100_comp_analysis.json")))
        ct = an["encoders"]["clip_b16"]["contrasts"]
        assert ct["seeds"] == [0, 2], ct
        assert abs(ct["interaction_delta"]["mean"] - 5.0) < 1e-9, ct
    print("s34 check ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["oneupload", "extract", "frozen", "pilot", "run", "analysis", "check"])
    ap.add_argument("rdir", nargs="?", default=RES)
    ap.add_argument("--encoders", default=",".join(ENCODERS))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--lr-clip", type=float, default=None)
    ap.add_argument("--lr-dino", type=float, default=None)
    ap.add_argument("--lrs", default="1e-4,5e-4")
    ap.add_argument("--configs", default="1q,4q")
    ap.add_argument("--lora-only", action="store_true")
    a = ap.parse_args()
    if a.stage in ("check", "analysis") and not os.path.isdir("/content"):
        os.environ.setdefault("PE_OUT", "/tmp/svfl_out")
    encs = [x for x in a.encoders.split(",") if x]
    seeds = tuple(int(x) for x in a.seeds.split(",") if x)
    lrs = tuple(float(x) for x in a.lrs.split(",") if x)
    configs = tuple(x for x in a.configs.split(",") if x)
    if a.stage == "oneupload":
        run_oneupload(encs, seeds=seeds)
    elif a.stage == "extract":
        extract_aug(encs)
    elif a.stage == "frozen":
        run_frozen_split(encs, seeds=seeds)
    elif a.stage == "pilot":
        run_pilot(encs, lrs=lrs)
    elif a.stage == "run":
        if not a.lora_only:
            run_oneupload(encs, seeds=seeds)
            extract_aug(encs)
            run_frozen_split(encs, seeds=seeds)
        lr_map = {}
        if a.lr_clip is not None:
            lr_map["clip_b16"] = a.lr_clip
        if a.lr_dino is not None:
            lr_map["dinov2_b"] = a.lr_dino
        run_lora_full(encs, seeds=seeds, lr_map=lr_map, configs=configs)
    elif a.stage == "analysis":
        analysis(a.rdir)
    else:
        check()


if __name__ == "__main__":
    main()
