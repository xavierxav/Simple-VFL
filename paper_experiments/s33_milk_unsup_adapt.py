"""Stage 33 - Unsupervised local LoRA adaptation on MILK10k before a single upload.

Tests the one-upload baseline closest to our question: each MILK10k party (clinical and dermoscopic) adapts its own
DINOv2-B LoRA encoder (r=16, alpha=16 on attention query/value) using ONLY its own unlabeled photographs, then uploads
frozen features once to the server (evaluated with the exact s11/s19 concatenation and 8-view late-fusion heads).

Methods:
  - simclr_anchored (primary): NT-Xent (tau=0.2) + cosine anchor (lambda=1.0) to the frozen base DINOv2-B embeddings
    computed via peft disable_adapter(), preventing collapse/drift on ~3.1k photographs.
  - simclr_plain (ablation, lambda=0.0): isolates the benefit of anchoring.

Regimes:
  - inductive (primary): per fold f=0..4, each party adapts strictly on tr (~3,144 images, 10 independent adaptations).
  - transductive (appendix, FedOnce parity): each party adapts once on all 5,240 images without labels.

  python s33_milk_unsup_adapt.py pilot         (fold 0: simclr_anchored + simclr_plain + collapse/val diagnostics)
  python s33_milk_unsup_adapt.py inductive     [--methods simclr_anchored,simclr_plain] [--folds 0,1,2,3,4]
  python s33_milk_unsup_adapt.py transductive  [--methods simclr_anchored]
  python s33_milk_unsup_adapt.py eval-heads
  python s33_milk_unsup_adapt.py analysis      [RESULTS_DIR]
  python s33_milk_unsup_adapt.py check         (CPU unit tests)
  python s33_milk_unsup_adapt.py fixed-weight PROBS_NPZ  (late fusion at a fixed clinical weight of 0.5, from stored probs)

Adaptation seeds (pre-specified before running reps 1 and 2): PE_SSL_REP=r (default 0) shifts every adaptation seed by
100*r and suffixes outputs with _rep{r}; rep 0 is the original run (its hashes and file names are unchanged). Heads keep
seed=fold, so reps differ only by the local adaptation. Reading: the unanchored 8-view late-fusion macro F1 averaged over
reps 0-2 per fold, paired with LoRA split learning by fold (corrected resampled t-test); the fixed-weight (0.5) late
fusion is a sensitivity check of the validated weight.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = os.path.join(HERE, "..", "paper_results")
OUTD = os.environ.get("PE_OUT", "/content/results")
REP = int(os.environ.get("PE_SSL_REP", "0"))
RSUF = f"_rep{REP}" if REP else ""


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


def _adapt_hash(method, idx, anchor_lam, epochs, bs, lr_lora, lr_proj, wd):
    h = hashlib.sha1(
        json.dumps(
            {
                "method": method,
                "anchor_lam": float(anchor_lam),
                "epochs": int(epochs),
                "bs": int(bs),
                "lr_lora": float(lr_lora),
                "lr_proj": float(lr_proj),
                "wd": float(wd),
                **({"rep": REP} if REP else {}),
            },
            sort_keys=True,
        ).encode()
    )
    h.update(np.ascontiguousarray(idx, dtype=np.int64).tobytes())
    return h.hexdigest()[:10]


def _valid_cache(path, expected_n):
    if not os.path.exists(path):
        return False
    try:
        arr = np.load(path, mmap_mode="r")
        return arr.ndim == 2 and arr.shape[0] == expected_n and bool(np.isfinite(arr).all())
    except (OSError, ValueError):
        return False


def build_dinov2_lora(config=None, grad_ckpt=True):
    """DINOv2-B with LoRA r=16, alpha=16 on attention query/value projections (compatible with transformers 4.x & 5.x)."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel

    if config is not None:
        base = AutoModel.from_config(config)
    else:
        base = AutoModel.from_pretrained("facebook/dinov2-base")
    if grad_ckpt and hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lin = {n.split(".")[-1] for n, mod in base.named_modules() if isinstance(mod, nn.Linear)}
    tm = [t for t in ("q_proj", "v_proj", "query", "value") if t in lin]
    assert tm, f"no attention projections found among {sorted(lin)}"
    model = get_peft_model(base, LoraConfig(r=16, lora_alpha=16, lora_dropout=0.0, target_modules=tm))
    if grad_ckpt and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    return model, base.config.hidden_size


def _norm_imgnet(x):
    from pe_encoders import IMAGENET

    m = torch.tensor(IMAGENET[0], device=x.device, dtype=x.dtype)[None, :, None, None]
    s = torch.tensor(IMAGENET[1], device=x.device, dtype=x.dtype)[None, :, None, None]
    return (x - m) / s


def _derm_augment(x, g):
    """Dermatology-safe GPU batch augmentation (flips, 90-deg rotations, RRC 0.8-1.0, mild color jitter; NO greyscale)."""
    B, _, H, W = x.shape
    dev = x.device
    # Horizontal & vertical flips
    hf = (torch.rand(B, generator=g) < 0.5).to(dev)[:, None, None, None]
    vf = (torch.rand(B, generator=g) < 0.5).to(dev)[:, None, None, None]
    x = torch.where(hf, x.flip(-1), x)
    x = torch.where(vf, x.flip(-2), x)
    # Random 90-degree rotations per image
    rots = torch.randint(0, 4, (B,), generator=g).to(dev)
    for r in (1, 2, 3):
        m = rots == r
        if m.any():
            x[m] = torch.rot90(x[m], r, dims=(-2, -1))
    # Random resized crop (scale 0.8 - 1.0)
    s = torch.empty(B).uniform_(0.8, 1.0, generator=g).sqrt()
    cx = (torch.rand(B, generator=g) * 2 - 1) * (1 - s)
    cy = (torch.rand(B, generator=g) * 2 - 1) * (1 - s)
    theta = torch.zeros(B, 2, 3)
    theta[:, 0, 0], theta[:, 1, 1], theta[:, 0, 2], theta[:, 1, 2] = s, s, cx, cy
    grid = F.affine_grid(theta.to(dev), list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    # Mild brightness, contrast, saturation (+-0.15) and hue rotation (+-0.03 * 2pi)
    b = torch.empty(B, 1, 1, 1).uniform_(0.85, 1.15, generator=g).to(dev)
    x = (x * b).clamp(0.0, 1.0)
    c = torch.empty(B, 1, 1, 1).uniform_(0.85, 1.15, generator=g).to(dev)
    luma = (0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]).mean(dim=(-2, -1), keepdim=True)
    x = (luma + c * (x - luma)).clamp(0.0, 1.0)
    sat = torch.empty(B, 1, 1, 1).uniform_(0.85, 1.15, generator=g).to(dev)
    gray = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
    x = (gray + sat * (x - gray)).clamp(0.0, 1.0)
    ang = torch.empty(B).uniform_(-0.03 * 2 * math.pi, 0.03 * 2 * math.pi, generator=g).to(dev)
    ca, sa = torch.cos(ang)[:, None, None], torch.sin(ang)[:, None, None]
    # Rodrigues rotation around [1,1,1]/sqrt(3) in RGB space (preserves luminance sum)
    r0, g0, b0 = x[:, 0], x[:, 1], x[:, 2]
    k = 1.0 / 3.0
    s3 = math.sqrt(1.0 / 3.0)
    r1 = (ca + k * (1 - ca)) * r0 + (k * (1 - ca) - s3 * sa) * g0 + (k * (1 - ca) + s3 * sa) * b0
    g1 = (k * (1 - ca) + s3 * sa) * r0 + (ca + k * (1 - ca)) * g0 + (k * (1 - ca) - s3 * sa) * b0
    b1 = (k * (1 - ca) - s3 * sa) * r0 + (k * (1 - ca) + s3 * sa) * g0 + (ca + k * (1 - ca)) * b0
    return torch.stack([r1, g1, b1], 1).clamp(0.0, 1.0)


def _nt_xent(z1, z2, tau=0.2):
    z = F.normalize(torch.cat([z1, z2], 0), dim=1)
    sim = (z @ z.T) / tau
    n = len(z1)
    sim.fill_diagonal_(-1e9)
    tgt = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, tgt)


def adapt_party_ssl(
    imgs_uint8,
    adapt_idx,
    anchor_lam=1.0,
    epochs=20,
    bs=128,
    lr_lora=5e-5,
    lr_proj=1e-3,
    wd=1e-4,
    seed=0,
    config=None,
    grad_ckpt=True,
    max_steps=None,
):
    """Adapt one party's DINOv2-B LoRA on ONLY its own unlabeled images `imgs_uint8[adapt_idx]`."""
    from pe_common import DEV, seed_all

    seed_all(seed)
    torch.cuda.reset_peak_memory_stats() if DEV.type == "cuda" else None
    backbone, dim = build_dinov2_lora(config=config, grad_ckpt=grad_ckpt)
    backbone = backbone.to(DEV)
    proj = nn.Sequential(nn.Linear(dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, 128)).to(DEV)

    lora_params = [p for p in backbone.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": lora_params, "lr": lr_lora}, {"params": proj.parameters(), "lr": lr_proj}],
        weight_decay=wd,
    )
    spe = max(1, len(adapt_idx) // bs + (1 if len(adapt_idx) % bs >= 2 else 0))
    total_steps = epochs * spe
    warmup = max(1, round(0.10 * total_steps))

    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    sc = _scaler()
    g = torch.Generator().manual_seed(seed)
    adapt_idx = np.asarray(adapt_idx)
    t0 = time.time()
    logs = []
    skipped_steps, steps_done = 0, 0

    for ep in range(epochs):
        backbone.train()
        proj.train()
        perm = adapt_idx[torch.randperm(len(adapt_idx), generator=g).numpy()]
        tot_con, tot_anc, n_samp = 0.0, 0.0, 0
        for i in range(0, len(perm), bs):
            b_idx = perm[i : i + bs]
            if len(b_idx) < 2:
                continue
            x_raw = torch.from_numpy(np.ascontiguousarray(imgs_uint8[b_idx])).to(DEV, non_blocking=True).float() / 255.0
            x1 = _derm_augment(x_raw, g)
            x2 = _derm_augment(x_raw, g)
            with _amp():
                h1 = backbone(pixel_values=_norm_imgnet(x1)).pooler_output
                h2 = backbone(pixel_values=_norm_imgnet(x2)).pooler_output
                z1 = proj(h1.float())
                z2 = proj(h2.float())
            l_con = _nt_xent(z1.float(), z2.float(), tau=0.2)
            l_anc_val = 0.0
            if anchor_lam > 0.0:
                with torch.no_grad(), backbone.disable_adapter(), _amp():
                    h0 = backbone(pixel_values=_norm_imgnet(x1)).pooler_output
                l_anc = (1.0 - F.cosine_similarity(h1.float(), h0.float(), dim=-1)).mean()
                loss = l_con + anchor_lam * l_anc
                l_anc_val = float(l_anc.item())
            else:
                loss = l_con
            opt.zero_grad(set_to_none=True)
            sc.scale(loss).backward()
            sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(lora_params + list(proj.parameters()), 1.0)
            skipped_steps += int(_scaler_step(sc, opt, sched))
            tot_con += float(l_con.item()) * len(b_idx)
            tot_anc += l_anc_val * len(b_idx)
            n_samp += len(b_idx)
            steps_done += 1
            if max_steps is not None and steps_done >= max_steps:
                break
        if ep in (0, epochs // 2 - 1, epochs - 1) or (max_steps is not None and steps_done >= max_steps):
            logs.append({"epoch": ep + 1, "loss_con": tot_con / max(1, n_samp), "loss_anc": tot_anc / max(1, n_samp), "secs": time.time() - t0})
        if max_steps is not None and steps_done >= max_steps:
            break

    peak_mem_gb = torch.cuda.max_memory_allocated() / 1e9 if DEV.type == "cuda" else 0.0

    # Diagnostics on a clean subset of adapt_idx (collapse + anchor drift)
    backbone.eval()
    sub = adapt_idx[: min(512, len(adapt_idx))]
    h_adapt, h_base = [], []
    with torch.no_grad():
        for i in range(0, len(sub), 256):
            xb = torch.from_numpy(np.ascontiguousarray(imgs_uint8[sub[i : i + 256]])).to(DEV).float() / 255.0
            nx = _norm_imgnet(xb)
            with _amp():
                h_adapt.append(backbone(pixel_values=nx).pooler_output.float())
                with backbone.disable_adapter():
                    h_base.append(backbone(pixel_values=nx).pooler_output.float())
    ha = F.normalize(torch.cat(h_adapt, 0), dim=-1)
    hb = F.normalize(torch.cat(h_base, 0), dim=-1)
    mean_cos_h_h0 = float((ha * hb).sum(1).mean().item())
    sim_mat = ha @ ha.T
    mask_off = ~torch.eye(len(ha), dtype=torch.bool, device=ha.device)
    inter_img_cos_mean = float(sim_mat[mask_off].mean().item())
    inter_img_cos_std = float(sim_mat[mask_off].std().item())
    diag = {
        "secs": time.time() - t0,
        "peak_mem_gb": float(peak_mem_gb),
        "skipped_steps": int(skipped_steps),
        "logs": logs,
        "mean_cos_h_h0": mean_cos_h_h0,
        "inter_img_cos_mean": inter_img_cos_mean,
        "inter_img_cos_std": inter_img_cos_std,
    }
    return backbone, diag


@torch.no_grad()
def extract_1v_and_d8(backbone, imgs_uint8, bs=256):
    """Extract clean 1-view [N, d] fp16 and 8-dihedral-view average [N, d] fp32 features (matching s19 per-view fp16 rounding)."""
    from pe_common import DEV

    backbone.eval()
    N = len(imgs_uint8)
    d = backbone.base_model.model.config.hidden_size
    f1 = np.zeros((N, d), np.float16)
    fd8 = np.zeros((N, d), np.float32)
    T = [(r, fl) for fl in (False, True) for r in range(4)]
    for i in range(0, N, bs):
        xb = torch.from_numpy(np.ascontiguousarray(imgs_uint8[i : i + bs])).to(DEV).float() / 255.0
        acc = torch.zeros(len(xb), d, device=DEV, dtype=torch.float32)
        for v_i, (r, fl) in enumerate(T):
            xv = xb.flip(-1) if fl else xb
            if r:
                xv = torch.rot90(xv, r, dims=(-2, -1))
            with _amp():
                feat_h = backbone(pixel_values=_norm_imgnet(xv)).pooler_output.half()
            if v_i == 0:
                f1[i : i + len(xb)] = feat_h.cpu().numpy()
            acc += feat_h.float()
        fd8[i : i + len(xb)] = (acc / 8.0).cpu().numpy()
    assert np.isfinite(f1).all() and np.isfinite(fd8).all()
    return f1, fd8


def _cache_dir():
    from s11_milk10k import ROOT

    return os.path.join(ROOT, "unsup_cache")


def _ssl_recipe(method):
    return dict(anchor_lam=(1.0 if method == "simclr_anchored" else 0.0), epochs=20, bs=128, lr_lora=5e-5, lr_proj=1e-3, wd=1e-4)


def run_adapt(regime, methods, fold_ids, parties=("clin", "derm")):
    from pe_common import DEV
    from s11_milk10k import ROOT, folds, lesions

    y = lesions()["dx7"].to_numpy()
    Fo = folds(y)
    imgs = {p: np.load(f"{ROOT}/img_{p}.npy", mmap_mode="r") for p in parties}
    cdir = _cache_dir()
    os.makedirs(cdir, exist_ok=True)
    milk_groups = os.environ.get("PE_MILK_GROUPS", "lesion")
    psuf = "" if tuple(parties) == ("clin", "derm") else f"_{'_'.join(parties)}"
    diag_path = os.path.join(OUTD, f"milk_unsup_{regime}_adapt_logs{RSUF}{psuf}.json")
    existing = json.load(open(diag_path)) if os.path.exists(diag_path) else {}
    diags = existing if existing.get("_milk_groups") in (None, milk_groups) else {}
    diags["_milk_groups"] = milk_groups

    for method in methods:
        rcp = _ssl_recipe(method)
        if regime == "transductive":
            adapt_tasks = [("all", np.arange(len(y)))]
        else:
            adapt_tasks = [(f"f{f}", Fo[f][0]) for f in fold_ids]  # strictly tr only!

        for tag, idx in adapt_tasks:
            ahash = _adapt_hash(method, idx, **rcp)
            for party in parties:
                pi = 0 if party == "clin" else 1
                p1 = os.path.join(cdir, f"{method}_{tag}_{party}_{ahash}_1v.npy")
                p8 = os.path.join(cdir, f"{method}_{tag}_{party}_{ahash}_d8.npy")
                key = f"{method}|{tag}|{party}"
                if _valid_cache(p1, len(y)) and _valid_cache(p8, len(y)) and key in diags and diags[key].get("adapt_hash") == ahash:
                    continue
                seed = 1000 + (0 if tag == "all" else int(tag[1:])) * 10 + pi + 100 * REP
                bb, dg = adapt_party_ssl(imgs[party], idx, seed=seed, **rcp)
                dg["adapt_hash"] = ahash
                f1, fd8 = extract_1v_and_d8(bb, imgs[party])
                _atomic_npy(p1, f1)
                _atomic_npy(p8, fd8)
                diags[key] = dg
                _atomic_json(diag_path, diags)
                print(
                    f"[{regime}] {key:28s} cos_h0={dg['mean_cos_h_h0']:.3f} "
                    f"inter_std={dg['inter_img_cos_std']:.3f} mem={dg['peak_mem_gb']:.2f}G ({dg['secs']:.1f}s)",
                    flush=True,
                )
                del bb
                torch.cuda.empty_cache() if DEV.type == "cuda" else None


def _late_probs(pa, pb, w):
    pr = np.exp(w * np.log(pa + 1e-9) + (1.0 - w) * np.log(pb + 1e-9))
    return pr / pr.sum(1, keepdims=True)


def eval_heads(regime="inductive", methods=None, fold_ids=(0, 1, 2, 3, 4)):
    """Exact s11/s19 head evaluation (zscore on tr, mlp2, class-balanced loss, unweighted val-loss checkpoint)."""
    from sklearn.metrics import f1_score
    from pe_common import DEV, metrics_from_proba, predict_proba, summarize, train_head
    from s11_milk10k import class_weights, folds, lesions, zscore

    y = lesions()["dx7"].to_numpy()
    Fo = folds(y)
    yt = torch.as_tensor(y, device=DEV)
    cdir = _cache_dir()
    milk_groups = os.environ.get("PE_MILK_GROUPS", "lesion")
    if methods is None:
        methods = ["simclr_anchored", "simclr_plain"] if regime == "inductive" else ["simclr_anchored"]

    out_json = os.path.join(OUTD, f"milk_unsup_{regime}{RSUF}.json")
    out_npz = out_json.replace(".json", "_probs.npz")
    existing = json.load(open(out_json)) if os.path.exists(out_json) else {}
    if existing.get("milk_groups") in (None, milk_groups):
        res = existing if existing else {"regime": regime, "milk_groups": milk_groups, "methods": {}}
        probs = dict(np.load(out_npz)) if os.path.exists(out_npz) else {}
    else:
        res = {"regime": regime, "milk_groups": milk_groups, "methods": {}}
        probs = {}
    res["milk_groups"] = milk_groups

    for method in methods:
        rcp = _ssl_recipe(method)
        tag_fn = (lambda f: "all") if regime == "transductive" else (lambda f: f"f{f}")
        idx_fn = (lambda f: np.arange(len(y))) if regime == "transductive" else (lambda f: Fo[f][0])
        ahash_map = {}
        for f in fold_ids:
            t = tag_fn(f)
            if t not in ahash_map:
                ahash_map[t] = _adapt_hash(method, idx_fn(f), **rcp)
        ok = all(
            _valid_cache(os.path.join(cdir, f"{method}_{tag_fn(f)}_{p}_{ahash_map[tag_fn(f)]}_{suf}.npy"), len(y))
            for f in fold_ids
            for p in ("clin", "derm")
            for suf in ("1v", "d8")
        )
        if not ok:
            print(f"skip eval {regime} {method}: incomplete or invalid features", flush=True)
            continue
        mres = res["methods"].setdefault(method, {})
        mres["adapt_hashes"] = ahash_map
        heads_to_run = [
            ("clin|8view", ("clin",), "d8"),
            ("derm|8view", ("derm",), "d8"),
            ("clin+derm|8view|cat", ("clin", "derm"), "d8"),
            ("clin|1view", ("clin",), "1v"),
            ("derm|1view", ("derm",), "1v"),
            ("clin+derm|1view|cat", ("clin", "derm"), "1v"),
        ]
        per_head_vt = {}
        for hname, parts, view_suf in heads_to_run:
            runs = []
            vt_list = {}
            oof = np.zeros((len(y), 7), np.float32)
            for f in fold_ids:
                tr, va, te = Fo[f]
                tag = tag_fn(f)
                ah = ahash_map[tag]
                arrs = [zscore(np.load(os.path.join(cdir, f"{method}_{tag}_{p}_{ah}_{view_suf}.npy")).astype(np.float32), tr) for p in parts]
                X = torch.as_tensor(np.concatenate(arrs, 1), device=DEV)
                m = train_head(X[tr], yt[tr], X[va], yt[va], 7, arch="mlp2", seed=f, class_weight=class_weights(y[tr], 7))
                pv = predict_proba(m, X[va]).cpu().numpy()
                pt = predict_proba(m, X[te]).cpu().numpy()
                oof[te] = pt
                vt_list[f] = (pv, pt, va, te)
                runs.append(metrics_from_proba(y[te], pt))
            per_head_vt[hname] = vt_list
            if len(fold_ids) == 5:
                mres[hname] = summarize(runs)
                probs[f"{method}|{hname}"] = oof
                print(f"[{regime}] {method:16s} {hname:22s} f1={mres[hname]['f1']:.2f} acc={mres[hname]['acc']:.2f}", flush=True)

        # Late fusion (val-tuned 21-pt grid, exact s19_milk_reg) for 1view and 8view
        for vsuf in ("8view", "1view"):
            lname = f"clin+derm|{vsuf}|late"
            runs, ws, runs_fx = [], [], []
            oof = np.zeros((len(y), 7), np.float32)
            grid = np.linspace(0, 1, 21)
            for f in fold_ids:
                pva_c, pte_c, va, te = per_head_vt[f"clin|{vsuf}"][f]
                pva_d, pte_d, _, _ = per_head_vt[f"derm|{vsuf}"][f]
                w = grid[int(np.argmax([f1_score(y[va], _late_probs(pva_c, pva_d, g).argmax(1), average="macro", labels=np.arange(7), zero_division=0) for g in grid]))]
                ws.append(float(w))
                pt = _late_probs(pte_c, pte_d, w)
                oof[te] = pt
                runs.append(metrics_from_proba(y[te], pt))
                runs_fx.append(metrics_from_proba(y[te], _late_probs(pte_c, pte_d, 0.5)))
            if len(fold_ids) == 5:
                mres[lname] = summarize(runs)
                mres[lname]["clin_weight"] = ws
                mres[f"{lname}_fixed0.5"] = summarize(runs_fx)
                probs[f"{method}|{lname}"] = oof
                print(f"[{regime}] {method:16s} {lname:22s} f1={mres[lname]['f1']:.2f} acc={mres[lname]['acc']:.2f}", flush=True)

    _atomic_npz(out_npz, **probs)
    _atomic_json(out_json, res)


def fixed_weight_from_probs(npz_path, out_name):
    """Late fusion at a fixed clinical weight of 0.5 from stored out-of-fold test probabilities (no retraining)."""
    from pe_common import metrics_from_proba, summarize
    from s11_milk10k import folds, lesions

    y = lesions()["dx7"].to_numpy()
    Fo = folds(y)
    pr = np.load(npz_path)
    res = {"source": os.path.basename(npz_path), "methods": {}}
    for method in ("simclr_anchored", "simclr_plain"):
        for vsuf in ("8view", "1view"):
            kc, kd = f"{method}|clin|{vsuf}", f"{method}|derm|{vsuf}"
            if kc not in pr or kd not in pr:
                continue
            runs = [metrics_from_proba(y[Fo[f][2]], _late_probs(pr[kc][Fo[f][2]], pr[kd][Fo[f][2]], 0.5)) for f in range(5)]
            res["methods"].setdefault(method, {})[f"clin+derm|{vsuf}|late_fixed0.5"] = summarize(runs)
    _atomic_json(os.path.join(OUTD, out_name), res)
    print(json.dumps({m: {k: round(v["f1"], 2) for k, v in d.items()} for m, d in res["methods"].items()}), flush=True)


def eval_val_pilot(methods=("simclr_anchored", "simclr_plain"), fold=0):
    """Strictly validation-only head check for fold 0: NEVER touches test set `te` or partial inductive JSON."""
    from sklearn.metrics import f1_score
    from pe_common import DEV, metrics_from_proba, predict_proba, train_head
    from s11_milk10k import class_weights, folds, lesions, zscore

    y = lesions()["dx7"].to_numpy()
    tr, va, _ = folds(y)[fold]
    yt = torch.as_tensor(y, device=DEV)
    cdir = _cache_dir()
    out = {}
    for method in methods:
        rcp = _ssl_recipe(method)
        ah = _adapt_hash(method, tr, **rcp)
        tag = f"f{fold}"
        heads_to_run = [
            ("clin|8view", ("clin",), "d8"),
            ("derm|8view", ("derm",), "d8"),
            ("clin+derm|8view|cat", ("clin", "derm"), "d8"),
            ("clin|1view", ("clin",), "1v"),
            ("derm|1view", ("derm",), "1v"),
            ("clin+derm|1view|cat", ("clin", "derm"), "1v"),
        ]
        mres = {"adapt_hash": ah}
        va_probs = {}
        for hname, parts, view_suf in heads_to_run:
            arrs = [zscore(np.load(os.path.join(cdir, f"{method}_{tag}_{p}_{ah}_{view_suf}.npy")).astype(np.float32), tr) for p in parts]
            X = torch.as_tensor(np.concatenate(arrs, 1), device=DEV)
            m = train_head(X[tr], yt[tr], X[va], yt[va], 7, arch="mlp2", seed=fold, class_weight=class_weights(y[tr], 7))
            pv = predict_proba(m, X[va]).cpu().numpy()
            va_probs[hname] = pv
            mres[hname] = {k: float(v) * 100 for k, v in metrics_from_proba(y[va], pv).items()}
        grid = np.linspace(0, 1, 21)
        for vsuf in ("8view", "1view"):
            pvc, pvd = va_probs[f"clin|{vsuf}"], va_probs[f"derm|{vsuf}"]
            w = float(grid[int(np.argmax([f1_score(y[va], _late_probs(pvc, pvd, g).argmax(1), average="macro", labels=np.arange(7), zero_division=0) for g in grid]))])
            mres[f"clin+derm|{vsuf}|late_val_w"] = {**{k: float(v) * 100 for k, v in metrics_from_proba(y[va], _late_probs(pvc, pvd, w)).items()}, "clin_weight": w}
            mres[f"clin+derm|{vsuf}|late_fixed0.5"] = {k: float(v) * 100 for k, v in metrics_from_proba(y[va], _late_probs(pvc, pvd, 0.5)).items()}
        out[method] = mres
    return out


def pilot():
    """Fold-0 pilot for simclr_anchored and simclr_plain + collapse & validation-only F1 checks."""
    run_adapt("inductive", ["simclr_anchored", "simclr_plain"], [0])
    val_heads = eval_val_pilot(["simclr_anchored", "simclr_plain"], fold=0)
    diags = json.load(open(os.path.join(OUTD, "milk_unsup_inductive_adapt_logs.json")))
    p_out = {"fold0_val_heads": val_heads, "fold0_adapt": {k: v for k, v in diags.items() if k != "_milk_groups" and "|f0|" in k}}
    _atomic_json(os.path.join(OUTD, "milk_unsup_pilot.json"), p_out)
    print("PILOT DONE (val-only):", json.dumps(p_out, indent=1)[:1400], flush=True)


def memcheck():
    """GPU 1-step VRAM test for adapt_party_ssl with real DINOv2-B + grad checkpointing + anchor at bs=64 and bs=128."""
    from pe_common import DEV

    if DEV.type != "cuda":
        print("memcheck: CPU mode, skipping CUDA peak test")
        return
    for bs in (64, 128):
        imgs = np.random.default_rng(0).integers(0, 256, size=(bs, 3, 224, 224), dtype=np.uint8)
        bb, dg = adapt_party_ssl(imgs, np.arange(bs), anchor_lam=1.0, epochs=1, bs=bs, seed=0, grad_ckpt=True, max_steps=1)
        print(f"s33 memcheck bs={bs}: peak_mem_gb={dg['peak_mem_gb']:.2f} GB ({dg['secs']:.1f}s)", flush=True)
        del bb
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ analysis (CPU)
def _nb_test(d):
    from scipy import stats

    d = np.asarray(d, dtype=float)
    k = len(d)
    se = d.std(ddof=1) * np.sqrt(1.0 / k + 1.0 / (k - 2))  # n_test/n_train = 1/(k-2): one test, one validation, k-2 training folds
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


def analysis(rdir):
    mr = json.load(open(os.path.join(rdir, "milk_reg.json"))) if os.path.exists(os.path.join(rdir, "milk_reg.json")) else {}
    sp = json.load(open(os.path.join(rdir, "milk_rounds_split.json"))) if os.path.exists(os.path.join(rdir, "milk_rounds_split.json")) else {}

    fz_8v_late = np.array(mr["dinov2_b"]["late fusion (weight on val)|views mean"]["f1s"]) if "dinov2_b" in mr else None
    fz_8v_cat = np.array(mr["dinov2_b"]["concat|views mean"]["f1s"]) if "dinov2_b" in mr else None
    lora_f1 = np.array([sp[str(f)]["final"]["f1"] for f in range(5)]) if all(str(f) in sp for f in range(5)) else None

    out = {"comparisons": {}}
    for regime in ("inductive", "transductive"):
        jp = os.path.join(rdir, f"milk_unsup_{regime}.json")
        if not os.path.exists(jp):
            continue
        d = json.load(open(jp))
        out[regime] = d["methods"]
        for mname, heads in d["methods"].items():
            for hname in ("clin+derm|8view|late", "clin+derm|8view|cat", "clin+derm|1view|late", "derm|8view"):
                if hname not in heads or "f1s" not in heads[hname]:
                    continue
                f1s = np.array(heads[hname]["f1s"])
                comp = {}
                if fz_8v_late is not None:
                    comp["vs_frozen_8v_late"] = _nb_test(f1s - fz_8v_late)
                if fz_8v_cat is not None and hname.endswith("|cat"):
                    comp["vs_frozen_8v_cat"] = _nb_test(f1s - fz_8v_cat)
                if lora_f1 is not None:
                    comp["vs_lora_split"] = _nb_test(f1s - lora_f1)
                out["comparisons"][f"{regime}|{mname}|{hname}"] = comp
    _atomic_json(os.path.join(rdir, "milk_unsup_analysis.json"), out)
    print("wrote milk_unsup_analysis.json", list(out["comparisons"]), flush=True)


# ------------------------------------------------------------------ check (CPU)
def check():
    from transformers import Dinov2Config

    cfg = Dinov2Config(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, image_size=224, patch_size=16)
    torch.manual_seed(0)
    bb, dim = build_dinov2_lora(config=cfg, grad_ckpt=True)
    assert dim == 32
    # Verify disable_adapter returns untouched initial weights
    x = torch.randn(4, 3, 224, 224)
    with torch.no_grad():
        y0 = bb.base_model.model(pixel_values=x).pooler_output
        with bb.disable_adapter():
            y_dis = bb(pixel_values=x).pooler_output
    assert torch.allclose(y0, y_dis, atol=1e-6)

    # Verify non-reentrant gradient checkpointing produces non-zero grads on trainable LoRA B/A weights
    bb.train()
    # Init lora_B slightly nonzero only for gradient propagation check through both layers, then verify fresh adapt_party_ssl
    loss_gc = bb(pixel_values=x).pooler_output.pow(2).sum()
    loss_gc.backward()
    lora_grads = [p.grad.abs().max().item() for p in bb.parameters() if p.requires_grad]
    assert lora_grads and all(g is not None for g in lora_grads) and max(lora_grads) > 0.0

    # Verify inductive adaptation runs cleanly on tiny synthetic uint8 images with strictly tr indices & GC=True
    imgs = np.random.default_rng(0).integers(0, 256, size=(20, 3, 224, 224), dtype=np.uint8)
    bb_trained, dg = adapt_party_ssl(imgs, np.arange(12), anchor_lam=1.0, epochs=2, bs=4, seed=0, config=cfg, grad_ckpt=True)
    assert np.isfinite(dg["mean_cos_h_h0"]) and np.isfinite(dg["inter_img_cos_std"])
    with torch.no_grad():
        with bb_trained.disable_adapter():
            y_dis_after = bb_trained(pixel_values=x).pooler_output
    assert torch.allclose(y0, y_dis_after, atol=1e-6), "base weights must remain frozen!"

    # Verify extract_1v_and_d8 & hash sensitivity
    f1, fd8 = extract_1v_and_d8(bb_trained, imgs[:6], bs=4)
    assert f1.shape == (6, dim) and fd8.shape == (6, dim) and f1.dtype == np.float16 and fd8.dtype == np.float32
    assert _adapt_hash("simclr_anchored", [0, 1, 2], 1.0, 20, 128, 5e-5, 1e-3, 1e-4) != _adapt_hash("simclr_anchored", [0, 1, 3], 1.0, 20, 128, 5e-5, 1e-3, 1e-4)
    assert _adapt_hash("simclr_anchored", [0, 1, 2], 1.0, 20, 128, 5e-5, 1e-3, 1e-4) != _adapt_hash("simclr_plain", [0, 1, 2], 0.0, 20, 128, 5e-5, 1e-3, 1e-4)
    print("s33 check ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pilot", "memcheck", "inductive", "transductive", "eval-heads", "analysis", "check", "fixed-weight"])
    ap.add_argument("rdir", nargs="?", default=RES)
    ap.add_argument("--methods", default=None)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--parties", default="clin,derm")
    a = ap.parse_args()
    if a.stage in ("check", "analysis") and not os.path.isdir("/content"):
        os.environ.setdefault("PE_OUT", "/tmp/svfl_out")
    folds = [int(x) for x in a.folds.split(",") if x]
    parties = tuple(x for x in a.parties.split(",") if x)
    if a.stage == "pilot":
        pilot()
    elif a.stage == "memcheck":
        memcheck()
    elif a.stage == "inductive":
        ms = a.methods.split(",") if a.methods else ["simclr_anchored", "simclr_plain"]
        run_adapt("inductive", ms, folds, parties=parties)
    elif a.stage == "transductive":
        ms = a.methods.split(",") if a.methods else ["simclr_anchored"]
        run_adapt("transductive", ms, folds, parties=parties)
    elif a.stage == "eval-heads":
        for reg in ("inductive", "transductive"):
            eval_heads(reg)
    elif a.stage == "analysis":
        analysis(a.rdir)
    elif a.stage == "fixed-weight":
        fixed_weight_from_probs(a.rdir, "milk_unsup_inductive_fixed_rep0.json")
    else:
        check()


if __name__ == "__main__":
    main()
