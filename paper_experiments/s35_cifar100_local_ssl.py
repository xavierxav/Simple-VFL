"""Stage 35 - Local unsupervised adaptation before one upload on CIFAR-100 quadrants (the missing cell of stage 34).

Question: on strongly complementary synthetic views (CIFAR-100 cut into four 16x16 quadrants, stage 34), does each party
adapting its own CLIP-B/16 encoder WITHOUT labels and WITHOUT interaction, then uploading features once, recover the gain
of LoRA split learning over one upload of frozen features?

Pre-specified before any run (commit of this file precedes the Kaggle run):
  - Encoder CLIP-B/16 only (largest stage-34 gap: one upload 4q 56.62 % vs LoRA split 4q 77.77 %), one adaptation seed.
  - Variant: unanchored SimCLR (NT-Xent, tau 0.2), chosen because it was the best variant on MILK10k (stage 33);
    no other variant is run here. LoRA r=16, alpha=16 on attention q/v of every block, projection 768-512-128,
    AdamW (LoRA 5e-5, projection 1e-3, wd 1e-4), 10 % warmup + cosine, batch 128, 5 epochs, fp16 autocast.
  - Each party q0..q3 adapts on ITS OWN quadrant of the 50,000 CIFAR-100 training images only (no test image).
  - SimCLR views: random resized crop (area 0.2-1, aspect 3/4-4/3, impossible draws re-sampled, then full crop) of
    the 16x16 quadrant rendered at 224 px, horizontal flip, colour jitter with p=0.8 in a fixed order (brightness,
    contrast, saturation factors in [0.6, 1.4]; hue as a rotation of +-0.1 turn around the grey axis, as in stage 33,
    not torchvision's HSV shift), greyscale with p=0.2. 390 full batches per epoch (the last 80 images of each
    shuffled epoch are dropped).
  - Upload: clean pooler features at 224 px (bilinear antialiased resize, as in stage 34), fp16.
  - Server heads: exactly stage 34's one-upload heads (mlp2, split_val 45k/5k, seeds 0,1,2); test = 10k CIFAR test.
  - Primary readout: ssl|4q against oneupload|4q and LoRA split 4q (stage 34). Reported as the share of the LoRA gain
    recovered, (ssl4q - ou4q) / (lora4q - ou4q). Reading rule: >= 1/2 -> "this local adaptation recovers most of the gain";
    < 1/2 -> "this local adaptation recovers less than half of the gain" (the residual is not attributed causally to
    interaction: supervision, augmentation and schedule also differ). Head seeds (0,1,2) vary the head initialisation
    and the validation split, not the adaptation.
  - Secondary: ssl|1q (q3) vs LoRA 1q, and the complementarity gain under SSL (ssl4q - ssl1q).

  python s35_cifar100_local_ssl.py smoke   (30 real GPU steps on q3: memory, speed, LoRA updates)
  python s35_cifar100_local_ssl.py adapt  [--parties q3,q0,q1,q2] [--epochs 5]
  python s35_cifar100_local_ssl.py heads  [--seeds 0,1,2]
  python s35_cifar100_local_ssl.py analysis [RESULTS_DIR]
  python s35_cifar100_local_ssl.py check   (CPU smoke test on a tiny random CLIP)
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
ENC = "clip_b16"
PARTIES = ("q0", "q1", "q2", "q3")
RECIPE = dict(epochs=5, bs=128, lr_lora=5e-5, lr_proj=1e-3, wd=1e-4, tau=0.2, rank=16, alpha=16)


def _root():
    from s34_cifar100_quadrants import ROOT

    return ROOT


AUG_VERSION = "v1"


def _seed(party):
    return 3500 + PARTIES.index(party)


def _feat_path(party, h):
    d = os.environ.get("PE_SSL_CACHE", os.path.join(_root(), "ssl_cache"))
    return os.path.join(d, f"ssl_{ENC}_{party}_{h}.npy")


def _hash(party, recipe):
    key = {"party": party, "enc": ENC, "seed": _seed(party), "aug": AUG_VERSION, **recipe}
    return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]


def build_clip_lora(config=None, rank=16, alpha=16, grad_ckpt=True):
    from peft import LoraConfig, get_peft_model
    from transformers import CLIPVisionModel

    from pe_encoders import HF

    base = CLIPVisionModel(config) if config is not None else CLIPVisionModel.from_pretrained(HF[ENC])
    if grad_ckpt and hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(base, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, target_modules=["q_proj", "v_proj"]))
    n_lora = sum(1 for n, _ in model.named_parameters() if "lora_A" in n)
    assert n_lora == 2 * base.config.num_hidden_layers, n_lora
    if grad_ckpt and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    return model, base.config.hidden_size


def _norm(x):
    from pe_encoders import CLIPN

    m = torch.tensor(CLIPN[0], device=x.device, dtype=x.dtype)[None, :, None, None]
    s = torch.tensor(CLIPN[1], device=x.device, dtype=x.dtype)[None, :, None, None]
    return (x - m) / s


def simclr_view(x, g, size=224):
    """x: [B,3,16,16] in [0,1] -> augmented [B,3,size,size]; crop sampled on the quadrant, rendered directly at `size`."""
    B, dev = x.shape[0], x.device
    sw, sh = torch.ones(B), torch.ones(B)
    todo = torch.ones(B, dtype=torch.bool)
    for _ in range(10):  # torchvision-style rejection: re-sample crops that do not fit, else keep the full quadrant
        area = torch.empty(B).uniform_(0.2, 1.0, generator=g)
        ar = torch.exp(torch.empty(B).uniform_(math.log(3 / 4), math.log(4 / 3), generator=g))
        w_, h_ = torch.sqrt(area * ar), torch.sqrt(area / ar)
        ok = todo & (w_ <= 1.0) & (h_ <= 1.0)
        sw, sh = torch.where(ok, w_, sw), torch.where(ok, h_, sh)
        todo = todo & ~ok
        if not todo.any():
            break
    cx = (torch.rand(B, generator=g) * 2 - 1) * (1 - sw)
    cy = (torch.rand(B, generator=g) * 2 - 1) * (1 - sh)
    flip = torch.where(torch.rand(B, generator=g) < 0.5, -1.0, 1.0)
    theta = torch.zeros(B, 2, 3)
    theta[:, 0, 0], theta[:, 1, 1], theta[:, 0, 2], theta[:, 1, 2] = sw * flip, sh, cx, cy
    grid = F.affine_grid(theta.to(dev), [B, 3, size, size], align_corners=False)
    v = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    # colour jitter with p=0.8 (brightness, contrast, saturation 0.4; hue 0.1 as a rotation around the grey axis)
    jit = (torch.rand(B, generator=g) < 0.8).to(dev)[:, None, None, None]
    b = torch.empty(B, 1, 1, 1).uniform_(0.6, 1.4, generator=g).to(dev)
    c = torch.empty(B, 1, 1, 1).uniform_(0.6, 1.4, generator=g).to(dev)
    s = torch.empty(B, 1, 1, 1).uniform_(0.6, 1.4, generator=g).to(dev)
    ang = torch.empty(B).uniform_(-0.1 * 2 * math.pi, 0.1 * 2 * math.pi, generator=g).to(dev)
    w = (v * b).clamp(0, 1)
    luma = (0.2989 * w[:, 0:1] + 0.5870 * w[:, 1:2] + 0.1140 * w[:, 2:3]).mean(dim=(-2, -1), keepdim=True)
    w = (luma + c * (w - luma)).clamp(0, 1)
    gray = 0.2989 * w[:, 0:1] + 0.5870 * w[:, 1:2] + 0.1140 * w[:, 2:3]
    w = (gray + s * (w - gray)).clamp(0, 1)
    ca, sa = torch.cos(ang)[:, None, None], torch.sin(ang)[:, None, None]
    k, s3 = 1.0 / 3.0, math.sqrt(1.0 / 3.0)
    r0, g0, b0 = w[:, 0], w[:, 1], w[:, 2]
    r1 = (ca + k * (1 - ca)) * r0 + (k * (1 - ca) - s3 * sa) * g0 + (k * (1 - ca) + s3 * sa) * b0
    g1 = (k * (1 - ca) + s3 * sa) * r0 + (ca + k * (1 - ca)) * g0 + (k * (1 - ca) - s3 * sa) * b0
    b1 = (k * (1 - ca) - s3 * sa) * r0 + (k * (1 - ca) + s3 * sa) * g0 + (ca + k * (1 - ca)) * b0
    w = torch.stack([r1, g1, b1], 1).clamp(0, 1)
    v = torch.where(jit, w, v)
    # greyscale with p=0.2
    gr = (torch.rand(B, generator=g) < 0.2).to(dev)[:, None, None, None]
    gv = (0.2989 * v[:, 0:1] + 0.5870 * v[:, 1:2] + 0.1140 * v[:, 2:3]).expand(-1, 3, -1, -1)
    return torch.where(gr, gv, v)


def adapt_party(imgs_uint8, idx, seed, recipe, config=None, size=224, max_steps=None, grad_ckpt=True):
    from pe_common import DEV, seed_all
    from s33_milk_unsup_adapt import _amp, _nt_xent, _scaler, _scaler_step

    seed_all(seed)
    if DEV.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    bb, dim = build_clip_lora(config=config, rank=recipe["rank"], alpha=recipe["alpha"], grad_ckpt=grad_ckpt)
    bb = bb.to(DEV)
    proj = nn.Sequential(nn.Linear(dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, 128)).to(DEV)
    lora = [p for p in bb.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": lora, "lr": recipe["lr_lora"]}, {"params": proj.parameters(), "lr": recipe["lr_proj"]}],
                            weight_decay=recipe["wd"])
    bs, epochs = recipe["bs"], recipe["epochs"]
    spe = len(idx) // bs
    total = epochs * spe if max_steps is None else min(max_steps, epochs * spe)
    warm = max(1, round(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: (st + 1) / warm if st < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (st - warm) / max(1, total - warm)))))
    sc, g = _scaler(), torch.Generator().manual_seed(seed)
    t0, steps, skipped, logs = time.time(), 0, 0, []
    bb.train(), proj.train()
    for ep in range(epochs):
        perm = idx[torch.randperm(len(idx), generator=g).numpy()]
        tot, n = 0.0, 0
        for i in range(0, spe * bs, bs):
            x = torch.from_numpy(np.ascontiguousarray(imgs_uint8[perm[i : i + bs]])).to(DEV).float() / 255.0
            x1, x2 = simclr_view(x, g, size), simclr_view(x, g, size)
            with _amp():
                h = bb(pixel_values=_norm(torch.cat([x1, x2], 0))).pooler_output
                z = proj(h.float())
            loss = _nt_xent(z[: len(x)].float(), z[len(x) :].float(), tau=recipe["tau"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite SimCLR loss at step {steps}")
            opt.zero_grad(set_to_none=True)
            sc.scale(loss).backward()
            sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(lora + list(proj.parameters()), 1.0)
            skipped += int(_scaler_step(sc, opt, sched))
            tot, n, steps = tot + float(loss.item()) * len(x), n + len(x), steps + 1
            if steps % 100 == 0:
                print(f"  step {steps}/{total} loss {tot / n:.4f} ({time.time() - t0:.0f}s)", flush=True)
            if steps >= total:
                break
        logs.append({"epoch": ep + 1, "loss": tot / max(1, n), "secs": time.time() - t0})
        if steps >= total:
            break
    return bb, {"secs": time.time() - t0, "steps": steps, "skipped_steps": skipped, "logs": logs,
                "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if DEV.type == "cuda" else 0.0}


@torch.no_grad()
def extract_clean(bb, imgs_uint8, size=224, bs=256):
    from pe_common import DEV
    from s33_milk_unsup_adapt import _amp

    bb.eval()
    out = []
    for i in range(0, len(imgs_uint8), bs):
        x = torch.from_numpy(np.ascontiguousarray(imgs_uint8[i : i + bs])).to(DEV).float() / 255.0
        x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
        with _amp():
            out.append(bb(pixel_values=_norm(x)).pooler_output.float().cpu())
    a = torch.cat(out).numpy().astype(np.float16)
    assert np.isfinite(a.astype(np.float32)).all()
    return a


def run_adapt(parties, epochs):
    from pe_common import DEV
    from s34_cifar100_quadrants import _atomic_json, _atomic_npy, load_quadrants

    recipe = dict(RECIPE, epochs=epochs)
    quads, y, ntr = load_quadrants()
    idx = np.arange(ntr)  # training images only; the 10k test images are never seen during adaptation
    diag_path = os.path.join(OUTD, "cifar100_ssl_adapt_logs.json")
    diags = json.load(open(diag_path)) if os.path.exists(diag_path) else {}
    for p in parties:
        h = _hash(p, recipe)
        fp = _feat_path(p, h)
        if os.path.exists(fp) and diags.get(p, {}).get("hash") == h:
            continue
        print(f"[adapt] {p} recipe={recipe}", flush=True)
        bb, dg = adapt_party(quads[p], idx, seed=_seed(p), recipe=recipe)
        moved = sum(float(t.detach().abs().sum()) for n, t in bb.named_parameters() if "lora_B" in n)
        assert moved > 0, "LoRA B did not move"
        dg["lora_B_abs_sum"] = moved
        a = extract_clean(bb, quads[p])
        _atomic_npy(fp, a)
        import peft
        import transformers

        dg.update(hash=h, recipe=recipe, seed=_seed(p), aug=AUG_VERSION, n_adapt=int(len(idx)), torch=torch.__version__,
                  transformers=transformers.__version__, peft=peft.__version__)
        diags = json.load(open(diag_path)) if os.path.exists(diag_path) else {}
        diags[p] = dg
        _atomic_json(diag_path, diags)
        print(f"[adapt] {p} done {dg['secs']:.0f}s mem={dg['peak_mem_gb']:.1f}G -> {fp}", flush=True)
        del bb
        torch.cuda.empty_cache() if DEV.type == "cuda" else None


def run_heads(seeds, epochs):
    from pe_common import DEV, evaluate_all, fmt, predict_proba, split_val, train_head
    from s34_cifar100_quadrants import NCLS, _atomic_json, _atomic_npz, _merge_seed_summary, load_quadrants

    recipe = dict(RECIPE, epochs=epochs)
    _, y, ntr = load_quadrants()
    te = np.arange(ntr, len(y))
    yt = torch.as_tensor(y, device=DEV)
    Fm = {}
    for p in PARTIES:
        a = np.load(_feat_path(p, _hash(p, recipe)))
        assert a.shape == (len(y), 768) and np.isfinite(a.astype(np.float32)).all(), (p, a.shape)
        Fm[p] = torch.as_tensor(a, device=DEV).float()
    cfgs = {"ssl|q0": ["q0"], "ssl|q1": ["q1"], "ssl|q2": ["q2"], "ssl|1q": ["q3"], "ssl|4q": list(PARTIES)}
    res = {"encoder": ENC, "recipe": recipe, "cells": {}}
    preds = {}
    for cname, parts in cfgs.items():
        X = torch.stack([Fm[p] for p in parts], 1)
        runs = {}
        for s in seeds:
            tr, va = split_val(ntr, s, 0.1, y[:ntr])
            m = train_head(X[tr], yt[tr], X[va], yt[va], NCLS, arch="mlp2", seed=s)
            runs[s] = evaluate_all(m, X[te], yt[te])
            preds[f"{ENC}|{cname}_s{s}"] = predict_proba(m, X[te]).argmax(1).cpu().numpy().astype(np.int16)
        cell = _merge_seed_summary({}, runs, extra_meta={"messages_seq": 1, "parties": parts})
        res["cells"][cname] = cell
        print(f"{ENC:10s} {cname:10s} {fmt(cell)}", flush=True)
    out = os.path.join(OUTD, "cifar100_ssl.json")
    _atomic_json(out, res)
    _atomic_npz(out.replace(".json", "_preds.npz"), y_te=y[te], **preds)


def analysis(rdir):
    ssl = json.load(open(os.path.join(rdir, "cifar100_ssl.json")))["cells"]
    s34 = json.load(open(os.path.join(rdir, "cifar100_comp_analysis.json")))["encoders"][ENC]

    def acc(cell):
        bs = cell["by_seed"]
        assert sorted(bs, key=int) == ["0", "1", "2"], sorted(bs)
        return np.array([bs[k]["acc"] for k in sorted(bs, key=int)])

    out = {"encoder": ENC}
    for q in ("1q", "4q"):
        a_ssl = acc(ssl[f"ssl|{q}"])
        ou, lo = s34["cells"][f"oneupload|{q}"]["acc"], s34["cells"][f"lora_split|{q}"]["acc"]
        assert lo > ou, (q, lo, ou)
        out[q] = {"ssl": float(a_ssl.mean()), "ssl_sd": float(a_ssl.std(ddof=1)), "oneupload": ou, "lora": lo,
                  "recovered_share": float((a_ssl.mean() - ou) / (lo - ou))}
    out["comp_gain_ssl"] = out["4q"]["ssl"] - out["1q"]["ssl"]
    out["reading"] = "recovers most of the gain" if out["4q"]["recovered_share"] >= 0.5 else "recovers less than half of the gain"
    print(json.dumps(out, indent=1))
    with open(os.path.join(rdir, "cifar100_ssl_analysis.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def check():
    from transformers import CLIPVisionConfig

    cfg = CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, image_size=32, patch_size=8)
    g = torch.Generator().manual_seed(0)
    x = torch.rand(6, 3, 16, 16)
    v = simclr_view(x, g, size=32)
    assert v.shape == (6, 3, 32, 32) and torch.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
    imgs = (np.random.RandomState(0).rand(20, 3, 16, 16) * 255).astype(np.uint8)
    rec = dict(RECIPE, epochs=1, bs=8)
    bb, dg = adapt_party(imgs, np.arange(16), seed=0, recipe=rec, config=cfg, size=32, grad_ckpt=False)
    assert dg["steps"] == 2, dg
    moved = sum(float(p.detach().abs().sum()) for n, p in bb.named_parameters() if "lora_B" in n)
    assert moved > 0, "LoRA B did not move"
    a = extract_clean(bb, imgs, size=32)
    assert a.shape == (20, 32) and a.dtype == np.float16
    print("check OK", dg["logs"])


def smoke(steps=30):
    """Real CLIP-B/16, gradient checkpointing and AMP on party q3 for a few steps: memory, speed, LoRA updates."""
    from s34_cifar100_quadrants import _atomic_json, load_quadrants

    quads, _, ntr = load_quadrants()
    bb, dg = adapt_party(quads["q3"], np.arange(ntr), seed=0, recipe=RECIPE, max_steps=steps)
    dg["lora_B_abs_sum"] = sum(float(t.detach().abs().sum()) for n, t in bb.named_parameters() if "lora_B" in n)
    dg["secs_per_step"] = dg["secs"] / max(1, dg["steps"])
    dg["est_hours_per_party"] = dg["secs_per_step"] * RECIPE["epochs"] * (ntr // RECIPE["bs"]) / 3600
    assert dg["steps"] == steps and dg["lora_B_abs_sum"] > 0, dg
    _atomic_json(os.path.join(OUTD, "cifar100_ssl_smoke.json"), dg)
    print("smoke OK", json.dumps(dg), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["smoke", "adapt", "heads", "analysis", "check"])
    ap.add_argument("rdir", nargs="?", default=RES)
    ap.add_argument("--parties", default="q3,q0,q1,q2")
    ap.add_argument("--epochs", type=int, default=RECIPE["epochs"])
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    if a.stage == "adapt":
        run_adapt([p for p in a.parties.split(",") if p], a.epochs)
    elif a.stage == "heads":
        run_heads([int(s) for s in a.seeds.split(",")], a.epochs)
    elif a.stage == "smoke":
        smoke()
    elif a.stage == "analysis":
        analysis(a.rdir)
    else:
        check()


if __name__ == "__main__":
    main()
