"""Stage 30 - split learning with CLIP-L/14 bottoms adapted by LoRA: does adapting the encoder of the one-upload reference
(CLIP-L) beat one upload of its features?  WorldStrat (stage 28 folds) and VertiBench Satellite (stage 26 site folds).

Recipe of the CLIP-B LoRA runs (stages 28 and 29) with CLIP-L/14 in place of CLIP-B/16: LoRA r=16 (alpha 16, no dropout,
peft's initialisation) on the attention query/value projections of every layer, one adapter per party, rest frozen; top
Linear(sum d,1000)-BN-ReLU-Linear; AdamW wd 1e-4, one-cycle (pct 0.15), peak lr 5e-4 (LoRA) and 1e-3 (top); flip +
random-resized-crop; 10 epochs; checkpoint with the lowest validation loss; fp16 autocast with loss scaling on a T4.
  ws  batch 64 areas, class-weighted loss, SPOT at 224 px and 4 random S2 RGB revisits per area and step (16 at evaluation,
      party B averages their embeddings), inputs standardised per band, validation fold k+1 (as stage 28).
  vb  batch 32 areas, 16 parties, 224 px RGB composites with the parties' standardisation, validation rows of stage 26
      (group_val, seed = fold), no class weights (as stage 29 / pe_split.train_split).
Two implementation changes make 16 CLIP-L bottoms fit a 16 GB T4; neither changes the model or its gradients:
  - the parties' bottoms share one copy of the frozen CLIP-L weights; each party has its own LoRA factors (A_k, B_k);
  - a step computes the parties' embeddings without keeping activations, the label owner's loss and its gradient with
    respect to the embeddings, then re-runs each party's bottom on chunks of the batch and back-propagates that gradient
    (exact: the bottoms have no batch-dependent layer and no dropout).  A party that does not keep its activations between
    the upload and the gradient download does the same in split learning.
Test predictions are made once, with the selected checkpoint (stage 28 also scored the test fold after every epoch, for
its learning curves); messages and bytes are counted as in stages 28 and 29.
Outputs ($PE_OUT): ws_par_split_clipl_lora_f{k}.json (+_probs.npz; s28 analysis reads them as recipe clipl_lora) and
vb_site_lora_l14_f{k}.json (+_probs.npz; s29 analysis, kind clip_l14_lora).

  python s30_clipl_lora.py ws --folds 0,1,2
  python s30_clipl_lora.py vb --folds 0,1
  python s30_clipl_lora.py vb --folds 0,1 --lr-lora 1e-4 --epochs 5   (lower-rate recipe; outputs vb_site_lora_l14_lr1e-4_e5_f{k})
  python s30_clipl_lora.py check          (CPU: chunked gradients == plain back-propagation, on a small random CLIP)
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

L14 = "openai/clip-vit-large-patch14"
RANK, ALPHA = 16, 16
LR_LORA, LR_TOP, WD, EPOCHS = 5e-4, 1e-3, 1e-4, 10
EPOCHS_VB = None  # --epochs (vb): None keeps stage 29's 10 epochs
CHUNK = int(os.environ.get("PE_CHUNK", "16"))  # images per re-run chunk with gradients (activations kept)
CHUNK_NG = int(os.environ.get("PE_CHUNK_NG", "64"))  # images per chunk without gradients
OUTD = os.environ.get("PE_OUT", "/content/results")


def build(K, n_cls, stats=None, config=None):
    """K parties sharing one frozen CLIP vision tower, each with its own LoRA on q/v; top as stages 28/29.
    stats: per-channel (mean, std) applied to [0,1] inputs (vb); None: inputs already standardised (ws).
    config: a CLIPVisionConfig for a randomly initialised tower (check), else the pre-trained CLIP-L/14."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import CLIPVisionModel

    class LoRALinear(nn.Module):
        def __init__(self, base, cur):
            super().__init__()
            self.base, self.cur = base, cur
            self.A = nn.Parameter(torch.empty(K, RANK, base.in_features))
            self.B = nn.Parameter(torch.zeros(K, base.out_features, RANK))
            for k in range(K):
                nn.init.kaiming_uniform_(self.A.data[k], a=math.sqrt(5))  # peft's default for lora_A; lora_B = 0

        def forward(self, x):
            k = self.cur[0]
            return self.base(x) + F.linear(F.linear(x, self.A[k]), self.B[k]) * (ALPHA / RANK)

    class Bottoms(nn.Module):
        def __init__(self):
            super().__init__()
            self.cur = [0]  # the party whose adapter is active (shared with the LoRA layers)
            if config is not None:
                net = CLIPVisionModel(config)
            else:
                try:
                    net = CLIPVisionModel.from_pretrained(L14, attn_implementation="sdpa")
                except (ValueError, TypeError, ImportError):
                    net = CLIPVisionModel.from_pretrained(L14)
            for p in net.parameters():
                p.requires_grad_(False)
            # attention modules found by their q/v projections (the module tree differs across transformers versions)
            attn = [m for m in net.modules() if isinstance(getattr(m, "q_proj", None), nn.Linear) and isinstance(getattr(m, "v_proj", None), nn.Linear)]
            assert len(attn) == net.config.num_hidden_layers, f"{len(attn)} attention modules for {net.config.num_hidden_layers} layers"
            for a in attn:
                a.q_proj = LoRALinear(a.q_proj, self.cur)
                a.v_proj = LoRALinear(a.v_proj, self.cur)
            self.net, self.dim = net, net.config.hidden_size
            if stats is not None:
                self.register_buffer("m", torch.tensor(stats[0], dtype=torch.float32)[None, :, None, None])
                self.register_buffer("s", torch.tensor(stats[1], dtype=torch.float32)[None, :, None, None])
            else:
                self.m = self.s = None

        def forward(self, x, k):
            self.cur[0] = k
            if self.m is not None:
                x = (x - self.m) / self.s
            return self.net(pixel_values=x).pooler_output

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.K = K
            self.bottoms = Bottoms()
            d = K * self.bottoms.dim
            self.top = nn.Sequential(nn.Linear(d, 1000), nn.BatchNorm1d(1000), nn.ReLU(), nn.Linear(1000, n_cls))

    return Net()


def f32(t):
    """Half-precision outputs of autocast regions to fp32; fp32 / fp64 (check) left as they are."""
    import torch

    return t.float() if t.dtype in (torch.float16, torch.bfloat16) else t


def embed(model, k, x, R, chunk):
    """Party k's embeddings of n areas from x [n*R,3,H,W] (R images per area, averaged), in chunks of ~chunk images."""
    import torch

    n = x.shape[0] // R
    per = max(1, chunk // R)
    out = [f32(model.bottoms(x[i * R : (i + per) * R], k)).view(-1, R, model.bottoms.dim).mean(1) for i in range(0, n, per)]
    return torch.cat(out)


def amp():
    import torch

    if not torch.cuda.is_available():
        return torch.autocast("cpu", enabled=False)
    from pe_split import amp as _amp

    return _amp()


def step(model, xs, Rs, yb, w, opt, sched, sc):
    """One split-learning step with exact chunked back-propagation.  xs: per party [B*R_k,3,H,W]; Rs: images per area."""
    import torch
    import torch.nn.functional as F

    with torch.no_grad(), amp():
        z = torch.cat([embed(model, k, x, R, CHUNK_NG) for k, (x, R) in enumerate(zip(xs, Rs))], 1)
    z.requires_grad_(True)
    with amp():
        loss = F.cross_entropy(f32(model.top(z)), yb, weight=w)
    opt.zero_grad(set_to_none=True)
    sc.scale(loss).backward()  # top gradients, and the (scaled) gradient of the loss w.r.t. the uploaded embeddings
    gz = z.grad.split(model.bottoms.dim, 1)
    B = len(yb)
    for k, (x, R) in enumerate(zip(xs, Rs)):  # each party: re-run on chunks, back-propagate the downloaded gradient
        per = max(1, CHUNK // R)
        for i in range(0, B, per):
            with amp():
                e = embed(model, k, x[i * R : (i + per) * R], R, CHUNK)
            e.backward(gz[k][i : i + per])
    sc.step(opt)
    sc.update()
    sched.step()
    return loss.item()


def predict(model, batches, Rs):
    """batches: iterable of per-party input lists -> logits (eval mode, no gradients)."""
    import torch

    was = model.training
    model.eval()
    out = []
    with torch.no_grad(), amp():
        for xs in batches:
            z = torch.cat([embed(model, k, x, R, CHUNK_NG) for k, (x, R) in enumerate(zip(xs, Rs))], 1)
            out.append(model.top(z).float())
    model.train(was)
    return torch.cat(out)


def optimiser(model, total):
    import torch

    lora = [p for p in model.bottoms.parameters() if p.requires_grad]
    groups = [{"params": lora, "lr": LR_LORA}, {"params": list(model.top.parameters()), "lr": LR_TOP}]
    opt = torch.optim.AdamW(groups, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=total, pct_start=0.15)
    return opt, sched


def trainable_state(model):
    keep = {n for n, p in model.named_parameters() if p.requires_grad}
    return {n: v.detach().clone() for n, v in model.state_dict().items() if n in keep or "running" in n or "num_batches" in n}


def atomic_json(path, obj):
    with open(path + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(path + ".tmp", path)


# ------------------------------------------------------------------ WorldStrat (stage 28 data, folds and accounting)
def ws(fold_ids):
    import torch
    import torch.nn.functional as F

    from pe_common import DEV, metrics_from_proba, seed_all
    from pe_split import _augment, scaler
    from s28_ws_parity import C, GPU, RECIPES, RGB, Data, cw, labels_folds, save_npz, split_idx

    cfg = RECIPES["clipl_lora"]
    D = Data()
    y, f, _ = labels_folds()
    yt = torch.as_tensor(y, device=DEV)
    allrev = np.arange(16)
    R_tr, bs, ebs = cfg["R"], cfg["bs"], 16

    def inputs(idx, revs, train, g):
        xa = D.spot_b(idx, cfg["spot"], z=cfg["z"])
        xb = D.s2_b(idx, revs, cfg["s2_bands"], cfg["s2"], z=cfg["z"])
        if train:
            xa = _augment(xa, g)
            xb = _augment(xb.flatten(0, 1), g).view(xb.shape)
        return [xa.contiguous(), xb.flatten(0, 1).contiguous()]

    def logits(model, idx):
        return predict(model, (inputs(idx[i : i + ebs], np.tile(allrev, (len(idx[i : i + ebs]), 1)), False, None) for i in range(0, len(idx), ebs)), [1, 16])

    for k in fold_ids:
        path = os.path.join(OUTD, f"ws_par_split_clipl_lora_f{k}.json")
        pz = path.replace(".json", "_probs.npz")
        if os.path.exists(path) and json.load(open(path)).get("done") and os.path.exists(pz):
            continue
        tr, va, te = split_idx(f, k)
        seed_all(k)
        torch.cuda.reset_peak_memory_stats() if DEV.type == "cuda" else None
        model = build(2, C).to(DEV)
        spe = int(np.ceil(len(tr) / bs))
        opt, sched = optimiser(model, cfg["epochs"] * spe)
        sc = scaler()
        w = torch.tensor(cw(y, tr), dtype=torch.float32, device=DEV)
        g = torch.Generator().manual_seed(k)
        rng = np.random.default_rng(k)
        d_up = 2 * model.bottoms.dim
        log, t0, best, best_state, best_tag, msgs = [], time.time(), float("inf"), None, None, 0
        nbytes = {"train": 0, "val": 0, "test": 0}
        for ep in range(cfg["epochs"]):
            model.train()
            perm = tr[torch.randperm(len(tr), generator=g).numpy()]
            tot, n = 0.0, 0
            for i in range(0, len(perm), bs):
                b = perm[i : i + bs]
                if len(b) < 2:
                    continue
                revs = np.stack([rng.choice(16, R_tr, replace=False) for _ in b])
                loss = step(model, inputs(b, revs, True, g), [1, R_tr], yt[b], w, opt, sched, sc)
                msgs += 2  # one upload of the batch embeddings, one download of their gradients
                nbytes["train"] += 2 * 2 * d_up * len(b)
                tot, n = tot + loss * len(b), n + len(b)
            vl = F.cross_entropy(logits(model, va), yt[va]).item()
            msgs += 1  # validation pass: one upload of the validation embeddings
            nbytes["val"] += 2 * d_up * len(va)
            rec = {"tag": f"ep{ep + 1}", "epoch": ep + 1, "train_loss": tot / max(n, 1), "val_loss": vl, "messages": msgs, "secs": time.time() - t0}
            if vl < best:
                best, best_state, best_tag, rec["best"] = vl, trainable_state(model), rec["tag"], True
            log.append(rec)
            print(f"clipl_lora f{k} ep {ep + 1} train {rec['train_loss']:.4f} val {vl:.4f} msgs {msgs} ({rec['secs']:.0f}s)", flush=True)
            atomic_json(path, {"recipe": "clipl_lora", "fold": k, "log": log, "done": False})
        model.load_state_dict(best_state, strict=False)
        p = F.softmax(logits(model, te), 1).cpu().numpy()
        nbytes["test"] = 2 * d_up * len(te)
        out = {"recipe": "clipl_lora", "cfg": dict(cfg), "fold": k, "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
               "steps_per_epoch": spe, "embedding_dims": [model.bottoms.dim] * 2, "log": log,
               "trainable_params": int(sum(q.numel() for q in model.parameters() if q.requires_grad)),
               "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if DEV.type == "cuda" else 0.0, "gpu": GPU(),
               "final": {a: v * 100 for a, v in metrics_from_proba(y[te], p).items()}, "final_from": best_tag, "messages_total": msgs,
               "bytes": nbytes, "bytes_total_per_train_sample": sum(nbytes.values()) / len(tr), "secs": time.time() - t0,
               "implementation": "s30: shared frozen CLIP-L, one LoRA per party, exact chunked back-propagation", "done": True}
        save_npz(pz, te=te, y=y[te], final=p.astype(np.float16))
        atomic_json(path, out)
        print("clipl_lora fold", k, "final", json.dumps(out["final"]), f"{out['secs']:.0f}s", flush=True)
        del model, opt
        torch.cuda.empty_cache() if DEV.type == "cuda" else None


# ------------------------------------------------------------------ VertiBench site folds (stage 26 data, stage 29 accounting)
def vb(fold_ids):
    import torch
    import torch.nn.functional as F

    from pe_common import DEV, metrics_from_proba, seed_all
    from pe_split import _augment, _batch, scaler
    from s26_vb_sitefolds import CACHE, all_labels, group_val, load_folds, save_npz
    from s7_vb_encoders import MEAN, RGB, STD
    from s29_vb_site_extras import SPLIT

    tag, epochs, bs = SPLIT["clip_l14_lora"]
    if EPOCHS_VB is not None or LR_LORA != 5e-4:  # another recipe: its own outputs, never the reference ones
        epochs = EPOCHS_VB or epochs
        tag = f"{tag}_lr{LR_LORA:.0e}_e{epochs}".replace("e-0", "e-")
    fold, group = load_folds()
    y = all_labels()
    yt = torch.as_tensor(y, device=DEV)
    A = [np.load(f"{CACHE}/full13_{s}.npy", mmap_mode="r") for s in ("train", "test")]
    parties = [np.ascontiguousarray(np.concatenate([A[0][:, p][:, RGB], A[1][:, p][:, RGB]])) for p in range(16)]
    stats = ((MEAN[RGB] / 255).tolist(), (STD[RGB] / 255).tolist())
    size = (224, 224)
    ones = [1] * 16

    def logits(model, idx):
        return predict(model, (_batch(parties, idx[i : i + 32], size) for i in range(0, len(idx), 32)), ones)

    for f in fold_ids:
        path = os.path.join(OUTD, f"vb_site_{tag}_f{f}.json")
        pz = path.replace(".json", "_probs.npz")
        try:
            if json.load(open(path)).get("done") and os.path.exists(pz):
                continue
        except (OSError, ValueError):
            pass
        tr_all, te = np.where(fold != f)[0], np.where(fold == f)[0]
        tr, va = group_val(tr_all, y, group, f)
        seed_all(f)
        torch.cuda.reset_peak_memory_stats() if DEV.type == "cuda" else None
        model = build(16, 4, stats=stats).to(DEV)
        opt, sched = optimiser(model, epochs * int(np.ceil(len(tr) / bs)))
        sc = scaler()
        g = torch.Generator().manual_seed(f)
        best, best_state, t0, log = float("inf"), None, time.time(), []
        for ep in range(epochs):
            model.train()
            perm = tr[torch.randperm(len(tr), generator=g).numpy()]
            for i in range(0, len(perm), bs):
                idx = perm[i : i + bs]
                if len(idx) < 2:
                    continue
                xs = [_augment(x, g) for x in _batch(parties, idx, size)]
                step(model, xs, ones, yt[idx], None, opt, sched, sc)
            vl = F.cross_entropy(logits(model, va), yt[va]).item()
            if vl < best:
                best, best_state = vl, trainable_state(model)
            log.append({"epoch": ep + 1, "val_loss": vl, "secs": time.time() - t0})
            print(f"clip_l14_lora {f}   ep {ep + 1}/{epochs} val loss {vl:.4f} ({time.time() - t0:.0f}s)", flush=True)
            atomic_json(path, {"kind": "clip_l14_lora", "fold": f, "log": log, "done": False})
        model.load_state_dict(best_state, strict=False)
        p = F.softmax(logits(model, te), 1).cpu().numpy()
        d = 16 * model.bottoms.dim
        comm = (2 * epochs * len(tr) + epochs * len(va) + len(te)) * d * 2  # as pe_split.train_split
        steps = epochs * int(np.ceil(len(tr) / bs))
        m = metrics_from_proba(y[te], p)
        info = {"secs": time.time() - t0, "epochs": epochs, "bytes_total": int(comm), "bytes_per_train_sample": float(comm / len(tr)),
                "trainable_params": int(sum(q.numel() for q in model.parameters() if q.requires_grad)),
                "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if DEV.type == "cuda" else 0.0, "log": log,
                "metrics": {k: float(v) * 100 for k, v in m.items()}, "fold": f, "seed": f, "kind": "clip_l14_lora", "batch_size": bs,
                "lr_lora": LR_LORA, "lr_top": LR_TOP, "tag": tag,
                "messages_train": 2 * steps + epochs, "implementation": "s30: shared frozen CLIP-L, one LoRA per party, exact chunked back-propagation",
                "done": True}
        save_npz(pz, te=te, y=y[te], p=p.astype(np.float32))
        atomic_json(path, info)
        print("clip_l14_lora fold", f, info["metrics"], f"{info['secs']:.0f}s", flush=True)
        del model, opt
        torch.cuda.empty_cache() if DEV.type == "cuda" else None


# ------------------------------------------------------------------ check (CPU)
def check():
    """Chunked step == plain back-propagation through the same model (small random CLIP, 3 parties, revisits)."""
    import copy

    import torch
    import torch.nn.functional as F
    from transformers import CLIPVisionConfig

    global CHUNK, CHUNK_NG
    torch.manual_seed(0)
    cfg = CLIPVisionConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, image_size=32, patch_size=8)
    model = build(3, 5, config=cfg).double()
    for mod in model.modules():  # non-zero B so that every LoRA factor gets a gradient
        if hasattr(mod, "B") and isinstance(mod.B, torch.nn.Parameter):
            torch.nn.init.normal_(mod.B, std=0.1)
    ref = copy.deepcopy(model)
    B, Rs = 6, [1, 4, 2]
    xs = [torch.randn(B * R, 3, 32, 32, dtype=torch.float64) for R in Rs]
    yb = torch.randint(0, 5, (B,))
    w = torch.rand(5, dtype=torch.float64) + 0.5

    class NoScale:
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

    CHUNK, CHUNK_NG = 3, 5  # chunks that split areas unevenly
    step(model, xs, Rs, yb, w, Nop(), Nop(), NoScale())
    z = torch.cat([ref.bottoms(x, k).view(-1, R, ref.bottoms.dim).mean(1) for k, (x, R) in enumerate(zip(xs, Rs))], 1)
    F.cross_entropy(ref.top(z), yb, weight=w).backward()
    worst = 0.0
    for (n, p), (_, q) in zip(model.named_parameters(), ref.named_parameters()):
        if p.requires_grad:
            assert p.grad is not None and q.grad is not None, n
            worst = max(worst, (p.grad - q.grad).abs().max().item() / (q.grad.abs().max().item() + 1e-12))
    n_lora = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and n.endswith((".A", ".B")))
    print(f"max relative gradient difference {worst:.2e} over {n_lora} LoRA weights and the top")
    assert worst < 1e-9, worst
    print("check ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ws", "vb", "check"])
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--lr-lora", type=float, default=None, help="vb: peak LoRA learning rate (default 5e-4)")
    ap.add_argument("--epochs", type=int, default=None, help="vb: epochs (default 10)")
    a = ap.parse_args()
    global LR_LORA, EPOCHS_VB
    if a.lr_lora is not None or a.epochs is not None:
        assert a.mode == "vb", "--lr-lora/--epochs: vb only"
        LR_LORA = a.lr_lora if a.lr_lora is not None else LR_LORA
        EPOCHS_VB = a.epochs
    fo = [int(x) for x in a.folds.split(",") if x != ""]
    if a.mode == "ws":
        ws(fo)
    elif a.mode == "vb":
        vb(fo)
    else:
        check()


if __name__ == "__main__":
    main()
