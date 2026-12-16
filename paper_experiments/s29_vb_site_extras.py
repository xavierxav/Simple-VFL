"""Stage 29 - VertiBench Satellite on the site-grouped folds of stage 26: the other methods of the comparison.

Same folds, validation rows (stage 26 group_val: 1/7 of the training folds, stratified and grouped by site, seed s),
features (stage 12 cache, inputs standardised per band) and paired analysis against SplitNN (stage 26 runs) as stage 26.
  logits   logit heads (pe_common PartyLogits: one MLP per party to the 4 class logits, summed by the label owner),
           CLIP-L, DINOv2-g and CLIP-B uploads, 5 seeds per fold; sequential messages = 2 per training step + 1 per epoch.
  lora     split learning with CLIP-B/16 bottoms adapted by LoRA (stage 22 recipe: pe_split, 10 epochs, batch 32, 224 px
           RGB composites with the parties' standardisation), one run per fold (seed = fold); --kind resnet18_in: the same
           with ImageNet ResNet-18 bottoms (20 epochs as on MILK10k, batch 16) -> vb_site_r18in_f{k}.json.
  fedonce --method nat|simclr   FedOnce (stage 3 objectives and schedule, 100 epochs, batch 256): each of the 16 parties
           trains a ResNet-18 on its own 13-band images without labels, on all areas (transductive, which favours FedOnce),
           and uploads its features once; MLP head per fold, 5 seeds.
  analysis paired comparison with SplitNN as stage 26 (site bootstrap, margin 1.0 accuracy point).
Outputs ($PE_OUT): vb_site_x_<method>.json (+ _probs.npz: out-of-fold probabilities [seeds, N, 4]), vb_site_lora_f{k}.json
(+ _probs.npz); analysis -> vb_site_extras_analysis.json.

  python s29_vb_site_extras.py logits|fedonce --method nat|lora --folds 0,2   (GPU, after s26 data + features)
  python s29_vb_site_extras.py analysis [RESULTS_DIR]                          (CPU)
"""

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from s26_vb_sitefolds import CACHE, FOLDS, K, MARGIN, RES, all_labels, group_val, load_folds, save_npz  # noqa: E402

ENCS = {"clip_l14": "clip_l14_224", "dinov2_g": "dinov2_g_224", "clip_b16": "clip_b16_224"}
OUTD = os.environ.get("PE_OUT", "/content/results")


def store(name, P, info):
    """One pair of files per method (methods may run in parallel on two GPUs)."""
    fold, _ = load_folds()
    path = os.path.join(OUTD, f"vb_site_x_{name}.json")
    save_npz(path.replace(".json", "_probs.npz"), y=all_labels(), fold=fold, P=P.astype(np.float32))
    with open(path + ".tmp", "w") as fh:
        json.dump(info, fh, indent=1, default=float)
    os.replace(path + ".tmp", path)


def heads_on(X, arch, tag):
    """X [N,16,d] on DEV -> out-of-fold probabilities [5 seeds, N, 4] + per-fold summaries (stage 26 protocol)."""
    import torch

    from pe_common import DEV, metrics_from_proba, predict_proba, summarize, train_head

    fold, group = load_folds()
    y = all_labels()
    yt = torch.as_tensor(y, device=DEV)
    P, per_fold, epochs_run, rows = np.zeros((5, len(y), 4), np.float32), [], [], []
    for f in range(K):
        tr_all, te = np.where(fold != f)[0], np.where(fold == f)[0]
        runs = []
        for s in range(5):
            tr, va = group_val(tr_all, y, group, s)
            m = train_head(X[tr], yt[tr], X[va], yt[va], 4, arch=arch, seed=s)
            P[s, te] = predict_proba(m, X[te]).cpu().numpy()
            runs.append(metrics_from_proba(y[te], P[s, te]))
            epochs_run.append(int(getattr(m, "epochs_run", 0)))
            rows.append([int(len(tr)), int(len(va))])
        per_fold.append(summarize(runs))
        print(tag, "fold", f, json.dumps(per_fold[-1])[:160], flush=True)
    return P, {"folds": per_fold, "epochs_run": epochs_run, "rows_train_val": rows, "oof_per_seed": summarize([metrics_from_proba(y, P[s]) for s in range(5)])}


def logits():
    import torch

    from pe_common import DEV

    sys.path.insert(0, HERE)
    from s12_vb224 import extract

    print(json.dumps(extract(sorted(ENCS.values()))), flush=True)
    for name, enc in ENCS.items():
        X = torch.from_numpy(np.concatenate([np.load(f"{CACHE}/f7_{enc}_{s}.npy") for s in ("train", "test")])).to(DEV).float()
        P, info = heads_on(X, "logits16", f"logits {name}")
        # per run (fold x seed), from the rows actually used: every epoch, 2 messages per training batch of 512 and one
        # validation pass; fp16 logits, 16 parties x 4 classes, up and down in training, up only in validation
        ep = np.array(info["epochs_run"])
        ntr, nva = np.array(info["rows_train_val"]).T
        steps = ep * np.ceil(ntr / 512)
        info.update({"encoder": enc, "messages_mean": float(np.mean(2 * steps + ep)),
                     "bytes_train_per_train_sample_mean": float(np.mean(ep * 16 * 4 * 2 * 2)),
                     "bytes_val_per_train_sample_mean": float(np.mean(ep * nva * 16 * 4 * 2 / ntr))})
        store(f"logits_{name}", P, info)


# kind -> (file tag, epochs, batch).  ResNet-18: the MILK10k epochs; batch 16 areas (256 images through 16 bottoms) fits a T4
SPLIT = {"clip_b16_lora": ("lora", 10, 32), "resnet18_in": ("r18in", 20, 16),
         "clip_l14_lora": ("lora_l14", 10, 32)}  # CLIP-L/14 bottoms: trained by stage 30 (shared frozen weights)


def lora(fold_ids, kind="clip_b16_lora"):
    if kind == "clip_l14_lora":  # 16 CLIP-L bottoms do not fit a T4 this way
        from s30_clipl_lora import vb

        return vb(fold_ids)
    tag, epochs, bs = SPLIT[kind]
    if kind.endswith("_lora"):
        os.environ.setdefault("PE_GC", "1")  # 16 CLIP-B bottoms x 32 images keep ~46 GB of activations without checkpointing
    from pe_split import train_split
    from s7_vb_encoders import MEAN, RGB, STD

    fold, group = load_folds()
    y = all_labels()
    A = [np.load(f"{CACHE}/full13_{s}.npy", mmap_mode="r") for s in ("train", "test")]
    parties = [np.ascontiguousarray(np.concatenate([A[0][:, p][:, RGB], A[1][:, p][:, RGB]])) for p in range(16)]
    stats = ((MEAN[RGB] / 255).tolist(), (STD[RGB] / 255).tolist())
    for f in fold_ids:
        path = os.path.join(OUTD, f"vb_site_{tag}_f{f}.json")
        pz = path.replace(".json", "_probs.npz")
        try:
            if json.load(open(path)).get("done") and os.path.exists(pz):
                continue
        except (OSError, ValueError):  # absent, or cut off by a kill
            pass
        tr_all, te = np.where(fold != f)[0], np.where(fold == f)[0]
        tr, va = group_val(tr_all, y, group, f)
        m, info = train_split(parties, y, tr, va, te, [kind] * 16, 4, epochs=epochs, bs=bs, size=(224, 224), seed=f,
                              log=lambda x: print(kind, f, x, flush=True), stats=stats)
        p = info.pop("test_proba")
        save_npz(pz, te=te, y=y[te], p=p.astype(np.float32))
        steps = epochs * int(np.ceil(len(tr) / bs))
        info.update({"metrics": {k: float(v) * 100 for k, v in m.items()}, "fold": f, "seed": f, "kind": kind, "batch_size": bs,
                     "messages_train": 2 * steps + epochs, "done": True})
        with open(path + ".tmp", "w") as fh:  # atomic
            json.dump(info, fh, indent=1, default=float)
        os.replace(path + ".tmp", path)
        print(kind, "fold", f, info["metrics"], f"{info['secs']:.0f}s", flush=True)


def fedonce(method, epochs=100, bs=256):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from scipy.optimize import linear_sum_assignment

    from pe_common import DEV, seed_all
    from s3_baselines import normalise, nt_xent, resnet18, simclr_view

    if os.path.exists(os.path.join(OUTD, f"vb_site_x_fedonce_{method}.json")) and os.path.exists(os.path.join(OUTD, f"vb_site_x_fedonce_{method}_probs.npz")):
        print(f"fedonce {method}: already done", flush=True)
        return
    A = [np.load(f"{CACHE}/full13_{s}.npy", mmap_mode="r") for s in ("train", "test")]
    N = len(A[0]) + len(A[1])
    nat = method == "nat"
    dim = 64 if nat else 512
    ch = list(range(13))
    H = torch.zeros(N, 16, dim, device=DEV)
    t0 = time.time()
    for p in range(16):
        seed_all(100 + p)
        X = torch.from_numpy(np.concatenate([np.ascontiguousarray(A[0][:, p]), np.ascontiguousarray(A[1][:, p])])).to(DEV)  # this party only
        enc = resnet18(13).to(DEV).to(memory_format=torch.channels_last)
        proj = nn.Linear(512, dim).to(DEV) if nat else nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 128)).to(DEV)
        if nat:
            targets = F.normalize(torch.randn(N, dim, device=DEV), dim=1)
            assign = torch.randperm(N, device=DEV)
        opt = torch.optim.Adam(list(enc.parameters()) + list(proj.parameters()), lr=1e-3, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (N // bs))
        scaler = torch.amp.GradScaler()
        for ep in range(epochs):
            enc.train()
            perm = torch.randperm(N, device=DEV)
            tot = 0.0
            for i in range(0, N - bs + 1, bs):  # every area, no labels (transductive)
                bi = perm[i : i + bs]
                x = normalise(X[bi], ch)
                if nat:
                    with torch.autocast("cuda", dtype=torch.float16):
                        z = F.normalize(proj(enc(simclr_view(x, 128))).float(), dim=1)
                    if ep % 3 == 0:
                        T = targets[assign[bi]]
                        r, c = linear_sum_assignment(-(z.detach() @ T.T).cpu().numpy())
                        assign[bi[torch.as_tensor(r, device=DEV)]] = assign[bi][torch.as_tensor(c, device=DEV)]
                    loss = ((z - targets[assign[bi]]) ** 2).sum(1).mean()
                else:
                    with torch.autocast("cuda", dtype=torch.float16):
                        z1, z2 = proj(enc(simclr_view(x, 128))), proj(enc(simclr_view(x, 128)))
                    loss = nt_xent(z1.float(), z2.float())
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot += loss.item()
            if ep % 25 == 24 or ep == 0:
                print(f"fedonce-{method} party {p} ep {ep + 1} loss {tot / (N // bs):.3f} ({time.time() - t0:.0f}s)", flush=True)
        enc.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for i in range(0, N, 256):
                h = enc(normalise(X[i : i + 256], ch)).float()
                H[i : i + 256, p] = F.normalize(proj(h).float(), dim=1) if nat else h
        del X
    secs = time.time() - t0
    P, info = heads_on(H, "mlp2", f"fedonce {method}")
    info.update({"party_pretrain_secs_all_parties": secs, "epochs": epochs, "batch_size": bs, "feature_dim": dim, "transductive": True})
    store(f"fedonce_{method}", P, info)


def analysis(rdir):
    from sklearn.metrics import f1_score

    fold, group = load_folds()
    import glob

    P_all, y = {}, all_labels() if os.path.exists(f"{CACHE}/labels_train.npy") else None
    fz = os.path.join(rdir, "vb_site_frozen_probs.npz")  # stage 26: one upload, 5 seeds (labels and folds of reference)
    if os.path.exists(fz):
        zf = np.load(fz)
        assert (zf["fold"] == fold).all(), "stage-26 one-upload run on other folds"
        assert y is None or (zf["y"] == y).all()
        y = zf["y"]
    for pz in sorted(glob.glob(os.path.join(rdir, "vb_site_x_*_probs.npz"))):
        z = np.load(pz)
        assert (z["fold"] == fold).all() and (y is None or (z["y"] == y).all())
        y = z["y"]
        P_all[os.path.basename(pz)[len("vb_site_x_"):-len("_probs.npz")]] = z["P"]
    split_done = {}
    # split learning, one run per fold; + the lower-rate CLIP-L recipe of stage 30 (analysis only)
    for kind, (tag, _, _) in list(SPLIT.items()) + [("clip_l14_lora_lr", ("lora_l14_lr1e-4_e5", 5, 32))]:
        lp = np.full((len(y), 4), np.nan, np.float32)
        done = []
        for f in range(K):
            p = os.path.join(rdir, f"vb_site_{tag}_f{f}.json")
            if os.path.exists(p) and json.load(open(p)).get("done"):
                q = np.load(p.replace(".json", "_probs.npz"))
                assert (q["te"] == np.flatnonzero(fold == f)).all() and (q["y"] == y[q["te"]]).all(), f"{p}: other folds"
                lp[q["te"]] = q["p"]
                done.append(f)
        split_done[tag] = done
        if len(done) == K:
            P_all["lora_clip_b16" if tag == "lora" else f"split_{tag}"] = lp[None]
    done = split_done["lora"]
    sn = np.full((len(y), 4), np.nan, np.float32)
    for f in range(K):
        q = np.load(os.path.join(rdir, f"vb_site_splitnn_f{f}_probs.npz"))
        assert (q["te"] == np.flatnonzero(fold == f)).all()
        sn[q["te"]] = q["ep50"]
    assert np.isfinite(sn).all()
    c_sn = (sn.argmax(1) == y).astype(float)
    c_up = (zf["clip_l14_full"].argmax(2) == y).mean(0) if os.path.exists(fz) else None
    rng = np.random.default_rng(0)
    G = group.max() + 1
    members = [np.where(group == g)[0] for g in range(G)]
    draws = [np.concatenate([members[g] for g in rng.integers(0, G, G)]) for _ in range(10000)]

    def f1(pred, idx):
        return f1_score(y[idx], pred[idx], average="macro", labels=np.arange(4), zero_division=0) * 100

    out = {"margin_acc_points": MARGIN, "lora_folds_done": done, "split_folds_done": split_done, "bootstrap": "as stage 26 (sites, 10,000 draws; F1: 2,000)"}
    for name, P in P_all.items():
        c = (P.argmax(2) == y).mean(0)
        d = c - c_sn
        boot = np.array([d[ix].mean() * 100 for ix in draws])
        pred = P.argmax(2)
        f1_one = np.mean([f1(pred[s], np.arange(len(y))) for s in range(len(P))])
        bf = np.array([np.mean([f1(pred[s], ix) for s in range(len(P))]) - f1(sn.argmax(1), ix) for ix in draws[:2000]])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out[name] = {"oof_acc": c.mean() * 100, "oof_f1": f1_one, "delta_acc": d.mean() * 100, "delta_acc_ci95": [lo, hi],
                     "delta_f1": f1_one - f1(sn.argmax(1), np.arange(len(y))), "delta_f1_ci95": np.percentile(bf, [2.5, 97.5]).tolist(),
                     "non_inferior": bool(lo > -MARGIN), "superior": bool(lo > 0)}
        if name.startswith(("lora_", "split_")) and c_up is not None:  # interaction against one upload of CLIP-L features
            d2 = c - c_up
            b2 = np.array([d2[ix].mean() * 100 for ix in draws])
            pu = zf["clip_l14_full"].argmax(2)  # macro F1 against the upload (mean of its seeds), same site draws
            f1u = lambda ix: np.mean([f1(pu[s], ix) for s in range(len(pu))])
            f1m = lambda ix: np.mean([f1(pred[s], ix) for s in range(len(P))])
            bf2 = np.array([f1m(ix) - f1u(ix) for ix in draws[:2000]])
            out[name]["vs_clip_l14_upload"] = {"delta_acc": d2.mean() * 100, "delta_acc_ci95": np.percentile(b2, [2.5, 97.5]).tolist(),
                                               "delta_f1": f1m(np.arange(len(y))) - f1u(np.arange(len(y))),
                                               "delta_f1_ci95": np.percentile(bf2, [2.5, 97.5]).tolist()}
        print(name, json.dumps(out[name], default=float), flush=True)
    for jp in sorted(glob.glob(os.path.join(rdir, "vb_site_x_logits_*.json"))):  # logit heads: messages and bytes per run
        info = json.load(open(jp))
        rows = info.get("rows_train_val")
        if rows is None:  # a run written before the rows were recorded: rebuilt (group_val is deterministic)
            rows = [[len(a), len(b)] for f in range(K) for s in range(5) for a, b in [group_val(np.where(fold != f)[0], y, group, s)]]
        ep = np.array(info["epochs_run"])
        ntr, nva = np.array(rows).T
        steps = ep * np.ceil(ntr / 512)
        out.setdefault("costs", {})[os.path.basename(jp)[len("vb_site_x_"):-len(".json")]] = {
            "messages_mean": float(np.mean(2 * steps + ep)), "bytes_train_per_train_sample_mean": float(np.mean(ep * 16 * 4 * 2 * 2)),
            "bytes_val_per_train_sample_mean": float(np.mean(ep * nva * 16 * 4 * 2 / ntr)), "epochs_run_mean": float(ep.mean())}
    json.dump(out, open(os.path.join(rdir, "vb_site_extras_analysis.json"), "w"), indent=1, default=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["logits", "lora", "fedonce", "analysis"])
    ap.add_argument("rdir", nargs="?", default=RES)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--method", default="nat", choices=["nat", "simclr"])
    ap.add_argument("--kind", default="clip_b16_lora", choices=list(SPLIT), help="lora: the bottoms of split learning")
    a = ap.parse_args()
    if a.stage == "logits":
        logits()
    elif a.stage == "lora":
        lora([int(x) for x in a.folds.split(",") if x != ""], a.kind)
    elif a.stage == "fedonce":
        fedonce(a.method)
    else:
        analysis(a.rdir)


if __name__ == "__main__":
    main()
