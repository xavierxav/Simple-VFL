"""Stage 32 - Distributional-parity frozen augmented-view control on satellite site folds (VertiBench and WorldStrat).

Isolates encoder adaptation (LoRA) from training-recipe differences (augmentation distribution, BN top, AdamW, OneCycleLR,
unstandardised embeddings) by running the LoRA split-learning top recipe on E=10 pre-extracted augmented views from
frozen CLIP-B/16 and CLIP-L/14, evaluating checkpoints on clean frozen features.  Also serves as a 1-message
(E x volume) augmented-upload baseline with zero downward gradient communication.

  python s32_frozen_aug_split.py vb-extract [--encoders clip_b16,clip_l14] [--aug-seeds 0,1]
  python s32_frozen_aug_split.py vb-run     [--folds 0,1,2,3,4]
  python s32_frozen_aug_split.py ws-extract [--encoders clip_b16,clip_l14] [--aug-seeds 0,1]
  python s32_frozen_aug_split.py ws-run     [--folds 0,1,2,3,4]
  python s32_frozen_aug_split.py analysis   [RESULTS_DIR]
  python s32_frozen_aug_split.py check      (CPU unit tests)
"""

import argparse
import functools
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pe_utils import amp, atomic_json, atomic_npz, nb_test, read_json  # noqa: E402
RES = os.path.join(HERE, "..", "paper_results")
OUTD = os.environ.get("PE_OUT", "/content/results")

E_VIEWS = 10
HF_CLIP = {
    "clip_b16": "openai/clip-vit-base-patch16",
    "clip_l14": "openai/clip-vit-large-patch14",
}


def _n_steps(n, bs):
    return n // bs + (1 if n % bs >= 2 else 0)


def _make_top(in_dim, n_cls):
    import torch.nn as nn

    return nn.Sequential(nn.Linear(in_dim, 1000), nn.BatchNorm1d(1000), nn.ReLU(), nn.Linear(1000, n_cls))


def _train_top_same_recipe(X_aug, X_clean, y, tr, va, te, n_cls, epochs, bs, seed, class_weight=None, parties=None):
    """Distributional-parity top training recipe matching LoRA split learning (s28/s29/s30):
    AdamW(lr=1e-3, wd=1e-4), OneCycleLR(pct_start=0.15), NO feature z-score, unweighted val-loss checkpoint.
    X_aug [E, N, K, d] holds the augmented views, X_clean [N, K, d] the clean features; `parties` selects some of the K.
    """
    import copy
    import torch
    import torch.nn.functional as F
    from pe_common import DEV, metrics_from_proba, seed_all

    seed_all(seed)
    K, d = X_clean.shape[1] if parties is None else len(parties), X_clean.shape[2]
    top = _make_top(K * d, n_cls).to(DEV)
    opt = torch.optim.AdamW(top.parameters(), lr=1e-3, weight_decay=1e-4)
    spe = _n_steps(len(tr), bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * spe, pct_start=0.15)
    w = None if class_weight is None else torch.tensor(class_weight, dtype=torch.float32, device=DEV)
    yt = torch.as_tensor(y, device=DEV)
    g = torch.Generator().manual_seed(seed)
    def clean(idx):
        x = X_clean[idx] if parties is None else X_clean[idx][:, parties]
        return torch.as_tensor(x, device=DEV).float().flatten(1)

    X_va, X_te = clean(va), clean(te)

    def logits(X):
        return torch.cat([top(X[i : i + 1024]) for i in range(0, len(X), 1024)])

    best, best_state, log, t0 = float("inf"), None, [], time.time()
    step = 0
    for ep in range(epochs):
        top.train()
        perm = tr[torch.randperm(len(tr), generator=g).numpy()]
        tot, n = 0.0, 0
        view_ep = X_aug[ep % len(X_aug)]
        if parties is not None:
            view_ep = np.asarray(view_ep[:, parties])
        for i in range(0, len(perm), bs):
            idx = perm[i : i + bs]
            if len(idx) < 2:
                continue
            xb = torch.as_tensor(view_ep[idx], device=DEV).float().flatten(1)
            loss = F.cross_entropy(top(xb), yt[idx], weight=w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            last_lr = opt.param_groups[0]["lr"]
            opt.step()
            sched.step()
            step += 1
            tot += loss.item() * len(idx)
            n += len(idx)
        top.eval()
        with torch.no_grad():
            vl = F.cross_entropy(logits(X_va), yt[va]).item()
        rec = {"epoch": ep + 1, "step": step, "lr": last_lr, "train_loss": tot / max(n, 1), "val_loss": vl, "secs": time.time() - t0}
        if vl < best:
            best = vl
            best_state = copy.deepcopy(top.state_dict())
            rec["best"] = True
        log.append(rec)

    top.load_state_dict(best_state)
    top.eval()
    with torch.no_grad():
        p = F.softmax(logits(X_te), 1).cpu().numpy()
    m = {k: float(v) * 100 for k, v in metrics_from_proba(y[te], p).items()}
    return m, p, log, time.time() - t0


def _is_done(path):
    """The fold's json says done and its probabilities exist; an unreadable json counts as not done."""
    try:
        return bool(read_json(path).get("done")) and os.path.exists(path.replace(".json", "_probs.npz"))
    except (OSError, ValueError):
        return False


def _upload_bytes(epochs, n_tr, n_va, n_te, n_parties, d):
    """fp16 payloads: E augmented training views, one clean validation view, one clean test view."""
    b_tr = epochs * n_tr * n_parties * d * 2
    b_va = n_va * n_parties * d * 2
    b_te = n_te * n_parties * d * 2
    return {
        "bytes_train_aug_upload": int(b_tr),
        "bytes_val_clean_upload": int(b_va),
        "bytes_test_inference": int(b_te),
        "bytes_train_val_total": int(b_tr + b_va),
        "bytes_total_with_test": int(b_tr + b_va + b_te),
        "bytes_per_train_sample": float((b_tr + b_va) / n_tr),
    }


# ------------------------------------------------------------------ VertiBench
def vb_extract(encoders, aug_seeds):
    import torch
    import torch.nn.functional as F
    from transformers import CLIPVisionModel
    from pe_common import DEV
    from pe_split import _augment
    from s12_vb224 import extract as s12_extract
    from s26_vb_sitefolds import CACHE, all_labels
    from s7_vb_encoders import MEAN, RGB, STD

    os.makedirs(CACHE, exist_ok=True)
    # Keep s12 f7 features available for frozen baselines too
    s12_extract([f"{e}_224" for e in encoders])

    A = [np.load(f"{CACHE}/full13_{s}.npy", mmap_mode="r") for s in ("train", "test")]
    parties = [np.ascontiguousarray(np.concatenate([A[0][:, p][:, RGB], A[1][:, p][:, RGB]])) for p in range(16)]
    N = len(all_labels())
    m = (MEAN[RGB] / 255.0).to(DEV)[None, :, None, None]
    s = (STD[RGB] / 255.0).to(DEV)[None, :, None, None]

    def encode_batch(model, P_arr, idx, aug_gen=None, bs=128):
        out = []
        with torch.no_grad():
            for i in range(0, len(idx), bs):
                b = idx[i : i + bs]
                x = torch.from_numpy(np.ascontiguousarray(P_arr[b])).to(DEV, non_blocking=True).float() / 255.0
                x = F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
                if aug_gen is not None:
                    x = _augment(x, aug_gen)
                x = (x - m) / s
                with amp():
                    z = model(pixel_values=x).pooler_output.float()
                z_np = z.cpu().numpy().astype(np.float16)
                assert np.isfinite(z_np).all()
                out.append(z_np)
        return np.concatenate(out, 0)

    all_idx = np.arange(N)
    for enc in encoders:
        clean_path = f"{CACHE}/faug_vb_clean_{enc}.npy"
        need_clean = not os.path.exists(clean_path)
        need_seeds = [sd for sd in aug_seeds if not os.path.exists(f"{CACHE}/faug_vb_aug10_{enc}_s{sd}.npy")]
        if not need_clean and not need_seeds:
            continue
        model = CLIPVisionModel.from_pretrained(HF_CLIP[enc]).to(DEV).eval()
        dim = model.config.hidden_size
        if need_clean:
            t0 = time.time()
            tmp = f"{clean_path}.tmp{os.getpid()}.npy"
            clean = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(N, 16, dim))
            for p in range(16):
                clean[:, p] = encode_batch(model, parties[p], all_idx, aug_gen=None)
            clean.flush()
            del clean
            os.replace(tmp, clean_path)
            print(f"vb clean {enc} ({N}, 16, {dim}) ({time.time() - t0:.1f}s)", flush=True)
        for sd in need_seeds:
            t0 = time.time()
            aug_path = f"{CACHE}/faug_vb_aug10_{enc}_s{sd}.npy"
            tmp = f"{aug_path}.tmp{os.getpid()}.npy"
            aug = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(E_VIEWS, N, 16, dim))
            g = torch.Generator().manual_seed(sd)
            for ep in range(E_VIEWS):
                for p in range(16):
                    aug[ep, :, p] = encode_batch(model, parties[p], all_idx, aug_gen=g)
                aug.flush()
            del aug
            os.replace(tmp, aug_path)
            print(f"vb aug10 {enc} seed={sd} ({E_VIEWS}, {N}, 16, {dim}) ({time.time() - t0:.1f}s)", flush=True)
        del model
        torch.cuda.empty_cache() if DEV.type == "cuda" else None


def vb_run(fold_ids):
    import torch
    from pe_common import DEV, metrics_from_proba, predict_proba, summarize, train_head
    from s26_vb_sitefolds import CACHE, K, all_labels, group_val, load_folds

    fold, group = load_folds()
    y = all_labels()
    yt = torch.as_tensor(y, device=DEV)

    # Also compute 5-seed one-upload CLIP-B/16 head on clean features for direct same-backbone reference on VB site folds
    b16_clean_path = f"{CACHE}/faug_vb_clean_clip_b16.npy"
    b16_up_json = os.path.join(OUTD, "vb_site_x_upload_clip_b16.json")
    b16_up_npz = b16_up_json.replace(".json", "_probs.npz")
    if os.path.exists(b16_clean_path) and not (os.path.exists(b16_up_json) and os.path.exists(b16_up_npz)):
        Xc = torch.from_numpy(np.load(b16_clean_path)).to(DEV).float()
        P = np.zeros((5, len(y), 4), np.float32)
        per_fold = []
        for f in range(K):
            tr_all, te = np.where(fold != f)[0], np.where(fold == f)[0]
            runs = []
            for s in range(5):
                tr, va = group_val(tr_all, y, group, s)
                m = train_head(Xc[tr], yt[tr], Xc[va], yt[va], 4, seed=s)
                P[s, te] = predict_proba(m, Xc[te]).cpu().numpy()
                runs.append(metrics_from_proba(y[te], P[s, te]))
            per_fold.append(summarize(runs))
        atomic_npz(b16_up_npz, y=y, fold=fold, P=P)
        up_info = {"folds": per_fold, "oof_per_seed": summarize([metrics_from_proba(y, P[s]) for s in range(5)]), "done": True}
        atomic_json(b16_up_json, up_info)
        print("vb upload clip_b16", json.dumps(up_info["oof_per_seed"])[:160], flush=True)

    runs_cfg = [
        ("clip_b16_e10", "clip_b16", 10, 0),
        ("clip_l14_e10", "clip_l14", 10, 0),
        ("clip_l14_e5", "clip_l14", 5, 0),
    ]
    if os.path.exists(f"{CACHE}/faug_vb_aug10_clip_l14_s1.npy"):
        runs_cfg.append(("clip_l14_e5_s1", "clip_l14", 5, 1))

    load_clean = functools.cache(np.load)
    for tag, enc, epochs, aug_sd in runs_cfg:
        clean_p = f"{CACHE}/faug_vb_clean_{enc}.npy"
        aug_p = f"{CACHE}/faug_vb_aug10_{enc}_s{aug_sd}.npy"
        if not (os.path.exists(clean_p) and os.path.exists(aug_p)):
            print(f"skip {tag}: missing cache {clean_p} or {aug_p}", flush=True)
            continue
        X_clean = load_clean(clean_p)
        X_aug = np.load(aug_p, mmap_mode="r")
        d = X_clean.shape[-1]
        for f in fold_ids:
            path = os.path.join(OUTD, f"vb_site_faug_{tag}_f{f}.json")
            if _is_done(path):
                continue
            tr_all, te = np.where(fold != f)[0], np.where(fold == f)[0]
            tr, va = group_val(tr_all, y, group, f)
            m, p, log, secs = _train_top_same_recipe(X_aug, X_clean, y, tr, va, te, 4, epochs=epochs, bs=32, seed=f)
            atomic_npz(path.replace(".json", "_probs.npz"), te=te, y=y[te], p=p.astype(np.float32))
            info = {
                "tag": tag,
                "encoder": enc,
                "epochs": epochs,
                "aug_seed": aug_sd,
                "fold": f,
                "seed": f,
                "batch_size": 32,
                "lr_top": 1e-3,
                "messages_train": 1,
                **_upload_bytes(epochs, len(tr), len(va), len(te), 16, d),
                "secs": secs,
                "log": log,
                "metrics": m,
                "done": True,
            }
            atomic_json(path, info)
            print(f"vb faug {tag} f{f}: acc={m['acc']:.2f} f1={m['f1']:.2f} ({secs:.1f}s)", flush=True)


# ------------------------------------------------------------------ WorldStrat
def ws_extract(encoders, aug_seeds):
    import torch
    from transformers import CLIPVisionModel
    from pe_common import DEV
    from pe_split import _augment
    from s28_ws_parity import ENC, RGB, ROOT, Data, feats as s28_feats

    s28_feats()
    D = Data()
    N = D.N
    for enc in encoders:
        for sd in aug_seeds:
            aug_path = f"{ROOT}/faug_ws_{enc}_s{sd}.npy"
            if os.path.exists(aug_path):
                continue
            model = CLIPVisionModel.from_pretrained(ENC[enc]).to(DEV).eval()
            d = model.config.hidden_size
            tmp = f"{aug_path}.tmp{os.getpid()}.npy"
            aug = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(E_VIEWS, N, 2, d))
            t0 = time.time()
            for ep in range(E_VIEWS):
                rng = np.random.default_rng(sd * 1000 + ep)
                g = torch.Generator().manual_seed(sd * 1000 + ep)
                for i in range(0, N, 64):
                    idx = np.arange(i, min(N, i + 64))
                    revs = np.stack([rng.choice(16, 4, replace=False) for _ in idx])
                    xa = _augment(D.spot_b(idx, 224, z=True), g)
                    xb = _augment(D.s2_b(idx, revs, RGB, 224, z=True).flatten(0, 1), g)
                    with torch.no_grad(), amp():
                        fa = model(pixel_values=xa).pooler_output.float()
                        fb = model(pixel_values=xb).pooler_output.float().view(len(idx), 4, d).mean(1)
                    fa_np = fa.cpu().numpy().astype(np.float16)
                    fb_np = fb.cpu().numpy().astype(np.float16)
                    assert np.isfinite(fa_np).all() and np.isfinite(fb_np).all(), (enc, sd, ep, i)
                    aug[ep, idx, 0] = fa_np
                    aug[ep, idx, 1] = fb_np
                aug.flush()
            del aug
            os.replace(tmp, aug_path)
            print(f"ws aug10 {enc} seed={sd} ({E_VIEWS}, {N}, 2, {d}) ({time.time() - t0:.1f}s)", flush=True)
            del model
            torch.cuda.empty_cache() if DEV.type == "cuda" else None


def ws_run(fold_ids):
    from s28_ws_parity import C, ROOT, cw, labels_folds, split_idx

    y, f, _ = labels_folds()
    runs_cfg = [("clip_b16", "clip_b16", 0), ("clip_l14", "clip_l14", 0)]
    if os.path.exists(f"{ROOT}/faug_ws_clip_l14_s1.npy"):
        runs_cfg.append(("clip_l14_s1", "clip_l14", 1))

    clean_cache = {}
    for tag, enc, aug_sd in runs_cfg:
        aug_p = f"{ROOT}/faug_ws_{enc}_s{aug_sd}.npy"
        sa, sb = f"{ROOT}/f_{enc}_spot.npy", f"{ROOT}/f_{enc}_s2rgb.npy"
        if not (os.path.exists(aug_p) and os.path.exists(sa) and os.path.exists(sb)):
            print(f"skip ws {tag}: missing cache", flush=True)
            continue
        if enc not in clean_cache:
            A = np.load(sa).astype(np.float16)
            B = np.load(sb).astype(np.float32).mean(1).astype(np.float16)
            clean_cache[enc] = np.stack([A, B], 1)
        X_clean = clean_cache[enc]
        X_aug = np.load(aug_p, mmap_mode="r")
        d = X_clean.shape[-1]
        for k in fold_ids:
            path = os.path.join(OUTD, f"ws_par_faug_{tag}_f{k}.json")
            if _is_done(path):
                continue
            tr, va, te = split_idx(f, k)
            m, p, log, secs = _train_top_same_recipe(X_aug, X_clean, y, tr, va, te, C, epochs=10, bs=64, seed=k, class_weight=cw(y, tr))
            atomic_npz(path.replace(".json", "_probs.npz"), te=te, y=y[te], final=p.astype(np.float32))
            sent = _upload_bytes(10, len(tr), len(va), len(te), 2, d)
            info = {
                "tag": tag,
                "encoder": enc,
                "epochs": 10,
                "aug_seed": aug_sd,
                "fold": k,
                "seed": k,
                "batch_size": 64,
                "lr_top": 1e-3,
                "messages_train": 1,
                "bytes": {
                    "train_aug_upload": sent["bytes_train_aug_upload"],
                    "val_clean_upload": sent["bytes_val_clean_upload"],
                    "test": sent["bytes_test_inference"],
                },
                **sent,
                "secs": secs,
                "log": log,
                "final": m,
                "done": True,
            }
            atomic_json(path, info)
            print(f"ws faug {tag} f{k}: acc={m['acc']:.2f} f1={m['f1']:.2f} ({secs:.1f}s)", flush=True)


# ------------------------------------------------------------------ analysis (CPU)
def _macro_f1(y, pred, n_cls):
    from sklearn.metrics import f1_score

    return 100.0 * float(f1_score(y, pred, average="macro", labels=np.arange(n_cls), zero_division=0))


def _per_fold_scores(y, fold, P, n_cls):
    """Accuracy and macro-F1 of each fold, averaged over the seeds of P [seeds, N, classes]."""
    acc, f1 = [], []
    for k in range(5):
        m = fold == k
        acc.append(np.mean([100.0 * float(np.mean(p[m].argmax(1) == y[m])) for p in P]))
        f1.append(np.mean([_macro_f1(y[m], p[m].argmax(1), n_cls) for p in P]))
    return np.array(acc), np.array(f1)


def _site_bootstrap(y, group, Pa, Pb, n_cls, n_draws=10000):
    pa = Pa.argmax(2)
    pb = Pb.argmax(2)
    rng = np.random.default_rng(0)
    G = int(group.max()) + 1
    members = [np.where(group == g)[0] for g in range(G)]
    draws = [np.concatenate([members[g] for g in rng.integers(0, G, G)]) for _ in range(n_draws)]

    ca = (pa == y).mean(0)
    cb = (pb == y).mean(0)
    da = ca - cb
    ba = np.array([da[ix].mean() * 100.0 for ix in draws])

    def mf1(pred, ix):
        return np.mean([_macro_f1(y[ix], pred[s, ix], n_cls) for s in range(len(pred))])

    f1_a = mf1(pa, np.arange(len(y)))
    f1_b = mf1(pb, np.arange(len(y)))
    bf = np.array([mf1(pa, ix) - mf1(pb, ix) for ix in draws[:2000]])
    return {
        "a_oof_acc": float(ca.mean() * 100.0),
        "b_oof_acc": float(cb.mean() * 100.0),
        "d_acc": float(da.mean() * 100.0),
        "d_acc_ci": [float(x) for x in np.percentile(ba, [2.5, 97.5])],
        "a_oof_f1": float(f1_a),
        "b_oof_f1": float(f1_b),
        "d_f1": float(f1_a - f1_b),
        "d_f1_ci": [float(x) for x in np.percentile(bf, [2.5, 97.5])],
    }


def _add_fold_probs(P_all, rdir, runs, key, fold, n_cls):
    """Out-of-fold probabilities [1, N, classes] of each (name, file prefix) run whose five folds are all done."""
    for name, prefix in runs:
        P = np.zeros((len(fold), n_cls), np.float32)
        for k in range(5):
            jp = os.path.join(rdir, f"{prefix}_f{k}.json")
            pz = jp.replace(".json", "_probs.npz")
            if not (read_json(jp).get("done") and os.path.exists(pz)):
                break
            q = np.load(pz)
            assert (q["te"] == np.flatnonzero(fold == k)).all()
            P[q["te"]] = q[key].astype(np.float32)
        else:
            P_all[name] = P[None]


def _compare(y, fold, group, P_all, pairs, n_cls, with_oof_f1=False):
    """Scores of every method, then site bootstrap and fold-level tests of the pre-specified pairs."""
    out = {"methods": {}, "comparisons": {}}
    pf = {}
    for name, P in P_all.items():
        acc_f, f1_f = _per_fold_scores(y, fold, P, n_cls)
        pf[name] = (acc_f, f1_f)
        ca = (P.argmax(2) == y).mean(0)
        out["methods"][name] = {
            "oof_acc": float(ca.mean() * 100.0),
            **({"oof_f1": _macro_f1(y, P[0].argmax(1), n_cls)} if with_oof_f1 else {}),
            "fold_acc_mean": float(acc_f.mean()),
            "fold_f1_mean": float(f1_f.mean()),
            "fold_acc": [round(float(x), 3) for x in acc_f],
            "fold_f1": [round(float(x), 3) for x in f1_f],
        }
    for a, b in pairs:
        if a in P_all and b in P_all:
            out["comparisons"][f"{a}_vs_{b}"] = {
                "site_bootstrap": _site_bootstrap(y, group, P_all[a], P_all[b], n_cls),
                "fold_level": {"acc": nb_test(pf[a][0] - pf[b][0]), "f1": nb_test(pf[a][1] - pf[b][1])},
            }
    return out


def analysis(rdir):
    from s26_vb_sitefolds import load_folds
    from s28_ws_parity import C as WS_C, labels_folds as ws_labels_folds, sites as ws_sites

    # --- VertiBench
    fz = os.path.join(rdir, "vb_site_frozen_probs.npz")
    if os.path.exists(fz):
        fold, group = load_folds()
        zf = np.load(fz)
        y = zf["y"]
        assert (zf["fold"] == fold).all()
        P_vb = {"upload_clip_l14": zf["clip_l14_full"].astype(np.float32)}
        up_b = os.path.join(rdir, "vb_site_x_upload_clip_b16_probs.npz")
        if os.path.exists(up_b):
            zb = np.load(up_b)
            assert (zb["fold"] == fold).all()
            P_vb["upload_clip_b16"] = zb["P"].astype(np.float32)
        runs = (
            ("lora_clip_b16", "vb_site_lora"),
            ("lora_clip_l14_e10", "vb_site_lora_l14"),
            ("lora_clip_l14_e5", "vb_site_lora_l14_lr1e-4_e5"),
            ("faug_clip_b16_e10", "vb_site_faug_clip_b16_e10"),
            ("faug_clip_l14_e10", "vb_site_faug_clip_l14_e10"),
            ("faug_clip_l14_e5", "vb_site_faug_clip_l14_e5"),
            ("faug_clip_l14_e5_s1", "vb_site_faug_clip_l14_e5_s1"),
        )
        _add_fold_probs(P_vb, rdir, runs, "p", fold, 4)
        pairs = [
            ("lora_clip_b16", "faug_clip_b16_e10"),
            ("lora_clip_l14_e10", "faug_clip_l14_e10"),
            ("lora_clip_l14_e5", "faug_clip_l14_e5"),
            ("faug_clip_l14_e10", "upload_clip_l14"),
            ("faug_clip_l14_e5", "upload_clip_l14"),
            ("faug_clip_b16_e10", "upload_clip_b16"),
            ("faug_clip_l14_e5_s1", "faug_clip_l14_e5"),
        ]
        vb_out = _compare(y, fold, group, P_vb, pairs, 4)
        atomic_json(os.path.join(rdir, "vb_site_faug_analysis.json"), vb_out)
        print("wrote vb_site_faug_analysis.json", list(vb_out["comparisons"]), flush=True)

    # --- WorldStrat
    wop = os.path.join(rdir, "ws_par_onepass_probs.npz")
    if os.path.exists(wop):
        y_ws, f_ws, _ = ws_labels_folds()
        grp_ws = ws_sites()
        zw = np.load(wop)
        P_ws = {
            "upload_clip_b16": zw["clip_b16|spot+s2"].astype(np.float32)[None],
            "upload_clip_l14": zw["clip_l14|spot+s2"].astype(np.float32)[None],
        }
        runs = (
            ("lora_clip_b16", "ws_par_split_clipb_lora"),
            ("lora_clip_l14", "ws_par_split_clipl_lora"),
            ("faug_clip_b16", "ws_par_faug_clip_b16"),
            ("faug_clip_l14", "ws_par_faug_clip_l14"),
            ("faug_clip_l14_s1", "ws_par_faug_clip_l14_s1"),
        )
        _add_fold_probs(P_ws, rdir, runs, "final", f_ws, WS_C)
        pairs = [
            ("lora_clip_b16", "faug_clip_b16"),
            ("lora_clip_l14", "faug_clip_l14"),
            ("faug_clip_b16", "upload_clip_b16"),
            ("faug_clip_l14", "upload_clip_l14"),
            ("faug_clip_l14_s1", "faug_clip_l14"),
        ]
        ws_out = _compare(y_ws, f_ws, grp_ws, P_ws, pairs, WS_C, with_oof_f1=True)
        atomic_json(os.path.join(rdir, "ws_par_faug_analysis.json"), ws_out)
        print("wrote ws_par_faug_analysis.json", list(ws_out["comparisons"]), flush=True)


# ------------------------------------------------------------------ check (CPU)
def check():
    # Verify _train_top_same_recipe runs cleanly on synthetic data with bs=32 and bs=64 and handles len(idx)<2
    rng = np.random.default_rng(0)
    N, K, d, C = 100, 4, 16, 4
    X_clean = rng.normal(size=(N, K, d)).astype(np.float16)
    X_aug = rng.normal(size=(10, N, K, d)).astype(np.float16)
    y = rng.integers(0, C, size=N)
    tr, va, te = np.arange(0, 65), np.arange(65, 82), np.arange(82, 100)  # 65 % 64 == 1 (triggers len(idx) < 2!)
    m, p, log, secs = _train_top_same_recipe(X_aug, X_clean, y, tr, va, te, C, epochs=5, bs=64, seed=0, class_weight=[1.0] * C)
    assert p.shape == (len(te), C) and np.allclose(p.sum(1), 1.0, atol=1e-5)
    assert len(log) == 5 and all("val_loss" in r for r in log)
    assert log[-1]["step"] == 5 * _n_steps(len(tr), 64) == 5
    assert log[-1]["lr"] < 1e-5, f"OneCycleLR did not complete decay: {log[-1]['lr']}"

    # Verify revisit sampling without replacement & Nadeau-Bengio test
    revs = np.stack([np.random.default_rng(1).choice(16, 4, replace=False) for _ in range(20)])
    assert revs.shape == (20, 4) and all(len(set(r)) == 4 for r in revs)
    nb = nb_test(np.array([1.2, 0.8, 1.5, 0.4, 1.1]))
    assert np.isfinite(nb["p"]) and nb["wins"] == 5
    print("s32 check ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["vb-extract", "vb-run", "ws-extract", "ws-run", "analysis", "check"])
    ap.add_argument("rdir", nargs="?", default=RES)
    ap.add_argument("--encoders", default="clip_b16,clip_l14")
    ap.add_argument("--aug-seeds", default="0,1")
    ap.add_argument("--folds", default="0,1,2,3,4")
    a = ap.parse_args()
    if a.stage in ("check", "analysis") and not os.path.isdir("/content"):
        os.environ.setdefault("PE_OUT", "/tmp/svfl_out")
    encs = [x for x in a.encoders.split(",") if x]
    aug_seeds = [int(x) for x in a.aug_seeds.split(",") if x]
    folds = [int(x) for x in a.folds.split(",") if x]
    if a.stage == "vb-extract":
        vb_extract(encs, aug_seeds)
    elif a.stage == "vb-run":
        vb_run(folds)
    elif a.stage == "ws-extract":
        ws_extract(encs, aug_seeds)
    elif a.stage == "ws-run":
        ws_run(folds)
    elif a.stage == "analysis":
        analysis(a.rdir)
    else:
        check()


if __name__ == "__main__":
    main()
