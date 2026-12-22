"""Stage 31 - Communication-efficient interactive VFL baselines: FedPBCD, C-VFL, and Compressed SplitNN.

Compares standard SplitNN (Q=1, fp16) against:
  - central_bottleneck: same bottom+top architecture trained centrally after 1 upload (frozen benchmarks only;
    isolates architecture from the communication protocol).
  - FedPBCD (Liu et al., 2022, Alg. 2, Eq. 15): private labels, Q local steps on the same mini-batch (and same
    augmentations) using stale server embedding-gradients g_k^(0) while recomputing the local Jacobian at current
    parameters, with proximal penalty (mu/2) ||theta - theta^(0)||^2 and BatchNorm running stats updated once per round.
  - C-VFL (Castiglia et al., 2022, Alg. 1): faithful shared-label reproduction on frozen features — every Q steps the
    server updates top parameters theta_0 on fixed compressed embeddings h_hat, while each party k updates ONLY its
    own bottom theta_k using a frozen round-start snapshot theta_0^(r) with its own uncompressed h_k and others' h_hat.
    Broadcasts server top weights (+ BN buffers) once per round; reports both activation-only and total-with-broadcast bytes.
  - Compressed SplitNN (csplit): private-label SplitNN / FedPBCD with STE-compressed activations (4-bit uniform or
    Top-10% magnitude) and optional 4-bit quantised downward gradients.

  python s31_comm_vfl.py frozen-vb   [--folds 0,1,2,3,4]
  python s31_comm_vfl.py frozen-ws   [--folds 0,1,2,3,4]
  python s31_comm_vfl.py frozen-milk [--encoders dinov2_g,dinov2_b] [--folds 0,1,2,3,4]
  python s31_comm_vfl.py lora-milk-pilot
  python s31_comm_vfl.py lora-milk   [--folds 0,1,2,3,4] [--mu 0.01] [--lr-lora 5e-4]
  python s31_comm_vfl.py analysis    [RESULTS_DIR]
  python s31_comm_vfl.py check       (CPU unit tests)
"""

import argparse
import copy
import hashlib
import json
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


def _atomic_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(tmp, path)


def _atomic_npz(path, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _run_id(payload):
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:12]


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


# ------------------------------------------------------------------ compression + byte accounting
def quant4_val(x):
    """Per-sample uniform 4-bit quantisation with fp32 min/max bounds (avoids fp16 underflow on tiny gradients)."""
    xf = x if x.dtype == torch.float64 else x.float()
    lo = xf.amin(dim=-1, keepdim=True)
    hi = xf.amax(dim=-1, keepdim=True)
    span = hi - lo
    step = span.clamp_min(1e-12) / 15.0
    xq = torch.where(span > 1e-12, lo + torch.round((xf - lo) / step).clamp(0.0, 15.0) * step, lo)
    return xq.to(x.dtype)


def quant4_ste(x):
    """Per-sample uniform 4-bit quantisation with Straight-Through Estimator."""
    xq = quant4_val(x)
    return x + (xq - x).detach()


def topk10_ste(x):
    """Per-sample Top-10% magnitude sparsification (fp16 transmitted values) with Straight-Through Estimator."""
    k = max(1, round(0.10 * x.shape[-1]))
    idx = torch.topk(x.abs(), k, dim=-1).indices
    mask = torch.zeros_like(x).scatter_(-1, idx, 1.0)
    xk = x * mask
    if x.dtype != torch.float64:
        xk = xk.half().float()
    return x + (xk - x).detach()


def compress_ste(x, kind, round_fp16=True):
    if kind == "fp16":
        return (x.half().float() if x.dtype != torch.float64 else x) if round_fp16 else x
    if kind == "q4":
        return quant4_ste(x)
    if kind == "top10":
        return topk10_ste(x)
    raise ValueError(kind)


def compress_grad(g, kind, round_fp16=True):
    if kind == "fp16":
        return (g.half().float() if g.dtype != torch.float64 else g) if round_fp16 else g
    if kind == "q4":
        return quant4_val(g)
    raise ValueError(kind)


def comp_bytes_per_vec(kind, dim):
    """Exact payload bytes per transmitted vector of dimension `dim`."""
    if kind == "fp16":
        return 2 * dim
    if kind == "q4":
        return 8 + (dim + 1) // 2  # fp32 lo + hi (8 B) + 4-bit packed coordinates
    if kind == "top10":
        k = max(1, round(0.10 * dim))
        return k * (2 + 2)  # fp16 values + uint16 indices
    raise ValueError(kind)


# ------------------------------------------------------------------ BN helper & proximal helper
class _BNMomentumGuard:
    """Temporarily sets BatchNorm momentum=0 on local steps q > 0 so running stats update once per round."""

    def __init__(self, module, freeze):
        self.saved = []
        if freeze:
            for m in module.modules():
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                    self.saved.append((m, m.momentum))
                    m.momentum = 0.0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        for m, mom in self.saved:
            m.momentum = mom


def _prox_term(params, ref):
    if not params:
        return 0.0
    return sum((p - r).pow(2).sum() for p, r in zip(params, ref))


def _n_steps(n, bs):
    return n // bs + (1 if n % bs >= 2 else 0)


def _batch_stream(tr, bs, g, n_batches):
    """Deterministic infinite-epoch mini-batch generator (matching s27/pe_split batch order and <2 drop)."""
    from pe_common import DEV

    tr_np = np.asarray(tr)
    yielded = 0
    while yielded < n_batches:
        perm = tr_np[torch.randperm(len(tr_np), generator=g).numpy()]
        for i in range(0, len(perm), bs):
            idx = perm[i : i + bs]
            if len(idx) < 2:
                continue
            yield torch.as_tensor(idx, device=DEV)
            yielded += 1
            if yielded >= n_batches:
                break


# ------------------------------------------------------------------ Part A: Frozen-feature models & protocols
class FrozenBottom(nn.Module):
    def __init__(self, d_in, d_b):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_b), nn.LayerNorm(d_b), nn.ReLU())
        self.dim = d_b

    def forward(self, x):
        return self.net(x)


class FrozenTop(nn.Module):
    def __init__(self, K, d_b, n_cls):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(K * d_b, 1000), nn.BatchNorm1d(1000), nn.ReLU(), nn.Linear(1000, n_cls))

    def forward(self, z):
        return self.net(z)


def _eval_frozen(bottoms, top, X, idx, comp_up="fp16", round_fp16=True):
    for b in bottoms:
        b.eval()
    top.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), 1024):
            j = idx[i : i + 1024]
            hs = [compress_ste(b(X[j, k]), comp_up, round_fp16=round_fp16) for k, b in enumerate(bottoms)]
            out.append(top(torch.cat(hs, 1)))
    return torch.cat(out, 0)


def run_frozen_protocol(
    X,
    y,
    tr,
    va,
    te,
    n_cls,
    d_b,
    mode,
    Q=1,
    mu=0.0,
    comp_up="fp16",
    comp_down="fp16",
    epochs=20,
    bs=64,
    lr=1e-3,
    wd=1e-4,
    class_weight=None,
    seed=0,
    budget="fixed_steps",
    round_fp16=True,
    clip_grad=1.0,
    eval_test=True,
):
    """Run one frozen-feature protocol on [N, K, d_enc] tensor X already on DEV.
    mode: 'central' | 'split' (covers SplitNN Q=1, FedPBCD Q>1, Compressed SplitNN) | 'cvfl' (shared labels).
    """
    from pe_common import DEV, metrics_from_proba, seed_all

    seed_all(seed)
    K, d_enc = X.shape[1], X.shape[2]
    bottoms = nn.ModuleList([FrozenBottom(d_enc, d_b).to(DEV) for _ in range(K)])
    top = FrozenTop(K, d_b, n_cls).to(DEV)
    n_top_floats = sum(p.numel() for p in top.parameters()) + sum(buf.numel() for buf in top.buffers() if buf.is_floating_point())
    yt = torch.as_tensor(y, device=DEV)
    w = None if class_weight is None else torch.tensor(class_weight, dtype=torch.float32, device=DEV)
    spe = _n_steps(len(tr), bs)
    base_T = epochs * spe
    if budget == "fixed_steps":
        T = base_T
        n_rounds = int(np.ceil(T / Q))
    elif budget == "fixed_batches":
        n_rounds = base_T
        T = n_rounds * Q
    else:
        raise ValueError(budget)

    g = torch.Generator().manual_seed(seed)
    val_eval_every = max(1, T // epochs)

    best, best_b_state, best_t_state = float("inf"), None, None
    msgs_seq = 0
    b_up_tr, b_dn_tr, b_up_va, b_sync_model = 0, 0, 0, 0
    t0 = time.time()

    if mode == "central":
        assert Q == 1 and comp_up == "fp16" and comp_down == "fp16"
        params = list(bottoms.parameters()) + list(top.parameters())
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=T, pct_start=0.15)
        msgs_seq = 1
        b_up_tr = (len(tr) + len(va)) * K * d_enc * 2
        for step_idx, idx in enumerate(_batch_stream(tr, bs, g, T), 1):
            for b in bottoms:
                b.train()
            top.train()
            hs = [b(X[idx, k]) for k, b in enumerate(bottoms)]
            loss = F.cross_entropy(top(torch.cat(hs, 1)), yt[idx], weight=w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if clip_grad:
                torch.nn.utils.clip_grad_norm_(params, clip_grad)
            opt.step()
            sched.step()
            if step_idx % val_eval_every == 0 or step_idx == T:
                lv = _eval_frozen(bottoms, top, X, va, "fp16", round_fp16=round_fp16)
                vl = F.cross_entropy(lv, yt[va]).item()
                if vl < best:
                    best = vl
                    best_b_state = copy.deepcopy(bottoms.state_dict())
                    best_t_state = copy.deepcopy(top.state_dict())

    elif mode == "split":
        opt_p = [torch.optim.AdamW(b.parameters(), lr=lr, weight_decay=wd) for b in bottoms]
        opt_t = torch.optim.AdamW(top.parameters(), lr=lr, weight_decay=wd)
        sch_p = [torch.optim.lr_scheduler.OneCycleLR(o, max_lr=lr, total_steps=T, pct_start=0.15) for o in opt_p]
        sch_t = torch.optim.lr_scheduler.OneCycleLR(opt_t, max_lr=lr, total_steps=T, pct_start=0.15)
        up_per_vec = comp_bytes_per_vec(comp_up, d_b)
        dn_per_vec = comp_bytes_per_vec(comp_down, d_b)
        step_idx = 0
        for idx in _batch_stream(tr, bs, g, n_rounds):
            q_steps = min(Q, T - step_idx)
            # Round start q=0: parties upload compressed activations; server computes g0 and takes step 0
            for b in bottoms:
                b.train()
            top.train()
            theta0_p = [[p.detach().clone() for p in b.parameters()] for b in bottoms]
            theta0_t = [p.detach().clone() for p in top.parameters()]

            with torch.no_grad():
                h0 = [b(X[idx, k]) for k, b in enumerate(bottoms)]
            h_var = [compress_ste(h, comp_up, round_fp16=round_fp16).detach().requires_grad_(True) for h in h0]

            # Server step q=0 (updates BN stats)
            loss_t0 = F.cross_entropy(top(torch.cat(h_var, 1)), yt[idx], weight=w)
            opt_t.zero_grad(set_to_none=True)
            loss_t0.backward()
            g0 = [compress_grad(hv.grad.detach(), comp_down, round_fp16=round_fp16) for hv in h_var]
            if clip_grad:
                torch.nn.utils.clip_grad_norm_(top.parameters(), clip_grad)
            opt_t.step()
            sch_t.step()

            msgs_seq += 2  # up activations, down gradients
            b_up_tr += len(idx) * K * up_per_vec
            b_dn_tr += len(idx) * K * dn_per_vec

            # Note: at Q=1 with comp_up != 'fp16', STE needs ∂h_hat/∂h in party backward:
            # For both quant4_ste and topk10_ste, ∂h_hat/∂h == 1 identically (identity STE!),
            # so (b(X) * g0).sum() applies the exact STE gradient without re-quantizing in party backward.
            h0_fixed = [hv.detach() for hv in h_var]
            for q in range(q_steps):
                if q > 0:
                    with _BNMomentumGuard(top, freeze=True):
                        loss_tq = F.cross_entropy(top(torch.cat(h0_fixed, 1)), yt[idx], weight=w)
                        if mu > 0:
                            loss_tq = loss_tq + 0.5 * mu * _prox_term(list(top.parameters()), theta0_t)
                        opt_t.zero_grad(set_to_none=True)
                        loss_tq.backward()
                        if clip_grad:
                            torch.nn.utils.clip_grad_norm_(top.parameters(), clip_grad)
                        opt_t.step()
                        sch_t.step()
                for k, b in enumerate(bottoms):
                    zk = b(X[idx, k])
                    loss_k = (zk * g0[k]).sum()
                    if mu > 0:
                        loss_k = loss_k + 0.5 * mu * _prox_term(list(b.parameters()), theta0_p[k])
                    opt_p[k].zero_grad(set_to_none=True)
                    loss_k.backward()
                    if clip_grad:
                        torch.nn.utils.clip_grad_norm_(b.parameters(), clip_grad)
                    opt_p[k].step()
                    sch_p[k].step()

                step_idx += 1
                if step_idx % val_eval_every == 0 or step_idx == T:
                    lv = _eval_frozen(bottoms, top, X, va, comp_up, round_fp16=round_fp16)
                    vl = F.cross_entropy(lv, yt[va]).item()
                    msgs_seq += 1
                    b_up_va += len(va) * K * up_per_vec
                    if vl < best:
                        best = vl
                        best_b_state = copy.deepcopy(bottoms.state_dict())
                        best_t_state = copy.deepcopy(top.state_dict())
                    for b in bottoms:
                        b.train()
                    top.train()

    elif mode == "cvfl":
        # Faithful Castiglia et al. (2022) Alg. 1 (shared labels): server updates top theta_0 for Q steps
        # on fixed compressed embeddings h_hat; each party k updates ONLY its bottom theta_k for Q steps
        # using frozen round-start server top theta_0^(r), uncompressed h_k, and cached compressed h_hat_{j!=k}.
        opt_p = [torch.optim.AdamW(b.parameters(), lr=lr, weight_decay=wd) for b in bottoms]
        opt_t = torch.optim.AdamW(top.parameters(), lr=lr, weight_decay=wd)
        sch_p = [torch.optim.lr_scheduler.OneCycleLR(o, max_lr=lr, total_steps=T, pct_start=0.15) for o in opt_p]
        sch_t = torch.optim.lr_scheduler.OneCycleLR(opt_t, max_lr=lr, total_steps=T, pct_start=0.15)
        up_per_vec = comp_bytes_per_vec(comp_up, d_b)
        step_idx = 0
        for idx in _batch_stream(tr, bs, g, n_rounds):
            q_steps = min(Q, T - step_idx)
            for b in bottoms:
                b.train()
            top.train()
            with torch.no_grad():
                h_hat = [compress_ste(b(X[idx, k]), comp_up, round_fp16=round_fp16).detach() for k, b in enumerate(bottoms)]
            top_snap = copy.deepcopy(top)
            if round_fp16:
                with torch.no_grad():
                    for p_snap in top_snap.parameters():
                        if p_snap.is_floating_point():
                            p_snap.copy_(p_snap.half().float())
                    for b_snap in top_snap.buffers():
                        if b_snap.is_floating_point():
                            b_snap.copy_(b_snap.half().float())
            top_snap.train()
            for p_snap in top_snap.parameters():
                p_snap.requires_grad_(False)

            msgs_seq += 2  # upload compressed embeddings + broadcast compressed embeddings & server top
            b_up_tr += len(idx) * K * up_per_vec
            b_dn_tr += len(idx) * K * (K - 1) * up_per_vec  # compressed embeddings of other parties received
            b_sync_model += K * n_top_floats * 2  # one-way server top (+ BN buffers) broadcast to K parties

            for q in range(q_steps):
                with _BNMomentumGuard(top, freeze=(q > 0)):
                    loss_t = F.cross_entropy(top(torch.cat(h_hat, 1)), yt[idx], weight=w)
                    opt_t.zero_grad(set_to_none=True)
                    loss_t.backward()
                    if clip_grad:
                        torch.nn.utils.clip_grad_norm_(top.parameters(), clip_grad)
                    opt_t.step()
                    sch_t.step()

                for k, b in enumerate(bottoms):
                    with _BNMomentumGuard(top_snap, freeze=True):
                        hk = b(X[idx, k])
                        parts = [hk if j == k else h_hat[j] for j in range(K)]
                        loss_k = F.cross_entropy(top_snap(torch.cat(parts, 1)), yt[idx], weight=w)
                        opt_p[k].zero_grad(set_to_none=True)
                        loss_k.backward()
                        if clip_grad:
                            torch.nn.utils.clip_grad_norm_(b.parameters(), clip_grad)
                        opt_p[k].step()
                        sch_p[k].step()

                step_idx += 1
                if step_idx % val_eval_every == 0 or step_idx == T:
                    lv = _eval_frozen(bottoms, top, X, va, comp_up, round_fp16=round_fp16)
                    vl = F.cross_entropy(lv, yt[va]).item()
                    msgs_seq += 1
                    b_up_va += len(va) * K * up_per_vec
                    if vl < best:
                        best = vl
                        best_b_state = copy.deepcopy(bottoms.state_dict())
                        best_t_state = copy.deepcopy(top.state_dict())
                    for b in bottoms:
                        b.train()
                    top.train()
                    top_snap.train()
    else:
        raise ValueError(mode)

    bottoms.load_state_dict(best_b_state)
    top.load_state_dict(best_t_state)
    test_comp = "fp16" if mode == "central" else comp_up
    pv = F.softmax(_eval_frozen(bottoms, top, X, va, test_comp, round_fp16=round_fp16), 1).cpu().numpy()
    vm = {k: float(v) * 100 for k, v in metrics_from_proba(y[va], pv).items()}
    if eval_test:
        p = F.softmax(_eval_frozen(bottoms, top, X, te, test_comp, round_fp16=round_fp16), 1).cpu().numpy()
        m = {k: float(v) * 100 for k, v in metrics_from_proba(y[te], p).items()}
        test_vec = 2 * d_enc if mode == "central" else comp_bytes_per_vec(comp_up, d_b)
        b_test = len(te) * K * test_vec
    else:
        p, m, b_test = None, None, 0
    info = {
        "mode": mode,
        "Q": Q,
        "mu": mu,
        "comp_up": comp_up,
        "comp_down": comp_down,
        "budget": budget,
        "shared_labels": (mode == "cvfl"),
        "steps_total": int(T),
        "rounds_total": int(n_rounds) if mode != "central" else 1,
        "n_top_floats": int(n_top_floats),
        "messages_seq": int(msgs_seq),
        "bytes_train_up": int(b_up_tr),
        "bytes_train_down": int(b_dn_tr),
        "bytes_val_up": int(b_up_va),
        "bytes_model_sync": int(b_sync_model),
        "bytes_act_per_train_sample": float((b_up_tr + b_dn_tr + b_up_va) / len(tr)),
        "bytes_total_with_sync_per_train_sample": float((b_up_tr + b_dn_tr + b_up_va + b_sync_model) / len(tr)),
        "bytes_test_inference": int(b_test),
        "best_val_loss": float(best),
        "val_metrics": vm,
        "secs": time.time() - t0,
    }
    if m is not None:
        info["metrics"] = m
    return m, p, info


def _frozen_methods_grid():
    methods = [
        ("central_bottleneck", dict(mode="central", Q=1, mu=0.0, comp_up="fp16", comp_down="fp16")),
        ("splitnn_q1", dict(mode="split", Q=1, mu=0.0, comp_up="fp16", comp_down="fp16")),
        ("fedpbcd_q2", dict(mode="split", Q=2, mu=0.01, comp_up="fp16", comp_down="fp16")),
        ("fedpbcd_q5", dict(mode="split", Q=5, mu=0.01, comp_up="fp16", comp_down="fp16")),
        ("fedpbcd_q10", dict(mode="split", Q=10, mu=0.01, comp_up="fp16", comp_down="fp16")),
        ("fedpbcd_q5_full", dict(mode="split", Q=5, mu=0.01, comp_up="fp16", comp_down="fp16", budget="fixed_batches")),
        ("cvfl_q4_q1", dict(mode="cvfl", Q=1, mu=0.0, comp_up="q4", comp_down="fp16")),
        ("cvfl_q4_q5", dict(mode="cvfl", Q=5, mu=0.0, comp_up="q4", comp_down="fp16")),
        ("cvfl_top10_q1", dict(mode="cvfl", Q=1, mu=0.0, comp_up="top10", comp_down="fp16")),
        ("cvfl_top10_q5", dict(mode="cvfl", Q=5, mu=0.0, comp_up="top10", comp_down="fp16")),
        ("csplit_q4_up_q1", dict(mode="split", Q=1, mu=0.0, comp_up="q4", comp_down="fp16")),
        ("csplit_top10_up_q1", dict(mode="split", Q=1, mu=0.0, comp_up="top10", comp_down="fp16")),
        ("csplit_q4_bi_q1", dict(mode="split", Q=1, mu=0.0, comp_up="q4", comp_down="q4")),
        ("csplit_q4_bi_q5", dict(mode="split", Q=5, mu=0.01, comp_up="q4", comp_down="q4")),
    ]
    return methods


def run_frozen_bench(bench_name, fold_ids):
    from pe_common import DEV, metrics_from_proba, split_val, summarize

    milk_groups = None
    if bench_name == "vb":
        from s26_vb_sitefolds import CACHE, all_labels, group_val, load_folds

        fold, group = load_folds()
        y = all_labels()
        n_cls, d_b = 4, 64
        arr = [np.load(f"{CACHE}/f7_clip_l14_224_{s}.npy") for s in ("train", "test")]
        X_raw = np.concatenate(arr, 0).astype(np.float32)
        folds_hash = hashlib.sha1(fold.tobytes() + group.tobytes()).hexdigest()[:12]

        def get_fold(f):
            tr_all, te = np.where(fold != f)[0], np.where(fold == f)[0]
            tr, va = group_val(tr_all, y, group, f)
            return torch.from_numpy(X_raw).to(DEV), tr, va, te, None

        def get_inner_f0():
            tr0_all = np.where(fold != 0)[0]
            tr0, _ = group_val(tr0_all, y, group, 0)
            tr_in, va_in = group_val(tr0, y, group, 99)
            return torch.from_numpy(X_raw).to(DEV), tr_in, va_in, None

    elif bench_name == "ws":
        from s28_ws_parity import C, ROOT, cw, labels_folds, split_idx

        y, f_arr, _ = labels_folds()
        n_cls, d_b = C, 256
        A = np.load(f"{ROOT}/f_clip_l14_spot.npy").astype(np.float32)
        B = np.load(f"{ROOT}/f_clip_l14_s2rgb.npy").astype(np.float32).mean(1)
        X_raw = np.stack([A, B], 1)
        folds_hash = hashlib.sha1(f_arr.tobytes()).hexdigest()[:12]

        def get_fold(f):
            tr, va, te = split_idx(f_arr, f)
            Z = np.stack([(X_raw[:, p] - X_raw[tr, p].mean(0)) / (X_raw[tr, p].std(0) + 1e-6) for p in range(2)], 1)
            return torch.from_numpy(Z).to(DEV), tr, va, te, cw(y, tr)

        get_inner_f0 = None

    elif bench_name.startswith("milk_"):
        enc = bench_name[len("milk_") :]
        from s11_milk10k import ROOT, class_weights, folds, lesions, zscore

        y = lesions()["dx7"].to_numpy()
        Fo = folds(y)
        n_cls, d_b = 7, 256
        A = np.load(f"{ROOT}/f_{enc}_clin.npy").astype(np.float32)
        B = np.load(f"{ROOT}/f_{enc}_derm.npy").astype(np.float32)
        milk_groups = os.environ.get("PE_MILK_GROUPS", "lesion")
        folds_hash = hashlib.sha1(b"".join(np.ascontiguousarray(Fo[f][2]).tobytes() for f in range(5))).hexdigest()[:12]

        def get_fold(f):
            tr, va, te = Fo[f]
            Z = np.stack([zscore(A, tr), zscore(B, tr)], 1)
            return torch.from_numpy(Z).to(DEV), tr, va, te, class_weights(y[tr], 7)

        def get_inner_f0():
            tr0 = Fo[0][0]
            a_in, b_in = split_val(len(tr0), 99, 0.2, y[tr0])
            tr_in, va_in = tr0[a_in], tr0[b_in]
            Z = np.stack([zscore(A, tr_in), zscore(B, tr_in)], 1)
            return torch.from_numpy(Z).to(DEV), tr_in, va_in, class_weights(y[tr_in], 7)

    else:
        raise ValueError(bench_name)

    rid = _run_id({"bench": bench_name, "d_b": d_b, "methods": _frozen_methods_grid(), "milk_groups": milk_groups, "folds_hash": folds_hash})
    out_json = os.path.join(OUTD, f"comm_frozen_{bench_name}.json")
    out_npz = out_json.replace(".json", "_probs.npz")
    existing = json.load(open(out_json)) if os.path.exists(out_json) else {}
    if existing.get("run_id") == rid:
        res = existing
        probs = dict(np.load(out_npz)) if os.path.exists(out_npz) else {}
    else:
        res = {"bench": bench_name, "d_b": d_b, "run_id": rid, "milk_groups": milk_groups, "methods": {}}
        probs = {}

    # Inner-tr mu sensitivity check on fold 0 (strictly disjoint from fold-0 va and all test sets!)
    if bench_name in ("vb", "milk_dinov2_b") and get_inner_f0 is not None:
        pilot = res.setdefault("mu_pilot_f0", {})
        X_in, tr_in, va_in, cw_in = get_inner_f0()
        for mu_v in (0.0, 0.01, 0.1):
            pk = f"fedpbcd_q5_mu{mu_v}"
            if pk not in pilot:
                _, _, inf0 = run_frozen_protocol(X_in, y, tr_in, va_in, va_in, n_cls, d_b, mode="split", Q=5, mu=mu_v, class_weight=cw_in, seed=0, eval_test=False)
                pilot[pk] = {
                    "best_val_loss": inf0["best_val_loss"],
                    "val_metrics": inf0["val_metrics"],
                    "bytes_act_per_train_sample": inf0["bytes_act_per_train_sample"],
                    "messages_seq": inf0["messages_seq"],
                }
                print(f"[{bench_name}] inner pilot {pk}: val_acc={inf0['val_metrics']['acc']:.2f} val_f1={inf0['val_metrics']['f1']:.2f}", flush=True)
        _atomic_json(out_json, res)

    for name, kw in _frozen_methods_grid():
        mres = res["methods"].setdefault(name, {"folds": {}})
        for f in fold_ids:
            fk = str(f)
            pk = f"{name}_f{f}"
            if fk in mres["folds"] and pk in probs:
                continue
            X_f, tr, va, te, cw_f = get_fold(f)
            m, p, info = run_frozen_protocol(X_f, y, tr, va, te, n_cls, d_b, class_weight=cw_f, seed=f, eval_test=True, **kw)
            mres["folds"][fk] = info
            probs[pk] = p.astype(np.float32)
            probs[f"te_f{f}"] = te
        if all(str(f) in mres["folds"] for f in range(5)):
            P = np.zeros((len(y), n_cls), np.float32)
            for f in range(5):
                P[probs[f"te_f{f}"]] = probs[f"{name}_f{f}"]
            probs[f"{name}_oof"] = P
            fold_runs = [{k: v / 100.0 for k, v in mres["folds"][str(f)]["metrics"].items()} for f in range(5)]
            mres["summary"] = summarize(fold_runs)
            mres["oof"] = {k: v * 100.0 for k, v in metrics_from_proba(y, P).items()}
            mres["messages_seq_mean"] = float(np.mean([mres["folds"][str(f)]["messages_seq"] for f in range(5)]))
            mres["bytes_act_per_train_sample_mean"] = float(np.mean([mres["folds"][str(f)]["bytes_act_per_train_sample"] for f in range(5)]))
            mres["bytes_total_with_sync_mean"] = float(np.mean([mres["folds"][str(f)]["bytes_total_with_sync_per_train_sample"] for f in range(5)]))
            print(f"[{bench_name}] {name:20s} acc={mres['summary']['acc']:.2f} f1={mres['summary']['f1']:.2f} "
                  f"msgs={mres['messages_seq_mean']:.0f} B/samp={mres['bytes_act_per_train_sample_mean']:.0f}", flush=True)
        _atomic_npz(out_npz, **probs)
        _atomic_json(out_json, res)


# ------------------------------------------------------------------ Part B: MILK10k LoRA DINOv2-B
def run_milk_lora_one(
    f,
    Q=1,
    mu=0.0,
    lr_lora=5e-4,
    lr_top=1e-3,
    comp_up="fp16",
    comp_down="fp16",
    epochs=10,
    bs=64,
    wd=1e-4,
    clip_grad=1.0,
    eval_test=True,
):
    from pe_common import DEV, metrics_from_proba, seed_all
    from pe_split import SplitModel, _augment, _batch, amp, scaler
    from s11_milk10k import ROOT, class_weights, folds, lesions

    les = lesions()
    y = les["dx7"].to_numpy()
    Fo = folds(y)
    tr, va, te = Fo[f]
    parties = [np.load(f"{ROOT}/img_{p}.npy") for p in ("clin", "derm")]

    seed_all(f)
    torch.cuda.reset_peak_memory_stats() if DEV.type == "cuda" else None
    model = SplitModel(["dinov2_b_lora", "dinov2_b_lora"], 7).to(DEV).to(memory_format=torch.channels_last)
    bottoms, top = model.bottoms, model.top
    # Top runs in pure fp32 (as s27_milk_rounds.py) so hv.grad is unscaled even when bottoms use fp16 GradScaler
    top.float()

    spe = _n_steps(len(tr), bs)
    T = epochs * spe
    n_rounds = int(np.ceil(T / Q))
    party_params = [[p for p in b.parameters() if p.requires_grad] for b in bottoms]
    opt_p = [torch.optim.AdamW(ps, lr=lr_lora, weight_decay=wd) for ps in party_params]
    opt_t = torch.optim.AdamW(top.parameters(), lr=lr_top, weight_decay=wd)
    sch_p = [torch.optim.lr_scheduler.OneCycleLR(o, max_lr=lr_lora, total_steps=T, pct_start=0.15) for o in opt_p]
    sch_t = torch.optim.lr_scheduler.OneCycleLR(opt_t, max_lr=lr_top, total_steps=T, pct_start=0.15)
    sc_p = [scaler() for _ in bottoms]
    w = torch.tensor(class_weights(y[tr], 7), dtype=torch.float32, device=DEV)
    yt = torch.as_tensor(y, device=DEV)
    g = torch.Generator().manual_seed(f)

    d_k = bottoms[0].dim  # 768
    K = len(bottoms)
    up_per_vec = comp_bytes_per_vec(comp_up, d_k)
    dn_per_vec = comp_bytes_per_vec(comp_down, d_k)

    def eval_split(idx_eval):
        for b in bottoms:
            b.eval()
        top.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(idx_eval), 256):
                xs = _batch(parties, idx_eval[i : i + 256], None)
                with amp():
                    hs = [compress_ste(b(x).float(), comp_up) for b, x in zip(bottoms, xs)]
                outs.append(top(torch.cat(hs, 1)).float())
        return torch.cat(outs, 0)

    log = []
    best, best_val_metrics, best_b_states, best_t_state = float("inf"), None, None, None
    msgs_seq, b_up_tr, b_dn_tr, b_up_va, skipped_steps = 0, 0, 0, 0, 0
    t0 = time.time()
    step_idx = 0
    drift_accum = []

    for idx_t in _batch_stream(tr, bs, g, n_rounds):
        idx = idx_t.cpu().numpy()
        q_steps = min(Q, T - step_idx)
        for b in bottoms:
            b.train()
        top.train()
        # Same augmented views across Q local steps of this round
        xs_fixed = [_augment(x, g) for x in _batch(parties, idx, None)]
        theta0_p = [[p.detach().clone() for p in ps] for ps in party_params]
        theta0_t = [p.detach().clone() for p in top.parameters()]

        with torch.no_grad(), amp():
            h0 = [b(x).float() for b, x in zip(bottoms, xs_fixed)]
        h_var = [compress_ste(h, comp_up).detach().requires_grad_(True) for h in h0]

        loss_t0 = F.cross_entropy(top(torch.cat(h_var, 1)), yt[idx_t], weight=w)
        opt_t.zero_grad(set_to_none=True)
        loss_t0.backward()
        g0 = [compress_grad(hv.grad.detach(), comp_down) for hv in h_var]
        if clip_grad:
            torch.nn.utils.clip_grad_norm_(top.parameters(), clip_grad)
        opt_t.step()
        sch_t.step()

        msgs_seq += 2
        b_up_tr += len(idx) * K * up_per_vec
        b_dn_tr += len(idx) * K * dn_per_vec
        h0_fixed = [hv.detach() for hv in h_var]

        for q in range(q_steps):
            if q > 0:
                with _BNMomentumGuard(top, freeze=True):
                    loss_tq = F.cross_entropy(top(torch.cat(h0_fixed, 1)), yt[idx_t], weight=w)
                    if mu > 0:
                        loss_tq = loss_tq + 0.5 * mu * _prox_term(list(top.parameters()), theta0_t)
                    opt_t.zero_grad(set_to_none=True)
                    loss_tq.backward()
                    if clip_grad:
                        torch.nn.utils.clip_grad_norm_(top.parameters(), clip_grad)
                    opt_t.step()
                    sch_t.step()
            for k, b in enumerate(bottoms):
                with amp():
                    zk = b(xs_fixed[k]).float()
                if q == q_steps - 1 and Q > 1:
                    with torch.no_grad():
                        drift_accum.append(float((zk.detach() - h0[k]).norm() / (h0[k].norm() + 1e-8)))
                loss_k = (zk * g0[k]).sum()
                if mu > 0:
                    loss_k = loss_k + 0.5 * mu * _prox_term(party_params[k], theta0_p[k])
                opt_p[k].zero_grad(set_to_none=True)
                sc_p[k].scale(loss_k).backward()
                sc_p[k].unscale_(opt_p[k])
                if clip_grad:
                    torch.nn.utils.clip_grad_norm_(party_params[k], clip_grad)
                skipped_steps += int(_scaler_step(sc_p[k], opt_p[k], sch_p[k]))

            step_idx += 1
            if step_idx % spe == 0 or step_idx == T:
                ep_num = int(np.ceil(step_idx / spe))
                lv = eval_split(va)
                vl = F.cross_entropy(lv, yt[va]).item()
                pv = F.softmax(lv, 1).cpu().numpy()
                vm = {k: float(v) * 100 for k, v in metrics_from_proba(y[va], pv).items()}
                msgs_seq += 1
                b_up_va += len(va) * K * up_per_vec
                mean_drift = float(np.mean(drift_accum)) if drift_accum else 0.0
                drift_accum.clear()
                rec = {
                    "epoch": ep_num,
                    "step": step_idx,
                    "val_loss": vl,
                    "val_f1": vm["f1"],
                    "val_acc": vm["acc"],
                    "rel_emb_drift": mean_drift,
                    "messages": msgs_seq,
                    "secs": time.time() - t0,
                }
                if vl < best:
                    best = vl
                    best_val_metrics = vm
                    best_b_states = [{n: v.detach().clone() for n, v in b.state_dict().items() if "lora_" in n or "running" in n or "num_batches" in n} for b in bottoms]
                    best_t_state = copy.deepcopy(top.state_dict())
                    rec["best"] = True
                log.append(rec)
                print(
                    f"milk lora f{f} Q={Q} mu={mu} lr={lr_lora} {comp_up}/{comp_down} ep {ep_num}/{epochs} "
                    f"val_loss={vl:.4f} val_f1={vm['f1']:.2f} drift={mean_drift:.3f} ({rec['secs']:.0f}s)",
                    flush=True,
                )
                for b in bottoms:
                    b.train()
                top.train()

    for b, st in zip(bottoms, best_b_states):
        b.load_state_dict(st, strict=False)
    top.load_state_dict(best_t_state)
    if eval_test:
        p = F.softmax(eval_split(te), 1).cpu().numpy()
        m = {k: float(v) * 100 for k, v in metrics_from_proba(y[te], p).items()}
        b_test = len(te) * K * up_per_vec
    else:
        p, m, b_test = None, None, 0
    info = {
        "fold": f,
        "Q": Q,
        "mu": mu,
        "lr_lora": lr_lora,
        "lr_top": lr_top,
        "comp_up": comp_up,
        "comp_down": comp_down,
        "epochs": epochs,
        "steps_total": int(T),
        "rounds_total": int(n_rounds),
        "skipped_steps": int(skipped_steps),
        "messages_seq": int(msgs_seq),
        "bytes_train_up": int(b_up_tr),
        "bytes_train_down": int(b_dn_tr),
        "bytes_val_up": int(b_up_va),
        "bytes_per_train_sample": float((b_up_tr + b_dn_tr + b_up_va) / len(tr)),
        "bytes_test_inference": int(b_test),
        "secs": time.time() - t0,
        "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if DEV.type == "cuda" else 0.0,
        "best_val_loss": float(best),
        "val_metrics": best_val_metrics,
        "log": log,
        "done": True,
    }
    if m is not None:
        info["metrics"] = m
        info["te"] = te
    del model, opt_p, opt_t
    torch.cuda.empty_cache() if DEV.type == "cuda" else None
    return m, p, info


def lora_milk_pilot(mu_grid=(0.01,)):
    """Fold-0 convergence & stability val-only pilot; preserves cached runs across mu_grid calls."""
    from s11_milk10k import folds, lesions

    y = lesions()["dx7"].to_numpy()
    Fo = folds(y)
    milk_groups = os.environ.get("PE_MILK_GROUPS", "lesion")
    folds_hash = hashlib.sha1(b"".join(np.ascontiguousarray(Fo[f][2]).tobytes() for f in range(5))).hexdigest()[:12]
    rid = _run_id({"pilot": True, "lr_lora": 5e-4, "milk_groups": milk_groups, "folds_hash": folds_hash})

    out_json = os.path.join(OUTD, "comm_milk_lora_pilot.json")
    existing = json.load(open(out_json)) if os.path.exists(out_json) else {}
    if existing.get("milk_groups") == milk_groups and existing.get("lr_lora_fixed") == 5e-4:
        res = existing
        res["run_id"] = rid
    else:
        res = {"run_id": rid, "milk_groups": milk_groups, "lr_lora_fixed": 5e-4, "mu_fixed": 0.01, "runs": {}}

    configs = [("splitnn_q1_lr5e-4", dict(Q=1, mu=0.0, lr_lora=5e-4))]
    for m_val in mu_grid:
        tag = f"{m_val:g}"
        configs.append((f"fedpbcd_q5_mu{tag}_lr5e-4", dict(Q=5, mu=float(m_val), lr_lora=5e-4)))

    for name, kw in configs:
        if name in res["runs"]:
            continue
        _, _, info = run_milk_lora_one(0, eval_test=False, **kw)
        res["runs"][name] = info
        _atomic_json(out_json, res)
        max_drift = max((r["rel_emb_drift"] for r in info["log"]), default=0.0)
        print(
            f"PILOT STABILITY {name}: best_val_loss={info['best_val_loss']:.4f} "
            f"val_f1={info['val_metrics']['f1']:.2f} max_drift={max_drift:.3f} skipped={info['skipped_steps']}",
            flush=True,
        )

    cands = [(k, v) for k, v in res["runs"].items() if k.startswith("fedpbcd_q5_mu")]
    if cands:
        best_k, best_v = min(cands, key=lambda kv: kv[1]["best_val_loss"])
        res["selected_mu"] = float(best_v["mu"])
        res["selected_key"] = best_k
        _atomic_json(out_json, res)
        print(
            f"PILOT SELECTED MU (val-only): {best_k} mu={res['selected_mu']} "
            f"val_loss={best_v['best_val_loss']:.4f} val_f1={best_v['val_metrics']['f1']:.2f}",
            flush=True,
        )


def lora_milk(fold_ids, mu=None, lr_lora=None, only_variants=None):
    from pe_common import summarize
    from s11_milk10k import folds, lesions

    if mu is None:
        pilot_p = os.path.join(OUTD, "comm_milk_lora_pilot.json")
        mu = json.load(open(pilot_p)).get("selected_mu", 0.01) if os.path.exists(pilot_p) else 0.01
    lr_lora = 5e-4 if lr_lora is None else lr_lora
    y = lesions()["dx7"].to_numpy()
    Fo = folds(y)
    milk_groups = os.environ.get("PE_MILK_GROUPS", "lesion")
    folds_hash = hashlib.sha1(b"".join(np.ascontiguousarray(Fo[f][2]).tobytes() for f in range(5))).hexdigest()[:12]

    variants = [
        ("splitnn_q1", dict(Q=1, mu=0.0, lr_lora=lr_lora, comp_up="fp16", comp_down="fp16")),
        ("fedpbcd_q2", dict(Q=2, mu=mu, lr_lora=lr_lora, comp_up="fp16", comp_down="fp16")),
        ("fedpbcd_q5", dict(Q=5, mu=mu, lr_lora=lr_lora, comp_up="fp16", comp_down="fp16")),
        ("csplit_q4_up", dict(Q=1, mu=0.0, lr_lora=lr_lora, comp_up="q4", comp_down="fp16")),
        ("csplit_top10_up", dict(Q=1, mu=0.0, lr_lora=lr_lora, comp_up="top10", comp_down="fp16")),
        ("csplit_q4_bi", dict(Q=1, mu=0.0, lr_lora=lr_lora, comp_up="q4", comp_down="q4")),
        ("csplit_q4_bi_q5", dict(Q=5, mu=mu, lr_lora=lr_lora, comp_up="q4", comp_down="q4")),
    ]
    if only_variants:
        variants = [(vn, kw) for vn, kw in variants if vn in only_variants]
    for vname, kw in variants:
        rid = _run_id({"variant": vname, "kw": kw, "milk_groups": milk_groups, "folds_hash": folds_hash})
        out_json = os.path.join(OUTD, f"comm_milk_lora_{vname}.json")
        out_npz = out_json.replace(".json", "_probs.npz")
        existing = json.load(open(out_json)) if os.path.exists(out_json) else {}
        if existing.get("run_id") == rid:
            res = existing
            probs = dict(np.load(out_npz)) if os.path.exists(out_npz) else {}
        else:
            res = {"variant": vname, "run_id": rid, "milk_groups": milk_groups, "folds": {}}
            probs = {}
        for f in fold_ids:
            fk = str(f)
            if fk in res["folds"] and res["folds"][fk].get("done") and f"f{f}_p" in probs:
                continue
            m, p, info = run_milk_lora_one(f, eval_test=True, **kw)
            te = info.pop("te")
            res["folds"][fk] = info
            probs[f"f{f}_p"] = p.astype(np.float32)
            probs[f"f{f}_te"] = te
            _atomic_npz(out_npz, **probs)
            _atomic_json(out_json, res)
        if all(str(f) in res["folds"] for f in range(5)):
            runs = [{k: v / 100.0 for k, v in res["folds"][str(f)]["metrics"].items()} for f in range(5)]
            res["summary"] = summarize(runs)
            res["messages_seq_mean"] = float(np.mean([res["folds"][str(f)]["messages_seq"] for f in range(5)]))
            res["bytes_per_train_sample_mean"] = float(np.mean([res["folds"][str(f)]["bytes_per_train_sample"] for f in range(5)]))
            res["done"] = True
            _atomic_json(out_json, res)
            print(f"[milk lora] {vname:18s} f1={res['summary']['f1']:.2f}+-{res['summary']['f1_std']:.2f} "
                  f"msgs={res['messages_seq_mean']:.0f} B/samp={res['bytes_per_train_sample_mean']:.0f}", flush=True)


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
    out = {"frozen": {}, "milk_lora": {}}
    # Frozen benchmarks
    for b in ("vb", "ws", "milk_dinov2_g", "milk_dinov2_b"):
        jp = os.path.join(rdir, f"comm_frozen_{b}.json")
        if not os.path.exists(jp):
            continue
        d = json.load(open(jp))
        met_key = "acc" if b == "vb" else "f1"
        ms = d.get("methods", {})
        ref = ms.get("splitnn_q1")
        ref_vals = np.array([ref["folds"][str(f)]["metrics"][met_key] for f in range(5)]) if ref and len(ref["folds"]) == 5 else None
        cent = ms.get("central_bottleneck")
        cent_vals = np.array([cent["folds"][str(f)]["metrics"][met_key] for f in range(5)]) if cent and len(cent["folds"]) == 5 else None
        rows = {}
        for mname, minfo in ms.items():
            if len(minfo.get("folds", {})) != 5:
                continue
            vals = np.array([minfo["folds"][str(f)]["metrics"][met_key] for f in range(5)])
            entry = {
                "acc": minfo["summary"]["acc"],
                "acc_std": minfo["summary"]["acc_std"],
                "f1": minfo["summary"]["f1"],
                "f1_std": minfo["summary"]["f1_std"],
                "messages_seq": minfo["messages_seq_mean"],
                "bytes_act_per_train_sample": minfo["bytes_act_per_train_sample_mean"],
                "bytes_total_with_sync": minfo["bytes_total_with_sync_mean"],
                "shared_labels": minfo["folds"]["0"]["shared_labels"],
            }
            if ref_vals is not None and mname != "splitnn_q1":
                entry[f"vs_splitnn_{met_key}"] = _nb_test(vals - ref_vals)
            if cent_vals is not None and mname != "central_bottleneck":
                entry[f"vs_central_{met_key}"] = _nb_test(vals - cent_vals)
            rows[mname] = entry
        out["frozen"][b] = rows

    # MILK10k LoRA variants vs s31 splitnn_q1 (same engine), s27 milk_rounds_split, & frozen DINOv2-B upload
    sp31_p = os.path.join(rdir, "comm_milk_lora_splitnn_q1.json")
    sp31_d = json.load(open(sp31_p)) if os.path.exists(sp31_p) else {}
    sp31_f1 = np.array([sp31_d["folds"][str(f)]["metrics"]["f1"] for f in range(5)]) if sp31_d.get("done") else None
    sp27_p = os.path.join(rdir, "milk_rounds_split.json")
    sp27_f1 = np.array([json.load(open(sp27_p))[str(f)]["final"]["f1"] for f in range(5)]) if os.path.exists(sp27_p) else None
    mr_p = os.path.join(rdir, "milk_reg.json")
    up_f1 = None
    if os.path.exists(mr_p):
        mr = json.load(open(mr_p))
        if "dinov2_b" in mr and "late fusion (weight on val)|views mean" in mr["dinov2_b"]:
            up_f1 = np.array(mr["dinov2_b"]["late fusion (weight on val)|views mean"]["f1s"])
    for vname in ("splitnn_q1", "fedpbcd_q2", "fedpbcd_q5", "csplit_q4_up", "csplit_top10_up", "csplit_q4_bi", "csplit_q4_bi_q5"):
        jp = os.path.join(rdir, f"comm_milk_lora_{vname}.json")
        if not os.path.exists(jp):
            continue
        d = json.load(open(jp))
        if not d.get("done"):
            continue
        f1s = np.array([d["folds"][str(f)]["metrics"]["f1"] for f in range(5)])
        entry = {
            "f1": d["summary"]["f1"],
            "f1_std": d["summary"]["f1_std"],
            "acc": d["summary"]["acc"],
            "acc_std": d["summary"]["acc_std"],
            "messages_seq": d["messages_seq_mean"],
            "bytes_per_train_sample": d["bytes_per_train_sample_mean"],
            "Q": d["folds"]["0"]["Q"],
            "mu": d["folds"]["0"]["mu"],
            "lr_lora": d["folds"]["0"]["lr_lora"],
            "comp_up": d["folds"]["0"]["comp_up"],
            "comp_down": d["folds"]["0"]["comp_down"],
        }
        if sp31_f1 is not None and vname != "splitnn_q1":
            entry["vs_splitnn_q1_f1"] = _nb_test(f1s - sp31_f1)
        if sp27_f1 is not None:
            entry["vs_s27_split_lora_f1"] = _nb_test(f1s - sp27_f1)
        if up_f1 is not None:
            entry["vs_one_upload_f1"] = _nb_test(f1s - up_f1)
        out["milk_lora"][vname] = entry

    _atomic_json(os.path.join(rdir, "comm_vfl_analysis.json"), out)
    print("wrote comm_vfl_analysis.json", {k: list(v) for k, v in out.items()}, flush=True)


# ------------------------------------------------------------------ check (CPU)
def check():
    # 1. Verify Q=1, mu=0, round_fp16=False FedPBCD and Q=1 C-VFL BOTH match plain SplitNN step-for-step!
    from pe_common import DEV, seed_all

    rng = np.random.default_rng(7)
    N, K, d_enc, d_b, C = 80, 3, 16, 8, 4
    X_np = rng.normal(size=(N, K, d_enc)).astype(np.float32)
    y = rng.integers(0, C, size=N)
    tr, va, te = np.arange(50), np.arange(50, 65), np.arange(65, 80)
    X = torch.from_numpy(X_np).to(DEV)

    _, p_fed, _ = run_frozen_protocol(
        X, y, tr, va, te, C, d_b, mode="split", Q=1, mu=0.0, comp_up="fp16", comp_down="fp16",
        epochs=3, bs=16, lr=1e-3, wd=1e-4, seed=0, round_fp16=False, clip_grad=0.0,
    )
    _, p_cvfl1, inf_cvfl1 = run_frozen_protocol(
        X, y, tr, va, te, C, d_b, mode="cvfl", Q=1, mu=0.0, comp_up="fp16", comp_down="fp16",
        epochs=3, bs=16, lr=1e-3, wd=1e-4, seed=0, round_fp16=False, clip_grad=0.0,
    )

    # Independent plain end-to-end SplitNN reference
    seed_all(0)
    bottoms = nn.ModuleList([FrozenBottom(d_enc, d_b).to(DEV) for _ in range(K)])
    top = FrozenTop(K, d_b, C).to(DEV)
    opt_p = [torch.optim.AdamW(b.parameters(), lr=1e-3, weight_decay=1e-4) for b in bottoms]
    opt_t = torch.optim.AdamW(top.parameters(), lr=1e-3, weight_decay=1e-4)
    spe = _n_steps(len(tr), 16)
    T = 3 * spe
    sch_p = [torch.optim.lr_scheduler.OneCycleLR(o, max_lr=1e-3, total_steps=T, pct_start=0.15) for o in opt_p]
    sch_t = torch.optim.lr_scheduler.OneCycleLR(opt_t, max_lr=1e-3, total_steps=T, pct_start=0.15)
    yt = torch.as_tensor(y, device=DEV)
    g = torch.Generator().manual_seed(0)
    best, bs_b, bs_t = float("inf"), None, None
    for s_idx, idx in enumerate(_batch_stream(tr, 16, g, T), 1):
        for b in bottoms:
            b.train()
        top.train()
        hs = [b(X[idx, k]) for k, b in enumerate(bottoms)]
        loss = F.cross_entropy(top(torch.cat(hs, 1)), yt[idx])
        for o in opt_p:
            o.zero_grad(set_to_none=True)
        opt_t.zero_grad(set_to_none=True)
        loss.backward()
        for o, s in zip(opt_p, sch_p):
            o.step()
            s.step()
        opt_t.step()
        sch_t.step()
        if s_idx % spe == 0 or s_idx == T:
            vl = F.cross_entropy(_eval_frozen(bottoms, top, X, va, "fp16", round_fp16=False), yt[va]).item()
            if vl < best:
                best = vl
                bs_b, bs_t = copy.deepcopy(bottoms.state_dict()), copy.deepcopy(top.state_dict())
    bottoms.load_state_dict(bs_b)
    top.load_state_dict(bs_t)
    p_ref = F.softmax(_eval_frozen(bottoms, top, X, te, "fp16", round_fp16=False), 1).cpu().numpy()
    diff_fed = float(np.abs(p_fed - p_ref).max())
    diff_cvfl1 = float(np.abs(p_cvfl1 - p_ref).max())
    print(f"Q=1 SplitNN vs FedPBCD max prob diff={diff_fed:.2e} | vs C-VFL Q=1 max diff={diff_cvfl1:.2e}")
    assert diff_fed < 1e-6 and diff_cvfl1 < 1e-6, (diff_fed, diff_cvfl1)
    assert inf_cvfl1["bytes_model_sync"] == inf_cvfl1["rounds_total"] * K * inf_cvfl1["n_top_floats"] * 2

    # 2. Verify Q=5, C-VFL, Compressed SplitNN, eval_test=False, and byte formulas
    _, _, inf_q5 = run_frozen_protocol(X, y, tr, va, te, C, d_b, mode="split", Q=5, mu=0.01, epochs=3, bs=16, seed=0)
    _, _, inf_cvfl = run_frozen_protocol(X, y, tr, va, te, C, d_b, mode="cvfl", Q=5, comp_up="q4", epochs=3, bs=16, seed=0)
    _, _, inf_cs = run_frozen_protocol(X, y, tr, va, te, C, d_b, mode="split", Q=1, comp_up="top10", comp_down="q4", epochs=3, bs=16, seed=0)
    m_no_te, p_no_te, inf_no_te = run_frozen_protocol(X, y, tr, va, te, C, d_b, mode="split", Q=1, epochs=3, bs=16, seed=0, eval_test=False)
    assert m_no_te is None and p_no_te is None and "metrics" not in inf_no_te and "val_metrics" in inf_no_te
    assert comp_bytes_per_vec("fp16", 256) == 512
    assert comp_bytes_per_vec("q4", 256) == 136
    assert comp_bytes_per_vec("top10", 256) == 26 * 4
    assert inf_q5["steps_total"] == T and inf_q5["rounds_total"] == int(np.ceil(T / 5))
    assert inf_cvfl["shared_labels"] is True and inf_cs["shared_labels"] is False
    assert inf_cvfl["bytes_model_sync"] == inf_cvfl["rounds_total"] * K * inf_cvfl["n_top_floats"] * 2

    # 3. Verify quant4_val fidelity on tiny scales (1e-4, 1e-6) and topk10 fp16 rounding + STE gradients
    for scale in (1.0, 1e-4, 1e-6):
        t = (torch.randn(8, 32) * scale)
        tq = quant4_val(t)
        span = (t.amax(dim=-1, keepdim=True) - t.amin(dim=-1, keepdim=True))
        max_err = (tq - t).abs().amax(dim=-1, keepdim=True)
        assert (max_err <= span / 30.0 + 1e-11).all(), (scale, max_err.max().item())
    t_zero = torch.zeros(2, 16)
    assert torch.equal(quant4_val(t_zero), t_zero)

    z = torch.randn(4, 32, requires_grad=True)
    tk = topk10_ste(z)
    assert torch.allclose(tk.detach(), tk.detach().half().float(), atol=0.0, rtol=0.0)
    (quant4_ste(z).sum() + tk.sum()).backward()
    assert z.grad is not None and torch.allclose(z.grad, torch.full_like(z, 2.0))
    print("s31 check ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["frozen-vb", "frozen-ws", "frozen-milk", "lora-milk-pilot", "lora-milk", "analysis", "check"])
    ap.add_argument("rdir", nargs="?", default=RES)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--encoders", default="dinov2_g,dinov2_b")
    ap.add_argument("--mu", type=float, default=None)
    ap.add_argument("--mu-grid", default="0.01")
    ap.add_argument("--lr-lora", type=float, default=None)
    ap.add_argument("--variants", default=None)
    a = ap.parse_args()
    if a.stage in ("check", "analysis") and not os.path.isdir("/content"):
        os.environ.setdefault("PE_OUT", "/tmp/svfl_out")
    folds = [int(x) for x in a.folds.split(",") if x]
    mu_grid = tuple(float(x) for x in a.mu_grid.split(",") if x)
    only_vars = {x for x in a.variants.split(",") if x} if a.variants else None
    if a.stage == "frozen-vb":
        run_frozen_bench("vb", folds)
    elif a.stage == "frozen-ws":
        run_frozen_bench("ws", folds)
    elif a.stage == "frozen-milk":
        for enc in [x for x in a.encoders.split(",") if x]:
            run_frozen_bench(f"milk_{enc}", folds)
    elif a.stage == "lora-milk-pilot":
        lora_milk_pilot(mu_grid=mu_grid)
    elif a.stage == "lora-milk":
        lora_milk(folds, mu=a.mu, lr_lora=a.lr_lora, only_variants=only_vars)
    elif a.stage == "analysis":
        analysis(a.rdir)
    else:
        check()


if __name__ == "__main__":
    main()
