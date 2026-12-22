"""Stage 28 - WorldStrat parity: the methods compared on VertiBench and MILK10k, now on WorldStrat (IPCC, 7 classes).

Two parties hold different sensors over the same 3,925 areas: A = SPOT 6/7 pan-sharpened RGB (1.5 m, 1050 px, stored at
448 px), B = the 16 Sentinel-2 L1C revisits (13 bands, 158 px, 10 m).  Labels, areas and site-grouped folds are those of
the one-upload results of stage 15 (paper_results/ws_sensors_oof_grouped.npz): test fold k, validation fold k+1, training
the other three; seed = fold.  Party B has one bottom model shared by its 16 revisits and sends the mean of their
embeddings, one d-dimensional vector per area, as its one-upload features are averaged over revisits.

  pack --half 0|1   (Kaggle CPU kernel; SPOT from the Kaggle copy of WorldStrat at $PE_WS_IN, which holds no L1C; the
          L1C archive streamed from Zenodo with resumable HTTP ranges, never stored) -> $PE_WS3:
          half 0: spot448.npy uint8 [N,3,448,448] (12-bit pan-sharpened RGB, 1050 px centre crop as stage 15, area-
          resampled, per-band 0.5-99.5 % stretch fitted on 200 areas) and s2_0.npy uint8 [N,8,13,158,158] (revisits
          1-8, reflectance x 255 as stage 15); half 1: s2_1.npy (revisits 9-16).
  feats             frozen CLIP-B/16 and CLIP-L/14 features at 224 px: SPOT RGB, S2 RGB (B4,B3,B2) of every revisit.
                    Inputs standardised per band with label-free statistics of all areas, as stage 15.
  onepass           one-upload heads on those features (stage 15 head: mlp2, class-weighted, z-scored, validation-loss
                    checkpoint): SPOT, S2, SPOT+S2; best single party chosen per fold on validation loss; logit heads
                    (pe_common PartyLogits, one MLP per party, summed logits); CLIP-L PCA-k x bits grid per party with a
                    nested choice per byte budget on validation accuracy.
  split --recipe R --folds ...   split learning, logged (test metrics, messages, bytes after 5/10/25 steps and every epoch).
          Every recipe draws 4 of the 16 revisits at random per area and training step (party B averages their
          embeddings) and uses all 16 at evaluation, so the recipes differ only in bottoms and optimisation (and the
          bottoms fit a T4).  Bytes: rows actually sent, fp16, training (up + down), validation and test (up) apart.
          vb       VertiBench SplitResNet recipe (stages 8/26): ResNet-18 bottoms with a 9x9 stride-2 stem, x/255, Adam 1e-5
                   wd 1e-5, StepLR(10, 0.5), batch 32, 50 epochs, no augmentation, no validation (training = 4 folds),
                   last epoch.  SPOT at 224 px; S2 13 bands.
          r18      stage 11 recipe, ResNet-18 from scratch: standardised inputs, AdamW wd 1e-4, one-cycle (peak 2e-3),
                   batch 64, flip + random-resized-crop, class weights, 30 epochs, validation-loss checkpoint; S2 13 bands.
          r18in    the same from ImageNet weights (peak 3e-4, 20 epochs); S2 RGB bands (3-channel stem).
          clipb_lora  CLIP-B/16 bottoms with LoRA r=16 on q/v (stages 11/27 recipe: 5e-4 LoRA, 1e-3 top, 10 epochs); S2
                   RGB upsampled to 224 px; gradient checkpointing.
          clipl_lora  the same with CLIP-L/14 bottoms (stage 30).
  fedonce --method nat|simclr     FedOnce (stage 3 objectives, Adam 1e-3, cosine, batch 256, 100 epochs): each party
                   trains a ResNet-18 on its own images WITHOUT labels, on all areas (transductive, which favours
                   FedOnce; one random revisit per area and epoch for S2), uploads its features once (S2: mean over the 16
                   revisits); stage 15 head per fold.
  analysis          paired comparisons on the out-of-fold predictions against SplitNN (vb): differences and 95 % intervals
                   by a bootstrap over sites (10,000 draws, seed 0); non-inferiority margins fixed before the runs: 2.0 points
                   of macro F1 (primary metric) and 1.0 accuracy point (as stage 26).
Preprocessing is label-free but transductive: the SPOT stretch and the per-band statistics are fitted once on 200 areas
drawn from all folds (as stage 15).  A revisit the pack could not read is replaced by a readable one of the same area.
Outputs ($PE_OUT): ws_par_onepass.json (+_probs.npz), ws_par_split_<recipe>_f<k>.json (+_probs.npz),
ws_par_fedonce_<method>.json (+_probs.npz), ws_par_analysis.json.
"""

import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = os.path.join(HERE, "..", "paper_results")
ROOT = os.environ.get("PE_WS3", "/tmp/ws3")
IN = os.environ.get("PE_WS_IN", "/kaggle/input/datasets/jucor1/worldstrat")
ZEN = "https://zenodo.org/records/6810792/files/lr_dataset_l1c.tar.gz?download=1"
K, C = 5, 7
RGB = [3, 2, 1]  # L1C band order B1..B8, B8A, B9..B12
MARGIN = 1.0  # non-inferiority margins, fixed before any parity result: 1 accuracy point (as stage 26) and,
MARGIN_F1 = 2.0  # for macro F1, the primary WorldStrat metric (7 classes, two of them with < 60 areas), 2 points


# ------------------------------------------------------------------ areas, labels, folds (as stage 15)
def table():
    import pandas as pd

    return pd.read_csv(os.path.join(RES, "ws_aoi.csv"))


def labels_folds():
    df = table()
    col = df["IPCC Class"].fillna("Other").astype(str)
    classes = sorted(col.unique())
    y = np.array([classes.index(c) for c in col])
    z = np.load(os.path.join(RES, "ws_sensors_oof_grouped.npz"))
    assert (z["ipcc__sel"] == np.arange(len(df))).all() and (z["ipcc__y"] == y).all()
    return y, z["ipcc__fold"].astype(int), classes


def sites():
    """Site of each area, as stage 15: Amnesty and ASMSpotter sites were imaged as 3 x 3 tiles <site>-<i>-<j>."""
    import pandas as pd

    aoi = pd.Series(table()["AOI"].values).astype(str)
    multi = aoi.str.match(r"^(Amnesty|ASMSpotter)")
    return np.unique(np.where(multi, aoi.str.replace(r"-\d+-\d+$", "", regex=True), aoi), return_inverse=True)[1]


def GPU():
    import torch

    return torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"


def split_idx(f, k):
    return np.where((f != k) & (f != (k + 1) % K))[0], np.where(f == (k + 1) % K)[0], np.where(f == k)[0]


def cw(y, idx):
    c = np.bincount(y[idx], minlength=C).astype(float)
    return (c.sum() / (C * np.maximum(c, 1))).tolist()


def save_npz(path, **arrays):
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


# ------------------------------------------------------------------ pack (Kaggle CPU kernel)
def locate_spot():
    """hr_dataset/12bit/<AOI>/<AOI>_ps.tiff in the Kaggle copy -> dict AOI -> path."""
    hr = [p for p in (f"{IN}/hr_dataset/12bit", *glob.glob(f"{IN}/*/hr_dataset/12bit")) if os.path.isdir(p)]
    assert hr, f"no hr_dataset/12bit under {IN}"
    aois = set(table()["AOI"])
    ps = {}
    for e in os.scandir(hr[0]):
        p = os.path.join(e.path, f"{e.name}_ps.tiff")
        if e.name in aois and os.path.exists(p):
            ps[e.name] = p
    print("SPOT files", len(ps), "of", len(aois), flush=True)
    return ps


class Resumable:
    """Read-only file object over an HTTP download that reconnects with a Range header after an error."""

    def __init__(self, url, tries=50):
        self.url, self.pos, self.tries, self.r = url, 0, tries, None

    def _open(self):
        import urllib.request

        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-", "User-Agent": "python-urllib"})
        self.r = urllib.request.urlopen(req, timeout=120)
        if self.pos and self.r.status != 206:
            raise IOError("server ignored the range request")

    def read(self, n=-1):
        for k in range(self.tries):
            try:
                if self.r is None:
                    self._open()
                b = self.r.read(n)
                self.pos += len(b)
                return b
            except Exception as e:
                print(f"!! stream error at {self.pos / 1e9:.2f} GB ({e!r}); reconnecting", flush=True)
                self.r = None
                time.sleep(min(60, 5 * (k + 1)))
        raise IOError("too many stream errors")


def pack(half):
    from concurrent.futures import ThreadPoolExecutor

    import tifffile
    import torch
    import torch.nn.functional as F

    os.makedirs(ROOT, exist_ok=True)
    aoi = table()["AOI"].tolist()
    N = len(aoi)
    ps = locate_spot() if half == 0 else {}
    t0 = time.time()
    if half == 0:
        def spot(i):
            a = tifffile.imread(ps[aoi[i]])[2:1052, 2:1052, :3].astype(np.float32)  # [1050,1050,3] 12-bit, as stage 15
            x = torch.from_numpy(a).permute(2, 0, 1)[None]
            return F.interpolate(x, size=(448, 448), mode="area")[0].numpy()

        rng = np.random.default_rng(0)
        sample = np.sort(rng.choice(N, 200, replace=False))
        with ThreadPoolExecutor(8) as ex:
            S = np.stack(list(ex.map(spot, sample)))
        lo = np.percentile(S, 0.5, axis=(0, 2, 3)).astype(np.float32)
        hi = np.percentile(S, 99.5, axis=(0, 2, 3)).astype(np.float32)
        np.savez(f"{ROOT}/spot_stretch.npz", lo=lo, hi=hi)
        print("SPOT stretch", lo, hi, flush=True)
        SP = np.lib.format.open_memmap(f"{ROOT}/spot448.npy", "w+", np.uint8, (N, 3, 448, 448))
        seen = np.zeros(N, bool)

        def job(i):
            if aoi[i] not in ps:
                return i, None
            a = spot(i)
            return i, np.clip((a - lo[:, None, None]) / (hi - lo)[:, None, None] * 255 + 0.5, 0, 255).astype(np.uint8)

        with ThreadPoolExecutor(8) as ex:
            for i, a in ex.map(job, range(N)):
                if a is not None:
                    SP[i], seen[i] = a, True
                if i % 500 == 0:
                    print(f"SPOT {i}/{N} ({time.time() - t0:.0f}s)", flush=True)
        SP.flush()
        np.save(f"{ROOT}/spot_seen.npy", seen)
        print("SPOT done", int(seen.sum()), "of", N, flush=True)
    import io
    import tarfile

    S2 = np.lib.format.open_memmap(f"{ROOT}/s2_{half}.npy", "w+", np.uint8, (N, 8, 13, 158, 158))
    seen = np.zeros((N, 8), bool)
    idx = {a: i for i, a in enumerate(aoi)}
    rx = re.compile(r"([^/]+)-(\d+)-L1C_data\.tiff$")
    src = Resumable(ZEN)
    with tarfile.open(fileobj=src, mode="r|gz") as tf:
        for m in tf:
            mm = rx.search(m.name)
            if not mm or mm.group(1) not in idx:
                continue
            i, r = idx[mm.group(1)], int(mm.group(2)) - 1 - 8 * half
            if not 0 <= r < 8:
                continue
            try:
                a = tifffile.imread(io.BytesIO(tf.extractfile(m).read()))  # [159,158,13] float32 reflectance
            except Exception as e:  # a corrupt tile: leave the revisit unseen
                print("!! unreadable", m.name, repr(e), flush=True)
                continue
            a = a[:158, :158]
            if a.shape[:2] != (158, 158):  # a few tiles are 159 x 157: edge replication, as stage 15
                a = np.pad(a, ((0, 158 - a.shape[0]), (0, 158 - a.shape[1]), (0, 0)), mode="edge")
            S2[i, r] = np.clip(np.nan_to_num(a.transpose(2, 0, 1), nan=0.0) * 255 + 0.5, 0, 255).astype(np.uint8)
            seen[i, r] = True
            if seen.sum() % 2000 == 0:
                print(f"L1C half {half}: {int(seen.sum())} tiles, {src.pos / 1e9:.1f} GB read ({time.time() - t0:.0f}s)", flush=True)
    S2.flush()
    np.save(f"{ROOT}/s2_{half}_seen.npy", seen)
    print(f"L1C half {half} done", int(seen.sum()), "of", seen.size, f"({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------ data access (GPU kernels)
class Data:
    def __init__(self):
        import torch

        from pe_common import DEV

        self.torch, self.DEV = torch, DEV
        self.spot = np.load(f"{ROOT}/spot448.npy", mmap_mode="r")
        self.s2 = [np.load(f"{ROOT}/s2_{h}.npy", mmap_mode="r") for h in (0, 1)]
        self.N = len(self.spot)
        # a revisit the pack could not read is never fed as a black image: it is replaced by a readable revisit of the
        # same area (so the 16-revisit mean is a mean over readable revisits, with repeats); an area without SPOT or
        # without any readable revisit stops the run
        sp_seen = np.load(f"{ROOT}/spot_seen.npy")
        seen = np.concatenate([np.load(f"{ROOT}/s2_{h}_seen.npy") for h in (0, 1)], 1)
        assert sp_seen.all(), f"{int((~sp_seen).sum())} areas without SPOT"
        assert seen.any(1).all(), f"{int((~seen.any(1)).sum())} areas without any readable revisit"
        self.revmap = np.tile(np.arange(16), (self.N, 1))
        for i in np.where(~seen.all(1))[0]:
            ok = np.where(seen[i])[0]
            for r in np.where(~seen[i])[0]:
                self.revmap[i, r] = ok[r % len(ok)]
        self.n_revisits = seen.sum(1)
        print("Data:", self.N, "areas;", int((~seen.all(1)).sum()), "with missing revisits;", int((~seen).sum()), "revisits replaced", flush=True)
        st = f"{ROOT}/band_stats.npz"
        if not os.path.exists(st):  # label-free per-band statistics over 200 areas (as stage 15), in [0,1] units
            idx = np.sort(np.random.default_rng(0).choice(self.N, min(200, self.N), replace=False))
            acc = {"sp": [0.0, 0.0, 0.0], "s2": [0.0, 0.0, 0.0]}  # count, sum, sum of squares per band (float64)
            for i in idx:
                for key, a, ax in (("sp", self.spot[i][None], (0, 2, 3)), ("s2", self.s2[0][i][seen[i, :8]], (0, 2, 3)), ("s2", self.s2[1][i][seen[i, 8:]], (0, 2, 3))):
                    if not len(a):
                        continue
                    a = np.asarray(a, np.float64) / 255
                    acc[key][0] += a.size / a.shape[1]
                    acc[key][1] += a.sum(ax)
                    acc[key][2] += (a * a).sum(ax)
            ms = {k: (v[1] / v[0], np.sqrt(np.maximum(v[2] / v[0] - (v[1] / v[0]) ** 2, 0)) + 1e-6) for k, v in acc.items()}
            np.savez(st, sp_m=ms["sp"][0].astype(np.float32), sp_s=ms["sp"][1].astype(np.float32), s2_m=ms["s2"][0].astype(np.float32), s2_s=ms["s2"][1].astype(np.float32))
        z = np.load(st)
        self.sp_m, self.sp_s = [torch.tensor(z[k], device=DEV)[None, :, None, None] for k in ("sp_m", "sp_s")]
        self.s2_m, self.s2_s = [torch.tensor(z[k], device=DEV)[None, :, None, None] for k in ("s2_m", "s2_s")]

    def spot_b(self, idx, size, z=True):
        F = self.torch.nn.functional
        idx = np.asarray(idx)
        o = np.argsort(idx)
        a = np.empty((len(idx), 3, 448, 448), np.uint8)
        a[o] = self.spot[idx[o]]
        x = self.torch.from_numpy(a).to(self.DEV, non_blocking=True).float() / 255
        if z:
            x = (x - self.sp_m) / self.sp_s
        return F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False) if size != 448 else x

    def s2_b(self, idx, revs, bands, size=158, z=True):
        """idx [B], revs [B,R] revisit ids (0..15) -> float [B,R,len(bands),size,size] on DEV."""
        F = self.torch.nn.functional
        idx, revs = np.asarray(idx), np.asarray(revs)
        revs = self.revmap[idx[:, None], revs]  # unreadable revisits -> readable ones of the same area
        B, R = revs.shape
        a = np.empty((B, R, 13, 158, 158), np.uint8)
        if R == 16:
            o = np.argsort(idx)
            a[o, :8] = self.s2[0][idx[o]]
            a[o, 8:] = self.s2[1][idx[o]]
            a = a[np.arange(B)[:, None], revs]
        else:
            for b in range(B):
                for j, r in enumerate(revs[b]):
                    a[b, j] = self.s2[r // 8][idx[b], r % 8]
        x = self.torch.from_numpy(a).to(self.DEV, non_blocking=True).float().flatten(0, 1) / 255
        if z:
            x = (x - self.s2_m) / self.s2_s
        x = x[:, bands]
        if size != 158:
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        return x.view(B, R, len(bands), size, size)


# ------------------------------------------------------------------ frozen features + one-upload heads
ENC = {"clip_b16": "openai/clip-vit-base-patch16", "clip_l14": "openai/clip-vit-large-patch14"}


def feats():
    import torch
    from transformers import CLIPVisionModel

    D = Data()
    allrev = np.tile(np.arange(16), (1, 1))
    for name, hf in ENC.items():
        pa, pb = f"{ROOT}/f_{name}_spot.npy", f"{ROOT}/f_{name}_s2rgb.npy"
        if os.path.exists(pa) and os.path.exists(pb):
            continue
        m = CLIPVisionModel.from_pretrained(hf).to(D.DEV).eval()
        d = m.config.hidden_size
        A, B = np.zeros((D.N, d), np.float16), np.zeros((D.N, 16, d), np.float16)
        t0 = time.time()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for i in range(0, D.N, 64):
                idx = np.arange(i, min(D.N, i + 64))
                A[idx] = m(pixel_values=D.spot_b(idx, 224)).pooler_output.float().cpu().numpy()
            ta = time.time() - t0
            for i in range(0, D.N, 8):
                idx = np.arange(i, min(D.N, i + 8))
                x = D.s2_b(idx, np.repeat(allrev, len(idx), 0), RGB, 224).flatten(0, 1)
                B[idx] = m(pixel_values=x).pooler_output.float().cpu().numpy().reshape(len(idx), 16, d)
        for path_, arr in ((pa, A), (pb, B)):  # atomic: a killed run never leaves a truncated array behind
            np.save(path_ + ".tmp.npy", arr)
            os.replace(path_ + ".tmp.npy", path_)
        json.dump({"spot_secs": ta, "s2_secs": time.time() - t0 - ta, "gpu": GPU()}, open(f"{ROOT}/f_{name}_secs.json", "w"))
        print(name, A.shape, B.shape, f"{time.time() - t0:.0f}s", flush=True)
        del m
        torch.cuda.empty_cache()


def compressor(d, bits, cache):
    """Per-party PCA to d components and uniform quantiser to `bits` bits (1-99 % range), both fitted on the party's
    training rows; the same projection as stages 2 and 24 (s24.cached_compressor), SVD cached per (fold, party)."""
    import torch

    def quantiser(Ztr):
        lo, hi = torch.quantile(Ztr, 0.01, dim=0), torch.quantile(Ztr, 0.99, dim=0)
        L = 2**bits
        step = (hi - lo).clamp_min(1e-6) / L
        return lambda Z: lo + (((Z - lo) / step).floor().clamp(0, L - 1) + 0.5) * step

    def prep(Xtr, Xva, Xt, seed):
        D = Xtr.shape[-1]
        outs = [[], [], []]
        for p in range(Xtr.shape[1]):
            tr_p = Xtr[:, p]
            if d < D:
                if (seed, p) not in cache:
                    mu = tr_p.mean(0)
                    _, _, Vh = torch.linalg.svd(tr_p - mu, full_matrices=False)
                    cache[(seed, p)] = (mu, Vh[:512].clone())
                mu, Vh = cache[(seed, p)]
                proj = lambda X, mu=mu, W=Vh[:d]: (X - mu) @ W.T  # noqa: E731
            else:
                proj = lambda X: X  # noqa: E731
            qf = (lambda Z: Z.half().float()) if bits == 16 else quantiser(proj(tr_p))
            for o, X in zip(outs, (Xtr, Xva, Xt)):
                o.append(qf(proj(X[:, p])))
        return tuple(torch.stack(o, 1) for o in outs)

    return prep


GRID = [(d, b) for d in (16, 32, 64, 128, 256, 512) for b in (1, 2, 4, 8, 16) if 2 * d * b / 8 <= 2048]
BUDGETS = (64, 256, 2048)


def onepass():
    import torch

    from pe_common import DEV, evaluate, metrics_from_proba, predict_proba, save_json, summarize, train_head
    y, f, classes = labels_folds()
    yt = torch.as_tensor(y, device=DEV)
    name = "ws_par_onepass"
    path = os.path.join(os.environ.get("PE_OUT", "/content/results"), f"{name}.json")
    npz = path.replace(".json", "_probs.npz")
    res = json.load(open(path)) if os.path.exists(path) else {}
    probs = dict(np.load(npz)) if os.path.exists(npz) else {}
    for key_, ref in (("y", y), ("fold", f)):  # saved alongside the probabilities; must match this run, then dropped
        if key_ in probs:
            assert np.array_equal(probs.pop(key_), ref), key_
    if res.get("done") is False or (res and not probs):
        res = {}
    res.update({"classes": classes, "folds": "stage 15 site-grouped folds; test k, validation k+1, training the rest"})

    def z(X, tr):
        return (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-6)

    def run(key, parts, arch="mlp2", prep=None):
        """parts: list of [N,d] arrays (one per party) -> out-of-fold probabilities, per-fold metrics, val loss/acc."""
        P, per_fold, vloss, vacc, ep = np.zeros((len(y), C), np.float32), [], [], [], []
        for k in range(K):
            tr, va, te = split_idx(f, k)
            X = torch.as_tensor(np.stack([z(p, tr) for p in parts], 1), device=DEV).float()  # [N, parties, d]
            if prep is not None:
                A, V, T = prep(X[tr], X[va], X[te], k)
            else:
                A, V, T = X[tr], X[va], X[te]
            A, V, T = A.flatten(1), V.flatten(1), T.flatten(1)
            m = train_head(A, yt[tr], V, yt[va], C, arch=arch, seed=k, class_weight=cw(y, tr))
            P[te] = predict_proba(m, T).cpu().numpy()
            pv = predict_proba(m, V)
            vloss.append(float(torch.nn.functional.cross_entropy(pv.clamp_min(1e-8).log(), yt[va]).item()))
            vacc.append(evaluate(m, V, yt[va])[0] * 100)
            ep.append(int(getattr(m, "epochs_run", 0)))
            per_fold.append(metrics_from_proba(y[te], P[te]))
        out = dict(summarize(per_fold), oof=metrics_from_proba(y, P), val_loss=vloss, val_acc=vacc, epochs_run=ep)
        print(f"{key:40s} oof", {a: round(v * 100, 2) for a, v in out["oof"].items()}, flush=True)
        return P, out

    for enc in ENC:
        A = np.load(f"{ROOT}/f_{enc}_spot.npy").astype(np.float32)
        B = np.load(f"{ROOT}/f_{enc}_s2rgb.npy").astype(np.float32).mean(1)
        for key, parts, arch in ((f"{enc}|spot", [A], "mlp2"), (f"{enc}|s2", [B], "mlp2"), (f"{enc}|spot+s2", [A, B], "mlp2"),
                                 (f"{enc}|logits", [A, B], "logits2")):
            if key in res and key in probs:
                continue
            probs[key], res[key] = run(key, parts, arch)
            save_npz(npz, y=y, fold=f, **probs)
            save_json(f"{name}.json", res)
        key = f"{enc}|best_single"  # one party alone, chosen per fold on validation loss
        P = np.zeros((len(y), C), np.float32)
        pick = []
        for k in range(K):
            te = f == k
            s = min(("spot", "s2"), key=lambda p: res[f"{enc}|{p}"]["val_loss"][k])
            P[te] = probs[f"{enc}|{s}"][te]
            pick.append(s)
        probs[key], res[key] = P, {"choice_per_fold": pick, "oof": metrics_from_proba(y, P)}
    # PCA-k x bits grid on the CLIP-L uploads (one PCA and quantiser per party, fitted on its training rows)
    A = np.load(f"{ROOT}/f_clip_l14_spot.npy").astype(np.float32)
    B = np.load(f"{ROOT}/f_clip_l14_s2rgb.npy").astype(np.float32).mean(1)
    G = res.setdefault("grid_clip_l14", {})
    cache = {}
    for d, b in GRID:
        key = f"d{d}_b{b}"
        if key in G and f"grid_{key}" in probs:
            continue
        P, out = run(f"grid {key}", [A, B], prep=compressor(d, b, cache))
        G[key] = dict(out, d=d, bits=b, bytes_per_sample=2 * d * b / 8)
        probs[f"grid_{key}"] = P
        save_npz(npz, y=y, fold=f, **probs)
        save_json(f"{name}.json", res)
    for Bud in BUDGETS:
        P, choice = np.zeros((len(y), C), np.float32), []
        for k in range(K):
            best = max((g for g in G if G[g]["bytes_per_sample"] <= Bud), key=lambda g: G[g]["val_acc"][k])
            P[f == k] = probs[f"grid_{best}"][f == k]
            choice.append(best)
        probs[f"nested_{Bud}"] = P
        res[f"nested_{Bud}"] = {"budget_bytes": Bud, "choice_per_fold": choice, "oof": metrics_from_proba(y, P)}
    res["done"] = True
    save_npz(npz, y=y, fold=f, **probs)
    save_json(f"{name}.json", res)


# ------------------------------------------------------------------ split learning (logged)
RECIPES = {
    "vb": dict(bottom="r18vb", s2_bands=list(range(13)), z=False, spot=224, s2=158, R=4, epochs=50, bs=32, aug=False, val=False, cw=False),
    "r18": dict(bottom="r18", s2_bands=list(range(13)), z=True, spot=224, s2=158, R=4, epochs=30, bs=64, aug=True, val=True, cw=True, lr=2e-3, top_lr=2e-3),
    "r18in": dict(bottom="r18in", s2_bands=RGB, z=True, spot=224, s2=158, R=4, epochs=20, bs=64, aug=True, val=True, cw=True, lr=3e-4, top_lr=1e-3),
    "clipb_lora": dict(bottom="clip_b16_lora", s2_bands=RGB, z=True, spot=224, s2=224, R=4, epochs=10, bs=64, aug=True, val=True, cw=True, lr=5e-4, top_lr=1e-3),
    # the same with CLIP-L/14 bottoms, trained by stage 30 (shared frozen weights, exact chunked back-propagation)
    "clipl_lora": dict(bottom="clip_l14_lora", s2_bands=RGB, z=True, spot=224, s2=224, R=4, epochs=10, bs=64, aug=True, val=True, cw=True, lr=5e-4, top_lr=1e-3),
}


def make_bottom(kind, c_in):
    import torch.nn as nn
    import torchvision

    if kind.startswith("r18"):
        m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if kind == "r18in" else None)
        if kind == "r18vb":
            m.conv1 = nn.Conv2d(c_in, 64, 9, stride=2, padding=3, bias=False)  # stage 8 SplitResNet stem
        elif kind == "r18":
            m.conv1 = nn.Conv2d(c_in, 64, 7, 2, 3, bias=False)
        else:
            assert c_in == 3
        m.fc = nn.Identity()
        m.dim = 512
        return m
    from peft import LoraConfig, get_peft_model
    from transformers import CLIPVisionModel

    base = CLIPVisionModel.from_pretrained(ENC["clip_b16"])
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})  # T4 memory
    dim = base.config.hidden_size
    m = get_peft_model(base, LoraConfig(r=16, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "v_proj"]))

    class Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.net, self.dim = m, dim

        def forward(self, x):
            return self.net(pixel_values=x).pooler_output

    return Wrap()


def build(recipe):
    import torch
    import torch.nn as nn
    import torchvision

    cfg = RECIPES[recipe]

    class WSNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = make_bottom(cfg["bottom"], 3)
            self.b = make_bottom(cfg["bottom"], len(cfg["s2_bands"]))
            d = self.a.dim + self.b.dim
            self.top = torchvision.ops.MLP(d, [1000, C]) if recipe == "vb" else nn.Sequential(nn.Linear(d, 1000), nn.BatchNorm1d(1000), nn.ReLU(), nn.Linear(1000, C))

        def embed(self, xa, xb):
            B, R = xb.shape[:2]
            return self.a(xa), self.b(xb.flatten(0, 1)).view(B, R, -1).mean(1)

        def forward(self, xa, xb):
            return self.top(torch.cat(self.embed(xa, xb), 1))

    return WSNet()


def split(recipe, fold_ids):
    import torch
    import torch.nn.functional as F

    from pe_common import DEV, metrics_from_proba, save_json, seed_all
    from pe_split import _augment

    if recipe == "clipl_lora":  # 2 CLIP-L bottoms do not fit a T4 this way
        from s30_clipl_lora import ws

        return ws(fold_ids)
    cfg = RECIPES[recipe]
    D = Data()
    y, f, _ = labels_folds()
    yt = torch.as_tensor(y, device=DEV)
    out_dir = os.environ.get("PE_OUT", "/content/results")
    allrev = np.arange(16)

    def batch(idx, revs, train, g):
        xa = D.spot_b(idx, cfg["spot"], z=cfg["z"])
        xb = D.s2_b(idx, revs, cfg["s2_bands"], cfg["s2"], z=cfg["z"])
        if train and cfg["aug"]:
            xa = _augment(xa, g)
            B, R = xb.shape[:2]
            xb = _augment(xb.flatten(0, 1), g).view(xb.shape)
        return xa.contiguous(memory_format=torch.channels_last), xb

    @torch.no_grad()
    def predict(model, idx, bs):
        was = model.training
        model.eval()
        out = []
        for i in range(0, len(idx), bs):
            b = idx[i : i + bs]
            xa, xb = batch(b, np.tile(allrev, (len(b), 1)), False, None)
            with torch.autocast("cuda", dtype=torch.float16):
                out.append(model(xa, xb).float())
        model.train(was)  # an early record (step 5, 10, 25) happens mid-epoch
        return torch.cat(out)

    for k in fold_ids:
        path = os.path.join(out_dir, f"ws_par_split_{recipe}_f{k}.json")
        pz = path.replace(".json", "_probs.npz")
        if os.path.exists(path) and json.load(open(path)).get("done") and os.path.exists(pz):
            continue
        tr, va, te = split_idx(f, k)
        if not cfg["val"]:
            tr, va = np.sort(np.concatenate([tr, va])), np.array([], int)
        seed_all(k)
        torch.cuda.reset_peak_memory_stats() if DEV.type == "cuda" else None
        model = build(recipe).to(DEV).to(memory_format=torch.channels_last)
        steps_per_epoch = int(np.ceil(len(tr) / cfg["bs"]))
        total = cfg["epochs"] * steps_per_epoch
        if recipe == "vb":
            opt = torch.optim.Adam(model.parameters(), lr=1e-5, weight_decay=1e-5)
            sched, sched_per_step = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5), False
        else:
            bott = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("top.")]
            groups = [{"params": bott, "lr": cfg["lr"]}, {"params": list(model.top.parameters()), "lr": cfg["top_lr"]}]
            opt = torch.optim.AdamW(groups, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=total, pct_start=0.15)
            sched_per_step = True
        scaler = torch.amp.GradScaler()
        w = torch.tensor(cw(y, tr), dtype=torch.float32, device=DEV) if cfg["cw"] else None
        g = torch.Generator().manual_seed(k)
        rng = np.random.default_rng(k)
        d_up = model.a.dim + model.b.dim
        log, probs, t0 = [], {}, time.time()
        best, best_state, msgs, step = float("inf"), None, 0, 0
        nbytes = {"train": 0, "val": 0, "test": 0}  # fp16 payloads: training up + down, validation and test up only
        trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        ebs = 16 if recipe == "clipb_lora" else 32

        def record(tag, ep, eligible):
            nonlocal best, best_state, msgs
            rec = {"tag": tag, "epoch": ep, "step": step, "secs": time.time() - t0}
            if cfg["val"] and eligible:
                lv = predict(model, va, ebs)
                rec["val_loss"] = F.cross_entropy(lv, yt[va]).item()
                msgs += 1  # validation pass: one upload of the validation embeddings
                nbytes["val"] += 2 * d_up * len(va)
                if rec["val_loss"] < best:
                    best = rec["val_loss"]
                    best_state = {n: v.detach().clone() for n, v in model.state_dict().items() if n in trainable or "running" in n or "num_batches" in n}
                    rec["best"] = True
            p = F.softmax(predict(model, te, ebs), 1).cpu().numpy()
            rec.update({f"test_{a}": v * 100 for a, v in metrics_from_proba(y[te], p).items()})
            rec.update({"messages": msgs, "bytes_per_train_sample": nbytes["train"] / len(tr), "bytes_val": nbytes["val"],
                        "bytes_val_per_train_sample": nbytes["val"] / len(tr), "eligible": eligible})
            probs[f"{tag}"] = p.astype(np.float16)
            log.append(rec)
            print(f"{recipe} f{k} {tag} step {step} msgs {msgs} test acc {rec['test_acc']:.2f} f1 {rec['test_f1']:.2f}"
                  + (f" val {rec['val_loss']:.4f}" if "val_loss" in rec else "") + f" ({rec['secs']:.0f}s)", flush=True)

        early = {5, 10, 25}
        for ep in range(cfg["epochs"]):
            model.train()
            perm = tr[torch.randperm(len(tr), generator=g).numpy()]
            tot, n = 0.0, 0
            for i in range(0, len(perm), cfg["bs"]):
                b = perm[i : i + cfg["bs"]]
                if len(b) < 2:
                    continue
                revs = np.tile(allrev, (len(b), 1)) if cfg["R"] == 16 else np.stack([rng.choice(16, cfg["R"], replace=False) for _ in b])
                xa, xb = batch(b, revs, True, g)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = F.cross_entropy(model(xa, xb).float(), yt[b], weight=w)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                if sched_per_step:
                    sched.step()
                step += 1
                msgs += 2  # one upload of the batch embeddings, one download of their gradients
                nbytes["train"] += 2 * 2 * d_up * len(b)
                tot, n = tot + loss.item() * len(b), n + len(b)
                if step in early:
                    record(f"s{step}", ep, False)
            if not sched_per_step:
                sched.step()
            print(f"{recipe} f{k} ep {ep + 1} train loss {tot / max(n, 1):.4f}", flush=True)
            record(f"ep{ep + 1}", ep + 1, True)
            out = {"recipe": recipe, "cfg": {a: v for a, v in cfg.items()}, "fold": k, "n_train": int(len(tr)), "n_val": int(len(va)),
                   "n_test": int(len(te)), "steps_per_epoch": steps_per_epoch, "embedding_dims": [model.a.dim, model.b.dim], "log": log,
                   "trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
                   "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if DEV.type == "cuda" else 0.0, "gpu": GPU(), "done": False}
            save_npz(pz, te=te, y=y[te], **probs)
            save_json(os.path.basename(path), out)
        if cfg["val"]:
            model.load_state_dict(best_state, strict=False)
            p = F.softmax(predict(model, te, ebs), 1).cpu().numpy()
            sel = [r for r in log if r.get("best")][-1]["tag"]
        else:
            p, sel = F.softmax(predict(model, te, ebs), 1).cpu().numpy(), f"ep{cfg['epochs']}"  # last epoch
        probs["final"] = p.astype(np.float16)
        nbytes["test"] = 2 * d_up * len(te)  # one inference pass on the test areas
        out.update({"final": {a: v * 100 for a, v in metrics_from_proba(y[te], p).items()}, "final_from": sel, "messages_total": msgs,
                    "bytes": nbytes, "bytes_total_per_train_sample": sum(nbytes.values()) / len(tr),
                    "secs": time.time() - t0, "done": True})
        save_npz(pz, te=te, y=y[te], **probs)
        save_json(os.path.basename(path), out)
        print(recipe, "fold", k, "final", json.dumps(out["final"]), f"{out['secs']:.0f}s", flush=True)
        del model, opt
        torch.cuda.empty_cache() if DEV.type == "cuda" else None


# ------------------------------------------------------------------ FedOnce
def fedonce(method, epochs=100, bs=256):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from scipy.optimize import linear_sum_assignment

    from pe_common import DEV, metrics_from_proba, predict_proba, save_json, seed_all, summarize, train_head
    from s3_baselines import nt_xent, resnet18, simclr_view

    D = Data()
    y, f, _ = labels_folds()
    yt = torch.as_tensor(y, device=DEV)
    nat = method == "nat"
    dim = 64 if nat else 512
    feats, secs = {}, {}
    for party, c_in, crop in (("spot", 3, 176), ("s2", 13, 128)):
        seed_all(100 + (party == "s2"))
        enc = resnet18(c_in).to(DEV).to(memory_format=torch.channels_last)
        proj = nn.Linear(512, dim).to(DEV) if nat else nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 128)).to(DEV)
        if nat:
            targets = F.normalize(torch.randn(D.N, dim, device=DEV), dim=1)
            assign = torch.randperm(D.N, device=DEV)
        opt = torch.optim.Adam(list(enc.parameters()) + list(proj.parameters()), lr=1e-3, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (D.N // bs))
        scaler = torch.amp.GradScaler()
        rng = np.random.default_rng(7)
        t0 = time.time()

        def load(idx, revs=None):
            if party == "spot":
                return D.spot_b(idx, 224)
            return D.s2_b(idx, revs[:, None], list(range(13)))[:, 0]

        for ep in range(epochs):
            enc.train()
            perm = torch.randperm(D.N).numpy()
            tot = 0.0
            for i in range(0, D.N - bs + 1, bs):  # every area, no labels (transductive)
                bi = np.sort(perm[i : i + bs])
                x = load(bi, rng.integers(0, 16, len(bi)))
                bt = torch.as_tensor(bi, device=DEV)
                if nat:
                    with torch.autocast("cuda", dtype=torch.float16):
                        z = F.normalize(proj(enc(simclr_view(x, crop))).float(), dim=1)
                    if ep % 3 == 0:
                        T = targets[assign[bt]]
                        r, c = linear_sum_assignment(-(z.detach() @ T.T).cpu().numpy())
                        assign[bt[torch.as_tensor(r, device=DEV)]] = assign[bt][torch.as_tensor(c, device=DEV)]
                    loss = ((z - targets[assign[bt]]) ** 2).sum(1).mean()
                else:
                    with torch.autocast("cuda", dtype=torch.float16):
                        z1, z2 = proj(enc(simclr_view(x, crop))), proj(enc(simclr_view(x, crop)))
                    loss = nt_xent(z1.float(), z2.float())
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot += loss.item()
            if ep % 10 == 9 or ep == 0:
                print(f"fedonce-{method} {party} ep {ep + 1} loss {tot / (D.N // bs):.3f} ({time.time() - t0:.0f}s)", flush=True)
        secs[party] = time.time() - t0
        enc.eval()
        H = np.zeros((D.N, dim), np.float32)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for i in range(0, D.N, 64):
                idx = np.arange(i, min(D.N, i + 64))
                if party == "spot":
                    h = enc(D.spot_b(idx, 224)).float()
                else:
                    x = D.s2_b(idx, np.tile(np.arange(16), (len(idx), 1)), list(range(13))).flatten(0, 1)
                    h = enc(x).float()
                h = F.normalize(proj(h).float(), dim=1) if nat else h
                H[idx] = (h.view(len(idx), -1, dim).mean(1) if party == "s2" else h).cpu().numpy()
        feats[party] = H
    runs, P = [], np.zeros((len(y), C), np.float32)
    for k in range(K):
        tr, va, te = split_idx(f, k)
        Z = [(X - X[tr].mean(0)) / (X[tr].std(0) + 1e-6) for X in (feats["spot"], feats["s2"])]
        X = torch.as_tensor(np.concatenate(Z, 1), device=DEV).float()
        m = train_head(X[tr], yt[tr], X[va], yt[va], C, arch="mlp2", seed=k, class_weight=cw(y, tr))
        P[te] = predict_proba(m, X[te]).cpu().numpy()
        runs.append(metrics_from_proba(y[te], P[te]))
    name = f"ws_par_fedonce_{method}"
    save_npz(os.path.join(os.environ.get("PE_OUT", "/content/results"), f"{name}_probs.npz"), y=y, fold=f, oof=P)
    save_json(f"{name}.json", {"summary": summarize(runs), "oof": metrics_from_proba(y, P), "party_pretrain_secs": secs, "epochs": epochs,
                               "batch_size": bs, "feature_dim": dim, "transductive": True, "gpu": GPU()})
    print(name, json.dumps(summarize(runs))[:300], flush=True)


# ------------------------------------------------------------------ analysis (CPU)
def analysis(rdir):
    from sklearn.metrics import f1_score

    y, f, classes = labels_folds()
    grp = sites()
    out = {"margin_acc_points": MARGIN, "margin_f1_points": MARGIN_F1, "n_areas": int(len(y)), "n_sites": int(grp.max() + 1)}
    oof = {}
    for rec in sorted(RECIPES):
        P = np.zeros((len(y), C), np.float32)
        got = []
        for k in range(K):
            p = os.path.join(rdir, f"ws_par_split_{rec}_f{k}.json")
            if os.path.exists(p) and json.load(open(p)).get("done"):
                z = np.load(p.replace(".json", "_probs.npz"))
                P[z["te"]] = z["final"].astype(np.float32)
                got.append(k)
        if len(got) == K:
            oof[f"split_{rec}"] = P
        out[f"split_{rec}_folds_done"] = got
    p = os.path.join(rdir, "ws_par_onepass_probs.npz")
    if os.path.exists(p):
        z = np.load(p)
        for key in z.files:
            if key not in ("y", "fold"):
                oof[f"onepass_{key}"] = z[key].astype(np.float32)
    for m in ("nat", "simclr"):
        p = os.path.join(rdir, f"ws_par_fedonce_{m}_probs.npz")
        if os.path.exists(p):
            oof[f"fedonce_{m}"] = np.load(p)["oof"]
    s15 = np.load(os.path.join(RES, "ws_sensors_oof_grouped.npz"))
    for key in ("SPOT 1.5m + S2 MS|mlp2", "SPOT CLIP-L + S2 CLIP-L|mlp2", "SPOT 1.5m|mlp2", "S2 MS|mlp2"):
        oof[f"s15_{key}"] = s15[f"ipcc__{key}"].astype(np.float32)

    def score(P, idx):
        pred = P[idx].argmax(1)
        return 100 * (pred == y[idx]).mean(), 100 * f1_score(y[idx], pred, average="macro", labels=list(range(C)))

    out["scores"] = {k: dict(zip(("acc", "f1"), score(P, np.arange(len(y))))) for k, P in oof.items()}
    rng = np.random.default_rng(0)
    members = [np.where(grp == s)[0] for s in range(grp.max() + 1)]
    draws = [np.concatenate([members[s] for s in rng.integers(0, len(members), len(members))]) for _ in range(10000)]

    def compare(ref, keys):  # paired site bootstrap of score(k) - score(ref)
        pr = oof[ref]
        cmp = {}
        for k in keys:
            P = oof[k]
            d = [np.subtract(score(P, ix), score(pr, ix)) for ix in draws]
            d = np.array(d)
            full = np.subtract(score(P, np.arange(len(y))), score(pr, np.arange(len(y))))
            lo, hi = np.percentile(d, 2.5, 0), np.percentile(d, 97.5, 0)
            cmp[k] = {"d_acc": float(full[0]), "d_acc_ci": [float(lo[0]), float(hi[0])], "d_f1": float(full[1]), "d_f1_ci": [float(lo[1]), float(hi[1])],
                      "non_inferior_acc": bool(lo[0] > -MARGIN), "superior_acc": bool(lo[0] > 0),
                      "non_inferior_f1": bool(lo[1] > -MARGIN_F1), "superior_f1": bool(lo[1] > 0)}
            print(f"{k:45s} vs {ref}: dacc {full[0]:+.2f} [{lo[0]:+.2f},{hi[0]:+.2f}] df1 {full[1]:+.2f} [{lo[1]:+.2f},{hi[1]:+.2f}]", flush=True)
        return cmp

    if "split_vb" in oof:
        out["vs_splitnn_vb"] = compare("split_vb", [k for k in oof if k != "split_vb" and not k.startswith("onepass_grid_")])
    up = "onepass_clip_l14|spot+s2"
    if up in oof:  # does any multi-message method beat one upload of CLIP-L features?
        out["vs_clip_l14_upload"] = compare(up, [k for k in oof if k.startswith(("split_", "fedonce_")) or k == "onepass_clip_l14|logits"])
    json.dump(out, open(os.path.join(rdir, "ws_par_analysis.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pack", "feats", "onepass", "split", "fedonce", "analysis"])
    ap.add_argument("rdir", nargs="?", default=RES)
    ap.add_argument("--half", type=int, default=0)
    ap.add_argument("--recipe", default="vb", choices=sorted(RECIPES))
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--method", default="nat", choices=["nat", "simclr"])
    a = ap.parse_args()
    if a.mode == "pack":
        pack(a.half)
    elif a.mode == "feats":
        feats()
    elif a.mode == "onepass":
        onepass()
    elif a.mode == "split":
        split(a.recipe, [int(x) for x in a.folds.split(",")])
    elif a.mode == "fedonce":
        fedonce(a.method)
    else:
        analysis(a.rdir)


if __name__ == "__main__":
    main()
