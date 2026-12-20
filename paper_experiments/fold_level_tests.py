"""Fold-level paired tests for the same-fold comparisons that carry a claim (satellite benchmarks).

The site bootstrap of stages 26, 28 and 29 resamples test sites with each method's predictions fixed: it covers the
sampling of test entities, not the variance of training.  Here each of the five folds is one training run per method
(the one-upload head: mean over its 5 seeds on VertiBench), so the spread of the per-fold differences includes training
variance.  Corrected resampled t-test (Nadeau and Bengio, 2003), as for MILK10k (make_assets2.py): se = sd * sqrt(1/k +
1/(k-2)), t with k-1 degrees of freedom; the k runs share their training data, which the plain t-test ignores.

  python paper_experiments/fold_level_tests.py          -> paper_results/fold_level_tests.json
"""

import json
import os

import numpy as np
from scipy import stats
from sklearn.metrics import f1_score

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "paper_results")


def per_fold(y, fold, P):
    """P: [N, C] out-of-fold probabilities, or [S, N, C] (mean over seeds of the per-fold scores)."""
    P = P[None] if P.ndim == 2 else P
    acc, f1 = [], []
    for k in range(5):
        m = fold == k
        a = [100 * np.mean(p[m].argmax(1) == y[m]) for p in P]
        f = [100 * f1_score(y[m], p[m].argmax(1), average="macro") for p in P]
        acc.append(np.mean(a))
        f1.append(np.mean(f))
    return np.array(acc), np.array(f1)


def nb(d):
    k = len(d)
    se = d.std(ddof=1) * np.sqrt(1 / k + 1 / (k - 2))  # n_test/n_train = 1/(k-2): one test, one validation, k-2 training folds
    t = d.mean() / se
    h = stats.t.ppf(0.975, k - 1) * se
    return {"per_fold": [round(float(x), 2) for x in d], "mean": float(d.mean()), "sd": float(d.std(ddof=1)), "wins": int((d > 0).sum()),
            "p": float(2 * stats.t.sf(abs(t), k - 1)), "ci95": [float(d.mean() - h), float(d.mean() + h)]}


def vb():
    z = np.load(f"{R}/vb_site_frozen_probs.npz")
    y, fold = z["y"], z["fold"]

    def oof(tag, key):
        P = np.zeros((len(y), 4), np.float32)
        for k in range(5):
            q = np.load(f"{R}/vb_site_{tag}_f{k}_probs.npz")
            P[q["te"]] = q[key]
        return P

    m = {"upload_clip_l14": z["clip_l14_full"].astype(np.float32), "upload_64B": z["dinov2_g_pca16_2bit"].astype(np.float32),
         "splitnn": oof("splitnn", "ep50"), "lora_l14": oof("lora_l14", "p")}
    for k in range(5):
        if not os.path.exists(f"{R}/vb_site_lora_l14_lr1e-4_e5_f{k}_probs.npz"):
            break
    else:
        m["lora_l14_lr1e-4"] = oof("lora_l14_lr1e-4_e5", "p")
    s = {n: per_fold(y, fold, P) for n, P in m.items()}
    pairs = [("upload_clip_l14", "splitnn"), ("upload_64B", "splitnn"), ("lora_l14", "upload_clip_l14"), ("lora_l14", "splitnn")]
    if "lora_l14_lr1e-4" in m:
        pairs += [("lora_l14_lr1e-4", "upload_clip_l14"), ("lora_l14_lr1e-4", "lora_l14")]
    out = {"scores_per_fold": {n: {"acc": v[0].round(2).tolist(), "f1": v[1].round(2).tolist()} for n, v in s.items()}}
    for a, b in pairs:
        out[f"{a}_vs_{b}"] = {"acc": nb(s[a][0] - s[b][0]), "f1": nb(s[a][1] - s[b][1])}
    return out


def ws():
    z = np.load(f"{R}/ws_par_onepass_probs.npz")
    y, fold = z["y"], z["fold"]

    def oof(recipe):
        P = np.zeros((len(y), 7), np.float32)
        for k in range(5):
            q = np.load(f"{R}/ws_par_split_{recipe}_f{k}_probs.npz")
            P[q["te"]] = q["final"].astype(np.float32)
        return P

    m = {"upload_clip_l14": z["clip_l14|spot+s2"], "logits_clip_l14": z["clip_l14|logits"], "split_vb": oof("vb"), "lora_l14": oof("clipl_lora")}
    s = {n: per_fold(y, fold, P) for n, P in m.items()}
    out = {"scores_per_fold": {n: {"acc": v[0].round(2).tolist(), "f1": v[1].round(2).tolist()} for n, v in s.items()}}
    for a, b in [("upload_clip_l14", "split_vb"), ("lora_l14", "upload_clip_l14"), ("logits_clip_l14", "upload_clip_l14")]:
        out[f"{a}_vs_{b}"] = {"acc": nb(s[a][0] - s[b][0]), "f1": nb(s[a][1] - s[b][1])}
    return out


if __name__ == "__main__":
    res = {"test": "corrected resampled t-test over the 5 folds, se = sd*sqrt(1/5+1/3), t with 4 df; per-fold scores", "vb": vb(), "ws": ws()}
    json.dump(res, open(f"{R}/fold_level_tests.json", "w"), indent=1)
    for b in ("vb", "ws"):
        print(b, json.dumps(res[b]["scores_per_fold"]))
        for k, v in res[b].items():
            if k != "scores_per_fold":
                print(f"  {k:36s} acc {v['acc']['mean']:+.2f} [{v['acc']['ci95'][0]:+.2f},{v['acc']['ci95'][1]:+.2f}] p={v['acc']['p']:.3f} w{v['acc']['wins']}"
                      f" | f1 {v['f1']['mean']:+.2f} [{v['f1']['ci95'][0]:+.2f},{v['f1']['ci95'][1]:+.2f}] p={v['f1']['p']:.3f} w{v['f1']['wins']}")
