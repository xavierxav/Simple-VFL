"""Macros and tables of the v4 paper that come from the same-fold comparisons (stages 26-29):
VertiBench site-grouped folds (vb_site_analysis.json, vb_site_extras_analysis.json), MILK10k rounds and demographic folds
(milk_rounds_analysis*.json, milk_heads_demo.json), WorldStrat parity (ws_par_*.json).  A result not yet available
prints as a bold '??', so the paper compiles while runs are pending.

  python make_v4.py   -> paper/src/gen/macros_v4.tex (prefixes sf, sx, md, rd, wp)
"""

import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "paper_results")
OUT = os.path.join(HERE, "..", "paper", "src", "gen")
MAC = {}
PENDING = r"\textbf{??}"


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def macro(name, value, fmt="{:.1f}"):
    MAC[name] = PENDING if value is None else (fmt.format(value) if isinstance(value, (int, float)) else str(value)).replace(",", "{,}")


def get(d, *keys):
    for k in keys:
        if d is None or k not in d:
            return None
        d = d[k]
    return d


# ---------------------------------------------------------------- VertiBench, site-grouped folds (stage 26)
sa = load("vb_site_analysis.json")
macro("sfSnAcc", get(sa, "splitnn", "oof_acc"))
macro("sfSnFOne", get(sa, "splitnn", "oof_f1"))
macro("sfNSites", get(sa, "n_sites"), "{:,}")
for tag, key in (("Prim", "dinov2_g_pca16_2bit"), ("Twok", "nested_2048"), ("Clip", "clip_l14_full"), ("Full", "dinov2_g_full"),
                 ("NestSf", "nested_64")):
    r = get(sa, key)
    macro(f"sf{tag}Acc", get(r, "oof_acc"))
    macro(f"sf{tag}Delta", get(r, "delta_acc"))
    ci = get(r, "delta_acc_ci95") or [None, None]
    macro(f"sf{tag}Lo", ci[0])
    macro(f"sf{tag}Hi", ci[1])
    macro(f"sf{tag}FOne", get(r, "oof_f1_mean_seeds"))
    macro(f"sf{tag}DeltaFOne", get(r, "delta_f1"))
    ci = get(r, "delta_f1_ci95") or [None, None]
    macro(f"sf{tag}FOneLo", ci[0])
    macro(f"sf{tag}FOneHi", ci[1])

macro("sfTwokFixAcc", get(sa, "dinov2_g_pca256_4bit", "oof_acc"))  # 2 KiB configuration fixed on the official split
macro("sfNUnmatched", get(sa, "n_unmatched"), "{:d}")
mo = get(sa, "clip_l14_full", "matched_only")  # areas with a confident WorldStrat match only
macro("sfClipMatchDelta", get(mo, "delta_acc"))
macro("sfClipMatchLo", (get(mo, "delta_acc_ci95") or [None, None])[0])
macro("sfClipMatchHi", (get(mo, "delta_acc_ci95") or [None, None])[1])
import sys  # noqa: E402

sys.path.insert(0, HERE)
from s26_vb_sitefolds import GRID  # noqa: E402  (PCA-k x bits candidates within 2 KiB for the 16 parties)

macro("sfGridTwokN", len(GRID), "{:d}")
macro("sfGridTwokKiB", sum(16 * d * b / 8 for d, b in GRID) / 1024)
ng = None
try:  # chance of top-10 re-identification among the MILK10k gallery (stage-21 macros)
    import re

    txt = open(os.path.join(OUT, "macros.tex")).read()
    ng = int(re.search(r"\\giMilkNGal\}\{([0-9{},]+)\}", txt).group(1).replace("{,}", "").replace(",", ""))
except (OSError, AttributeError, ValueError):
    pass
macro("giMilkChanceTen", 1000 / ng if ng else None, "{:.2f}")

# ---------------------------------------------------------------- VertiBench site folds, extra methods (stage 29)
sx = load("vb_site_extras_analysis.json")
for tag, key in (("LgClip", "logits_clip_l14"), ("LgG", "logits_dinov2_g"), ("LgB", "logits_clip_b16"), ("Nat", "fedonce_nat"),
                 ("Simclr", "fedonce_simclr"), ("Lora", "lora_clip_b16"), ("Rin", "split_r18in"), ("LoraL", "split_lora_l14"),
                 ("LoraLr", "split_lora_l14_lr1e-4_e5")):
    r = get(sx, key)
    macro(f"sx{tag}Acc", get(r, "oof_acc"))
    macro(f"sx{tag}Delta", get(r, "delta_acc"))
    ci = get(r, "delta_acc_ci95") or [None, None]
    macro(f"sx{tag}Lo", ci[0])
    macro(f"sx{tag}Hi", ci[1])
    vu = get(r, "vs_clip_l14_upload")  # split learning against one upload of CLIP-L features, same folds
    if tag in ("Lora", "Rin", "LoraL", "LoraLr"):
        macro(f"sx{tag}VsUp", get(vu, "delta_acc"))
        macro(f"sx{tag}VsUpAbs", abs(get(vu, "delta_acc")) if get(vu, "delta_acc") is not None else None)
        macro(f"sx{tag}VsUpLo", (get(vu, "delta_acc_ci95") or [None, None])[0])
        macro(f"sx{tag}VsUpHi", (get(vu, "delta_acc_ci95") or [None, None])[1])
        macro(f"sx{tag}VsUpFOne", get(vu, "delta_f1"))
        macro(f"sx{tag}VsUpFOneLo", (get(vu, "delta_f1_ci95") or [None, None])[0])
        macro(f"sx{tag}VsUpFOneHi", (get(vu, "delta_f1_ci95") or [None, None])[1])

for tag, key in (("LgClip", "logits_clip_l14"), ("LgG", "logits_dinov2_g"), ("LgB", "logits_clip_b16")):
    macro(f"sx{tag}Msgs", get(sx, "costs", key, "messages_mean"), "{:.0f}")

for tag, rec in (("Rin", "r18in"), ("Lora", "lora"), ("LoraL", "lora_l14"), ("LoraLr", "lora_l14_lr1e-4_e5")):  # split learning on the site folds: sequential training messages, mean over folds
    js = [load(f"vb_site_{rec}_f{k}.json") for k in range(5)]
    js = [j for j in js if j and j.get("done")]
    macro(f"sx{tag}Msgs", sum(j["messages_train"] for j in js) / 5 if len(js) == 5 else None, "{:,.0f}")

# ---------------------------------------------------------------- MILK10k rounds (stage 27)
rd = load("milk_rounds_analysis.json")
macro("rdSplitFOne", get(rd, "split", "final_f1"))
macro("milkRdSplitMsgs", get(rd, "split", "messages_total"), "{:,}")
st = get(rd, "target_R4E3", "stop_after_r") or []
macro("rdZeroFOne", st[0]["test_f1"] if st else None)
macro("rdLastFOne", st[-1]["test_f1"] if st else None)
macro("rdLastMsgs", st[-1]["messages"] if st else None, "{:d}")
macro("rdLastRounds", st[-1]["rounds"] if st else None, "{:d}")

# ---------------------------------------------------------------- MILK10k, demographic-grouped folds (stages 11/27, PE_MILK_GROUPS=demo)
md = load("milk_rounds_analysis_demo.json")
macro("mdSplitFOne", get(md, "split", "final_f1"))  # DINOv2-B LoRA split learning
st = get(md, "target_R4E3", "stop_after_r") or []
macro("mdZeroFOne", st[0]["test_f1"] if st else None)
# Same one-upload head and same ResNet split on lesion folds (milk_heads/milk_split) and demographic folds (*_demo)
HEAD = ("dinov2_g", "clin+derm+meta|mlp2|bal")
for suf, tag in (("", "Les"), ("_demo", "")):
    macro(f"mdHeadG{tag}FOne", get(load(f"milk_heads{suf}.json"), *HEAD, "f1"))
    sp = load(f"milk_split{suf}.json")
    macro(f"mdSplitRin{tag}FOne", get(sp, "resnet18_in", "f1"))
    macro(f"mdSplitR{tag}FOne", get(sp, "resnet18", "f1"))
mdl, mdd = load("milk_rounds_analysis.json"), md
# MILK10k logit heads against one upload of the same encoder's features with the concatenation head (milk_frontier.json)
mf = load("milk_frontier.json") or {}
lg = {e: v["heads"] for e, v in mf.items() if isinstance(v, dict) and any(k.startswith("clin+derm|logits") for k in v.get("heads", {}))}
if lg:
    be = max(lg, key=lambda e: next(v["f1"] for k, v in lg[e].items() if k.startswith("clin+derm|logits")))
    macro("mkLogitSameEncUpload", get(lg[be], "clin+derm|mlp2|bal", "f1"))
else:
    macro("mkLogitSameEncUpload", None)
macro("mdSplitLesFOne", get(mdl, "split", "final_f1"))
for one, tag in (("derm", "Derm"), ("clin", "Clin")):  # one image party adapting its encoder alone (no federation), lesion folds
    r = get(rd, f"split_{one}_only")
    macro(f"rdSplit{tag}OnlyFOne", get(r, "final_f1"))
    macro(f"rdSplit{tag}OnlyGap", get(r, "two_parties_minus_this"))
    macro(f"rdSplit{tag}OnlyGapSd", get(r, "two_parties_minus_this_sd"))
    macro(f"rdSplit{tag}OnlyWins", get(r, "two_parties_wins"), "{:d}")


def nb_p(d):
    """Corrected resampled t-test (Nadeau & Bengio, 2003) for k-fold differences: test/training ratio 1/(k-2) (one test, one validation, k-2 training folds)."""
    from scipy import stats
    k = len(d)
    se = np.std(d, ddof=1) * np.sqrt(1 / k + 1 / (k - 2))  # n_test/n_train = 1/(k-2)
    return float(2 * stats.t.sf(abs(np.mean(d)) / se, k - 1))


# dermoscopy alone with LoRA against the best two-party upload (DINOv2-g, 8 views, late fusion), paired by lesion fold
best = get(load("milk_reg.json"), "dinov2_g", "late fusion (fixed 0.5)|views mean", "f1s")
der = get(rd, "split_derm_only", "final_f1_folds")
if best and der and len(best) == len(der):
    d = np.array(der) - np.array(best)
    macro("rdSplitDermOnlyOverBest", d.mean())
    macro("rdSplitDermOnlyOverBestSd", d.std(ddof=1))
    macro("rdSplitDermOnlyOverBestWins", int((d > 0).sum()), "{:d}")
    macro("rdSplitDermOnlyOverBestP", nb_p(d), "{:.2f}")
    macro("rdSplitDermOnlyGapP", nb_p(np.array(get(rd, "split_derm_only", "two_parties_minus_this_folds"))), "{:.2f}")
else:
    for n in ("OverBest", "OverBestSd", "OverBestWins", "OverBestP", "GapP"):
        macro(f"rdSplitDermOnly{n}", None)
# one encoder (DINOv2-B), one or two image parties, frozen (8 views, late fusion) or adapted with LoRA by split learning
regb = get(load("milk_reg.json"), "dinov2_b") or {}
fd, ft = get(regb, "derm|views mean", "f1"), get(regb, "late fusion (fixed 0.5)|views mean", "f1")
ld, lt = get(rd, "split_derm_only", "final_f1"), get(rd, "split", "final_f1")
macro("rdFrozenDermB", fd)
macro("rdSecondFrozen", ft - fd if fd and ft else None)
macro("rdAdaptOne", ld - fd if fd and ld else None)
macro("rdAdaptTwo", lt - ft if ft and lt else None)

# ---------------------------------------------------------------- WorldStrat parity (stage 28)
wp = load("ws_par_analysis.json")
WS = {"SplitVb": "split_vb", "SplitR": "split_r18", "SplitRin": "split_r18in", "Lora": "split_clipb_lora", "Nat": "fedonce_nat",
      "Simclr": "fedonce_simclr", "BestSingle": "onepass_clip_l14|best_single", "Nested": "onepass_nested_64",
      "NestedTwok": "onepass_nested_2048", "ClipL": "onepass_clip_l14|spot+s2", "ClipB": "onepass_clip_b16|spot+s2",
      "Logits": "onepass_clip_l14|logits", "LogitsB": "onepass_clip_b16|logits", "Spot": "onepass_clip_l14|spot", "Stwo": "onepass_clip_l14|s2",
      "FixTwok": "onepass_grid_d256_b4", "NestedTwoFiveSix": "onepass_nested_256", "LoraL": "split_clipl_lora"}
for tag, key in WS.items():
    macro(f"wp{tag}FOne", get(wp, "scores", key, "f1"))
    macro(f"wp{tag}Acc", get(wp, "scores", key, "acc"))
    c = get(wp, "vs_splitnn_vb", key)
    macro(f"wp{tag}DFOne", get(c, "d_f1"))
    ci = get(c, "d_f1_ci") or [None, None]
    macro(f"wp{tag}DFOneLo", ci[0])
    macro(f"wp{tag}DFOneHi", ci[1])
    macro(f"wp{tag}DAcc", get(c, "d_acc"))
    ca = get(c, "d_acc_ci") or [None, None]
    macro(f"wp{tag}DAccLo", ca[0])
    macro(f"wp{tag}DAccHi", ca[1])
wo = load("ws_par_onepass.json")
macro("wpClipLFOneFoldMean", get(wo, "clip_l14|spot+s2", "f1"))  # mean over folds (the scores above pool the out-of-fold predictions)
for tag, key in (("Lora", "split_clipb_lora"), ("SplitVb", "split_vb"), ("Logits", "onepass_clip_l14|logits"), ("LoraL", "split_clipl_lora")):  # vs one upload of CLIP-L
    c = get(wp, "vs_clip_l14_upload", key)
    macro(f"wp{tag}VsUpFOne", get(c, "d_f1"))
    macro(f"wp{tag}VsUpFOneAbs", abs(c["d_f1"]) if c else None)
    ci = get(c, "d_f1_ci") or [None, None]
    macro(f"wp{tag}VsUpFOneLo", ci[0])
    macro(f"wp{tag}VsUpFOneHi", ci[1])
    macro(f"wp{tag}VsUpAcc", get(c, "d_acc"))
    ca = get(c, "d_acc_ci") or [None, None]
    macro(f"wp{tag}VsUpAccLo", ca[0])
    macro(f"wp{tag}VsUpAccHi", ca[1])
macro("wpNAreas", get(wp, "n_areas"), "{:,}")
macro("wpNSites", get(wp, "n_sites"), "{:,}")
for tag, rec in (("SplitVb", "vb"), ("SplitRin", "r18in"), ("SplitR", "r18"), ("Lora", "clipb_lora")):  # costs, mean over folds
    js = [load(f"ws_par_split_{rec}_f{k}.json") for k in range(5)]
    js = [j for j in js if j and j.get("done")]
    macro(f"wp{tag}Msgs", sum(j["messages_total"] for j in js) / len(js) if len(js) == 5 else None, "{:,.0f}")
    macro(f"wp{tag}KiB", sum(j["bytes_total_per_train_sample"] for j in js) / len(js) / 1024 if len(js) == 5 else None, "{:,.0f}")


# ---------------------------------------------------------------- same-fold table (Table tab:samefolds)
def cell(name):
    return f"\\{name}" if name else "--"


ROWS = [  # (group, method, encoder, sequential messages (range over the benchmarks: s26/s28/s29 JSON, frontier_points.csv), VertiBench site folds acc, WorldStrat IPCC F1, MILK10k F1)
    ("Without a foundation encoder", None),
    ("SplitNN, VertiBench recipe", "ResNet-18, scratch", "$\\sim$10{,}000", "sfSnAcc", "wpSplitVbFOne", None),
    ("Split learning", "ResNet-18, scratch", "2{,}300--3{,}000", None, "wpSplitRFOne", "mkSplitRFOne"),
    ("Split learning", "ResNet-18, ImageNet", "1{,}500--6{,}800", "sxRinAcc", "wpSplitRinFOne", "frMilkBestNonFound"),
    ("FedOnce, Noise As Targets", "ResNet-18, own data", "1", "sxNatAcc", "wpNatFOne", "mkNatFOne"),
    ("FedOnce, SimCLR", "ResNet-18, own data", "1", "sxSimclrAcc", "wpSimclrFOne", "mkSimclrFOne"),
    ("FedOnce-FM: one upload of frozen features", None),
    ("Best single party", "CLIP-L / DINOv2-g", "1", None, "wpBestSingleFOne", "mfGDerm"),
    ("64 bytes per sample (PCA)", "DINOv2-g$^a$", "1", "sfPrimAcc", "wpNestedFOne", "mkSixtyFourFOne"),
    ("Full features", "CLIP-L / DINOv2-g", "1", "sfClipAcc", "wpClipLFOne", "frMilkBestOneShot"),
    ("Interaction with a foundation encoder", None),
    ("Logit heads", "CLIP-L / DINOv2-g", "200--300", "sxLgClipAcc", "wpLogitsFOne", "frMilkLogitBest"),
    ("Split learning, LoRA", "CLIP-B / DINOv2-B", "750--1{,}700", "sxLoraAcc", "wpLoraFOne", "frMilkBest"),
    ("Split learning, LoRA", "CLIP-L / --", "750--1{,}700", "sxLoraLAcc", "wpLoraLFOne", None),
    ("\\quad lower LoRA rate, 5 epochs", "CLIP-L / --", "850", "sxLoraLrAcc", None, None),
    ("\\quad dermoscopic party alone", "-- / DINOv2-B", "1{,}000", None, None, "rdSplitDermOnlyFOne"),
]
lines = []
for r in ROWS:
    if r[1] is None:
        lines.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{r[0]}}}}}\\\\")
    else:
        lines.append(" & ".join([r[0], r[1], r[2], cell(r[3]), cell(r[4]), cell(r[5])]) + "\\\\")
with open(os.path.join(OUT, "tab_samefolds.tex"), "w") as f:
    f.write("\n".join(lines) + "\n")
mk = json.load(open(os.path.join(RES, "milk_split.json"))) if os.path.exists(os.path.join(RES, "milk_split.json")) else {}
macro("mkSplitRFOne", get(mk, "resnet18", "f1"))
mfo = load("milk_fedonce.json")  # stage 11 fedonce, lesion folds
macro("mkNatFOne", get(mfo, "nat", "f1"))
macro("mkSimclrFOne", get(mfo, "simclr", "f1"))
macro("mkSixtyFourFOne", get(load("milk_frontier.json"), "dinov2_g", "E7_selected", "budgets", "64", "f1"))  # nested PCA-k x bits

# ---------------------------------------------------------------- fold-level tests (fold_level_tests.py; Table tab:foldlevel)
FL = load("fold_level_tests.json")
FLROWS = [  # (macro key, benchmark, json path, metric, label, site-bootstrap macros (mean, lo, hi) or None)
    ("VbClipSn", "vb", "upload_clip_l14_vs_splitnn", "acc", "One upload (CLIP-L) $-$ SplitNN", ("sfClipDelta", "sfClipLo", "sfClipHi")),
    ("VbPrimSn", "vb", "upload_64B_vs_splitnn", "acc", "64-byte upload $-$ SplitNN", ("sfPrimDelta", "sfPrimLo", "sfPrimHi")),
    ("VbLoraLUp", "vb", "lora_l14_vs_upload_clip_l14", "acc", "CLIP-L LoRA split $-$ one upload (CLIP-L)", ("sxLoraLVsUp", "sxLoraLVsUpLo", "sxLoraLVsUpHi")),
    ("VbLoraLrUp", "vb", "lora_l14_lr1e-4_vs_upload_clip_l14", "acc", "\\quad lower rate (App.~\\ref{app:details})", ("sxLoraLrVsUp", "sxLoraLrVsUpLo", "sxLoraLrVsUpHi")),
    ("WsClipVb", "ws", "upload_clip_l14_vs_split_vb", "f1", "One upload (CLIP-L) $-$ SplitNN, VB recipe", ("wpClipLDFOne", "wpClipLDFOneLo", "wpClipLDFOneHi")),
    ("WsClipVbAcc", "ws", "upload_clip_l14_vs_split_vb", "acc", "\\quad same, accuracy", ("wpClipLDAcc", "wpClipLDAccLo", "wpClipLDAccHi")),
    ("WsLgUp", "ws", "logits_clip_l14_vs_upload_clip_l14", "f1", "Logit heads $-$ one upload (CLIP-L)", ("wpLogitsVsUpFOne", "wpLogitsVsUpFOneLo", "wpLogitsVsUpFOneHi")),
    ("WsLoraLUp", "ws", "lora_l14_vs_upload_clip_l14", "f1", "CLIP-L LoRA split $-$ one upload (CLIP-L)", ("wpLoraLVsUpFOne", "wpLoraLVsUpFOneLo", "wpLoraLVsUpFOneHi")),
]
fl_lines = []
for key, b, path, met, label, site in FLROWS:
    r = get(FL, b, path, met)
    for suf, v in (("", get(r, "mean")), ("Lo", r["ci95"][0] if r else None), ("Hi", r["ci95"][1] if r else None)):
        macro(f"fl{key}{suf}", v)
    macro(f"fl{key}P", get(r, "p"), "{:.2f}" if r and r["p"] >= 0.01 else "{:.3f}")
    macro(f"fl{key}Wins", get(r, "wins"), "{:d}")
    if r is None:
        continue
    sb = f"${MAC[site[0]] if site[0] in MAC else '\\' + site[0]}$ [${'\\' + site[1]}$, ${'\\' + site[2]}$]" if site else "--"
    sb = sb.replace("$" + MAC.get(site[0], "") + "$", f"$\\{site[0]}$") if site else sb
    fl_lines.append(" & ".join([{"vb": "VertiBench", "ws": "WorldStrat"}[b], label, {"acc": "acc.", "f1": "F1"}[met], sb,
                                f"${r['mean']:.1f}$ [${r['ci95'][0]:.1f}$, ${r['ci95'][1]:.1f}$]", f"{r['p']:.2f}" if r["p"] >= 0.01 else f"{r['p']:.3f}",
                                f"{r['wins']}/5"]) + "\\\\")
fl_lines.append(" & ".join(["MILK10k", "DINOv2-B LoRA split $-$ best single-encoder frozen upload (DINOv2-g)", "F1", "--",
                            "$\\fzLoraOverBest$ [$\\fzLoraOverBestNBLo$, $\\fzLoraOverBestNBHi$]", "\\fzLoraOverBestNBp", "\\fzLoraOverBestWins/5"]) + "\\\\")
with open(os.path.join(OUT, "tab_foldlevel.tex"), "w") as f:
    f.write("\n".join(fl_lines) + "\n")

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "macros_v4.tex"), "w") as f:
    f.write("% generated by paper_experiments/make_v4.py from paper_results/ -- do not edit\n")
    for k, v in sorted(MAC.items()):
        f.write(f"\\providecommand{{\\{k}}}{{{v}}}\n")
print("wrote macros_v4.tex,", len(MAC), "macros,", sum(v == PENDING for v in MAC.values()), "pending")
