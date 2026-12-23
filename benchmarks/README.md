# Natural benchmarks for image VFL: folds

Fold files of the three benchmarks of the paper
([arXiv:2612.37342](https://arxiv.org/abs/2612.37342)). The images are not redistributed here: download them from their
authors, under their own terms, and join on the identifiers below.

| File | Parties | Entities | Metric |
|---|---|---:|---|
| `vertibench_satellite.csv` | 16 Sentinel-2 revisits of an area | 3,927 | accuracy, 4 classes |
| `worldstrat_two_sensors.csv` | a SPOT image; 16 Sentinel-2 revisits | 3,925 | macro F1, IPCC (7 classes) |
| `milk10k.csv` | a clinical photograph; a dermoscopic image | 5,240 | macro F1, 7 classes |

**Use these files rather than re-drawing the folds.** The grouped folds come from scikit-learn's
`StratifiedGroupKFold(5, shuffle=True, random_state=0)`, whose output depends on the version: 1.6 and 1.7 give the
folds of the paper, 1.10 does not.

## Protocol

Fold `f` is the test set. On WorldStrat and MILK10k, fold `(f + 1) % 5` is the validation set and the other three are the
training set. On VertiBench, the validation set (about 1/7) is carved from the four remaining folds, stratified and
grouped by site; the SplitNN recipe of VertiBench uses no validation set. Report the mean over the five folds and the
per-fold differences to a baseline run on the same folds.

## Columns

**`vertibench_satellite.csv`** — [VertiBench Satellite](https://vertibench.xtra.science/datasets/1/)
- `split`, `index`: official split and row in its arrays. The official split itself is unchanged.
- `fold`: test fold, grouped by site. `site_group`: anonymous site number.
- `site_matched`: 0 for the 78 areas without a confident match to a WorldStrat site (each is its own group).

**`worldstrat_two_sensors.csv`** — [WorldStrat](https://zenodo.org/records/6810792)
- `aoi`: area name in the WorldStrat metadata, which also holds the labels.
- `site_group`: tiles of one site share a number.
- `fold_ipcc`, `fold_smod`, `fold_lccs`: test fold for each label (`IPCC Class`, `SMOD Class`, `LCCS class`).
  `-1`: area left out, because its land-cover class has fewer than 40 areas.

**`milk10k.csv`** — [MILK10k](https://doi.org/10.34970/648456)
- `lesion_id`, `clinical`, `dermoscopic`: lesion and ISIC identifiers of its two photographs.
- `fold`: main folds, over lesions. `fold_demographic`: folds grouped by age, sex and skin tone (sensitivity check).
- Classes: BCC, NV, BKL, SCCKA, MEL, AKIEC, and *other* for the five remaining diagnoses. The release has no patient
  identifier, so lesions of one patient may fall on both sides.

## Reference scores

Mean over the five folds (%), one upload of frozen features (FedOnce-FM) and the best interactive method with a
foundation encoder:

| Benchmark | FedOnce-FM | Split learning with LoRA |
|---|---:|---:|
| VertiBench, site folds | 82.3 (CLIP-L) | 82.9 (CLIP-L) |
| WorldStrat, IPCC | 57.9 (CLIP-L) | 58.6 (CLIP-L) |
| MILK10k | 58.9 (DINOv2-B), 60.5 (DINOv2-g) | 63.6 (DINOv2-B) |

`make_folds.py` writes these files and checks them against the predictions in `../paper_results/`.
