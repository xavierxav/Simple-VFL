# Experiments

One script per experiment; its docstring gives the usage, the inputs and the result files it writes. Re-running them
needs a CUDA GPU and the original data, which the scripts download. To only rebuild the tables and figures from
`../paper_results/`, see [`../paper/README.md`](../paper/README.md).

| Topic | Scripts |
|---|---|
| VertiBench, features and frozen encoders | `s1`, `s2`, `s7`, `s12`, `s18` |
| VertiBench, reproduced SplitNN and FedOnce | `s3`, `s8` |
| VertiBench, audit of the official split | `s22`, `s23` |
| VertiBench, folds grouped by site | `s26` (folds, FedOnce-FM, SplitNN), `s29` (other methods), `s30` (CLIP-L with LoRA) |
| WorldStrat, two sensors | `s15` (data, folds, FedOnce-FM), `s16` (heads), `s28` (all methods), `s30` (CLIP-L with LoRA) |
| MILK10k | `s11` (data, folds, main methods), `s17`, `s19` (heads), `s27` (a few rounds) |
| Local adaptation without labels | `s33` (MILK10k), `s35` (CIFAR-100) |
| Synthetic splits | `s14` (CIFAR, ModelNet40), `s34` (CIFAR-100 quadrants) |
| Controls and communication | `s9`, `s10`, `s24`, `s31` (local updates, compression), `s32` (frozen encoder, augmented views) |
| Cost | `s6` (time), `s25` (FLOPs) |
| Attacks and protections | `s4`, `s20`, `s21` (image reconstruction), `s13` (encrypted ridge); DP noise in `s2` and `s24` |

- `pe_common.py`, `pe_encoders.py`, `pe_split.py`, `pe_utils.py` (stages) and `make_common.py` (`make_*.py`): shared code. `fold_level_tests.py`, `nb_ratio_recompute.py`:
  intervals over the folds. `make_*.py`: tables, figures and numbers of the paper.
- `kaggle_*/` (`kaggle_m1.py`: driver of `kaggle_m1*/`), `run_chain*.sh` (common part: `chain_lib.sh`), `colab*`, `vbctl.sh`, `keepalive.sh`: how the runs were launched on Kaggle and Colab,
  kept for the record; they depend on our machines.
