# Simple-VFL

[![arXiv](https://img.shields.io/badge/arXiv-2612.37342-b31b1b.svg)](https://arxiv.org/abs/2612.37342)
[![CI](https://github.com/xavierxav/Simple-VFL/actions/workflows/ci.yml/badge.svg)](https://github.com/xavierxav/Simple-VFL/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code, folds and results of **[Foundation Models and Natural Benchmarks for Image Vertical Federated Learning: When Is
One Upload Enough?](https://arxiv.org/abs/2612.37342)** (Xavier Desprez and Oudom Kem, 2026).

In vertical federated learning (VFL), parties hold different views of the same entities. Image VFL is mostly evaluated on
one image cut into pieces. We curate three benchmarks where each party holds its own observation, and compare the main
VFL methods with a simple baseline, **FedOnce-FM**: each party uploads the features of a frozen public foundation model
once, and the label owner trains a small head.

## Results

Mean over five folds, on the same folds for every method. VertiBench: accuracy (%); the others: macro F1 (%).

| Benchmark | Parties | Best method without a foundation encoder | FedOnce-FM, one upload | Split learning + LoRA, about 1,000 messages |
|---|---|---:|---:|---:|
| VertiBench Satellite | 16 satellite revisits | 78.0 | **82.3** | 82.9 |
| WorldStrat | 2 satellite sensors | 55.3 | **57.9** | 58.6 |
| MILK10k | clinical and dermoscopic photographs | 51.4 | **58.9** | 63.6 |

- The parties of natural benchmarks complement each other far less than the four quadrants of a CIFAR-100 image.
- No tested method without a foundation encoder beats FedOnce-FM on the primary metric. The lead is established on
  VertiBench; on the two others, the 95 % interval includes zero.
- Adapting the encoder by split learning brings at most a small gain on VertiBench (under 2 points), and an uncertain one
  on WorldStrat. It helps on dermatology, where adapting each encoder locally, without labels, before one upload comes
  within 1 point of it (exploratory).

FedOnce-FM uses CLIP ViT-L/14 on satellites and DINOv2 ViT-B/14 on MILK10k, the same encoder as split learning + LoRA.
Intervals and all other comparisons are in the paper.

![Score against bytes exchanged per training sample](paper/src/gen/fig_frontier.png)

An upload of plain features is not private: an attacker who holds the candidate images can link each upload to its image
(Sec. 6 of the paper).

## Use the benchmarks

[`benchmarks/`](benchmarks/) holds the folds of the three benchmarks, their protocol and reference scores. Images come
from their original authors.

## Reproduce the paper

Every table, figure and number is generated from the result files in the repository, without a GPU or a dataset:

```bash
pip install numpy pandas scipy scikit-learn matplotlib
for s in make_assets2 make_v4 make_sc1 make_frontier; do
    python paper_experiments/$s.py paper_results paper/src/gen
done
```

| Folder | Content |
|---|---|
| [`benchmarks/`](benchmarks/) | folds and protocol |
| [`paper/`](paper/) | LaTeX sources, and how to build the PDF |
| [`paper_experiments/`](paper_experiments/) | one script per experiment, with its purpose and usage |
| [`paper_results/`](paper_results/) | raw results and predictions |

## The 2024 library

The `simple_vfl` package is the earlier code of this project, from a 2024 internship at CEA: a small PyTorch and Hydra
implementation of SplitNN, late fusion and one-shot feature upload. Its numbers ([RESULTS.md](RESULTS.md)) come from
another pipeline and other splits; **for any comparison, use those of the paper**.

```bash
git clone https://github.com/xavierxav/Simple-VFL.git && cd Simple-VFL
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e .
simple-vfl --config-name=credit epochs=2 batch_size=128   # smoke test, needs no data
```

Data, configurations and protocols: [technical guide](docs/TECHNICAL.md).

## Citation

```bibtex
@article{desprez2026foundation,
  title   = {Foundation Models and Natural Benchmarks for Image Vertical Federated Learning: When Is One Upload Enough?},
  author  = {Desprez, Xavier and Kem, Oudom},
  journal = {arXiv preprint arXiv:2612.37342},
  year    = {2026}
}
```

## License

The original code is under the MIT license; third-party code and data keep their own terms
([ATTRIBUTION.md](ATTRIBUTION.md)).
