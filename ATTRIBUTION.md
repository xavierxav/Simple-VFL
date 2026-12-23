# Attribution and third-party notices

This repository contains original code by Xavier Desprez ([@xavierxav](https://github.com/xavierxav)) and code adapted from other projects. The MIT license in `LICENSE` applies to the original code. Third-party components remain subject to their own terms.

## VFLAIR

Inspired by [VFLAIR](https://github.com/FLAIR-THU/VFLAIR) (THU-AIR).

## WorldStrat

`worldstrat_downloading_and_features_extraction/dataset_download_tools.py` is derived from the [WorldStrat](https://github.com/worldstrat/worldstrat) repository.

> BSD 3-Clause License
>
> Copyright (c) 2022, WhyHow Ltd, All rights reserved.

The full license text is available in [`THIRD_PARTY_LICENSES/WorldStrat-BSD-3-Clause.txt`](THIRD_PARTY_LICENSES/WorldStrat-BSD-3-Clause.txt).

## DINOv2

Feature extraction uses DINOv2 through the Hugging Face `transformers` library. DINOv2 is released by Meta AI under the Apache-2.0 license. No DINOv2 source code is vendored in this repository.

## Datasets

- **UCI Credit Card Default**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients).
- **WorldStrat**: [worldstrat.github.io](https://worldstrat.github.io/) / [GitHub](https://github.com/worldstrat/worldstrat).
- **VertiBench**: [vertibench.xtra.science](https://vertibench.xtra.science/datasets/1/).
- **MILK10k**: [doi.org/10.34970/648456](https://doi.org/10.34970/648456), by the MILK study team, CC BY-NC.
  `benchmarks/milk10k.csv` holds its lesion and image identifiers with our folds, no image.
