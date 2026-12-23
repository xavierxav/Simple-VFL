# Paper sources

LaTeX sources (Springer LNCS) of [arXiv:2612.37342](https://arxiv.org/abs/2612.37342), in `src/`. Every number, table
and figure in `src/gen/` is generated from `../paper_results/`; do not edit these files by hand.

```bash
# from the repository root
pip install numpy pandas scipy scikit-learn matplotlib
for s in make_assets2 make_v4 make_sc1 make_frontier; do   # in this order
    python paper_experiments/$s.py paper_results paper/src/gen
done
cd paper/src && pdflatex main && bibtex main && pdflatex main && pdflatex main   # LaTeX 2022 or later
```

`make_review_html.py` and `make_review_diff.py` build an HTML reading copy and a comparison of two versions.
