# Revision batch agreed with Xavier (2026-12-20, after the Opus PDF review) -- DONE (commits 6c3c178 and following)

Do all of this together with the SimCLR seed integration (Kaggle kernel simple-vfl-milk-ssl-reps).
Targeted fixes only: the text must not get longer.

1. **Table 4 (tab:foldlevel) replaced, not moved to the appendix.** New "key results" table,
   ~8 rows, one per claim: benchmark, comparison, score A, score B, difference [fold-level 95 % CI],
   folds won. No site-bootstrap column, no p column. Groups: one upload vs best non-FM method
   (VB, WS, MILK); interaction with the same encoder (LoRA vs upload VB/WS/MILK); local adaptation
   (MILK SimCLR vs frozen, vs LoRA). Drop the 64-byte, WS-accuracy and LoRA-rate rows.
   Scores A/B must be consistent with the shown difference (use fold means where the difference is a fold mean).
2. **No p-values, no Holm, no McNemar in the main text.** Replace p by intervals. Keep Nadeau-Bengio
   (it gives the fold-level interval). Limitations: one line "intervals are not corrected for the
   number of comparisons". Delete the Holm sentences (p. 11 "How sure", limitations).
3. **Satellites wording.** Abstract: "brought at most a small gain on the satellite benchmarks
   (under 2 points on VertiBench Satellite)". Body (5.2) and conclusion: "under 2 points on VertiBench
   Satellite; on WorldStrat, the estimate is near zero (+0.7 macro-F1 points) but too uncertain to
   rule out a gain of several points". No extra LoRA seeds (decided: ~28 GPU-h per seed, little gain).
4. **Dermatology conclusion bug.** Conclusion must not say "no established gain" for MILK:
   "on dermatology, adaptation helped (3 to 5 points), and local adaptation without labels came close".
5. **MILK numbers unified.** Main-text comparisons use only frozen DINOv2-B and one LoRA run;
   DINOv2-g only in Table 3 and the frontier; other values to the appendix. The -0.5 vs LoRA must be
   against the LoRA value shown.
6. **One name**: "one upload (FedOnce-FM)" at first use, then "one upload" (no frozen upload /
   one-upload head / full features variants in the main text).
7. **Define "anchored"** in half a sentence in 5.2 (loss keeping features close to the frozen ones).
8. **One decimal** throughout the main text.
9. **Sec. 5.4 CIFAR simplified**: "LoRA split learning gains about 21 points over one upload; local
   SimCLR recovers about a third of that gap" replaces the interaction x complementarity and
   "35 % below the half we had set" sentences.

Not done (Xavier's decision): no conditional clause on weak complementarity; title unchanged.
Pending decision after seeds: keep or drop "within 0.5 points" in the abstract.
