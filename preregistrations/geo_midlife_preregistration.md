# Preregistration: nuclear mRNA density in mouse liver from 10 to 60 weeks of age (GEO GSE310392)

*Frozen 1 December 2026, before any sample beyond the two method-development samples was processed. Written by Claude for imad. No em-dashes by design.*

## 1. Question and status

Does the hepatocyte nuclear density ratio (NDR) of mRNA rise between young adult (about 10 weeks) and middle age (about 60 weeks) in mouse liver?

This is a mid-life test, not an old-age test. A null result here says nothing about 24+ months.

## 2. Data

GEO GSE310392 (Ding lab, WashU), Xenium 5K, male C57BL/6J. Surgery at 8 weeks of age, sham or 75% small-bowel resection (SBR). Collection at 2, 10, 26 and 52 weeks after surgery.

| Animal | Arm | Weeks after surgery | Approx. age (weeks) | Status |
|---|---|---|---|---|
| 7352 | sham | 2 | 10 | used for method development (seen) |
| 7435 | sham | 10 | 18 | used for method development (seen) |
| 7248, 7250 | sham | 26 | 34 | unseen |
| 7001 | sham | 52 | 60 | unseen |
| 7361, 7448, 7450, 7259, 7260, 7239 | SBR | per GEO | per GEO | unseen |

- The tumour sample is excluded.
- GSM IDs and the arm and time point of each animal are taken from the GEO SOFT file before processing and recorded in `data/geo_gse310392_design.tsv`.
- Seen animals stay in the analysis. Their data fixed the method and the gene set, which is disclosed.

## 3. Pipeline (fixed)

- **Software:** `ndr.py` (3 um ring, QV 20) and `hepato_controls.py` v2 (hep_strict subset), unchanged from the gate run.
- **Mutation probes:** excluded.
- **Index:** per animal, the median of log NDR over a **fixed gene set** chosen from the two seen animals only. A gene enters the set only if:
  - it has at least 5000 counts in hep_strict in both animals; and
  - it is not an NPC marker (the hepato_controls.py NPC list); and
  - its transcripts per nucleus in npc_high do not exceed those in hep_strict (this removes ring borrowing from non-parenchymal cells).

  The list is written to `data/geo_fixed_genes.txt` before any unseen animal is processed.

## 4. Per-sample quality gate (applied before age is looked at)

A sample is used only if, in hep_strict, all of the following hold:
1. NEAT1 and MLXIPL are each at least 2x the median gene NDR.
2. Negative-control NDR is between 0.8 and 1.35. The upper bound was widened from 1.25 because the seen sample 7352 measured 1.24, with a Poisson 95% interval of 1.14 to 1.36.
3. At least 2000 genes have at least 200 counts.
4. Cell-type flip holds: MLXIPL is below 1x the median in npc_high.

Excluded samples are reported with the reason.

## 5. Primary analysis

- **Model:** OLS of the index on age in weeks, arm (sham or SBR) and log depth, where depth is gene transcripts per nucleus in hep_strict.
- **Estimate:** the age slope, expressed as the fold change in NDR over 50 weeks, with a 95% CI and an exact permutation p (age labels permuted within arm).
- **Decision rule, with SESOI = 10% over 50 weeks:**

| Result | Conclusion |
|---|---|
| CI lower bound above +10% | increase in mid-life |
| CI entirely inside -10% to +10% (TOST) | no material change in mid-life |
| anything else | inconclusive |

## 6. Secondary analyses (labelled exploratory)

1. Sham only (up to 5 animals), the same model without the arm term.
2. Per-gene age slopes on the fixed gene set, with Benjamini-Hochberg control. Reported as hypotheses only.
3. Depth sensitivity:
   - the model without the depth term; and
   - deep samples binomially thinned to the shallowest depth and reanalysed.
4. Blank-subtracted NDR as a sensitivity analysis, carried over from the mouse gate report.
5. Nuclear area and ploidy proxy (nuclear area tertile) as covariates.

## 7. What would falsify the hypothesis in this range

A primary CI entirely inside +/-10%, with all quality gates passing, falsifies "nuclear mRNA share rises materially between 10 and 60 weeks in mouse hepatocytes". It does not falsify a late-life rise.

## 8. Known weaknesses

- One animal per sham time point; SBR is a liver-relevant perturbation, which is why arm is a covariate.
- All animals come from one lab, but processing batches are unknown. Xenium slide and run IDs are recorded from `experiment.xenium` and reported.
- n of about 11 gives power only for effects well above the 1.5 to 4% between-animal noise seen in the two seen animals.

## 9. Changes after freezing

Any change to this file after today is logged in `04_Decision_Log.md` with a date and a reason, and marked as a deviation.
