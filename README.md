# Liver mRNA Nuclear Retention Benchmark

Measurement benchmark and confounding audit of nuclear-to-cytoplasmic (N/C) mRNA density ratios in mouse and human liver using public spatial transcriptomics datasets (Xenium 5K GEO `GSE310392`, Visium HD / HiVis, Bahar Halpern bulk fractionation, and SenNet JAX Xenium).

## Summary of Findings

### 1. Mouse Liver Midlife Age Test (GEO `GSE310392`, Xenium 5K)
Nine of eleven animals passed frozen quality checks (two held out for method development, seven held out for evaluation). The primary age estimate across midlife was **inconclusive**: **1.363-fold per 50 weeks** (95% CI 0.860 to 2.160, exact p = 0.281), limited by surgical timing, unknown processing batches, and one passing sham animal at 60 weeks.

### 2. Cross-Assay Concordance (7 Held-Out Passing Mice)
Per-animal nuclear-to-cytoplasmic density ratios from Xenium 5K correlated consistently with independent published liver localization references:

| Reference | Measurable Overlaps per Animal | Median Spearman rho (95% CI) | Fixed 795-Gene Panel Matched | Median rho (Selected Genes) |
|---|---:|---:|---:|---:|
| Published pooled HiVis hepatocyte enrichment | 790 | 0.684 [0.653, 0.689] | 516 | 0.723 |
| Pooled Bahar Halpern bulk fractionation | 2,839 to 2,840 | 0.471 [0.447, 0.508] | 749 | 0.712 |

Higher hepatocyte specificity improved concordance in both references (HiVis rho = 0.755 and bulk fractionation rho = 0.663 for genes with >= 2 log2 hepatocyte enrichment).

### 3. Perinuclear 3 um Ring vs. Whole-Cell Cytoplasm Benchmark
- **HiVis (2 mice; 11,703 and 13,895 matched hepatocytes):** A clipped 3 um perinuclear ring achieved median absolute log2 errors of 0.087 and 0.076 against whole-cell cytoplasm (Spearman rho = 0.857 and 0.934 for genes with >= 20 UMIs per compartment). An unbounded nearest-nucleus ring assigned 4.6% and 2.1% of ring bins outside the focal cell.
- **GEO Xenium (`GSM9295279`, 24 interior tiles, 551 matched cells, 4,136,587 QV >= 20 transcripts):** Clipped-ring and whole-cell cytoplasm log ratios agreed at rho = 0.983 across 1,892 genes (median signed difference -0.142 log2 units; median absolute difference 0.151). About 13.5% of geometrically owned unbounded ring area fell outside the focal cell.

### 4. Depth-Thinning & Asymmetric Loss Simulations
Thinning three deep young human donors across a 167-gene panel (250 repeats per scenario) down to 21 transcripts per nucleus shifted the index by only +0.003 to +0.032 natural-log units under symmetric thinning, whereas 25% additional cytoplasmic ring loss shifted it by +0.289 to +0.320 (theoretical expectation +0.288).

### 5. SenNet JAX Mouse Liver Slide Audit (NO-GO for Confirmatory Age Test)
An outcome-blind metadata and geometry audit of the SenNet JAX liver Xenium cohort (`XR24025 / 0050863`) found complete confounding between donor age and horizontal slide column: all young ROI centroids lie at 39,047 to 40,869 px horizontally, whereas all old ROI centroids lie at 6,938 to 22,771 px. Under log SD 0.15 and 15% attrition, the nominal 5 vs 8 design also has ~15% power for a 10% contrast.

## Repository Structure

```text
code/              Core Xenium N/C density ratio pipeline and follow-up benchmark scripts
preregistrations/  Frozen GEO midlife preregistration, boundary plan, and JAX outcome-blind decision
results/           Verified summary tables, plots, and provenance records
data/              Public dataset inventories
```

## Data Sources

Raw spatial transcriptomics files (multi-GB `.parquet`, `.h5ad`, and `.ome.tif` archives) are not included in this repository and can be retrieved from their public repositories:
- Mouse liver Xenium 5K: NCBI GEO `GSE310392`
- Visium HD / HiVis mouse liver: published hepatocyte nuclear/cytoplasmic tables and cell bins
- Bulk liver fractionation: Bahar Halpern et al. (2015)
- Human & mouse liver Xenium inventories: SenNet Consortium public portal

## License

MIT
