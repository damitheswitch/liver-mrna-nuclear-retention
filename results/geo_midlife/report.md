# GSE310392 mouse liver midlife analysis

Male C57BL/6J liver, approximately 10–60 weeks. The mouse is the experimental unit.

## Preregistered estimate

9/11 mice passed QC (5 sham, 4 SBR).
The estimated fold change over 50 weeks was 1.3629 (95% CI 0.8602–2.1596). Exact within-arm permutation p = 0.280556 across 720 distinct assignments.
Protocol decision **inconclusive**.

## QC exclusions

- GSM9295281 (animal 7259, sbr, 34 weeks) failed hep_negctrl 2.08571 (requires 0.80–1.35 NDR).
- GSM9295285 (animal 7239, sbr, 60 weeks) failed hep_negctrl 0.774944 (requires 0.80–1.35 NDR).

## Exploratory analyses

- Sham only, n=5, fold 1.3814 (95% CI 0.3737–5.1061).
- Without depth, n=9, fold 1.3787 (95% CI 0.9448–2.0119).
- Thinned to common depth, n=9, fold 1.3746 (95% CI 0.9453–1.9990).
- Thinned adjusted for realized depth, n=9, fold 1.4369 (95% CI 0.8601–2.4004).
- Blank subtracted, n=9, fold 1.3627 (95% CI 0.8599–2.1596).
- Blank ndr age association, n=9, fold 1.4063 (95% CI 1.1565–1.7101).
- Blank subtracted with blank ndr covariate, n=9, fold 1.3785 (95% CI 0.3968–4.7886).
- Area and ploidy proxy, n=9, fold 1.3372 (95% CI 0.4810–3.7175).
- Gene-level analyses tested 795 of 795 fixed genes. 0 had BH q ≤ 0.05. These associations are hypotheses.
- Area-tertile cut points in µm² (including endpoints) 49.15, 62.99, 67.84, 87.6.

## Limitations

Two sham mice informed method development and fixed-gene selection. The cohort is small, SBR is a liver-relevant perturbation, and the available GEO tarballs lacked Xenium slide and run IDs. Processing batches are unknown. The age range covers midlife. The four disk-backed recovery samples are documented in the project decision log.

## Reproduction

The blind QC, animal-level model inputs, exploratory estimates, per-gene results, and plot are saved alongside this report. Provenance includes SHA-256 hashes and implementation conventions.

```powershell
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\pythonw.exe" "C:\Users\ASUS\Desktop\master xidian\Ageing Research Project\mRNA_Nuclear_Retention\GEO_midlife_experiment_handoff\primary_model.py"
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\pythonw.exe" "C:\Users\ASUS\Desktop\master xidian\Ageing Research Project\mRNA_Nuclear_Retention\GEO_midlife_experiment_handoff\test_cohort.py"
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\pythonw.exe" "C:\Users\ASUS\Desktop\master xidian\Ageing Research Project\mRNA_Nuclear_Retention\GEO_midlife_experiment_handoff\run_cohort.py" --project-root "C:\Users\ASUS\Desktop\master xidian\Ageing Research Project\mRNA_Nuclear_Retention" --out "C:\Users\ASUS\Desktop\master xidian\Ageing Research Project\mRNA_Nuclear_Retention\results\geo_midlife\analysis"
```

python 3.12.10, numpy 2.3.5, pandas 2.3.3, scipy 1.17.1, pyarrow 25.0.1, matplotlib 3.10.9.
