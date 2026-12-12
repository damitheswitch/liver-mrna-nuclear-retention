"""Stratify the localization benchmark by Ben-Moshe et al.'s baseline liver signature."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
OUT = HERE / "benchmark"


if __name__ == "__main__":
    source = HERE / "staging/benmoshe_sig.mat"
    signature = loadmat(source, simplify_cells=True)["sig"]
    time = np.flatnonzero(signature["tp"] == "0").item()
    hep = np.flatnonzero(signature["cell_type"] == "Hep").item()
    abundances = signature["mat"][:, :, time]
    a = abundances[:, hep]
    b = np.delete(abundances, hep, axis=1).mean(axis=1)
    p = a[a > 0].min()
    scores = pd.DataFrame(dict(key=pd.Series(signature["gene_name"]).str.upper(),
                               hep_abundance=a, mean_nonhep_abundance=b,
                               hep_log2_specificity=np.log2((a + p) / (b + p))))
    duplicate = scores.key.duplicated(keep=False)
    scores.loc[duplicate].to_csv(OUT / "duplicates_specificity.tsv", sep="\t", index=False)
    scores = scores.loc[~duplicate]
    scores["passes_hivis_signature_rule"] = (scores.hep_log2_specificity >= 0) & (scores.hep_abundance > 1e-5)
    scores.to_csv(OUT / "baseline_hepatocyte_specificity.tsv.gz", sep="\t", index=False)
    geo = pd.read_csv(OUT / "gene_concordance.tsv.gz", sep="\t")
    joined = geo.merge(scores, on="key", how="left", validate="many_to_one")
    strata = ["nonhep-enriched", "0-to-1 log2", "1-to-2 log2", "at-least-2 log2"]
    joined["stratum"] = pd.cut(joined.hep_log2_specificity, bins=[-np.inf, 0, 1, 2, np.inf],
                              right=False, labels=strata)
    rows = []
    for (gsm, s), group in joined.groupby(["GSM", "stratum"], observed=True):
        for subset, frame in [("all", group), ("fixed", group[group.fixed_795])]:
            for ref in ("hivis_log2_nc", "fraction_log2_nc"):
                ok = frame[["geo_log_nc", ref]].dropna()
                rows.append(dict(GSM=gsm, specificity=s, subset=subset, reference=ref, measured=len(frame),
                                 eligible=len(ok), spearman=spearmanr(ok.geo_log_nc, ok[ref]).statistic
                                 if len(ok) >= 4 else np.nan))
    pd.DataFrame(rows).to_csv(OUT / "specificity_concordance.tsv", sep="\t", index=False)
    joined[["key", "GSM", "geo_log_nc", "hep_log2_specificity", "stratum", "passes_hivis_signature_rule"]].to_csv(
        OUT / "geo_specificity_join.tsv.gz", sep="\t", index=False)
    print("Signature MD5", hashlib.md5(source.read_bytes()).hexdigest())
    print("Hepatocyte signature rule retained",
          joined.loc[joined.hivis_log2_nc.notna()].drop_duplicates("key").passes_hivis_signature_rule.value_counts())
