"""Compare the shared JAX subset with GEO's frozen targets without using JAX outcomes."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


if __name__ == "__main__":
    geo = pd.read_csv(HERE / "benchmark/gene_concordance.tsv.gz", sep="\t")
    source = geo[geo.fixed_795 & geo.development]
    genes = source.groupby("key", as_index=False).agg(
        symbol=("geo_symbol", "first"), geo_log_nc=("geo_log_nc", "median"), geo_counts_min=("n_total", "min"),
        hivis_log2_nc=("hivis_log2_nc", "first"), hivis_direction=("hivis_direction", "first"),
        fraction_molecule_direction=("fraction_molecule_direction", "first"),
        fraction_log2_nc=("fraction_log2_nc", "first"))
    panel = pd.read_csv(HERE / "jax/panel_reference_checks.tsv", sep="\t")
    keys = set(panel.loc[panel.geo_fixed, "key"])
    signature = pd.read_csv(HERE / "benchmark/baseline_hepatocyte_specificity.tsv.gz", sep="\t")
    genes = genes.merge(signature[["key", "hep_log2_specificity"]], on="key", how="left", validate="one_to_one")
    genes["in_jax"] = genes.key.isin(keys)
    if len(genes) != 795 or genes.in_jax.sum() != 18:
        raise ValueError("Unexpected fixed-panel overlap")
    genes.to_csv(HERE / "jax/geo_fixed_panel_representativeness.tsv", sep="\t", index=False)
    findings = []
    for name, frame in genes.groupby("in_jax"):
        findings.append(dict(
            group="JAX overlap" if name else "GEO only", genes=len(frame),
            median_geo_dev_min_counts=int(np.median(frame.geo_counts_min)),
            median_geo_dev_log_nc=frame.geo_log_nc.median(),
            geo_rank_interquartile_range=frame.geo_log_nc.quantile(.75) - frame.geo_log_nc.quantile(.25),
            median_baseline_hep_log2_specificity=frame.hep_log2_specificity.median(),
            hivis_paired=frame.hivis_log2_nc.notna().sum(),
            hivis_nuclear=(frame.hivis_direction == 1).sum(),
            hivis_cytoplasmic=(frame.hivis_direction == -1).sum(),
            fraction_paired=frame.fraction_log2_nc.notna().sum(),
            fraction_nuclear_molecule_direction=(frame.fraction_molecule_direction == 1).sum(),
            fraction_cytoplasmic_molecule_direction=(frame.fraction_molecule_direction == -1).sum()))
    pd.DataFrame(findings).to_csv(HERE / "jax/representativeness_summary.tsv", sep="\t", index=False)
