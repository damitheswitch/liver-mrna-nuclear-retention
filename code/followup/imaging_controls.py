"""Compare published imaging concentration directions against the observed GEO signal."""

from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BENCH = HERE / "benchmark"
# Figure 3, Bahar Halpern et al. (2015), PII S2211-1247(15)01351-0.
FISH = {"Mlxipl": +1, "Nlrp6": +1, "Pck1": -1, "Actb": -1, "Slc2a2": -1}

if __name__ == "__main__":
    geo = pd.read_csv(BENCH / "gene_concordance.tsv.gz", sep="\t")
    geo = geo[geo.geo_symbol.isin(FISH)].copy()
    pd.DataFrame([dict(gene=gene, fish_concentration_direction=direction,
                       geo_measured=gene in set(geo.geo_symbol)) for gene, direction in FISH.items()]).to_csv(
        BENCH / "published_smfish_coverage.tsv", sep="\t", index=False)
    geo["fish_concentration_direction"] = geo.geo_symbol.map(FISH)
    geo["geo_raw_density_direction"] = np.sign(geo.geo_log_nc)
    geo["same_density_direction"] = geo.geo_raw_density_direction == geo.fish_concentration_direction
    geo["same_centered_direction"] = geo.relative_sign == geo.fish_concentration_direction
    columns = ["GSM", "geo_symbol", "development", "frozen_qc_pass", "pilot_control", "fixed_795",
               "fish_concentration_direction", "geo_log_nc", "geo_raw_density_direction", "relative_sign",
               "same_density_direction", "same_centered_direction", "hivis_log2_nc", "fraction_log2_nc"]
    geo[columns].sort_values(["geo_symbol", "GSM"]).to_csv(BENCH / "published_smfish_controls.tsv",
                                                          sep="\t", index=False)
