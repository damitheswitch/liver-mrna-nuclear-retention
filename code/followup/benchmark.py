"""Descriptive cross-assay comparison using the frozen GEO pooled count cache."""

import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STAGE = HERE / "staging"
FROZEN = ROOT / "results/geo_midlife/analysis"
OUT = HERE / "benchmark"
sys.path[:0] = [str(ROOT / "GEO_midlife_experiment_handoff"), str(STAGE / "python_deps")]
from cohort_qc import log_ndr
from hepato_controls import POS, CYT, HEP, NPC

DEVELOPMENT = {"GSM9295277", "GSM9295280"}
PILOT_CONTROLS = {x.upper() for x in POS + CYT}
REFERENCE_MARKERS = {"MLXIPL", "NLRP6", "SEMA4G", "PIGR", "SCD1", "APOC1", "APOA2", "APOE", "ALB"}
NONCODING_CONTROLS = {"MALAT1", "NEAT1"}


def key(values):
    return values.astype("string").str.strip().str.upper()


def unique_table(frame, column, label):
    frame = frame.copy()
    frame["key"] = key(frame[column])
    duplicate = frame[frame.key.notna() & frame.key.duplicated(keep=False)]
    duplicate.assign(source=label).to_csv(OUT / f"duplicates_{label}.tsv", sep="\t", index=False)
    return frame[frame.key.notna() & ~frame.key.duplicated(keep=False)]


def read_references():
    panel = pd.read_csv(STAGE / "geo_panel.csv.gz")
    panel = unique_table(panel, "Gene", "geo_accession_panel")
    hi = pd.read_excel(STAGE / "hivis_data2.xlsx", sheet_name="Mouse liver nuc_cyto", header=1)
    hi = unique_table(hi.rename(columns={"Unnamed: 0": "hivis_symbol"}), "hivis_symbol", "hivis")
    hi = hi[["key", "hivis_symbol", "log2fc_allzones", "expression_mean_allzones", "qval_allzones",
             "count_nuc_allzones", "count_cyto_allzones"]].rename(columns={"log2fc_allzones": "hivis_log2_nc"})
    hi["hivis_direction"] = np.where(
        (hi.qval_allzones <= .05) & (hi[["count_nuc_allzones", "count_cyto_allzones"]].max(axis=1) == 2),
        np.sign(hi.hivis_log2_nc), np.nan)
    with ZipFile(STAGE / "hivis_source.zip") as archive:
        prior = pd.read_excel(BytesIO(archive.read("Fig6_SourceData.xlsx")), sheet_name="Fig6c")
    prior = unique_table(prior, "gene", "hivis_fig6c").set_index("key")
    hal = pd.read_excel(STAGE / "halpern_S2.xlsx", header=1)
    alt = pd.read_excel(STAGE / "halpern_GEO_S2.xlsx").rename(columns={"A": "Ensemble ID"})
    cols = ["Nuc liver 1", "Cyto liver 1", "Nuc liver 2", "Cyto liver 2"]
    hal = hal[["Ensemble ID", "Gene name", *cols]].dropna(subset=["Ensemble ID"])
    alt = alt[["Ensemble ID", "Gene name", *cols]].dropna(subset=["Ensemble ID"])
    pd.testing.assert_frame_equal(hal.reset_index(drop=True), alt.reset_index(drop=True),
                                  check_exact=False, rtol=1e-12)
    hal = unique_table(hal.rename(columns={"Ensemble ID": "reference_ensembl", "Gene name": "fraction_symbol"}),
                       "fraction_symbol", "fraction")
    hal["fraction_mean_molecules_per_cell"] = hal[cols].sum(axis=1) / 2
    nuc, cyto = hal[cols[::2]].to_numpy(), hal[cols[1::2]].to_numpy()
    for i in range(2):
        hal[f"fraction_rep{i+1}_log2_nc"] = log_ndr(np.column_stack((nuc[:, i], cyto[:, i])), 1, 1) / np.log(2)
    hal["fraction_log2_nc"] = log_ndr(np.column_stack((nuc.sum(axis=1), cyto.sum(axis=1))), 1, 1) / np.log(2)
    hal["fraction_both_positive_each_rep"] = (hal[cols] > 0).all(axis=1)
    hal["fraction_molecule_direction"] = np.where(
        hal.fraction_both_positive_each_rep & (hal.fraction_mean_molecules_per_cell >= 1)
        & (np.sign(nuc[:, 0] - cyto[:, 0]) == np.sign(nuc[:, 1] - cyto[:, 1])),
        np.sign(hal.fraction_log2_nc), np.nan)
    return panel, hi, hal, prior


def geo_counts():
    frozen = pd.read_csv(FROZEN / "animal_level.tsv", sep="\t")
    fixed = (ROOT / "data/geo_fixed_genes.txt").read_text().split()
    frames = []
    for row in frozen.itertuples(index=False):
        cache = FROZEN / "blind_cache" / f"{row.GSM}.npz"
        meta = json.loads(cache.with_suffix(".json").read_text())
        with cache.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest != meta["cache_sha256"]:
            raise ValueError(f"Frozen count cache mismatch for {row.GSM}")
        with np.load(cache) as data:
            pool = pd.DataFrame(data["pooled"], columns=["n_nuc", "n_ring"], index=data["names"])
            np.testing.assert_array_equal(pool.reindex(fixed, fill_value=0), data["fixed"])
        pool["geo_log_nc"] = log_ndr(pool.to_numpy(), row.hep_total_nuclear_area, row.hep_total_ring_area)
        pool["n_total"] = pool.n_nuc + pool.n_ring
        pool["GSM"] = row.GSM
        pool["development"] = row.GSM in DEVELOPMENT
        pool["frozen_qc_pass"] = row.passed
        pool["n_nuclei"] = row.n_hep_strict
        pool["area_n_um2"] = row.hep_total_nuclear_area
        pool["area_ring_um2"] = row.hep_total_ring_area
        pool["fixed_795"] = pool.index.isin(fixed)
        pool.index.name = "geo_symbol"
        if pool.loc[pool.fixed_795, "geo_log_nc"].notna().all():
            np.testing.assert_allclose(pool.loc[pool.fixed_795, "geo_log_nc"].median(), row.index_log_ndr, atol=1e-12)
        frames.append(pool.reset_index())
    data = pd.concat(frames, ignore_index=True)
    data["key"] = key(data.geo_symbol)
    collision = data[["geo_symbol", "key"]].drop_duplicates().key.duplicated(keep=False)
    if collision.any():
        raise ValueError("Ambiguous GEO symbol keys require adjudication")
    dev = data[data.development]
    stability = dev.pivot(index="key", columns="GSM", values=["n_nuc", "n_ring", "n_total", "geo_log_nc"])
    stability["min_compartment"] = stability[["n_nuc", "n_ring"]].min(axis=1, skipna=False)
    stability["min_total"] = stability["n_total"].min(axis=1, skipna=False)
    return data, stability


def quantiles(values):
    q = pd.Series(np.nan, index=values.index, dtype="float")
    valid = values.notna()
    q[valid] = pd.qcut(values[valid], 3, labels=False, duplicates="drop") + 1
    return q


def correlation(frame, left, right):
    valid = frame[[left, right]].dropna()
    rho = spearmanr(valid[left], valid[right]).statistic if len(valid) >= 4 else np.nan
    return len(valid), rho


def summarize(data):
    rows = []
    for gsm, sample in data.groupby("GSM"):
        for set_name, subset in (
            ("all", sample), ("fixed_795", sample[sample.fixed_795]),
            ("development_rule", sample[sample.development_rule]),
            ("beyond_pilot_controls", sample[~sample.pilot_control & ~sample.noncoding_control]),
        ):
            for layer, group in [("all", subset), *[(f"abundance_tertile_{int(i)}", d) for i, d in subset.groupby("abundance_tertile")],
                                 *list(subset.groupby("marker_class"))]:
                if group.empty:
                    continue
                for ref, symbol, metric in (("HiVis_pooled", "hivis_symbol", "hivis_log2_nc"),
                                            ("fraction_pooled", "fraction_symbol", "fraction_log2_nc"),
                                            ("fraction_rep1", "fraction_symbol", "fraction_rep1_log2_nc"),
                                            ("fraction_rep2", "fraction_symbol", "fraction_rep2_log2_nc")):
                    n, rho = correlation(group, "geo_log_nc", metric)
                    both = group.geo_log_nc.notna()
                    if ref == "HiVis_pooled":
                        supported = group.hivis_direction.notna() & both
                        # Sign is relative to the median over all finite GEO ratios in this mouse.
                        agreements = group.loc[supported, "relative_sign"] == group.loc[supported, "hivis_direction"]
                        calls = group.loc[supported, "hivis_direction"]
                        sensitivity_n = agreements[calls == 1].mean()
                        sensitivity_c = agreements[calls == -1].mean()
                    else:
                        supported = pd.Series(False, index=group.index)
                        agreements = pd.Series(dtype=bool)
                        sensitivity_n = sensitivity_c = np.nan
                    rows.append(dict(GSM=gsm, gene_set=set_name, stratum=layer, reference=ref,
                                     n_geo_measured=len(group), n_symbol_or_id_matched=group[symbol].notna().sum(),
                                     n_geo_ratio=both.sum(), n_pairs=n, spearman_rho=rho,
                                     n_relative_direction=len(agreements), relative_direction_agreement=agreements.mean(),
                                     proportion_nuclear_correct=sensitivity_n, proportion_cytoplasmic_correct=sensitivity_c,
                                     balanced_direction_accuracy=(sensitivity_n + sensitivity_c) / 2,
                                     n_reference_nuclear=(group.loc[supported, "hivis_direction"] == 1).sum(),
                                     n_reference_cytoplasmic=(group.loc[supported, "hivis_direction"] == -1).sum()))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    panel, hi, hal, prior = read_references()
    geo, dev = geo_counts()
    geo = geo.merge(hi, on="key", how="left", validate="many_to_one")
    # The small GEO accession panel is partial. Stable IDs take priority wherever
    # supplied. A conflicting exact-symbol match is reported and left unmatched.
    panel_ids = panel.set_index("key")["Ensembl ID"].astype("string")
    geo["geo_ensembl"] = geo.key.map(panel_ids).where(lambda x: x.str.startswith("ENSMUSG", na=False))
    geo = geo.merge(hal, on="key", how="left", validate="many_to_one")
    conflicts = geo.geo_ensembl.notna() & geo.reference_ensembl.notna() & (geo.geo_ensembl != geo.reference_ensembl)
    geo.loc[conflicts, ["geo_symbol", "geo_ensembl", "reference_ensembl"]].drop_duplicates().to_csv(
        OUT / "id_conflicts.tsv", sep="\t", index=False)
    geo.loc[conflicts, hal.columns.drop("key")] = np.nan
    stable = hal[~hal.reference_ensembl.duplicated(keep=False)].set_index("reference_ensembl")
    rescue = geo.fraction_symbol.isna() & geo.geo_ensembl.isin(stable.index)
    for col in hal.columns.drop(["key", "reference_ensembl"]):
        geo.loc[rescue, col] = geo.loc[rescue, "geo_ensembl"].map(stable[col])
    geo.loc[rescue, "reference_ensembl"] = geo.loc[rescue, "geo_ensembl"]
    geo["fraction_match_method"] = np.select(
        [rescue, geo.geo_ensembl.notna() & geo.fraction_symbol.notna(), geo.fraction_symbol.notna()],
        ["unique_ensembl_rescue", "symbol_and_ensembl", "unique_symbol"], default="unmatched")
    geo["pilot_control"] = geo.key.isin(PILOT_CONTROLS)
    geo["noncoding_control"] = geo.key.isin(NONCODING_CONTROLS)
    geo["published_hivis_marker"] = geo.key.isin(REFERENCE_MARKERS)
    geo["marker_class"] = np.select([geo.key.isin(HEP), geo.key.isin(NPC)],
                                    ["project_hepatocyte_marker", "project_NPC_marker"], default="unclassified")
    geo["dev_min_compartment"] = geo.key.map(dev["min_compartment"])
    geo["dev_min_total"] = geo.key.map(dev["min_total"])
    geo["development_rule"] = (geo.dev_min_compartment >= 20) & (geo.dev_min_total >= 200)
    geo["relative_sign"] = np.sign(geo.geo_log_nc - geo.groupby("GSM").geo_log_nc.transform("median"))
    geo["abundance_tertile"] = geo.groupby("GSM").n_total.transform(quantiles)
    geo["in_hivis_published_fraction_comparison"] = geo.key.isin(prior.index)
    geo.to_csv(OUT / "gene_concordance.tsv.gz", sep="\t", index=False)
    scores = summarize(geo)
    scores.to_csv(OUT / "animal_concordance.tsv", sep="\t", index=False)
    intersection = geo[geo.frozen_qc_pass & ~geo.development]
    curves = []
    for minimum in (1, 5, 10, 20, 50, 100, 200):
        eligible = (intersection.dev_min_compartment >= minimum) & (intersection.dev_min_total >= 200)
        for gsm, frame in intersection[eligible].groupby("GSM"):
            n, rho = correlation(frame, "geo_log_nc", "hivis_log2_nc")
            delta = np.abs(frame.geo_log_nc.to_numpy()[:, None] -
                           dev.loc[frame.key, "geo_log_nc"].to_numpy())
            curves.append(dict(minimum_dev_each_compartment=minimum, GSM=gsm, retained=len(frame),
                               defined_geo=frame.geo_log_nc.notna().sum(), hivis_paired=n, hivis_rho=rho,
                               median_absolute_log_difference_from_dev=np.nanmedian(delta)))
    curve = pd.DataFrame(curves)
    curve.to_csv(OUT / "coverage_curve.tsv", sep="\t", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for _, frame in curve.groupby("GSM"):
        axes[0].plot(frame.retained, frame.median_absolute_log_difference_from_dev, alpha=.55, marker="o")
        axes[1].plot(frame.retained, frame.hivis_rho, alpha=.55, marker="o")
    axes[0].set(xlabel="Retained genes", ylabel="Median absolute log NDR difference from development")
    axes[1].set(xlabel="Retained genes", ylabel="Spearman ρ with published HiVis")
    fig.savefig(OUT / "coverage_curve.png", dpi=175)
    plt.close(fig)
    retained = intersection[intersection.development_rule]
    med = retained.groupby("key").agg(
        geo_symbol=("geo_symbol", "first"), geo_log_nc=("geo_log_nc", "median"),
        hivis_log2_nc=("hivis_log2_nc", "first"), fraction_log2_nc=("fraction_log2_nc", "first"),
        pilot_control=("pilot_control", "first"), published_hivis_marker=("published_hivis_marker", "first"))
    both = med.dropna(subset=["hivis_log2_nc"]).copy()
    both["rank_difference"] = both.geo_log_nc.rank(pct=True) - both.hivis_log2_nc.rank(pct=True)
    both.reindex(both.rank_difference.abs().sort_values(ascending=False).index).to_csv(
        OUT / "discordance_ranked.tsv", sep="\t")
    geo[geo.published_hivis_marker | geo.pilot_control].to_csv(OUT / "control_genes.tsv", sep="\t", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, metric, label in zip(axes, ["hivis_log2_nc", "fraction_log2_nc"],
                                 ["HiVis relative enrichment", "Fractionated molecules per cell"]):
        points = med.dropna(subset=[metric])
        ax.scatter(points[metric], points.geo_log_nc / np.log(2), s=6, alpha=.30, color="#246553")
        n, rho = correlation(points, "geo_log_nc", metric)
        ax.set(xlabel=f"{label}, log₂ N/C", ylabel="Xenium log₂ nucleus/ring density",
               title=f"{n:,} genes, Spearman ρ = {rho:.2f}")
    fig.savefig(OUT / "cross_assay.png", dpi=175)
    plt.close(fig)
    rng = np.random.default_rng(5603)
    summaries = []
    for ref in ("HiVis_pooled", "fraction_pooled", "fraction_rep1", "fraction_rep2"):
        for label, ids in (("development", DEVELOPMENT), ("held_out_passing", set(intersection.GSM)),
                           ("held_out_failed", set(geo.GSM) - DEVELOPMENT - set(intersection.GSM))):
            cells = scores[(scores.reference == ref) & (scores.stratum == "all") & scores.GSM.isin(ids)]
            for name, frame in cells.groupby("gene_set"):
                values = frame.spearman_rho.dropna().to_numpy()
                boots = np.median(rng.choice(values, size=(5000, len(values))), axis=1)
                low, high = np.quantile(boots, [.025, .975]) if len(values) >= 5 else [np.nan, np.nan]
                summaries.append(dict(reference=ref, group=label, gene_set=name, mice=len(values),
                                      pairs_min=frame.n_pairs.min(), pairs_max=frame.n_pairs.max(),
                                      median_rho=np.median(values), min_rho=values.min(), max_rho=values.max(),
                                      geo_boot_low=low, geo_boot_high=high))
    pd.DataFrame(summaries).to_csv(OUT / "animal_summary.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
