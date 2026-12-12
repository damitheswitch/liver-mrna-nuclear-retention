"""Processing-loss and precision simulations using only permitted development inputs."""

from pathlib import Path
import hashlib
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "simulations"
sys.path.insert(0, str(ROOT / "GEO_midlife_experiment_handoff"))
from cohort_qc import inspect_sample, log_ndr

DEPTHS = (21, 31, 40, 43, 46, 154, 180, 182)
DEEP = ("SN018", "SN059", "SN046")
LOSSES = {"equal": (1., 1.), "ring_minus_10pct": (1., .9), "ring_minus_25pct": (1., .75),
          "ring_minus_50pct": (1., .5), "nucleus_minus_25pct": (.75, 1.)}
SEED = 432027


def load_development():
    sources = {}
    hashes = {}
    for donor in DEEP:
        directory = ROOT / "results/young_dev" / donor / "ndr"
        row, pool, _ = inspect_sample(directory, donor, ["HPX"])
        sources[donor] = (row, pool)
        for file in ("counts.parquet", "nuclei.parquet"):
            source = directory / file
            with source.open("rb") as handle:
                hashes[str(source.relative_to(ROOT))] = hashlib.file_digest(handle, "sha256").hexdigest()
    return sources, hashes


def thin(rng, sources):
    eligible = []
    for row, pool in sources.values():
        eligible.append(set(pool.index[(pool.sum(axis=1) >= 200) & (pool.min(axis=1) >= 20)]))
    genes = sorted(set.intersection(*eligible))
    if not genes:
        raise ValueError("Empty common development panel")
    pd.Series(genes, name="feature").to_csv(OUT / "fixed_young_panel.tsv", sep="\t", index=False)
    rows = []
    for donor, (row, pool) in sources.items():
        counts = pool.to_numpy(dtype=np.int64)
        fixed = pool.index.isin(genes)
        area_n, area_r = row["hep_total_nuclear_area"], row["hep_total_ring_area"]
        baseline = np.median(log_ndr(counts[fixed], area_n, area_r))
        n_cells = row["n_hep_strict"]
        for label, loss in LOSSES.items():
            maximum = np.dot(counts.sum(axis=0), loss) / n_cells
            for target in DEPTHS:
                prob = np.array(loss) * min(1., target / maximum)
                expectation = np.log(prob[0] / prob[1])
                for seed in range(250):
                    kept = rng.binomial(counts, prob)
                    ratios = log_ndr(kept, area_n, area_r)
                    covered = np.isfinite(ratios)
                    dynamic = covered & (kept.sum(axis=1) >= 200)
                    all_fixed = covered[fixed].all()
                    rows.append(dict(
                        donor=donor, scenario=label, replicate=seed, depth_target=target,
                        baseline_depth=counts.sum()/n_cells, achieved_in_expectation=target <= maximum,
                        p_nuc=prob[0], p_ring=prob[1], expected_log_shift=expectation,
                        realized_depth=kept.sum()/n_cells, n_nuc=kept[:, 0].sum(), n_ring=kept[:, 1].sum(),
                        nuclear_density=kept[:, 0].sum()/area_n, ring_density=kept[:, 1].sum()/area_r,
                        baseline_fixed_log_n_ratio=baseline, fixed_total=fixed.sum(),
                        fixed_positive=(covered & fixed).sum(), detectable_ge200=dynamic.sum(),
                        fixed_ge200=(dynamic & fixed).sum(),
                        fixed_ge20_each=((kept.min(axis=1) >= 20) & fixed).sum(),
                        fixed_shift=np.median(ratios[fixed]) - baseline if all_fixed else np.nan,
                        dynamic_median_log_ndr=np.median(ratios[dynamic]) if dynamic.any() else np.nan))
    runs = pd.DataFrame(rows)
    runs.to_csv(OUT / "thinning_draws.tsv.gz", sep="\t", index=False)
    groups = runs.groupby(["donor", "scenario", "depth_target", "achieved_in_expectation"])
    summary = groups.agg(
        mean_depth=("realized_depth", "mean"), mean_n_nuc=("n_nuc", "mean"), mean_n_ring=("n_ring", "mean"),
        mean_nuclear_density=("nuclear_density", "mean"), mean_ring_density=("ring_density", "mean"),
        expected_log_shift=("expected_log_shift", "first"), mean_fixed_shift=("fixed_shift", "mean"),
        fixed_shift_low=("fixed_shift", lambda x: x.quantile(.025)),
        fixed_shift_high=("fixed_shift", lambda x: x.quantile(.975)),
        endpoint_coverage=("fixed_shift", lambda x: x.notna().mean()),
        fixed_total=("fixed_total", "first"), mean_fixed_positive=("fixed_positive", "mean"),
        mean_fixed_ge200=("fixed_ge200", "mean"), mean_fixed_ge20_each=("fixed_ge20_each", "mean"),
        median_dynamic_log_ndr=("dynamic_median_log_ndr", "median"),
        median_dynamic_genes=("detectable_ge200", "median")).reset_index()
    summary.to_csv(OUT / "thinning_summary.tsv", sep="\t", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for label, frame in summary.groupby("scenario", sort=False):
        med = frame.groupby("depth_target").median(numeric_only=True)
        line, = axes[0].plot(med.index, med.mean_fixed_shift, marker="o", label=label.replace("_", " "))
        axes[0].plot(med.index, med.expected_log_shift, color=line.get_color(), ls=":")
        axes[1].plot(med.index, med.mean_fixed_ge20_each / med.fixed_total, marker="o", color=line.get_color())
    axes[0].set(xlabel="Target transcripts per selected nucleus", ylabel="Change in median log density ratio")
    axes[1].set(xlabel="Target transcripts per selected nucleus", ylabel="Fraction with ≥20 in each compartment",
                ylim=(0, 1.02))
    axes[0].legend(fontsize=8)
    fig.savefig(OUT / "processing_recovery.png", dpi=175)


def precision_case(rng, design, enroll, attrition, sd, effect, iterations=20000):
    n = rng.binomial(np.array(enroll), 1 - attrition, size=(iterations, len(enroll)))
    good = (n >= 2).all(axis=1)
    margin = np.log(1.10)
    # Paired: SD is the within-liver contrast SD. All other cases use the
    # between-animal SD. Interaction cases use four independent groups.
    df = np.maximum(n.sum(axis=1) - len(enroll), 1)
    factor = np.sqrt((1 / np.maximum(n, 1)).sum(axis=1))
    true_se = sd * factor
    estimated_se = true_se * np.sqrt(rng.chisquare(df) / df)
    estimate = effect + true_se * rng.standard_normal(iterations)
    half = t.ppf(.975, df) * estimated_se
    reject = np.abs(estimate) > half
    equivalent_95 = (np.abs(estimate) + half) < margin
    return dict(design=design, enrollment=",".join(map(str, enroll)), total_enrollment=sum(enroll),
                attrition=attrition, assumed_log_sd=sd, true_log_effect=effect, simulations=iterations,
                analyzable=good.mean(), power_two_sided=(reject & good).mean(),
                prob_95ci_within_equivalence=(equivalent_95 & good).mean(),
                median_95ci_log_halfwidth=np.median(half[good]) if good.any() else np.nan,
                prob_95ci_halfwidth_le_10pct=((half <= margin) & good).mean())


def power(rng):
    rows = []
    cases = {"processing_paired": [(n,) for n in (6, 8, 12, 16, 24, 32, 48, 64, 96)],
             "age_old_young": [(n,n) for n in (8, 12, 16, 24, 32, 48, 64, 96, 128)],
             "jax_young_old": [(5,8), (3,7)],
             "sex_by_age": [(n,n,n,n) for n in (8, 12, 16, 24, 32, 48, 64, 96)],
             "zone_by_age": [(n,n) for n in (8, 12, 16, 24, 32, 48, 64, 96)]}
    for design, enrollments in cases.items():
        for enroll in enrollments:
            for attrition in (0, .15, .25):
                for sd in (.10, .15, .23, .30):
                    for fold in (1., 1.10, 1.15, 1.25):
                        rows.append(precision_case(rng, design, enroll, attrition, sd, np.log(fold)))
    pd.DataFrame(rows).to_csv(OUT / "precision_power.tsv", sep="\t", index=False)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    sources, hashes = load_development()
    (OUT / "input_sha256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    thin(rng, sources)
    power(rng)
