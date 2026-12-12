"""Check the follow-up outputs and record source checksums and software versions."""

import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STAGE = HERE / "staging"
FROZEN = HERE.parent / "results/geo_midlife/analysis"
ZENODO = "https://zenodo.org/records/17779250/files"
HIVIS = "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-026-72156-7/MediaObjects"
ELSEVIER = "https://ars.els-cdn.com/content/image/1-s2.0-S2211124715013510"
PUBLIC = {
    "source3": "https://www.nature.com/articles/s41467-026-72156-7",
    "source4": "https://zenodo.org/api/records/17779250",
    "hivis_data2.xlsx": f"{HIVIS}/41467_2026_72156_MOESM4_ESM.xlsx",
    "hivis_source.zip": f"{HIVIS}/41467_2026_72156_MOESM9_ESM.zip",
    "hivis_paper_tree.json": "https://api.github.com/repos/roynov01/HiVis_paper/git/trees/main?recursive=1",
    "halpern_epmc.xml": "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4700052/fullTextXML",
    "halpern_S1.pdf": f"{ELSEVIER}-mmc1.pdf",
    "halpern_S2.xlsx": f"{ELSEVIER}-mmc2.xlsx",
    "halpern_GEO_S2.xlsx": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE73nnn/GSE73977/suppl/GSE73977_Table_S2.xlsx",
    "geo_panel.csv.gz": ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE310nnn/GSE310392/suppl/"
                         "GSE310392_Q6VTXC_mMulti_100g_gene_list.csv.gz"),
    "geo_filelist.txt": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE310nnn/GSE310392/suppl/filelist.txt",
    "benmoshe_code_record.json": "https://zenodo.org/api/records/14571626",
    "benmoshe_code.zip": "https://zenodo.org/records/14571626/files/code_upload.zip?download=1",
    "benmoshe_sig.mat": "Derived by exact ZIP member extraction: code_upload/data/sig.mat",
}


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def table(path):
    return pd.read_csv(HERE / path, sep="\t")


def verify():
    files = json.loads((STAGE / "source4").read_bytes())["files"]
    published = {f["key"]: f for f in files}
    input_urls = dict(PUBLIC)
    for i in (1, 2):
        for name in (f"liver_rep{i}_HiVis.h5ad", f"Mouse{i}_cells_masks.geojson", f"liver_rep{i}_highres.tif",
                     f"liver_rep{i}_scalefactors_json.json"):
            input_urls[name] = f"{ZENODO}/{name}?download=1"
    sha = []
    for name, url in input_urls.items():
        path = STAGE / name
        row = dict(file=str(path.relative_to(HERE)), origin=url, bytes=path.stat().st_size, sha256=digest(path))
        if name in published:
            entry = published[name]
            assert path.stat().st_size == entry["size"]
            algorithm, checksum = entry["checksum"].split(":")
            assert digest(path, algorithm) == checksum
            row["publisher_checksum"] = entry["checksum"]
        sha.append(row)
    pd.DataFrame(sha).to_csv(HERE / "source_files.tsv", sep="\t", index=False)
    comparisons = {}
    for file in ("primary.json", "animal_level.tsv", "per_gene.tsv", "qc.tsv", "sensitivity.tsv"):
        comparisons[file] = digest(FROZEN / file) == digest(HERE / "geo_replay" / file)
    assert all(comparisons.values())
    replays = table("geo_replay/animal_level.tsv")
    assert len(replays) == 11 and replays.passed.sum() == 9
    assert "OVERALL: PASS" in (STAGE / "self_test_release.log").read_text(encoding="utf-8")
    bench = table("benchmark/animal_concordance.tsv")
    eligible = bench[(bench.reference == "HiVis_pooled") & (bench.stratum == "all")]
    assert eligible.GSM.nunique() == 11 and eligible[eligible.gene_set == "fixed_795"].n_pairs.eq(516).all()
    bins = table("boundary/geometry_concordance.tsv")
    assert set(bins.replicate) == {1, 2}
    held = table("boundary/replicate2_held_out.tsv")
    assert (held.n_within_margin <= held.n_measurable).all()
    assert (held.n_measurable <= held.n_retained).all()
    geo_manifest = json.loads((STAGE / "GSM9295279/manifest.json").read_bytes())
    for member, item in geo_manifest["members"].items():
        path = STAGE / "GSM9295279" / member
        assert path.stat().st_size == item["bytes"] and digest(path) == item["sha256"]
    name, size, sha_morphology = (STAGE / "geo_morphology_transfer.log").read_text(encoding="utf-8").strip().split()
    morphology = STAGE / "GSM9295279" / name
    assert morphology.stat().st_size == int(size) and digest(morphology) == sha_morphology
    tiles = table("boundary/GSM9295279/native_tile_key.tsv")
    assert len(tiles) == 8 and tiles.projected_planes.eq(14).all()
    x = table("boundary/GSM9295279/matched_gene_counts.tsv")
    assert (x.clipped_ring <= x.whole_cytoplasm).all()
    finite = x[x.log2_nc_clipped_ring.notna() & x.log2_nc_whole_cytoplasm.notna()]
    observed = finite.log2_nc_clipped_ring - finite.log2_nc_whole_cytoplasm
    expected = np.log2(finite.whole_cytoplasm_density / finite.clipped_ring_density)
    np.testing.assert_allclose(observed, expected, atol=1e-12)
    sim = table("simulations/thinning_draws.tsv.gz")
    assert len(sim) == 3 * 5 * 8 * 250
    assert (sim.fixed_positive <= sim.fixed_total).all()
    assert sim.loc[sim.scenario == "equal", "expected_log_shift"].eq(0).all()
    jax = table("jax/verified_young_design.tsv")
    assert len(jax) == 5 and jax.panel_sha256.nunique() == 1 and jax.roi_sha256.nunique() == 5
    positions = table("jax/roi_placement.tsv")
    assert positions.group.value_counts().to_dict() == {"old": 8, "young": 5}
    assert positions.loc[positions.group == "young", "centroid_x_pixels"].min() > positions.loc[
        positions.group == "old", "centroid_x_pixels"].max()
    prefixes = json.loads((HERE / "jax/blinded_prefix_checks.json").read_bytes())
    assert len(prefixes) == 4 and len({x["common_prefix_sha256"] for x in prefixes}) == 1
    geometry = table("jax/young_geometry_candidate.tsv")
    assert set(geometry.liver) == set(jax.liver)
    assert (geometry.exclusive_cells_with_registered_nucleus <= geometry.cells_wholly_within_exclusive_roi).all()
    counter = {
        "python": platform.python_version(),
        **{name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scipy", "pyarrow", "shapely",
                                                                "matplotlib", "h5py", "tifffile", "requests")},
        "openpyxl": "3.1.5",
        "xlrd": "2.0.2",
        "imagecodecs": "2026.11.11",
    }
    record = dict(frozen_replay_byte_parity=comparisons, reference_sources=len(sha), software=counter,
                  synthetic_self_test="OVERALL: PASS", xenium_density_identity="PASS",
                  native_xenium_crop_count=len(tiles), jax_verified_young_designs=len(jax),
                  jax_shared_prefix_sha256_matches=len(prefixes), jax_age_slide_position_separates=True,
                  jax_geometry_only_rois=len(geometry), jax_expression_opened=False)
    (HERE / "verification.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("Follow-up artifact verification: PASS", flush=True)


if __name__ == "__main__":
    verify()
