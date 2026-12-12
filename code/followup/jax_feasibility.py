"""Public metadata, one local panel, and young-only file integrity."""

from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from datetime import date
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from pyarrow.parquet import ParquetFile
import requests

from benchmark import read_references, OUT as BENCHMARK

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "jax"
ENTITY = "https://entity.api.sennetconsortium.org/entities"
TRANSFER = "https://g-9e4a6b.100a06.8540.data.globus.org"
FILES = ("transcripts.parquet", "nucleus_boundaries.parquet", "cell_boundaries.parquet", "cells.parquet",
         "gene_panel.json", "experiment.xenium", "metrics_summary.csv")
YOUNG = {"SNT478.QBJJ.723", "SNT334.KWRF.825", "SNT725.BNHM.796", "SNT839.TLDH.275", "SNT229.VGMN.356"}
ORIGINAL_CONTROLS = {"MALAT1", "NEAT1", "MLXIPL", "NLRP6", "GCK", "GCGR", "ALB", "ACTB"}


def get_json(url):
    response = requests.get(url, timeout=20)
    response.raise_for_status()
    return response.json(), hashlib.sha256(response.content).hexdigest()


def metadata(row):
    dataset, sha = get_json(f"{ENTITY}/{row.uuid}")
    animal, animal_sha = get_json(f"{ENTITY}/{row.animal}")
    data = dataset.get("cedar_mapped_metadata", {})
    donor = animal.get("cedar_mapped_metadata", {})
    selected = {name: value for name, value in donor.items()
                if any(word in name.lower() for word in ("death", "birth", "sex", "sacrific"))}
    for name, value in animal.items():
        if isinstance(value, str) and any(word in name.lower() for word in ("death", "birth", "sex", "sacrific")):
            selected[name] = value
    return {"liver": row.liver, "dataset_uuid": row.uuid, "animal": row.animal, "sex": row.sex,
            "age_months": row.age_months, "group": "young" if row.liver in YOUNG else "old",
            "roi_label": data.get("Roi Label"), "panel": data.get("Oligo Probe Panel"),
            "panel_target_count_metadata": data.get("Number Of Panel Targets"),
            "slide_run_fields": json.dumps({k: v for k, v in data.items()
                                            if any(word in k.lower() for word in ("run", "slide", "acquisition time",
                                                                                 "segment", "scan date"))}),
            "source_demographics": json.dumps(selected), "dataset_metadata_sha256": sha,
            "animal_metadata_sha256": animal_sha}


def probe(task):
    sample, uuid, name = task
    path = f"/{uuid}/lab_processed/xenium_bundle/{name}"
    try:
        with requests.get(TRANSFER + path, headers={"Range": "bytes=0-7"}, stream=True,
                          timeout=15, allow_redirects=False) as response:
            return dict(liver=sample, file=name, collection_path=path, status=response.status_code,
                        content_range=response.headers.get("Content-Range"),
                        redirects_to_auth="auth.globus.org" in response.headers.get("Location", ""),
                        source_checksum=response.headers.get("Digest"))
    except requests.RequestException as error:
        return dict(liver=sample, file=name, collection_path=path, status=type(error).__name__)


def local_integrity():
    rows = []
    for sample in sorted(YOUNG):
        for directory in ROOT.glob(f"raw_data/mouse*{sample.split('.')[0]}*young"):
            rows.append((sample, directory))
        rows.append((sample, ROOT / "raw_data" / f"mouse_JAX_liver_{sample}"))
    results = []
    for sample, directory in rows:
        for file in FILES:
            path = directory / file
            if not path.is_file():
                continue
            with path.open("rb") as handle:
                sha = hashlib.file_digest(handle, "sha256").hexdigest()
            record = dict(liver=sample, path=str(path.relative_to(ROOT)), bytes=path.stat().st_size, sha256=sha)
            if path.suffix == ".parquet":
                try:
                    with ParquetFile(path) as parquet:
                        record["footer"] = "readable"
                        record["rows"] = parquet.metadata.num_rows
                except (OSError, ValueError) as error:
                    record["footer"] = str(error)
            results.append(record)
    return results


def panel_controls():
    source = ROOT / "raw_data/mouse_JAX_liver_SNT725.BNHM.796/gene_panel.json"
    panel = json.loads(source.read_text(encoding="utf-8"))
    targets = panel["payload"]["targets"]
    genes = pd.DataFrame([{"key": x["type"]["data"]["name"].upper(), "symbol": x["type"]["data"]["name"],
                           "jax_ensembl": x["type"]["data"]["id"]}
                          for x in targets if x["type"]["descriptor"] == "gene"])
    BENCHMARK.mkdir(exist_ok=True)
    _, hi, frac, _ = read_references()
    fixed = set((ROOT / "data/geo_fixed_genes.txt").read_text().upper().split())
    genes = genes.merge(hi, on="key", how="left").merge(
        frac[~frac.reference_ensembl.duplicated(keep=False)], left_on="jax_ensembl",
        right_on="reference_ensembl", how="left", suffixes=("", "_fraction"))
    genes["geo_fixed"] = genes.key.isin(fixed)
    genes["published_control"] = genes.key.isin(ORIGINAL_CONTROLS)
    genes["same_direction_candidate"] = np.where(
        (genes.hivis_direction != 0) & (genes.hivis_direction == genes.fraction_molecule_direction),
        genes.hivis_direction, np.nan)
    genes.to_csv(OUT / "panel_reference_checks.tsv", sep="\t", index=False)
    return dict(panel_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                target_classes=dict(Counter(x["type"]["descriptor"] for x in targets)),
                original_controls_present=sorted(ORIGINAL_CONTROLS & set(genes.key)),
                original_controls_absent=sorted(ORIGINAL_CONTROLS - set(genes.key)),
                fixed_overlap=sorted(genes.loc[genes.geo_fixed, "symbol"]),
                aligned_candidate_controls=genes.loc[genes.same_direction_candidate.notna(),
                                                      ["symbol", "same_direction_candidate"]].to_dict("records"))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    inventory = pd.read_csv(HERE / "jax_metadata_inventory.tsv", sep="\t")
    with ThreadPoolExecutor(max_workers=8) as executor:
        sources = list(executor.map(metadata, inventory.itertuples(index=False)))
        jobs = [(r.liver, r.uuid, f) for r in inventory.itertuples(index=False) if r.liver in YOUNG for f in FILES]
        access = list(executor.map(probe, jobs))
    pd.DataFrame(sources).to_csv(OUT / "cohort_metadata.tsv", sep="\t", index=False)
    pd.DataFrame(access).to_csv(OUT / "young_transfer_access.tsv", sep="\t", index=False)
    pd.DataFrame(local_integrity()).to_csv(OUT / "young_local_integrity.tsv", sep="\t", index=False)
    (OUT / "panel_summary.json").write_text(json.dumps(panel_controls(), indent=2), encoding="utf-8")
