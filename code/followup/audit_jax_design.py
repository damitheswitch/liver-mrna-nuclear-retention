"""Audit checksummed SenNet ROI geometry and panel metadata with expression kept blinded."""

import hashlib
import itertools
import json
from pathlib import Path

import pandas as pd
from shapely.geometry import shape

from stage_jax_young import HERE, YOUNG


if __name__ == "__main__":
    result, masks = [], {}
    sources = {line["liver"]: line for line in json.loads((HERE / "jax/roi_polygon_listing.json").read_bytes())}
    for sample in YOUNG:
        directory = HERE / "staging" / "jax_young" / sample
        check = json.loads((directory / "verified_design_manifest.json").read_bytes())
        for name, item in check["files"].items():
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(f"Checksum failure in ROI metadata {sample} {name}")
        exp = json.loads((directory / "experiment.xenium").read_bytes())
        panel = json.loads((directory / "gene_panel.json").read_bytes())
        roi = json.loads((directory / "tissue_boundary.geojson").read_bytes())
        polygon = shape(roi["geometry"])
        if not polygon.is_valid or polygon.area <= 0:
            raise ValueError(f"Invalid young ROI outline {sample}")
        pixel = exp["pixel_size"]
        masks[sample] = polygon
        gene_count = sum(x["type"]["descriptor"] == "gene" for x in panel["payload"]["targets"])
        control_count = sum(x["type"]["descriptor"] == "negative_control" for x in panel["payload"]["targets"])
        result.append(dict(liver=sample, roi_name=sources[sample]["polygons"][0]["name"], source_run=exp["run_name"],
                           run_start_time=exp["run_start_time"], slide=exp["slide_id"], bundle_region=exp["region_name"],
                           acquisition_uuid=exp["experiment_uuid"], segmentation_analysis=exp["analysis_sw_version"],
                           pixel_size_um=pixel, gene_targets=gene_count, negative_control_targets=control_count,
                           panel_sha256=check["files"]["gene_panel.json"]["sha256"],
                           experiment_sha256=check["files"]["experiment.xenium"]["sha256"],
                           roi_sha256=check["files"]["tissue_boundary.geojson"]["sha256"],
                           roi_area_pixel2=polygon.area, roi_area_mm2_assuming_unscaled_pixel=polygon.area * pixel**2 / 1e6,
                           roi_pixel_bounds=",".join(str(v) for v in polygon.bounds)))
    df = pd.DataFrame(result)
    df.to_csv(HERE / "jax/verified_young_design.tsv", sep="\t", index=False)
    pairs = [dict(left=a, right=b, intersection_pixel2=masks[a].intersection(masks[b]).area)
             for a, b in itertools.combinations(YOUNG, 2)]
    pd.DataFrame(pairs).to_csv(HERE / "jax/young_roi_overlap.tsv", sep="\t", index=False)
    print(df[["liver", "source_run", "slide", "bundle_region", "roi_area_mm2_assuming_unscaled_pixel"]].to_string(index=False))
    print("Experiment hashes", df.experiment_sha256.nunique(), "panel hashes", df.panel_sha256.nunique(),
          "ROI hashes", df.roi_sha256.nunique(), "overlapping young ROI pairs",
          sum(x["intersection_pixel2"] > 0 for x in pairs))
