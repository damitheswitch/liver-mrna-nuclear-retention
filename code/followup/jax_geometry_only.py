"""Check candidate young masks against structural boundaries. No expression is read."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from pyarrow.parquet import ParquetFile
from shapely import area, buffer, centroid, difference, union_all
from shapely.affinity import scale
from shapely.geometry import shape
from shapely.strtree import STRtree

from stage_jax_young import HERE, SHARED_REPRESENTATIVE, YOUNG

ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "code"))
from ndr import LABEL_COLS, build_nuclei


if __name__ == "__main__":
    source = ROOT / "raw_data" / "_followup_jax_staging" / "XR24025_BLINDED"
    stages = HERE / "staging"
    roi_dir = stages / "jax_roi_context"
    manifest = json.loads((stages / "jax_young" / SHARED_REPRESENTATIVE / "source_manifest.json").read_bytes())
    designs = pd.read_csv(HERE / "jax" / "verified_young_design.tsv", sep="\t")
    pixel, = designs.pixel_size_um.unique()
    annotations = json.loads((HERE / "jax/roi_polygon_listing.json").read_bytes())
    polygons = {}
    for record in annotations:
        key = record["liver"]
        path = (stages / "jax_young" / key / "tissue_boundary.geojson" if key in YOUNG
                else roi_dir / f"{key}_roi.geojson")
        polygons[key] = scale(shape(json.loads(path.read_bytes())["geometry"]),
                              xfact=pixel, yfact=pixel, origin=(0, 0))
    structural = {}
    geom = {}
    for name in ("cell_boundaries.parquet", "nucleus_boundaries.parquet"):
        path = source / name
        bytes_expected = manifest["files"][name]["size"]
        if path.stat().st_size != bytes_expected:
            raise ValueError(f"Structural file was incomplete: {name}")
        allowed = {"cell_id", "vertex_x", "vertex_y", *LABEL_COLS}
        with ParquetFile(path) as table:
            if set(table.schema_arrow.names) - allowed:
                raise ValueError(f"Unexpected non-geometry fields in {name}")
        with path.open("rb") as handle:
            structural[name] = dict(bytes=bytes_expected, sha256=hashlib.file_digest(handle, "sha256").hexdigest())
        geom[name] = build_nuclei(path)
    cells, c_ids, c_info = geom["cell_boundaries.parquet"]
    nuclei, n_ids, n_info = geom["nucleus_boundaries.parquet"]
    tree = STRtree(cells)
    center_tree = STRtree(centroid(cells))
    nuclear_cells = set(n_ids)
    rows = []
    for sample in YOUNG:
        roi = polygons[sample]
        # Explore coordinate consistency with a 3 µm guard and no overlapping
        # donor annotation. This candidate pixel scaling is not a released mask.
        exclusive = difference(buffer(roi, -3.), buffer(union_all([x for k, x in polygons.items() if k != sample]), 3.))
        covered = tree.query(exclusive, predicate="covers")
        rows.append(dict(liver=sample, assumed_pixel_um=pixel, cells_with_roi_centroid=len(center_tree.query(
            roi, predicate="covers")), cells_wholly_within_exclusive_roi=len(covered),
            exclusive_cells_with_registered_nucleus=sum(c_ids[i] in nuclear_cells for i in covered),
            annotation_mm2=area(roi)/1e6, exclusive_mm2=area(exclusive)/1e6))
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "jax" / "young_geometry_candidate.tsv", sep="\t", index=False)
    audit = dict(expression_columns_read=False, transform_assumption="positive X/Y pixel scaling about the origin",
                 structural_sources=structural, cells=c_info, nuclei=n_info)
    (HERE / "jax" / "young_geometry_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(table.to_string(index=False))
