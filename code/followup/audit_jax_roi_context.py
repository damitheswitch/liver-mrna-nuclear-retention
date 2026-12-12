"""Quantify all donor-mask intersections using only structural metadata."""

import hashlib
import itertools
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely import get_parts
from shapely.geometry import shape

from stage_jax_young import HERE, YOUNG


if __name__ == "__main__":
    stages = HERE / "staging"
    annotations = stages / "jax_roi_context"
    mask_manifest = json.loads((annotations / "verified.json").read_bytes())["files"]
    masks = {}
    for record in json.loads((HERE / "jax/roi_polygon_listing.json").read_bytes()):
        sample = record["liver"]
        if sample in YOUNG:
            stage = stages / "jax_young" / sample
            name = "tissue_boundary.geojson"
            checksum = json.loads((stage / "verified_design_manifest.json").read_bytes())["files"][name]["sha256"]
        else:
            stage = annotations
            name = f"{sample}_roi.geojson"
            checksum = mask_manifest[name]["sha256"]
        raw = (stage / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != checksum:
            raise ValueError(f"ROI checksum mismatch {sample}")
        polygon = shape(json.loads(raw)["geometry"])
        if not polygon.is_valid or polygon.area <= 0:
            raise ValueError(f"Invalid donor polygon {sample}")
        masks[sample] = polygon
    overlap = []
    for a, b in itertools.combinations(masks, 2):
        x, y = masks[a], masks[b]
        intersection = x.intersection(y).area
        overlap.append(dict(left=a, right=b, left_group="young" if a in YOUNG else "old",
                            right_group="young" if b in YOUNG else "old",
                            overlap_pixel2=intersection, fraction_of_smaller=intersection / min(x.area, y.area)))
    overlaps = pd.DataFrame(overlap)
    overlaps.to_csv(HERE / "jax/roi_overlap_all.tsv", sep="\t", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 9), layout="constrained")
    axes[0].imshow(plt.imread(annotations / "overview_scan.png"), cmap="gray")
    axes[0].set(title="Instrument overview")
    axes[0].axis("off")
    for i, (sample, polygon) in enumerate(masks.items(), 1):
        col = "#176487" if sample in YOUNG else "#66625e"
        for part in get_parts(polygon):
            axes[1].plot(*np.asarray(part.exterior.coords).T, color=col)
        p = polygon.representative_point()
        axes[1].text(p.x, p.y, f"{i}", color=col, ha="center", va="center")
    axes[1].invert_yaxis()
    axes[1].set(aspect="equal", title="Donor annotation coordinates",
                xlabel="Annotation X (pixels)", ylabel="Annotation Y (pixels)")
    fig.savefig(HERE / "jax/roi_context.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(dict(index=range(1, len(masks)+1), sample=masks.keys(),
                      group=["young" if s in YOUNG else "old" for s in masks])).to_csv(
        HERE / "jax/roi_context_key.tsv", sep="\t", index=False)
    placement = [{"liver": key, "group": "young" if key in YOUNG else "old",
                  "centroid_x_pixels": polygon.centroid.x, "centroid_y_pixels": polygon.centroid.y,
                  "area_pixel2": polygon.area} for key, polygon in masks.items()]
    pd.DataFrame(placement).to_csv(HERE / "jax/roi_placement.tsv", sep="\t", index=False)
    cross = overlaps[overlaps.left_group.ne(overlaps.right_group)]
    print(f"Cross-age overlaps: {(cross.overlap_pixel2 > 0).sum()} of {len(cross)}. "
          f"Largest fraction of smaller polygon: {cross.fraction_of_smaller.max():.4%}")
