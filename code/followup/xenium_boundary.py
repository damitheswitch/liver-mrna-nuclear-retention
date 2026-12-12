"""Exploratory matched molecule geometry on the staged young GEO liver archive."""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from scipy.spatial import cKDTree
import shapely as sh
from shapely.strtree import STRtree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GSM = "GSM9295279"
SOURCE = HERE / "staging" / GSM
OUT = HERE / "boundary" / GSM
TILE = 160
sys.path[:0] = [str(ROOT / "GEO_midlife_experiment_handoff"), str(ROOT / "code")]
from cohort_qc import batches, feature_masks
from ndr import Geometry, build_nuclei, classify_feature


def archived_selection():
    cache = ROOT / "results/geo_midlife/analysis/blind_cache" / f"{GSM}.json"
    archived = json.loads(cache.read_bytes())
    directory = Path(archived["identity"]["directory"])
    qc = archived["qc"]
    nuclei = pd.read_parquet(directory / "nuclei.parquet").set_index("nucleus_id", verify_integrity=True)
    total, nonhep = np.zeros((2, len(nuclei)), dtype=np.int64)
    for positions, features, names, category, values in batches(directory, nuclei):
        mutation, npc = feature_masks(names)
        gene = (category == "gene") & ~mutation[features]
        npc_rows = gene & npc[features]
        sums = values.sum(axis=1)
        np.add.at(total, positions[gene], sums[gene])
        np.add.at(nonhep, positions[npc_rows], sums[npc_rows])
    take = ((total > 0) & (nuclei.nuc_area >= qc["area_q67"]) &
            (nonhep / np.maximum(total, 1) <= qc["npc_q50"]))
    if take.sum() != qc["n_hep_strict"]:
        raise ValueError("Archived hepatocyte-neighborhood mask failed replay")
    return set(nuclei.cell_id[take].astype(str))


def outline_groups(file):
    polygons, ids, info = build_nuclei(file)
    ids = np.asarray(ids).astype(str)
    by_cell = pd.Series(np.arange(len(ids)), index=ids).groupby(level=0, sort=False)
    union = pd.Series({cell: sh.union_all(polygons[group.to_numpy()]) for cell, group in by_cell})
    count = pd.Series(ids).value_counts(sort=False)
    return union, count, info


def tile_code(xy):
    coords = np.floor(np.asarray(xy) / TILE).astype(np.int64)
    return coords[:, 0]*1_000_000 + coords[:, 1]


def without_other_polygons(polys, obstacles, same_index):
    hits = STRtree(obstacles).query(polys, predicate="intersects")
    result = polys.copy()
    pairs = pd.DataFrame({"owner": hits[0], "other": hits[1]})
    pairs = pairs[pairs.owner != pairs.other] if same_index else pairs
    for owner, rows in pairs.groupby("owner", sort=False):
        result[owner] = sh.difference(result[owner], sh.union_all(obstacles[rows.other.to_numpy()]))
    return result


def prepare_geometry():
    eligible = archived_selection()
    cells, _, cell_info = outline_groups(SOURCE / "cell_boundaries.parquet")
    nuclei, nucleus_counts, nuc_info = outline_groups(SOURCE / "nucleus_boundaries.parquet")
    common = cells.index.intersection(nuclei.index)
    cell_polys, nuc_polys = cells.loc[common].to_numpy(), nuclei.loc[common].to_numpy()
    centers = sh.get_coordinates(sh.centroid(nuc_polys))
    geom = sh.intersection(nuc_polys, cell_polys)
    fit = sh.area(geom) / sh.area(nuc_polys)
    tile = tile_code(centers)
    # Keep a whole cell and the potential ring inside the sampled grid tile.
    local = np.floor(centers / TILE) * TILE
    bounds = sh.bounds(sh.union(cell_polys, sh.buffer(geom, 3)))
    inside = (bounds[:, :2] >= local).all(axis=1) & (bounds[:, 2:] < local + TILE).all(axis=1)
    # Requiring occupied neighboring tiles screens the section perimeter.
    valid_tiles = set(tile)
    counts = pd.Series(tile).value_counts()
    interior = [k for k, n in counts.items() if n >= 50 and
                all(k + dx + dy in valid_tiles for dx, dy in ((1_000_000, 0), (-1_000_000, 0), (0, 1), (0, -1)))]
    rng = np.random.default_rng(5279)
    sampled = np.sort(rng.choice(sorted(interior), min(len(interior), 24), replace=False))
    if len(sampled) == 0:
        raise ValueError("No sufficiently supported interior tiles")
    match = common.isin(eligible) & (fit >= .95) & inside & np.isin(tile, sampled)
    # Include neighboring, non-selected cells and nuclei when defining ownership.
    x, y = np.divmod(sampled, 1_000_000)
    boxes = sh.box(x*TILE-15, y*TILE-15, (x+1)*TILE+15, (y+1)*TILE+15)
    nearby_cells = np.unique(STRtree(cells.to_numpy()).query(boxes, predicate="intersects")[1])
    nearby_nuclei = np.unique(STRtree(nuclei.to_numpy()).query(boxes, predicate="intersects")[1])
    idx = cells.index[nearby_cells].union(nuclei.index[nearby_nuclei])
    all_cells = np.array([cells.get(i, None) for i in idx], dtype=object)
    all_nuc = np.array([nuclei.get(i, None) for i in idx], dtype=object)
    has_nuc = ~sh.is_missing(all_nuc)
    cell_map = idx.get_indexer(common[match])
    clean_cells = without_other_polygons(all_cells, all_cells, True)
    nuclear_overlap = sh.area(sh.intersection(all_nuc[cell_map], clean_cells[cell_map])) / sh.area(all_nuc[cell_map])
    cell_map = cell_map[nuclear_overlap >= .95]
    # Nuclear masks extending into a second segmented cell are excluded from
    # the matched set. All observed nuclear masks remain ring obstacles.
    clean_nuc = all_nuc[has_nuc]
    geometry = Geometry(clean_nuc, 3)
    nuclear_index = pd.Series(np.arange(len(clean_nuc)), index=idx[has_nuc])
    g_idx = nuclear_index.loc[idx[cell_map]].to_numpy()
    nuclear = sh.intersection(clean_cells[cell_map], clean_nuc[g_idx])
    cyto = without_other_polygons(sh.difference(clean_cells[cell_map], nuclear), clean_nuc, False)
    ring = sh.intersection(cyto, sh.buffer(nuclear, 3))
    if not (sh.area(ring) > 0).all():
        raise ValueError("Degenerate clipped ring after overlap removal")
    unbounded = geometry.ring[g_idx]
    nuclear_centers = sh.get_coordinates(sh.centroid(clean_nuc))
    focal_centers = nuclear_centers[g_idx]
    neighbors = cKDTree(nuclear_centers).query_ball_point(focal_centers, 20., return_length=True) - 1
    low, high = np.quantile(neighbors, [1/3, 2/3])
    crowding = np.select([neighbors <= low, neighbors >= high], ["least_crowded", "most_crowded"],
                         default="middle")
    np.save(OUT / "tiles.npy", sampled)
    accounts = pd.DataFrame(dict(cell_id=idx[cell_map], nucleus_polygons=nucleus_counts.loc[idx[cell_map]].to_numpy(),
                                 nuclear_area=sh.area(nuclear), cytoplasm_area=sh.area(cyto),
                                 clipped_ring_area=sh.area(ring), unbounded_ring_area=sh.area(unbounded),
                                 unbounded_ring_outside_cell=sh.area(sh.difference(unbounded, clean_cells[cell_map])),
                                 x_um=focal_centers[:, 0], y_um=focal_centers[:, 1],
                                 tile=tile_code(focal_centers), neighbors_within_20um=neighbors, crowding=crowding))
    accounts.to_csv(OUT / "matched_cells.tsv", sep="\t", index=False)
    info = dict(GSM=GSM, cell_polygon_audit=cell_info, nucleus_polygon_audit=nuc_info,
                n_tiles=len(sampled), n_frozen_hepatocyte_cell_ids=len(eligible), matched_cells=len(cell_map))
    return sampled, nuclear, cyto, ring, geometry, g_idx, info, accounts


def compute():
    sampled, nuclear, cyto, ring, geometry, g_idx, info, accounts = prepare_geometry()
    trees = [STRtree(geom) for geom in (nuclear, cyto, ring)]
    groups = ("nucleus", "whole_cytoplasm", "clipped_ring", "unbounded_ring")
    masks = {"all": np.ones(len(accounts), dtype=bool), "mononucleate": accounts.nucleus_polygons == 1,
             "two_nuclear_polygons": accounts.nucleus_polygons == 2,
             "three_or_more_polygons": accounts.nucleus_polygons >= 3,
             **{x: accounts.crowding == x for x in ("least_crowded", "middle", "most_crowded")}}
    masks = {key: np.asarray(value) for key, value in masks.items() if np.any(value)}
    pools = {key: pd.DataFrame(dtype="int64") for key in masks}
    n = 0
    lookup = np.full(len(geometry.nuc), -1, dtype=np.int32)
    lookup[g_idx] = np.arange(len(g_idx))
    with pq.ParquetFile(SOURCE / "transcripts.parquet") as source:
        for batch in source.iter_batches(batch_size=1_000_000,
                                         columns=["x_location", "y_location", "feature_name", "qv"]):
            coords = np.column_stack([batch.column(axis).to_numpy() for axis in range(2)])
            keep = (batch.column(3).to_numpy() >= 20) & np.isin(tile_code(coords), sampled)
            selected = np.flatnonzero(keep)
            if not len(selected):
                continue
            points = sh.points(coords[selected])
            names = batch.column(2).take(selected).to_pandas().astype(str)
            owner, compartment = geometry.assign(*coords[selected].T)
            pairs = [tree.query(points, predicate="within") for tree in trees]
            r = np.flatnonzero((owner >= 0) & (compartment == 1) & (lookup[owner] >= 0))
            pairs.append((r, lookup[owner[r]]))
            for key, mask in masks.items():
                got = pd.DataFrame({label: names.iloc[p[mask[c]]].value_counts()
                                    for label, (p, c) in zip(groups, pairs)}).fillna(0)
                pools[key] = pools[key].add(got, fill_value=0)
            n += len(selected)
    summary = []
    pool_tables = []
    for key, counts in pools.items():
        frame = counts.reindex(columns=groups).fillna(0).astype(np.int64)
        frame["category"] = [classify_feature(str(gene)) for gene in frame.index]
        areas = accounts.loc[masks[key], ["nuclear_area", "cytoplasm_area", "clipped_ring_area",
                                          "unbounded_ring_area"]].sum()
        for label, area in zip(groups, areas):
            frame[f"{label}_area_um2"] = area
            frame[f"{label}_density"] = frame[label] / area
        for name in groups[1:]:
            with np.errstate(divide="ignore", invalid="ignore"):
                frame[f"log2_nc_{name}"] = np.log2(frame.nucleus_density / frame[f"{name}_density"])
        frame = frame.replace([np.inf, -np.inf], np.nan)
        if key == "all":
            frame.to_csv(OUT / "matched_gene_counts.tsv", sep="\t", index_label="feature")
        pool_tables.append(frame.assign(stratum=key))
        for name in groups[2:]:
            for minimum in (1, 20, 100, 200):
                keep = (frame.category == "gene") & (frame[["nucleus", "whole_cytoplasm", name]].min(axis=1) >= minimum)
                one, two = frame.loc[keep, [f"log2_nc_{name}", "log2_nc_whole_cytoplasm"]].to_numpy().T
                error = one - two
                summary.append(dict(stratum=key, n_cells=masks[key].sum(), ring=name, minimum_each=minimum,
                                    n_genes=len(one), rho=spearmanr(one, two).statistic if len(one) >= 4 else np.nan,
                                    median_signed_log2_error=np.median(error) if len(error) else np.nan,
                                    median_abs_log2_error=np.median(np.abs(error)) if len(error) else np.nan,
                                    p90_abs_log2_error=np.quantile(np.abs(error), .9) if len(error) else np.nan,
                                    within_25pct_ratio=(np.abs(error) <= np.log2(1.25)).mean() if len(error) else np.nan,
                                    sign_agreement=(np.sign(one) == np.sign(two)).mean() if len(one) else np.nan))
    pd.concat(pool_tables).to_csv(OUT / "matched_stratified_gene_counts.tsv.gz", sep="\t", index_label="feature")
    stats = pd.DataFrame(summary)
    stats.to_csv(OUT / "matched_stratified_concordance.tsv", sep="\t", index=False)
    stats.loc[stats.stratum == "all"].to_csv(OUT / "matched_concordance.tsv", sep="\t", index=False)
    info["total_qv20_molecules_in_tiles"] = n
    (OUT / "geometry_audit.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info, flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    compute()
