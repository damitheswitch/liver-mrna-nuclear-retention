"""Matched 2 µm Visium HD bins in the two released young liver sections."""

import argparse
from collections import Counter
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
import shapely as sh
from shapely.geometry import shape
from shapely.strtree import STRtree
import tifffile

HERE = Path(__file__).resolve().parent
STAGE = HERE / "staging"
OUT = HERE / "boundary"
STEP = 100_000
HEP_CLASSES = {"Cell-oneNuc", "Cell-twoNuc"}


def column(node):
    if isinstance(node, h5py.Dataset):
        return node.asstr()[:] if h5py.check_string_dtype(node.dtype) else node[:]
    categories = column(node["categories"])
    indices = node["codes"][:]
    values = categories[np.maximum(indices, 0)]
    return np.where(indices >= 0, values, None)


def load_masks(rep, unit, shape_yx, hires_scale):
    features = json.loads((STAGE / f"Mouse{rep}_cells_masks.geojson").read_bytes())["features"]
    cells = np.array([shape(f["geometry"]) for f in features], dtype=object)
    nuclei = np.array([shape(f["nucleusGeometry"]) if f.get("nucleusGeometry") else None
                       for f in features], dtype=object)
    kinds = np.array([f["properties"].get("classification", {}).get("name", "") for f in features])
    cells = sh.make_valid(cells)
    nuclei = sh.make_valid(nuclei)
    inside = sh.intersection(nuclei, cells)
    nas = sh.area(nuclei)
    fit = np.divide(sh.area(inside), nas, out=np.zeros(len(nas)), where=nas > 0)
    extent = sh.bounds(cells)
    margin = 3 / unit
    near_image_edge = np.any(extent[:, :2] < margin, axis=1) | np.any(
        extent[:, 2:] >= np.asarray(shape_yx[::-1]) / hires_scale - margin, axis=1)
    hep = np.isin(kinds, list(HEP_CLASSES))
    valid = hep & (fit >= .95) & ~near_image_edge
    info = pd.DataFrame(dict(cell_id=[f["id"] for f in features], cell_class=kinds, nuclear_fit=fit,
                             cell_area_um2=sh.area(cells) * unit**2, image_edge=near_image_edge, hep=hep,
                             accepted_geometry=valid))
    return cells, inside, info


def unique_owner(tree, points):
    i, j = tree.query(points, predicate="covered_by")
    totals = np.bincount(i, minlength=len(points))
    out = np.full(len(points), -1, dtype=np.int32)
    single = totals[i] == 1
    out[i[single]] = j[single]
    return out, totals


def assign(cells, nuclei, spots, in_tissue, ring_pix):
    cell_tree = STRtree(cells)
    nuclear_tree = STRtree(nuclei)
    owner = np.full(len(spots), -1, dtype=np.int32)
    ring_owner = owner.copy()
    state = np.zeros(len(spots), dtype=np.int8)
    overlaps = 0
    for start in range(0, len(spots), STEP):
        idx = np.arange(start, min(start + STEP, len(spots)))
        idx = idx[in_tissue[idx]]
        points = sh.points(spots[idx])
        c, c_hits = unique_owner(cell_tree, points)
        n, n_hits = unique_owner(nuclear_tree, points)
        overlaps += int(np.count_nonzero((c_hits > 1) | (n_hits > 1)))
        legitimate = (c >= 0) & ((n_hits == 0) | (n == c))
        owner[idx[legitimate]] = c[legitimate]
        state[idx[legitimate & (n == c)]] = 1
        cyto = legitimate & (n_hits == 0)
        state[idx[cyto]] = 2
        dist = sh.distance(points[cyto], nuclei[c[cyto]])
        state[idx[np.flatnonzero(cyto)[dist <= ring_pix]]] = 3
        # Keep just one nearest nuclear owner per non-nuclear bin. Exclude ties
        # and bins whose cell segmentation overlaps multiple cells.
        outside = (n_hits == 0) & (c_hits <= 1)
        local = np.flatnonzero(outside)
        pair, distance = nuclear_tree.query_nearest(points[outside], max_distance=ring_pix,
                                                     all_matches=True, return_distance=True)
        one = np.bincount(pair[0], minlength=len(local))[pair[0]] == 1
        ring_owner[idx[local[pair[0, one]]]] = pair[1, one]
    return owner, state, ring_owner, overlaps


def counts_for_masks(x, masks):
    dims = tuple(x.attrs["shape"])
    sums = np.zeros((len(masks), dims[1]), dtype=np.int64)
    indptr = x["indptr"][:].astype(np.int64)
    bins = np.zeros(len(masks), dtype=np.int64)
    for start in range(0, dims[0], STEP):
        stop = min(start + STEP, dims[0])
        weights = np.array([m[start:stop] for m in masks], dtype=np.int8)
        bins += weights.sum(axis=1)
        if not weights.any():
            continue
        lo, hi = indptr[[start, stop]]
        values = x["data"][lo:hi]
        if np.any(values < 0) or np.any(values != np.floor(values)):
            raise ValueError("Expected raw nonnegative integer UMI counts")
        matrix = sparse.csr_matrix((values.astype(np.int64), x["indices"][lo:hi], indptr[start:stop+1] - lo),
                                   shape=(stop - start, dims[1]))
        sums += (sparse.csr_matrix(weights) @ matrix).toarray()
    return sums, bins


def ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((a > 0) & (b > 0), np.log2(a / b), np.nan)


def plot_review(rep, image, scale, cells, nuclei, info, centers, ring_pix):
    rng = np.random.default_rng(617 + rep)
    ids = []
    for kind in ["least_crowded", "most_crowded"]:
        eligible = np.flatnonzero(info.matched.to_numpy() & (info.crowding.to_numpy() == kind))
        ids.extend(rng.choice(eligible, min(4, len(eligible)), replace=False))
    rng.shuffle(ids)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), layout="constrained")
    reviews = []
    index = STRtree(cells)
    height, width = image.shape[:2]
    for rank, (ax, cell) in enumerate(zip(axes.flat, ids), 1):
        x, y = centers[cell] * scale
        x0, x1 = max(0, int(x) - 32), min(width, int(x) + 32)
        y0, y1 = max(0, int(y) - 32), min(height, int(y) + 32)
        rect = sh.box(x0/scale, y0/scale, x1/scale, y1/scale)
        ax.imshow(image[y0:y1, x0:x1], extent=(x0, x1, y1, y0))
        other = index.query(rect, predicate="intersects")
        for polygon, color, line in [*((cells[i], "#b3b9c4", .5) for i in other if i != cell),
                                     (cells[cell], "#f9fbff", 1.1), (nuclei[cell], "#51e9ff", 1.1),
                                     (sh.buffer(nuclei[cell], ring_pix), "#ffc35e", .9)]:
            for part in sh.get_parts(polygon):
                if sh.get_type_id(part) != 3:
                    continue
                xy = np.asarray(part.exterior.coords) * scale
                ax.plot(xy[:, 0], xy[:, 1], color=color, lw=line)
        ax.set(xlim=(x0, x1), ylim=(y1, y0), title=f"Tile {rank}")
        ax.axis("off")
        reviews.append(dict(tile=rank, cell_id=info.cell_id[cell], crowding=info.crowding[cell]))
    fig.savefig(OUT / f"rep{rep}_blinded_tiles.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(reviews).to_csv(OUT / f"rep{rep}_tile_key.tsv", sep="\t", index=False)


def analyze(rep):
    scale = json.loads((STAGE / f"liver_rep{rep}_scalefactors_json.json").read_bytes())
    unit, hires = scale["microns_per_pixel"], scale["tissue_hires_scalef"]
    ring_pix = 3 / unit
    img = tifffile.imread(STAGE / f"liver_rep{rep}_highres.tif")
    cells, nuclei, audit = load_masks(rep, unit, img.shape[:2], hires)
    with h5py.File(STAGE / f"liver_rep{rep}_HiVis.h5ad") as data:
        obs = data["obs"]
        spots = data["obsm/spatial"][:]
        for axis, field in enumerate(("pxl_col_in_fullres", "pxl_row_in_fullres")):
            np.testing.assert_allclose(spots[:, axis], column(obs[field]), atol=.02)
        in_tissue = np.asarray(column(obs["in_tissue"]), dtype=float) == 1
        owner, state, ring_owner, overlaps = assign(cells, nuclei, spots, in_tissue, ring_pix)
        classified = owner >= 0
        recorded_in_nucleus = np.asarray(column(obs["InNuc"]), dtype=float) == 1
        recorded_in_cell = np.asarray(column(obs["InCell"]), dtype=float) == 1
        outside = (ring_owner >= 0) & (ring_owner != owner)
        comparable = classified & recorded_in_cell & audit.hep.to_numpy()[owner]
        agreement = np.mean((state[comparable] == 1) == recorded_in_nucleus[comparable])
        if agreement < .80:
            raise ValueError(f"Rep {rep}: archived nucleus membership concordance {agreement:.3f}")
        n_cells = len(cells)
        n_by_cell = np.bincount(owner[state == 1], minlength=n_cells)
        cyt_by_cell = np.bincount(owner[state >= 2], minlength=n_cells)
        ring_by_cell = np.bincount(owner[state == 3], minlength=n_cells)
        fraction_observed = (n_by_cell + cyt_by_cell) * scale["bin_size_um"]**2 / audit.cell_area_um2
        # Use only the shared set of cells with all three compartments sampled.
        audit["matched"] = audit.accepted_geometry & (n_by_cell > 0) & (ring_by_cell > 0) & (cyt_by_cell > ring_by_cell)
        audit["matched"] &= fraction_observed.between(.75, 1.25)
        audit["nuclear_bins"] = n_by_cell
        audit["cytoplasmic_bins"] = cyt_by_cell
        audit["clipped_ring_bins"] = ring_by_cell
        audit["unbounded_ring_bins"] = np.bincount(ring_owner[ring_owner >= 0], minlength=n_cells)
        audit["neighbor_or_unassigned_ring_bins"] = np.bincount(ring_owner[outside], minlength=n_cells)
        audit["cell_area_resampled_fraction"] = fraction_observed
        edge_distance = np.asarray(column(obs["Distance to annotation empty µm"]), dtype=float)
        close_to_edge = classified & np.isfinite(edge_distance) & (np.abs(edge_distance) <= 3)
        edge_mask = np.bincount(owner[close_to_edge], minlength=n_cells) > 0
        audit["near_empty_mask"] = edge_mask
        audit["matched"] &= ~edge_mask
        centers = sh.get_coordinates(sh.centroid(cells))
        nucleus_center = sh.centroid(nuclei)
        have_nuc = ~sh.is_missing(nucleus_center) & ~sh.is_empty(nucleus_center)
        local_centers = sh.get_coordinates(nucleus_center[have_nuc])
        neighbors = np.full(n_cells, np.nan)
        neighbors[have_nuc] = cKDTree(local_centers).query_ball_point(local_centers, 20 / unit,
                                                                    return_length=True) - 1
        audit["nuclear_centroids_within_20um"] = neighbors
        low, high = np.quantile(neighbors[audit.matched], [1/3, 2/3])
        audit["crowding"] = np.select([neighbors <= low, neighbors >= high],
                                      ["least_crowded", "most_crowded"], default="middle")
        zone = np.asarray(column(obs["zone"]), dtype=float)
        valid_zone = classified & (zone >= 1) & (zone <= 6)
        z_counts = np.zeros((n_cells, 6), dtype=np.int32)
        np.add.at(z_counts, (owner[valid_zone], zone[valid_zone].astype(int) - 1), 1)
        majority_zone = z_counts.argmax(axis=1) + 1
        audit["zone"] = np.where(z_counts.sum(axis=1) > 0, majority_zone, 0)
        audit.to_csv(OUT / f"rep{rep}_cells.tsv", sep="\t", index=False)
        checks = dict(
            replicate=rep, mask_class_counts=dict(Counter(audit.cell_class)), n_tissue_bins=int(in_tissue.sum()),
            n_overlap_bins_excluded=overlaps, n_assigned_hepatocyte_bins=int(comparable.sum()),
            agreement_with_published_nuclear_membership=float(agreement), microns_per_pixel=unit,
            n_matched=int(audit.matched.sum()), n_candidate_hepatocytes=int(audit.hep.sum()),
            near_empty_mask=int(np.count_nonzero(audit.accepted_geometry & edge_mask)),
            n_matched_binucleate=int(np.count_nonzero(audit.matched & (audit.cell_class == "Cell-twoNuc"))))
        plot_review(rep, img, hires, cells, nuclei, audit, centers, ring_pix)
        print(checks, flush=True)
        groups = {"all": audit.matched, **{label: audit.matched & (audit.crowding == label)
                                           for label in ("least_crowded", "middle", "most_crowded")},
                  "central": audit.matched & audit.zone.isin([1, 2]),
                  "portal": audit.matched & audit.zone.isin([5, 6]),
                  "binucleate": audit.matched & (audit.cell_class == "Cell-twoNuc"),
                  "mononucleate": audit.matched & (audit.cell_class == "Cell-oneNuc")}
        checks["n_cells_by_stratum"] = {label: int(mask.sum()) for label, mask in groups.items()}
        groups = {label: mask for label, mask in groups.items() if mask.any()}
        masks = []
        for mask in groups.values():
            ok_cell = mask.to_numpy(dtype=bool)
            inner = (owner >= 0) & ok_cell[owner]
            masks.extend((inner & (state == 1), inner & (state >= 2), inner & (state == 3),
                          (ring_owner >= 0) & ok_cell[ring_owner]))
        # Published-style comparison from the deposit's own compartment
        # annotations. Compute the 500 UMI cell filter on the raw bin totals.
        labels = column(obs["Classification"]).astype(str)
        cell_id = column(obs["Cell_ID"]).astype(str)
        cell_codes, names = pd.factorize(cell_id)
        annotated_hep = np.isin(labels, [*HEP_CLASSES, "Cell-noNuc"]) & recorded_in_cell
        umi = np.asarray(column(obs["nUMI"]), dtype=float)
        per_cell = np.bincount(cell_codes[annotated_hep], weights=umi[annotated_hep], minlength=len(names))
        original = annotated_hep & (per_cell[cell_codes] >= 500) & (zone >= 1) & (zone <= 6)
        apicome = np.char.lower(column(obs["apicome"]).astype(str))
        masks.extend((original & (apicome == "nuc"), original & (apicome == "cyto")))
        groups["published_style"] = None
        sums, bins = counts_for_masks(data["X"], masks)
        keys = column(data["var"]["_index"])
        ids = column(data["var"]["gene_ids"])
        tables = []
        for j, (label, match) in enumerate(groups.items()):
            k = 4*j
            if label == "published_style":
                n, c = sums[k:k+2]
                frame = pd.DataFrame(dict(geo_symbol=keys, ensembl=ids, n_nuc=n, n_cyto=c,
                                          bins_n=bins[k], bins_c=bins[k+1],
                                          log2_relative=ratio(n / n.sum(), c / c.sum())))
            else:
                n, c, q, r = sums[k:k+4]
                an, ac, aq, ar = bins[k:k+4] * scale["bin_size_um"]**2
                frame = pd.DataFrame(dict(geo_symbol=keys, ensembl=ids, n_nuc=n, n_cyto=c, n_within_ring=q,
                                          n_unbounded_ring=r, bins_n=bins[k], bins_c=bins[k+1],
                                          bins_within_ring=bins[k+2], bins_unbounded_ring=bins[k+3],
                                          n_cells=int(match.sum()),
                                          log2_whole=ratio(n/an, c/ac), log2_within_ring=ratio(n/an, q/aq),
                                          log2_unbounded_ring=ratio(n/an, r/ar),
                                          log2_relative=ratio(n/n.sum(), c/c.sum())))
            frame["replicate"] = rep
            frame["stratum"] = label
            tables.append(frame)
        result = pd.concat(tables)
        result.to_csv(OUT / f"rep{rep}_binned_gene_counts.tsv.gz", sep="\t", index=False)
        (OUT / f"rep{rep}_geometry.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
        return result


def summarize(result):
    rows = []
    for (rep, label), frame in result.groupby(["replicate", "stratum"]):
        if label == "published_style":
            continue
        for col, count in [("log2_within_ring", "n_within_ring"), ("log2_unbounded_ring", "n_unbounded_ring")]:
            for minimum in (1, 20, 100, 200):
                yes = (frame[["n_nuc", "n_cyto", count]].min(axis=1) >= minimum)
                ok = frame[yes]
                delta = ok[col] - ok.log2_whole
                rows.append(dict(replicate=rep, stratum=label, ring=col, min_umis_each=minimum,
                                 n_genes=len(ok), n_cells=frame.n_cells.iloc[0],
                                 spearman=spearmanr(ok[col], ok.log2_whole).statistic if len(ok) >= 4 else np.nan,
                                 median_signed_log2_error=delta.median(), median_absolute_log2_error=delta.abs().median(),
                                 p90_absolute_log2_error=delta.abs().quantile(.90),
                                 sign_agreement=(np.sign(ok[col]) == np.sign(ok.log2_whole)).mean()))
    pd.DataFrame(rows).to_csv(OUT / "geometry_concordance.tsv", sep="\t", index=False)
    if result.replicate.nunique() == 2:
        held_out(result)
        figure(result)


def figure(result):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained", sharex=True, sharey=True)
    for rep, ax in zip([1, 2], axes):
        frame = result[(result.replicate == rep) & (result.stratum == "all")]
        keep = frame[["n_nuc", "n_cyto", "n_within_ring"]].min(axis=1) >= 20
        data = frame.loc[keep]
        extent = [-2, 2, -.5, .5]
        hexplot = ax.hexbin(data.log2_whole, data.log2_within_ring - data.log2_whole,
                            gridsize=65, bins="log", mincnt=1, cmap="viridis", extent=extent)
        for y, style in [(0, "-"), (-np.log2(1.25), "--"), (np.log2(1.25), "--")]:
            ax.axhline(y, color="#1e293b", lw=.8, ls=style)
        ax.set(xlabel="Whole-cell log₂ nuclear/cytoplasmic density",
               title=f"Mouse {rep} · {len(data):,} genes")
    axes[0].set_ylabel("Clipped-ring minus whole-cell log₂ ratio")
    fig.colorbar(hexplot, ax=axes, label="Genes per hexagon")
    fig.savefig(OUT / "matched_bins_error.png", dpi=180)
    plt.close(fig)


def held_out(result):
    frame = result[result.stratum == "all"]
    one = frame[frame.replicate == 1].set_index("ensembl", verify_integrity=True)
    two = frame[frame.replicate == 2].set_index("ensembl", verify_integrity=True)
    margin = np.log2(1.25)
    rows = []
    for col, count in [("log2_within_ring", "n_within_ring"), ("log2_unbounded_ring", "n_unbounded_ring")]:
        err1 = (one[col] - one.log2_whole).abs()
        err2 = (two[col] - two.log2_whole).abs()
        eligible = one[["n_nuc", "n_cyto", count]].min(axis=1) >= 20
        for rule, keep in [("count_only", eligible), ("count_and_development_error", eligible & (err1 <= margin))]:
            e = err2.reindex(one.index[keep])
            rows.append(dict(ring=col, rule=rule, n_panel=len(one), n_retained=len(e), n_measurable=e.notna().sum(),
                             n_within_margin=(e <= margin).sum(), fraction_measurable=e.notna().mean(),
                             fraction_within_margin_among_measured=(e.dropna() <= margin).mean(),
                             fraction_within_margin_among_retained=(e <= margin).mean(),
                             median_abs_log2_error=e.median(), p90_abs_log2_error=e.quantile(.90)))
    pd.DataFrame(rows).to_csv(OUT / "replicate2_held_out.tsv", sep="\t", index=False)
    geo = pd.read_csv(HERE / "benchmark/gene_concordance.tsv.gz", sep="\t")
    geo = geo[["GSM", "geo_symbol", "geo_ensembl", "geo_log_nc", "fixed_795", "hivis_log2_nc",
               "development", "frozen_qc_pass", "in_hivis_published_fraction_comparison"]]
    original = result[result.stratum == "published_style"].copy()
    original["geo_symbol"] = original.geo_symbol.str.upper()
    geo["geo_symbol"] = geo.geo_symbol.str.upper()
    joined = geo.merge(original, on="geo_symbol", how="left")
    joined = joined[joined.replicate.notna() & (joined.geo_ensembl.isna() | (joined.geo_ensembl == joined.ensembl))]
    joined.to_csv(OUT / "geo_by_hivis_replicate.tsv.gz", sep="\t", index=False)
    records = []
    for (gsm, rep), sample in joined.groupby(["GSM", "replicate"]):
        for subset, sub in [("all", sample), ("fixed_795", sample[sample.fixed_795])]:
            for label, values in [("all_binned_overlaps", sub), ("shared_with_published_hivis", sub[sub.hivis_log2_nc.notna()])]:
                ok = values.dropna(subset=["geo_log_nc", "log2_relative"])
                records.append(dict(GSM=gsm, hivis_replicate=int(rep), gene_set=subset, reference_subset=label,
                                    gene_id_matches=len(values), pairs=len(ok),
                                    spearman=spearmanr(ok.geo_log_nc, ok.log2_relative).statistic,
                                    development=sample.development.iloc[0], frozen_qc_pass=sample.frozen_qc_pass.iloc[0]))
    pd.DataFrame(records).to_csv(OUT / "per_replicate_concordance.tsv", sep="\t", index=False)
    pooled = original.pivot_table(index="geo_symbol", columns="replicate", values="log2_relative")
    published = joined[["geo_symbol", "hivis_log2_nc"]].drop_duplicates().set_index("geo_symbol")
    check = pooled.join(published).dropna()
    check["computed_pooled_log2_nc"] = check[[1, 2]].median(axis=1)
    check.to_csv(OUT / "published_ratio_parity.tsv", sep="\t")
    print("Agreement of pooled rederivation with published HiVis", len(check),
          spearmanr(check.computed_pooled_log2_nc, check.hivis_log2_nc).statistic, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("replicates", type=int, nargs="+", choices=[1, 2])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    summarize(pd.concat([analyze(r) for r in args.replicates]))
