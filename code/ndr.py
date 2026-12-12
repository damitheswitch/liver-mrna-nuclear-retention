#!/usr/bin/env python
"""Per-nucleus, per-gene nuclear density ratio (NDR) from 10x Xenium outputs.

NDR(nucleus i, gene g) = (n_nuc / nuclear area) / (n_ring / ring area), where the ring is the band of
width --ring-um outside the nucleus, minus every other nucleus. Where rings of neighbouring nuclei
overlap, the overlap is split by nearest nucleus boundary (a Voronoi split of the boundaries), and
transcripts are assigned with the same rule, so areas and counts use the same partition.

Outputs in --out: nuclei.parquet, counts.parquet, run_info.json.
Library functions: Geometry, pooled_ndr, global_index.
"""
import argparse
import json
import os
import platform
try:
    import resource  # Unix only; used for the peak-RSS line
except ImportError:  # Windows
    resource = None
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import shapely
from shapely import STRtree

CONTROL_PREFIXES = (
    ("BLANK_", "blank"),
    ("UnassignedCodeword", "blank"),
    ("DeprecatedCodeword", "blank"),
    ("NegControlProbe_", "negctrl"),
    ("NegControlCodeword_", "negctrl"),
    ("Intergenic", "negctrl"),
)
EXPECTED_TX_COLS = ["transcript_id", "cell_id", "overlaps_nucleus", "feature_name", "x_location",
                    "y_location", "z_location", "qv", "nucleus_distance", "codeword_category", "is_gene"]
LABEL_COLS = ("label_id", "nucleus_id", "polygon_id")


def classify_feature(name):
    for p, cat in CONTROL_PREFIXES:
        if name.startswith(p):
            return cat
    return "gene"


# ----------------------------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------------------------
class Geometry:
    """Nuclei, rings and point assignment. All operations are vectorised shapely 2 calls."""

    def __init__(self, nuc, ring_um, verbose=True):
        self.nuc = np.asarray(nuc, dtype=object)
        self.ring_um = float(ring_um)
        self.buf = shapely.buffer(self.nuc, self.ring_um)
        self.ring_raw = self._make_rings()
        self.ring, self.n_split = self._split_overlaps()
        self.nuc_area = shapely.area(self.nuc)
        self.ring_area = shapely.area(self.ring)
        self.tree_nuc = STRtree(self.nuc)
        self.tree_ring = STRtree(self.ring_raw)
        if verbose:
            print(f"[geometry] {len(self.nuc)} nuclei, {self.n_split} rings needed an overlap split", flush=True)

    def _make_rings(self):
        nuc = self.nuc
        ring = shapely.difference(self.buf, nuc)
        i, j = STRtree(nuc).query(self.buf, predicate="intersects")
        m = i != j
        i, j = i[m], j[m]
        if len(i):
            o = np.argsort(i, kind="stable")
            i, j = i[o], j[o]
            rank = np.arange(len(i)) - np.searchsorted(i, i)
            for r in range(int(rank.max()) + 1):
                s = rank == r
                ii = i[s]
                ring[ii] = shapely.difference(ring[ii], nuc[j[s]])
        return ring

    def _split_overlaps(self, seg=0.5):
        ring = self.ring_raw.copy()
        i, j = STRtree(self.ring_raw).query(self.ring_raw, predicate="intersects")
        m = i != j
        i, j = i[m], j[m]
        if not len(i):
            return ring, 0
        a = shapely.area(shapely.intersection(self.ring_raw[i], self.ring_raw[j]))
        m = a > 1e-9
        i, j = i[m], j[m]
        if not len(i):
            return ring, 0
        o = np.argsort(i, kind="stable")
        i, j = i[o], j[o]
        uniq, start = np.unique(i, return_index=True)
        end = np.r_[start[1:], len(i)]
        for u, s, e in zip(uniq, start, end):
            members = np.r_[u, j[s:e]]
            dens = shapely.segmentize(self.nuc[members], seg)
            coords, ix = shapely.get_coordinates(dens, return_index=True)
            lab = members[ix]
            pts = shapely.points(coords)
            env = shapely.envelope(shapely.union_all(self.buf[members]))
            vor = shapely.voronoi_polygons(shapely.multipoints(coords), extend_to=shapely.buffer(env, 5.0))
            cells = shapely.get_parts(vor)
            ci, pj = STRtree(pts).query(cells, predicate="contains")
            own = cells[ci[lab[pj] == u]]
            if len(own) == 0:
                continue
            try:
                own_u = shapely.union_all(own)
            except shapely.errors.GEOSException:
                own_u = shapely.union_all(shapely.buffer(own, 1e-7))
            ring[u] = shapely.intersection(self.ring_raw[u], own_u)
        return ring, len(uniq)

    def assign(self, x, y):
        """Return (nucleus index or -1, region 0=nucleus 1=ring or -1) per point."""
        n = len(x)
        idx = np.full(n, -1, np.int32)
        reg = np.full(n, -1, np.int8)
        if n == 0:
            return idx, reg
        pts = shapely.points(np.asarray(x, np.float64), np.asarray(y, np.float64))
        pi, nj = self.tree_nuc.query(pts, predicate="within")
        if len(pi):
            u, first = np.unique(pi, return_index=True)
            idx[u] = nj[first]
            reg[u] = 0
        rem = np.flatnonzero(reg < 0)
        if len(rem):
            pi, rj = self.tree_ring.query(pts[rem], predicate="intersects")
            if len(pi):
                pidx = rem[pi]
                d = shapely.distance(pts[pidx], self.nuc[rj])
                o = np.lexsort((d, pi))
                ps = pi[o]
                first = np.r_[True, ps[1:] != ps[:-1]]
                sel = o[first]
                idx[pidx[sel]] = rj[sel]
                reg[pidx[sel]] = 1
        return idx, reg


def build_nuclei(path):
    """Read nucleus_boundaries.parquet. Returns (polygons, cell_id array, info dict)."""
    t = pq.read_table(path)
    cols = t.schema.names
    need = [c for c in ("cell_id", "vertex_x", "vertex_y") if c not in cols]
    if need:
        raise SystemExit(f"nucleus_boundaries missing columns {need}; found {cols}")
    df = t.to_pandas()
    label = next((c for c in LABEL_COLS if c in cols), None)
    key = df["cell_id"].astype(str) if label is None else df["cell_id"].astype(str) + "|" + df[label].astype(str)
    code, uniq = pd.factorize(key, sort=False)
    order = np.argsort(code, kind="stable")
    code = code[order]
    xy = df[["vertex_x", "vertex_y"]].to_numpy(np.float64)[order]
    cell = df["cell_id"].to_numpy()[order]
    nverts = np.bincount(code, minlength=len(uniq))
    good = nverts >= 3
    keepv = good[code]
    code2 = np.cumsum(good) - 1
    rings = shapely.linearrings(xy[keepv], indices=code2[code[keepv]])
    polys = shapely.polygons(rings)
    first_row = np.searchsorted(code, np.arange(len(uniq)))
    cell_ids = cell[first_row][good]
    bad = ~shapely.is_valid(polys)
    n_invalid = int(bad.sum())
    if n_invalid:
        polys[bad] = shapely.buffer(polys[bad], 0)
    ok = (~shapely.is_empty(polys)) & (shapely.area(polys) > 0) & (shapely.get_type_id(polys) == 3)
    n_dropped = int((~ok).sum()) + int((~good).sum())
    polys = polys[ok]
    cell_ids = cell_ids[ok]
    info = dict(label_column=label, n_polygons=int(len(polys)), n_invalid_fixed=n_invalid, n_dropped=n_dropped)
    return polys, cell_ids, info


# ----------------------------------------------------------------------------------------------
# Transcript reading (streaming)
# ----------------------------------------------------------------------------------------------
def _decode(v):
    return v.decode("utf-8", "replace") if isinstance(v, (bytes, bytearray)) else str(v)


def iter_transcripts(xdir, qv_min):
    """Yield (x, y, z or None, feature_name_array) for transcripts passing qv; plus a column report.

    Returns a generator; the first item yielded is the dict report.
    """
    pq_path = os.path.join(xdir, "transcripts.parquet")
    csv_path = os.path.join(xdir, "transcripts.csv.gz")
    if os.path.exists(pq_path):
        pf = pq.ParquetFile(pq_path)
        found = pf.schema_arrow.names
        fmt = "parquet"
        total = pf.metadata.num_rows
    elif os.path.exists(csv_path):
        found = list(pd.read_csv(csv_path, nrows=0).columns)
        fmt = "csv.gz"
        total = None
    else:
        raise SystemExit(f"no transcripts.parquet or transcripts.csv.gz in {xdir}")
    missing = [c for c in EXPECTED_TX_COLS if c not in found]
    report = dict(format=fmt, columns_found=list(found), columns_missing=missing, total_rows=total)
    for c in ("feature_name", "x_location", "y_location"):
        if c not in found:
            raise SystemExit(f"required column {c} missing; found {found}")
    print(f"[transcripts] {fmt}; missing optional/expected columns: {missing}", flush=True)
    yield report
    use = [c for c in ("feature_name", "x_location", "y_location", "z_location", "qv") if c in found]
    if "qv" not in found:
        print("[transcripts] WARNING no qv column: qv filter NOT applied", flush=True)
    if fmt == "parquet":
        for b in pf.iter_batches(batch_size=2_000_000, columns=use):
            n_in = b.num_rows
            x = b.column("x_location").to_numpy(zero_copy_only=False).astype(np.float32)
            y = b.column("y_location").to_numpy(zero_copy_only=False).astype(np.float32)
            z = b.column("z_location").to_numpy(zero_copy_only=False).astype(np.float32) if "z_location" in use else None
            qv = b.column("qv").to_numpy(zero_copy_only=False) if "qv" in use else None
            fcol = b.column("feature_name")
            if not pa.types.is_dictionary(fcol.type):
                if pa.types.is_binary(fcol.type) or pa.types.is_large_binary(fcol.type):
                    fcol = fcol.cast(pa.string())
                fcol = pc.dictionary_encode(fcol)
            fid_local = fcol.indices.fill_null(-1).to_numpy(zero_copy_only=False).astype(np.int64)
            names = [_decode(v) for v in fcol.dictionary.to_pylist()]
            yield n_in, x, y, z, qv, fid_local, names
    else:
        for ch in pd.read_csv(csv_path, usecols=use, chunksize=2_000_000):
            fid_local, uniq = pd.factorize(ch["feature_name"].map(_decode))
            yield (len(ch), ch["x_location"].to_numpy(np.float32), ch["y_location"].to_numpy(np.float32),
                   ch["z_location"].to_numpy(np.float32) if "z_location" in use else None,
                   ch["qv"].to_numpy() if "qv" in use else None, fid_local.astype(np.int64), list(uniq))


# ----------------------------------------------------------------------------------------------
# Pooled statistics
# ----------------------------------------------------------------------------------------------
def pooled_ndr(nuclei, counts, nucleus_ids=None):
    """Pooled NDR per feature: (sum n_nuc / sum nuc_area) / (sum n_ring / sum ring_area).

    nuclei: DataFrame with nucleus_id, nuc_area, ring_area. counts: long DataFrame (nucleus_id,
    feature_name, category, n_nuc, n_ring). nucleus_ids: optional subset (e.g. hepatocytes). Areas are
    summed over all selected nuclei, including those with zero counts for a gene.
    """
    if nucleus_ids is not None:
        ids = np.asarray(list(nucleus_ids))
        nuclei = nuclei[nuclei["nucleus_id"].isin(ids)]
        counts = counts[counts["nucleus_id"].isin(ids)]
    a_n = float(nuclei["nuc_area"].sum())
    a_r = float(nuclei["ring_area"].sum())
    g = counts.groupby(["feature_name", "category"], observed=True)[["n_nuc", "n_ring"]].sum().reset_index()
    g["nuc_area"] = a_n
    g["ring_area"] = a_r
    with np.errstate(divide="ignore", invalid="ignore"):
        g["ndr"] = (g["n_nuc"] / a_n) / (g["n_ring"] / a_r)
    g.loc[g["n_ring"] == 0, "ndr"] = np.nan
    g["n_total"] = g["n_nuc"] + g["n_ring"]
    return g


def global_index(pooled, min_counts=200, category="gene", genes=None):
    """Per-sample index: median over genes (n_nuc + n_ring >= min_counts) of log(pooled NDR)."""
    p = pooled[pooled["category"] == category]
    if genes is not None:
        p = p[p["feature_name"].isin(list(genes))]
    p = p[(p["n_total"] >= min_counts) & np.isfinite(p["ndr"]) & (p["ndr"] > 0)]
    if len(p) == 0:
        return float("nan"), 0
    return float(np.median(np.log(p["ndr"]))), int(len(p))


# ----------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------
def run(xdir, out, ring_um=3.0, qv_min=20.0, tile_um=500.0, sample_id=None):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    sample_id = sample_id or os.path.basename(os.path.normpath(xdir))
    polys, cell_ids, ninfo = build_nuclei(os.path.join(xdir, "nucleus_boundaries.parquet"))
    print(f"[nuclei] {ninfo}", flush=True)
    geom = Geometry(polys, ring_um)
    n_nuc = len(polys)
    cen = shapely.centroid(polys)
    cx, cy = shapely.get_x(cen), shapely.get_y(cen)

    # pass 1: read, filter, store compact arrays
    names, name_id = [], {}
    X, Y, Z, F = [], [], [], []
    n_read = n_pass = 0
    gen = iter_transcripts(xdir, qv_min)
    report = next(gen)
    has_z = "z_location" in report["columns_found"]
    for n_in, x, y, z, qv, fl, nm in gen:
        n_read += n_in
        loc2glob = np.empty(len(nm), np.int32)
        for k, s in enumerate(nm):
            if s not in name_id:
                name_id[s] = len(names)
                names.append(s)
            loc2glob[k] = name_id[s]
        keep = fl >= 0
        if qv is not None:
            keep &= qv >= qv_min
        n_pass += int(keep.sum())
        X.append(x[keep]); Y.append(y[keep])
        if has_z:
            Z.append(z[keep])
        F.append(loc2glob[fl[keep]])
    x = np.concatenate(X); y = np.concatenate(Y); f = np.concatenate(F)
    z = np.concatenate(Z) if has_z else None
    del X, Y, Z, F
    print(f"[transcripts] read {n_read}, pass qv>={qv_min}: {n_pass}", flush=True)
    cat_names = np.array([classify_feature(s) for s in names])
    is_gene_f = cat_names == "gene"
    nF = len(names)

    # pass 2: tiles
    x0, y0 = float(np.min(shapely.bounds(polys)[:, 0])), float(np.min(shapely.bounds(polys)[:, 1]))
    tx = np.floor((x - x0) / tile_um).astype(np.int64)
    ty = np.floor((y - y0) / tile_um).astype(np.int64)
    tx -= tx.min(); ty -= ty.min()
    tid = tx * (ty.max() + 1) + ty
    del tx, ty
    order = np.argsort(tid, kind="stable")
    tid = tid[order]
    bounds = np.flatnonzero(np.r_[True, tid[1:] != tid[:-1], True])
    del tid
    parts, zparts = [], []
    n_nuc_assigned = n_ring_assigned = 0
    for a, b in zip(bounds[:-1], bounds[1:]):
        sel = order[a:b]
        for s in range(0, len(sel), 2_000_000):
            ss = sel[s:s + 2_000_000]
            idx, reg = geom.assign(x[ss], y[ss])
            m = reg >= 0
            if not m.any():
                continue
            ni, fi, ri = idx[m].astype(np.int64), f[ss][m].astype(np.int64), reg[m].astype(np.int64)
            n_nuc_assigned += int((ri == 0).sum()); n_ring_assigned += int((ri == 1).sum())
            u, c = np.unique((ni * nF + fi) * 2 + ri, return_counts=True)
            parts.append(np.column_stack([u, c]))
            if has_z:
                g = is_gene_f[fi]
                zparts.append(np.column_stack([ni[g], ri[g], z[ss][m][g]]).astype(np.float64))
    allp = np.concatenate(parts) if parts else np.zeros((0, 2), np.int64)
    d = pd.DataFrame({"k": allp[:, 0], "c": allp[:, 1]}).groupby("k")["c"].sum()
    k = d.index.to_numpy()
    ri, rest = k % 2, k // 2
    cdf = pd.DataFrame({"nucleus_id": (rest // nF).astype(np.int32), "fid": (rest % nF).astype(np.int32),
                        "ri": ri, "c": d.to_numpy()})
    cdf["n_nuc"] = np.where(cdf.ri == 0, cdf.c, 0)
    cdf["n_ring"] = np.where(cdf.ri == 1, cdf.c, 0)
    counts = cdf.groupby(["nucleus_id", "fid"], as_index=False)[["n_nuc", "n_ring"]].sum()
    counts["feature_name"] = pd.Categorical.from_codes(counts["fid"].to_numpy(), categories=names)
    counts["category"] = pd.Categorical(cat_names[counts["fid"].to_numpy()], categories=["gene", "blank", "negctrl"])
    counts = counts[["nucleus_id", "feature_name", "category", "n_nuc", "n_ring"]]
    counts["n_nuc"] = counts["n_nuc"].astype(np.int32); counts["n_ring"] = counts["n_ring"].astype(np.int32)

    nuclei = pd.DataFrame({"nucleus_id": np.arange(n_nuc, dtype=np.int32), "cell_id": cell_ids,
                           "sample_id": sample_id, "x": cx, "y": cy, "nuc_area": geom.nuc_area,
                           "ring_area": geom.ring_area, "ring_area_raw": shapely.area(geom.ring_raw)})
    cg = counts[counts["category"] == "gene"]
    cc = counts[counts["category"] != "gene"]
    for nm, cdf2, col in (("n_gene_nuc", cg, "n_nuc"), ("n_gene_ring", cg, "n_ring"),
                          ("n_ctrl_nuc", cc, "n_nuc"), ("n_ctrl_ring", cc, "n_ring")):
        nuclei[nm] = np.bincount(cdf2["nucleus_id"].to_numpy(), weights=cdf2[col].to_numpy(), minlength=n_nuc).astype(np.int64)
    if has_z and zparts:
        zz = pd.DataFrame(np.concatenate(zparts), columns=["n", "r", "z"])
        nuclei["z_median"] = zz.groupby("n")["z"].median().reindex(range(n_nuc)).to_numpy()
        nuclei["z_median_nuc"] = zz[zz.r == 0].groupby("n")["z"].median().reindex(range(n_nuc)).to_numpy()
    else:
        nuclei["z_median"] = np.nan; nuclei["z_median_nuc"] = np.nan
    nuclei.to_parquet(os.path.join(out, "nuclei.parquet"), index=False)
    counts.to_parquet(os.path.join(out, "counts.parquet"), index=False)
    info = dict(
        sample_id=sample_id, xenium_dir=os.path.abspath(xdir),
        parameters=dict(ring_um=ring_um, qv_min=qv_min, tile_um=tile_um),
        versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                      pyarrow=pa.__version__, shapely=shapely.__version__, geos=shapely.geos_version_string),
        transcripts=report, nuclei=ninfo, n_rings_split=int(geom.n_split),
        n_transcripts_read=int(n_read), n_transcripts_pass_qv=int(n_pass),
        n_assigned_nucleus=n_nuc_assigned, n_assigned_ring=n_ring_assigned,
        n_nuclei=int(n_nuc), n_features=int(nF), n_counts_rows=int(len(counts)),
        n_tiles=int(len(bounds) - 1), runtime_s=round(time.time() - t0, 1),
        peak_rss_gb=(round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2) if resource else None),
    )
    with open(os.path.join(out, "run_info.json"), "w") as fh:
        json.dump(info, fh, indent=2, default=str)
    print(f"[done] {info['runtime_s']} s, peak RSS {info['peak_rss_gb']} GB", flush=True)
    return nuclei, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--xenium", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ring-um", type=float, default=3.0)
    ap.add_argument("--qv-min", type=float, default=20.0)
    ap.add_argument("--tile-um", type=float, default=500.0)
    ap.add_argument("--sample-id", default=None)
    a = ap.parse_args()
    run(a.xenium, a.out, a.ring_um, a.qv_min, a.tile_um, a.sample_id)


if __name__ == "__main__":
    main()
