#!/usr/bin/env python
"""Write a copy of a Xenium folder in which a fraction F of the ring transcripts of K random genes
is relocated to uniform random positions inside the nucleus that owns the ring.

Only transcripts.parquet changes (x_location, y_location of moved rows; overlaps_nucleus set to 1,
nucleus_distance set to 0 and cell_id set to the nucleus's cell_id where those columns exist). All other
files are copied (or symlinked when larger than 200 MB). Output transcripts are always parquet.
"""
import argparse
import json
import os
import re
import shutil
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ndr  # noqa: E402


def sample_in_polygons(polys, rng):
    """One uniform random point inside each polygon (rejection sampling in the bounding box)."""
    n = len(polys)
    b = shapely.bounds(polys)
    px = np.empty(n); py = np.empty(n)
    todo = np.arange(n)
    while len(todo):
        u = rng.random(len(todo)); v = rng.random(len(todo))
        x = b[todo, 0] + u * (b[todo, 2] - b[todo, 0])
        y = b[todo, 1] + v * (b[todo, 3] - b[todo, 1])
        ok = shapely.contains_xy(polys[todo], x, y)
        px[todo[ok]] = x[ok]; py[todo[ok]] = y[ok]
        todo = todo[~ok]
    return px, py


def relocate(geom, x, y, eligible, frac, rng):
    """Move a fraction of eligible ring points into their owning nucleus.

    Returns (new_x, new_y, moved_mask, nucleus_index_of_moved).
    """
    x = np.asarray(x, np.float64).copy(); y = np.asarray(y, np.float64).copy()
    moved = np.zeros(len(x), bool)
    cand = np.flatnonzero(eligible)
    nuc_idx = np.full(len(x), -1, np.int32)
    if len(cand) == 0 or frac <= 0:
        return x, y, moved, nuc_idx
    idx, reg = geom.assign(x[cand], y[cand])
    ring = cand[reg == 1]
    ring_idx = idx[reg == 1]
    take = rng.random(len(ring)) < frac
    sel, ni = ring[take], ring_idx[take]
    if len(sel):
        nx, ny = sample_in_polygons(geom.nuc[ni], rng)
        x[sel] = nx; y[sel] = ny
        moved[sel] = True; nuc_idx[sel] = ni
    return x, y, moved, nuc_idx


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--xenium", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fraction", type=float, required=True, help="fraction F of ring transcripts to relocate")
    ap.add_argument("--n-genes", type=int, default=50, help="K random genes")
    ap.add_argument("--gene-regex", default=None, help="restrict the candidate genes to names matching this regex")
    ap.add_argument("--ring-um", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    polys, cell_ids, _ = ndr.build_nuclei(os.path.join(a.xenium, "nucleus_boundaries.parquet"))
    geom = ndr.Geometry(polys, a.ring_um)
    src = os.path.join(a.xenium, "transcripts.parquet")
    pf = pq.ParquetFile(src)
    # choose genes: scan the feature_name column only
    col = pf.read(columns=["feature_name"]).column("feature_name").combine_chunks()
    if not hasattr(col, "dictionary"):
        col = col.dictionary_encode()
    allnames = [ndr._decode(v) for v in col.dictionary.to_pylist()]
    del col
    genes = [g for g in allnames if ndr.classify_feature(g) == "gene"]
    if a.gene_regex:
        genes = [g for g in genes if re.search(a.gene_regex, g)]
    genes = sorted(genes)
    k = min(a.n_genes, len(genes))
    chosen = sorted(rng.choice(genes, size=k, replace=False).tolist())
    chosen_set = set(chosen)
    names = pf.schema_arrow.names
    writer = pq.ParquetWriter(os.path.join(a.out, "transcripts.parquet"), pf.schema_arrow)
    n_moved = 0
    for b in pf.iter_batches(batch_size=1_000_000):
        t = pa.Table.from_batches([b])
        fcol = t.column("feature_name").combine_chunks()
        if not hasattr(fcol, "dictionary"):
            fcol = fcol.dictionary_encode()
        dn = [ndr._decode(v) for v in fcol.dictionary.to_pylist()]
        flag = np.array([d in chosen_set for d in dn])
        li = fcol.indices.fill_null(0).to_numpy(zero_copy_only=False)
        elig = flag[li]
        x = t.column("x_location").to_numpy(zero_copy_only=False)
        y = t.column("y_location").to_numpy(zero_copy_only=False)
        nx, ny, moved, ni = relocate(geom, x, y, elig, a.fraction, rng)
        n_moved += int(moved.sum())
        if moved.any():
            def rep(name, newvals):
                nonlocal t
                if name not in names:
                    return
                old = t.column(name).to_numpy(zero_copy_only=False)
                arr = old.copy()
                arr[moved] = newvals
                t = t.set_column(t.schema.get_field_index(name), t.schema.field(name),
                                 pa.array(arr, type=t.schema.field(name).type))
            rep("x_location", nx[moved]); rep("y_location", ny[moved])
            rep("overlaps_nucleus", 1)
            rep("nucleus_distance", 0.0)
            if "cell_id" in names:
                ctype = t.schema.field("cell_id").type
                old = t.column("cell_id").to_pylist()
                for r, n_ in zip(np.flatnonzero(moved), ni[moved]):
                    old[r] = cell_ids[n_].item() if hasattr(cell_ids[n_], "item") else cell_ids[n_]
                t = t.set_column(t.schema.get_field_index("cell_id"), t.schema.field("cell_id"), pa.array(old, type=ctype))
        writer.write_table(t.cast(pf.schema_arrow))
    writer.close()
    for fn in os.listdir(a.xenium):
        p = os.path.join(a.xenium, fn)
        if fn in ("transcripts.parquet", "transcripts.csv.gz") or not os.path.isfile(p):
            continue
        d = os.path.join(a.out, fn)
        if os.path.exists(d):
            os.remove(d)
        if os.path.getsize(p) > 200e6:
            os.symlink(os.path.abspath(p), d)
        else:
            shutil.copy2(p, d)
    with open(os.path.join(a.out, "spike_in.json"), "w") as fh:
        json.dump(dict(fraction=a.fraction, ring_um=a.ring_um, seed=a.seed, genes=chosen, n_moved=n_moved), fh, indent=1)
    print(f"[spike_in] F={a.fraction}, {len(chosen)} genes, {n_moved} transcripts relocated")


if __name__ == "__main__":
    main()
