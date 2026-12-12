"""Disk-backed NDR execution for large Xenium sections."""

import argparse
import json
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import shapely

from ndr import Geometry, build_nuclei, classify_feature, iter_transcripts, resource


def run(raw, out, sample, shard_size=2048):
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    polys, cell_ids, nuclear_info = build_nuclei(raw / "nucleus_boundaries.parquet")
    print(f"[nuclei] {nuclear_info}", flush=True)
    geometry = Geometry(polys, 3.0)
    centroids = shapely.centroid(polys)
    nuclei = pd.DataFrame({
        "nucleus_id": np.arange(len(polys), dtype=np.int32), "cell_id": cell_ids,
        "sample_id": sample, "x": shapely.get_x(centroids), "y": shapely.get_y(centroids),
        "nuc_area": geometry.nuc_area, "ring_area": geometry.ring_area,
        "ring_area_raw": shapely.area(geometry.ring_raw),
    })
    batches = iter_transcripts(raw, 20.0)
    report = next(batches)
    has_z = "z_location" in report["columns_found"]
    record_type = np.dtype([("key", "<u8"), ("z", "<f4")])
    feature_ids = {}
    n_rings_split = geometry.n_split
    n_read = n_pass = 0
    assigned = np.zeros(2, dtype=np.int64)
    count_rows = 0
    with tempfile.TemporaryDirectory(prefix="ndr-shards-", dir=raw.parent) as scratch:
        scratch = Path(scratch)
        for number, (size, x, y, z, qv, features, local_names) in enumerate(batches, 1):
            n_read += size
            remap = np.array([feature_ids.setdefault(name, len(feature_ids)) for name in local_names])
            keep = features >= 0
            if qv is not None:
                keep &= qv >= 20.0
            n_pass += int(keep.sum())
            idx, region = geometry.assign(x[keep], y[keep])
            found = region >= 0
            idx, region = idx[found], region[found]
            assigned += np.bincount(region, minlength=2)
            records = np.empty(len(idx), dtype=record_type)
            # High 32 bits identify the nucleus; low bits identify feature and region.
            records["key"] = ((idx.astype(np.uint64) << 32)
                              | (remap[features[keep][found]].astype(np.uint64) << 1)
                              | region.astype(np.uint64))
            if has_z:
                records["z"] = z[keep][found]
            else:
                records["z"] = np.nan
            shards = idx // shard_size
            order = np.argsort(shards, kind="stable")
            for shard in np.unique(shards):
                first, last = np.searchsorted(shards, [shard, shard + 1], sorter=order)
                with (scratch / str(shard)).open("ab") as handle:
                    records[order[first:last]].tofile(handle)
            if number % 10 == 0:
                print(f"[transcripts] read {n_read:,}, passing QV {n_pass:,}", flush=True)
        del batches, geometry
        print(f"[aggregate] {n_read:,} transcripts read, {n_pass:,} passed QV", flush=True)
        names = list(feature_ids)
        categories = ["gene", "blank", "negctrl"]
        feature_categories = np.array([categories.index(classify_feature(name)) for name in names], dtype=np.int8)
        totals = np.zeros((4, len(nuclei)), dtype=np.int64)
        z_all = np.full(len(nuclei), np.nan)
        z_nuc = z_all.copy()
        schema = pa.schema([
            ("nucleus_id", pa.int32()), ("feature_name", pa.dictionary(pa.int32(), pa.string())),
            ("category", pa.dictionary(pa.int8(), pa.string())),
            ("n_nuc", pa.int32()), ("n_ring", pa.int32()),
        ])
        with pq.ParquetWriter(out / "counts.parquet", schema) as writer:
            for path in sorted(scratch.iterdir(), key=lambda item: int(item.name)):
                records = np.fromfile(path, dtype=record_type)
                key, frequency = np.unique(records["key"], return_counts=True)
                pair, inverse = np.unique(key >> 1, return_inverse=True)
                is_nuc = (key & 1) == 0
                n_nuc = np.zeros(len(pair), dtype=np.int32)
                n_ring = n_nuc.copy()
                n_nuc[inverse[is_nuc]] = frequency[is_nuc]
                n_ring[inverse[~is_nuc]] = frequency[~is_nuc]
                idx = (pair >> 31).astype(np.int32)
                fid = (pair & 0x7fffffff).astype(np.int32)
                cat = feature_categories[fid]
                writer.write_table(pa.Table.from_arrays([
                    pa.array(idx), pa.DictionaryArray.from_arrays(pa.array(fid), pa.array(names)),
                    pa.DictionaryArray.from_arrays(pa.array(cat, type=pa.int8()), pa.array(categories)),
                    pa.array(n_nuc), pa.array(n_ring),
                ], schema=schema))
                gene = cat == 0
                for row, mask, values in ((0, gene, n_nuc), (1, gene, n_ring),
                                          (2, ~gene, n_nuc), (3, ~gene, n_ring)):
                    np.add.at(totals[row], idx[mask], values[mask])
                if has_z:
                    raw_key = records["key"]
                    gene = feature_categories[((raw_key & 0xffffffff) >> 1).astype(np.int32)] == 0
                    frame = pd.DataFrame({
                        "n": (raw_key[gene] >> 32).astype(np.int32),
                        "region": raw_key[gene] & 1, "z": records["z"][gene].astype(np.float64),
                    })
                    median = frame.groupby("n").z.median()
                    z_all[median.index] = median
                    median = frame[frame.region == 0].groupby("n").z.median()
                    z_nuc[median.index] = median
                count_rows += len(pair)
                path.unlink()
    for name, values in zip(("n_gene_nuc", "n_gene_ring", "n_ctrl_nuc", "n_ctrl_ring"), totals):
        nuclei[name] = values
    nuclei["z_median"] = z_all
    nuclei["z_median_nuc"] = z_nuc
    nuclei.to_parquet(out / "nuclei.parquet", index=False)
    info = dict(
        sample_id=sample, xenium_dir=str(raw.resolve()),
        parameters=dict(ring_um=3.0, qv_min=20.0, nuclei_per_shard=shard_size),
        versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                      pyarrow=pa.__version__, shapely=shapely.__version__, geos=shapely.geos_version_string),
        transcripts=report, nuclei=nuclear_info, n_rings_split=int(n_rings_split),
        n_transcripts_read=n_read, n_transcripts_pass_qv=n_pass,
        n_assigned_nucleus=int(assigned[0]), n_assigned_ring=int(assigned[1]),
        n_nuclei=len(nuclei), n_features=len(names), n_counts_rows=count_rows,
        runtime_s=round(time.monotonic() - start, 1),
        peak_rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2) if resource else None,
    )
    (out / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"[done] {info['runtime_s']} s, peak RSS {info['peak_rss_gb']} GB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xenium", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sample-id", required=True)
    args = parser.parse_args()
    run(args.xenium, args.out, args.sample_id)
