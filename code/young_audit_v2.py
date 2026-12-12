"""Audit of the human young-donor NDR result: code, data or design? Young donors only (blinding R3). No em-dashes.

Usage (from mRNA_Nuclear_Retention):  python code/young_audit_v2.py --raw raw_data --out results/young_dev
 T1 Code check: independent NDR from Xenium's own labels (overlaps_nucleus; ring = outside nucleus and nucleus_distance <= 3 um), same areas.
 T2 QV filter by compartment. T3 absolute densities. T4 within-donor tiles, depth vs NDR (conservative). T5 fixed gene set.
Mutation-probe features are excluded from gene statistics.
"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd
import pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ndr import classify_feature, pooled_ndr

YOUNG = ["SN094", "SN079", "SN059", "SN032", "SN018", "SN046", "SN004", "SN007"]
MUT = ("_p.", "_WT", "_ALT", "CDKN2A_p16")


def is_mut(n):
    return any(m in n for m in MUT)


def raw_counts(xdir, ring_um=3.0):
    pf = pq.ParquetFile(os.path.join(xdir, "transcripts.parquet"))
    need = ["feature_name", "qv", "overlaps_nucleus", "nucleus_distance"]
    miss = [c for c in need if c not in pf.schema_arrow.names]
    if miss:
        return None, miss
    acc = {}
    for b in pf.iter_batches(batch_size=4_000_000, columns=need):
        f = b.column("feature_name")
        if not pa.types.is_dictionary(f.type):
            if pa.types.is_binary(f.type) or pa.types.is_large_binary(f.type):
                f = f.cast(pa.string())
            f = pc.dictionary_encode(f)
        idx = f.indices.fill_null(-1).to_numpy(zero_copy_only=False).astype(np.int64)
        names = [v.decode("utf-8", "replace") if isinstance(v, (bytes, bytearray)) else str(v) for v in f.dictionary.to_pylist()]
        qv = b.column("qv").to_numpy(zero_copy_only=False)
        on = b.column("overlaps_nucleus").to_numpy(zero_copy_only=False).astype(bool)
        nd = b.column("nucleus_distance").to_numpy(zero_copy_only=False).astype(np.float64)
        ok = idx >= 0
        ring = (~on) & (nd <= ring_um)
        q = qv >= 20
        k = len(names)
        mat = np.column_stack([np.bincount(idx[ok & m], minlength=k) for m in (on & q, ring & q, on, ring)])
        for i, nm in enumerate(names):
            acc[nm] = acc.get(nm, 0) + mat[i]
    df = pd.DataFrame.from_dict(acc, orient="index", columns=["nuc_q20", "ring_q20", "nuc_all", "ring_all"])
    df["category"] = [classify_feature(n) for n in df.index]
    df["mut"] = [is_mut(n) for n in df.index]
    return df, []


def med_ndr(n_nuc, n_ring, a_n, a_r, min_n=200):
    tot = n_nuc + n_ring
    m = (tot >= min_n) & (n_ring > 0)
    r = (n_nuc[m] / a_n) / (n_ring[m] / a_r)
    return float(np.median(r)) if m.any() else None, int(m.sum())


def tiles(nuc, tile=500.0, min_nuclei=200):
    tx = np.floor((nuc.x - nuc.x.min()) / tile).astype(int); ty = np.floor((nuc.y - nuc.y.min()) / tile).astype(int)
    g = nuc.assign(t=tx * 100000 + ty).groupby("t").agg(n=("nucleus_id", "size"), an=("nuc_area", "sum"), ar=("ring_area", "sum"),
                                                        gn=("n_gene_nuc", "sum"), gr=("n_gene_ring", "sum"))
    g = g[(g.n >= min_nuclei) & (g.gr > 0)]
    if len(g) < 5:
        return {"n_tiles": int(len(g))}
    ndr = (g.gn / g.an) / (g.gr / g.ar); depth = (g.gn + g.gr) / g.n
    return {"n_tiles": int(len(g)), "spearman_depth_vs_ndr": float(spearmanr(depth, ndr).correlation),
            "tile_ndr_q10_q50_q90": np.percentile(ndr, [10, 50, 90]).round(3).tolist(),
            "tile_depth_q10_q50_q90": np.percentile(depth, [10, 50, 90]).round(1).tolist()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--donors", nargs="+", default=YOUNG)
    a = ap.parse_args()
    bad = [d for d in a.donors if d not in YOUNG]
    if bad:
        raise SystemExit(f"refusing non-young donors {bad} (blinding R3)")
    hcp = os.path.join(a.out, "hepato", "hepato_controls.json")
    hc = json.load(open(hcp)) if os.path.exists(hcp) else {}
    res = {}
    for d in a.donors:
        hits = [p for p in glob.glob(os.path.join(a.raw, f"human_{d}_*")) if os.path.exists(os.path.join(p, "transcripts.parquet"))]
        if len(hits) != 1:
            print(f"[{d}] skip, folders {hits}"); continue
        o = os.path.join(a.out, d, "ndr")
        nuc = pd.read_parquet(os.path.join(o, "nuclei.parquet"))
        a_n, a_r = float(nuc.nuc_area.sum()), float(nuc.ring_area.sum())
        r = {"depth_gene_tx_per_nucleus": float((nuc.n_gene_nuc.sum() + nuc.n_gene_ring.sum()) / len(nuc))}
        cnt = pd.read_parquet(os.path.join(o, "counts.parquet"), columns=["nucleus_id", "feature_name", "category", "n_nuc", "n_ring"])
        cnt["feature_name"] = cnt["feature_name"].astype(str)
        p = pooled_ndr(nuc, cnt); p["feature_name"] = p["feature_name"].astype(str)
        pg = p[(p.category == "gene") & ~p.feature_name.map(is_mut) & (p.n_total >= 200)].set_index("feature_name")
        r["ndrpy_median_gene_ndr_all"] = float(pg.ndr.median()); r["ndrpy_n_genes"] = int(len(pg))
        r["ndrpy_hepato_json_all_median"] = hc.get(d, {}).get("all", {}).get("median_gene_ndr")
        df, miss = raw_counts(hits[0])
        if df is None:
            r["T1_error"] = f"missing columns {miss}"
        else:
            g = df[(df.category == "gene") & ~df.mut]; nc = df[df.category == "negctrl"]
            m1, n1 = med_ndr(g.nuc_q20.values, g.ring_q20.values, a_n, a_r)
            r["T1_xenium_labels_median_gene_ndr"] = m1; r["T1_n_genes"] = n1
            gi = g[(g.nuc_q20 + g.ring_q20 >= 200) & (g.ring_q20 > 0)]
            xr = (gi.nuc_q20 / a_n) / (gi.ring_q20 / a_r)
            common = xr.index.intersection(pg.index)
            if len(common) > 10:
                r["T1_per_gene_spearman_vs_ndrpy"] = float(spearmanr(xr[common], pg.ndr[common]).correlation)
                r["T1_median_log2_ratio_xenium_over_ndrpy"] = float(np.median(np.log2(xr[common] / pg.ndr[common])))
            r["T1_assigned_gene_tx_xenium_nuc_ring"] = [int(g.nuc_q20.sum()), int(g.ring_q20.sum())]
            r["T1_assigned_gene_tx_ndrpy_nuc_ring"] = [int(nuc.n_gene_nuc.sum()), int(nuc.n_gene_ring.sum())]
            r["T2_q20_share_nuc"] = float(g.nuc_q20.sum() / max(g.nuc_all.sum(), 1))
            r["T2_q20_share_ring"] = float(g.ring_q20.sum() / max(g.ring_all.sum(), 1))
            r["T2_median_gene_ndr_no_qv_filter"] = med_ndr(g.nuc_all.values, g.ring_all.values, a_n, a_r)[0]
            r["T3_gene_density_nuc_per_um2"] = float(g.nuc_q20.sum() / a_n)
            r["T3_gene_density_ring_per_um2"] = float(g.ring_q20.sum() / a_r)
            r["T3_negctrl_density_nuc_per_um2"] = float(nc.nuc_q20.sum() / a_n)
            r["T3_negctrl_density_ring_per_um2"] = float(nc.ring_q20.sum() / a_r)
            r["T3_negctrl_over_gene_tx"] = float(nc[["nuc_q20", "ring_q20"]].values.sum() / max(g[["nuc_q20", "ring_q20"]].values.sum(), 1))
        r["T4_tiles"] = tiles(nuc)
        res[d] = r
        print(d, json.dumps(r), flush=True)
        json.dump(res, open(os.path.join(a.out, "young_audit_v2.json"), "w"), indent=1)
    fixed = {}
    for sub in ("all", "hep_strict"):
        ser = {}
        for d in res:
            f = os.path.join(a.out, "hepato", f"{d}_{sub}_gene_ndr.tsv")
            if os.path.exists(f):
                s = pd.read_csv(f, sep="\t", index_col=0).iloc[:, 0]
                ser[d] = s[[not is_mut(str(i)) for i in s.index]]
        mat = pd.DataFrame(ser).dropna()
        if len(mat):
            fixed[sub] = {"n_genes": int(len(mat)), "donor_median": mat.median().round(3).to_dict(),
                          "sd_log_donor_median": float(np.log(mat.median()).std(ddof=1)) if mat.shape[1] > 1 else None}
    dep = {d: v["depth_gene_tx_per_nucleus"] for d, v in res.items()}
    summ = {"T5_fixed_gene_set": fixed}
    if len(dep) > 3 and "hep_strict" in fixed:
        ds = list(dep); summ["spearman_depth_vs_fixedset_hep_strict"] = float(spearmanr([dep[d] for d in ds], [fixed["hep_strict"]["donor_median"][d] for d in ds]).correlation)
    res["_summary"] = summ
    json.dump(res, open(os.path.join(a.out, "young_audit_v2.json"), "w"), indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
