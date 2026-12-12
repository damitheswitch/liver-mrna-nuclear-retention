"""Task T2.3 pilot (v2): parenchymal-nucleus restriction as a prespecified sensitivity grid, the T2.4 controls
in each subset, and between-sample agreement. No em-dashes by design.

Usage: python hepato_controls.py --ndr DIR1 [DIR2 ...] --labels A B --out OUTDIR

Why a grid and not one threshold (v1 failed, 24 Nov 2026): in dense liver the 3 um ring of almost every nucleus
touches hepatocyte cytoplasm, so the hepatocyte-marker fraction is unimodal and cannot separate cell types.
Two signals that a ring cannot borrow from neighbours as easily are used instead:
  (1) nuclear area (hepatocyte nuclei are the largest in liver; NPC nuclei are small or elongated), and
  (2) the fraction of non-parenchymal (NPC) marker transcripts in nucleus plus ring (high only near NPCs).
Subsets, each defined by within-sample quantiles fixed here before seeing results:
  all            every nucleus
  big_area       nuc_area >= 67th percentile
  npc_low        npc_frac <= 50th percentile
  hep_strict     big_area AND npc_low                       (pilot primary)
  npc_high       npc_frac >= 90th percentile                (expected NPC-rich comparison group)
A control conclusion is read as robust only if it holds in all, big_area, npc_low and hep_strict.
The JSON is written after each sample, so a later failure cannot lose earlier results.
"""
import argparse, os, sys, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ndr import pooled_ndr

NPC = ["KDR", "STAB2", "CLEC4G", "PECAM1", "PTPRB", "LYVE1", "FCGR2B", "EMCN", "CDH5", "TEK",     # endothelial
       "CLEC4F", "VSIG4", "CD5L", "MARCO", "ADGRE1", "C1QA", "C1QB", "CD68", "CSF1R",              # Kupffer, macrophage
       "PTPRC", "CD3E", "CD79A", "CD19", "NKG7", "LYZ2",                                          # leukocytes
       "DCN", "LRAT", "RELN", "PDGFRB", "DES", "COL1A1", "COL3A1",                                # stellate, fibroblast
       "KRT19", "EPCAM", "SOX9", "KRT7"]                                                         # cholangiocyte
HEP = ["ALB", "APOA1", "APOA2", "APOC3", "APOH", "TTR", "AHSG", "FGA", "FGB", "FGG", "HP", "HPX", "TF",
       "APOB", "BHMT", "C3", "PZP", "CYP2E1", "CYP2F2", "ASS1", "GLUL", "PCK1", "G6PC1", "HAMP"]
POS = ["MALAT1", "NEAT1", "MLXIPL", "NLRP6", "GCK", "GCGR"]
CYT = ["PCK1", "ACTB", "ACLY"]

def controls(nuc, cnt, ids, tag):
    if len(ids) == 0:
        return {"subset": tag, "n_nuclei": 0}, pd.Series(dtype=float)
    p = pooled_ndr(nuc, cnt, nucleus_ids=ids)
    p["feature_name"] = p["feature_name"].astype(str)
    sub = nuc[nuc.nucleus_id.isin(ids)]
    a_n, a_r = float(sub.nuc_area.sum()), float(sub.ring_area.sum())
    g = p[p.category == "gene"]; ok = g[g.n_total >= 200]
    med = float(np.median(ok.ndr)) if len(ok) else float("nan")
    r = {"subset": tag, "n_nuclei": int(len(sub)), "median_nuc_area_um2": float(sub.nuc_area.median()),
         "median_ring_area_um2": float(sub.ring_area.median()), "n_genes_ge200": int(len(ok)), "median_gene_ndr": med,
         "all_gene_density_ratio": float((g.n_nuc.sum() / a_n) / max(g.n_ring.sum() / a_r, 1e-12))}
    for cat in ("blank", "negctrl"):
        s = p[p.category == cat]
        if len(s) and s.n_ring.sum() > 0:
            r[f"{cat}_ndr"] = float((s.n_nuc.sum() / a_n) / (s.n_ring.sum() / a_r)); r[f"{cat}_n"] = int(s.n_total.sum())
            r[f"{cat}_over_median_gene"] = r[f"{cat}_ndr"] / med
    up = p.feature_name.str.upper()
    for x in POS + CYT:
        row = p[up == x]
        if len(row):
            r[f"gene_{x}"] = {"ndr": round(float(row.ndr.iloc[0]), 4), "n": int(row.n_total.iloc[0]),
                              "ratio_to_median": round(float(row.ndr.iloc[0] / med), 4)}
    if len(ok):
        r["ndr_quantiles"] = ok.ndr.quantile([.05, .25, .5, .75, .95]).round(3).to_dict()
        r["top10"] = [[a, round(b, 3), int(c)] for a, b, c in ok.sort_values("ndr", ascending=False).head(10)[["feature_name", "ndr", "n_total"]].values.tolist()]
        r["bottom10"] = [[a, round(b, 3), int(c)] for a, b, c in ok.sort_values("ndr").head(10)[["feature_name", "ndr", "n_total"]].values.tolist()]
    s = ok.set_index("feature_name").ndr; s.index = s.index.astype(str)
    return r, s

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ndr", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    jpath = os.path.join(a.out, "hepato_controls.json")
    summary, series = {}, {}
    for d, lab in zip(a.ndr, a.labels):
        nuc = pd.read_parquet(os.path.join(d, "nuclei.parquet"))
        cnt = pd.read_parquet(os.path.join(d, "counts.parquet"), columns=["nucleus_id", "feature_name", "category", "n_nuc", "n_ring"])
        cnt["feature_name"] = cnt["feature_name"].astype(str)
        g = cnt[cnt.category == "gene"].copy()
        g["tot"] = g.n_nuc + g.n_ring
        up = g.feature_name.str.upper()
        per = g.groupby("nucleus_id").tot.sum().rename("total").to_frame()
        per["npc"] = g[up.isin(NPC)].groupby("nucleus_id").tot.sum()
        per["hep"] = g[up.isin(HEP)].groupby("nucleus_id").tot.sum()
        per = per.fillna(0)
        per["npc_frac"] = per.npc / per.total.clip(lower=1); per["hep_frac"] = per.hep / per.total.clip(lower=1)
        per = per.join(nuc.set_index("nucleus_id")[["nuc_area"]], how="left")
        q_area = float(per.nuc_area.quantile(0.67)); q_npc50 = float(per.npc_frac.quantile(0.50)); q_npc90 = float(per.npc_frac.quantile(0.90))
        sets = {"all": per.index,
                "big_area": per.index[per.nuc_area >= q_area],
                "npc_low": per.index[per.npc_frac <= q_npc50],
                "hep_strict": per.index[(per.nuc_area >= q_area) & (per.npc_frac <= q_npc50)],
                "npc_high": per.index[per.npc_frac >= q_npc90]}
        tert = pd.qcut(per.nuc_area, 3, labels=["low", "mid", "high"])
        info = {"npc_markers_found": sorted(set(g.feature_name[up.isin(NPC)])),
                "hep_markers_found": sorted(set(g.feature_name[up.isin(HEP)])),
                "cutoffs": {"area_q67_um2": q_area, "npc_frac_q50": q_npc50, "npc_frac_q90": q_npc90},
                "npc_frac_quantiles": per.npc_frac.quantile([.05, .25, .5, .75, .9, .95, .99]).round(4).to_dict(),
                "area_quantiles": per.nuc_area.quantile([.05, .25, .5, .75, .9, .95]).round(1).to_dict(),
                "npc_frac_by_area_tertile": per.groupby(tert, observed=True).npc_frac.median().round(4).to_dict(),
                "hep_frac_by_area_tertile": per.groupby(tert, observed=True).hep_frac.median().round(4).to_dict()}
        summary[lab] = {"info": info}
        for name, ids in sets.items():
            r, s = controls(nuc, cnt, ids, name)
            summary[lab][name] = r; series[(lab, name)] = s
            s.rename("ndr").to_csv(os.path.join(a.out, f"{lab}_{name}_gene_ndr.tsv"), sep="\t")
            print(f"[{lab}:{name}] n={r.get('n_nuclei')} genes200={r.get('n_genes_ge200')} blank={r.get('blank_ndr')} "
                  f"med={r.get('median_gene_ndr')} NEAT1x={r.get('gene_NEAT1', {}).get('ratio_to_median')}", flush=True)
        json.dump(summary, open(jpath, "w"), indent=1, default=str)
    labs = list(dict.fromkeys(l for l, _ in series))
    if len(labs) >= 2:
        bs = {}
        for name in ("all", "big_area", "npc_low", "hep_strict", "npc_high"):
            x, y = series.get((labs[0], name)), series.get((labs[1], name))
            if x is None or y is None:
                continue
            common = x.index.intersection(y.index)
            bs[name] = {"n_genes": int(len(common)),
                        "spearman": float(spearmanr(x[common], y[common]).correlation) if len(common) > 10 else None,
                        "median_log2_ratio": float(np.median(np.log2(x[common] / y[common]))) if len(common) else None}
        # within-sample: does restriction change the gene ranking? (hep_strict vs npc_high, sample 1)
        for lab in labs:
            x, y = series.get((lab, "hep_strict")), series.get((lab, "npc_high"))
            if x is not None and y is not None:
                c = x.index.intersection(y.index)
                bs[f"{lab}_hep_strict_vs_npc_high"] = {"n_genes": int(len(c)),
                    "spearman": float(spearmanr(x[c], y[c]).correlation) if len(c) > 10 else None}
        summary["between_sample"] = {"pair": labs[:2], **bs}
        json.dump(summary, open(jpath, "w"), indent=1, default=str)
    print(json.dumps(summary.get("between_sample", {}), indent=1))

if __name__ == "__main__":
    main()
