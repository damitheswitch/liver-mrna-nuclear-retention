"""Gate controls (task T2.4) for one ndr.py output folder. No em-dashes by design.
Usage: python pilot_controls.py --ndr OUTDIR [--label NAME]
Writes OUTDIR/gene_ndr.tsv and OUTDIR/controls.json and prints the json.
Note: all nuclei are pooled here (no hepatocyte filter); hepatocyte calling is task T2.3.
"""
import argparse, os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ndr import pooled_ndr

POS = ["MALAT1", "NEAT1", "MLXIPL", "NLRP6", "GCK", "GCGR"]
CYT = ["PCK1", "ACTB", "ACLY"]

ap = argparse.ArgumentParser(); ap.add_argument("--ndr", required=True); ap.add_argument("--label", default="")
a = ap.parse_args()
nuc = pd.read_parquet(os.path.join(a.ndr, "nuclei.parquet"))
cnt = pd.read_parquet(os.path.join(a.ndr, "counts.parquet"))
p = pooled_ndr(nuc, cnt)
p.to_csv(os.path.join(a.ndr, "gene_ndr.tsv"), sep="\t", index=False)
genes = p[p.category == "gene"]
ok = genes[genes.n_total >= 200]
med = float(np.median(ok.ndr)) if len(ok) else float("nan")
res = {"label": a.label, "n_nuclei": int(len(nuc)), "median_nuc_area_um2": float(nuc.nuc_area.median()),
       "n_genes_total": int(len(genes)), "n_genes_ge200": int(len(ok)), "median_gene_ndr": med,
       "categories": p.groupby("category").n_total.sum().astype(int).to_dict()}
a_n, a_r = float(nuc.nuc_area.sum()), float(nuc.ring_area.sum())
for cat in ("blank", "negctrl"):
    s = p[p.category == cat]
    if len(s) and s.n_ring.sum() > 0:
        res[f"{cat}_pooled_ndr"] = float((s.n_nuc.sum() / a_n) / (s.n_ring.sum() / a_r))
        res[f"{cat}_n"] = int(s.n_total.sum())
up = p.feature_name.astype(str).str.upper()
for g in POS + CYT:
    r = p[up == g]
    if len(r):
        res[f"gene_{g}"] = {"ndr": float(r.ndr.iloc[0]), "n": int(r.n_total.iloc[0]),
                            "ratio_to_median": float(r.ndr.iloc[0] / med)}
res["top15"] = ok.sort_values("ndr", ascending=False).head(15)[["feature_name", "ndr", "n_total"]].values.tolist()
res["bottom10"] = ok.sort_values("ndr").head(10)[["feature_name", "ndr", "n_total"]].values.tolist()
res["ndr_quantiles"] = ok.ndr.quantile([.05, .25, .5, .75, .95]).round(3).to_dict()
print(json.dumps(res, indent=1, default=str))
json.dump(res, open(os.path.join(a.ndr, "controls.json"), "w"), indent=1, default=str)
