"""Build the prespecified fixed gene set (03b_Prereg_GEO_midlife) from the two already-seen GEO animals only.
No em-dashes by design.

Rule: gene qualifies if, in BOTH seen animals, (1) total transcripts (nucleus + ring) in hep_strict >= 5000,
(2) not on the NPC marker list, (3) npc_high transcripts per nucleus <= hep_strict transcripts per nucleus,
(4) category gene and not a mutation probe. Subsets follow hepato_controls.py v2 exactly
(within-sample quantiles: hep_strict = area >= q67 and npc_frac <= q50; npc_high = npc_frac >= q90).
Usage (from mRNA_Nuclear_Retention): python code/geo_fixed_genes.py
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hepato_controls import NPC

SEEN = {"GSM9295277": "raw_data/kaggle_geo_pilot/GSM9295277/ndr",
        "GSM9295280": "raw_data/kaggle_geo_pilot_GSM9295280/GSM9295280/ndr"}
MUT = ("_p.", "_WT", "_ALT", "CDKN2A_p16")

def per_animal(d):
    nuc = pd.read_parquet(os.path.join(d, "nuclei.parquet"), columns=["nucleus_id", "nuc_area"])
    cnt = pd.read_parquet(os.path.join(d, "counts.parquet"), columns=["nucleus_id", "feature_name", "category", "n_nuc", "n_ring"])
    cnt["feature_name"] = cnt["feature_name"].astype(str)
    g = cnt[cnt.category == "gene"].copy(); g["tot"] = g.n_nuc + g.n_ring
    up = g.feature_name.str.upper()
    per = g.groupby("nucleus_id").tot.sum().rename("total").to_frame()
    per["npc"] = g[up.isin(NPC)].groupby("nucleus_id").tot.sum()
    per = per.fillna(0); per["npc_frac"] = per.npc / per.total.clip(lower=1)
    per = per.join(nuc.set_index("nucleus_id")[["nuc_area"]], how="left")
    q_area = per.nuc_area.quantile(0.67); q50 = per.npc_frac.quantile(0.50); q90 = per.npc_frac.quantile(0.90)
    hep = per.index[(per.nuc_area >= q_area) & (per.npc_frac <= q50)]
    npch = per.index[per.npc_frac >= q90]
    gh = g[g.nucleus_id.isin(hep)].groupby("feature_name").tot.sum()
    gn = g[g.nucleus_id.isin(npch)].groupby("feature_name").tot.sum()
    out = pd.DataFrame({"hep_strict_tx": gh, "npc_high_tx": gn}).fillna(0)
    out["hep_strict_per_nucleus"] = out.hep_strict_tx / len(hep)
    out["npc_high_per_nucleus"] = out.npc_high_tx / len(npch)
    return out, {"n_hep_strict": int(len(hep)), "n_npc_high": int(len(npch))}

def main():
    tabs, ok = {}, None
    for gsm, d in SEEN.items():
        t, info = per_animal(d); tabs[gsm] = t
        print(gsm, info, "genes", len(t), flush=True)
        q = (t.hep_strict_tx >= 5000) & (~t.index.str.upper().isin(NPC)) & (t.npc_high_per_nucleus <= t.hep_strict_per_nucleus) \
            & (~t.index.map(lambda n: any(m in n for m in MUT)))
        print(f"  pass >=5000: {(t.hep_strict_tx >= 5000).sum()}, all rules: {q.sum()}", flush=True)
        ok = set(t.index[q]) if ok is None else ok & set(t.index[q])
    genes = sorted(ok)
    with open("data/geo_fixed_genes.txt", "w", newline="\n") as fh:
        fh.write("\n".join(genes) + "\n")
    detail = pd.concat({k: v for k, v in tabs.items()}, axis=1).loc[genes]
    detail.to_csv("data/geo_fixed_genes_detail.tsv", sep="\t")
    print("fixed genes:", len(genes))

if __name__ == "__main__":
    main()
