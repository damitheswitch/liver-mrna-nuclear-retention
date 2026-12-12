#!/usr/bin/env bash
# Usage: run_self_test.sh <scratch_dir>
# Simulates a Xenium folder with known truth, runs ndr.py, checks recovery, then runs the spike-in checks.
set -u
S="${1:?usage: run_self_test.sh <scratch_dir>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python}"
mkdir -p "$S"
$PY "$HERE/simulate_xenium.py" --out "$S/sim" --seed 1 || { echo "FAIL simulate"; echo "OVERALL: FAIL"; exit 1; }
$PY "$HERE/ndr.py" --xenium "$S/sim" --out "$S/ndr_base" || { echo "FAIL ndr base"; echo "OVERALL: FAIL"; exit 1; }
for F in 0.15 0.25; do
  $PY "$HERE/spike_in.py" --xenium "$S/sim" --out "$S/spike_$F" --fraction $F --n-genes 20 --gene-regex '^UNI_' --seed 7 \
    && $PY "$HERE/ndr.py" --xenium "$S/spike_$F" --out "$S/ndr_spike_$F" || { echo "FAIL spike $F run"; echo "OVERALL: FAIL"; exit 1; }
done
$PY - "$S" "$HERE" <<'PYEOF'
import sys, json, numpy as np, pandas as pd
S, HERE = sys.argv[1], sys.argv[2]
sys.path.insert(0, HERE)
import ndr
ok = True
def report(name, passed, detail):
    global ok
    ok &= bool(passed)
    print(("PASS " if passed else "FAIL ") + name + "  " + detail)

truth = json.load(open(f"{S}/sim/truth.json"))
def load(d):
    return pd.read_parquet(f"{d}/nuclei.parquet"), pd.read_parquet(f"{d}/counts.parquet")
nuc0, cnt0 = load(f"{S}/ndr_base")
p0 = ndr.pooled_ndr(nuc0, cnt0).set_index("feature_name")
for cls, true in truth["true_ndr"].items():
    g = truth["genes"][cls]
    v = p0.loc[g, "ndr"]
    med = float(np.median(v))
    pooled_cls = (p0.loc[g, "n_nuc"].sum() / p0.loc[g, "nuc_area"].iloc[0]) / (p0.loc[g, "n_ring"].sum() / p0.loc[g, "ring_area"].iloc[0])
    report(f"class {cls} median gene NDR within 5% of {true}", abs(med / true - 1) <= 0.05,
           f"median={med:.3f} class-pooled={pooled_cls:.3f} gene range {v.min():.3f}-{v.max():.3f}")
bl = truth["genes"]["BLANK"]
bp = (p0.loc[bl, "n_nuc"].sum() / p0.loc[bl, "nuc_area"].iloc[0]) / (p0.loc[bl, "n_ring"].sum() / p0.loc[bl, "ring_area"].iloc[0])
report("blank codewords pooled NDR within 0.9-1.1", 0.9 <= bp <= 1.1, f"pooled={bp:.3f}")
cat_ok = set(p0.loc[bl, "category"].astype(str)) == {"blank"} and set(p0.loc[truth["genes"]["UNI"], "category"].astype(str)) == {"gene"}
report("feature categories (blank vs gene)", cat_ok, "")

# Spike-in. Derivation of the expected NDR after moving a fraction F of ring transcripts into the nucleus:
#   pooled before: S_n, S_r are summed nuclear and ring counts; A_n, A_r summed areas; R0 = (S_n/A_n)/(S_r/A_r).
#   after: S_n' = S_n + F*S_r (moved transcripts land in the nucleus that owns the ring), S_r' = (1-F)*S_r.
#   R' = ((S_n + F*S_r)/A_n) / ((1-F)*S_r/A_r) = (R0 + F*A_r/A_n) / (1-F),  since S_n/A_n = R0*S_r/A_r.
#   So the expected shift in log NDR is log((R0 + F*A_r/A_n)/((1-F)*R0)). It depends on the pooled ring to
#   nuclear area ratio A_r/A_n, which is read from nuclei.parquet. (The brief's (1+F*R)/(1-F) form is the
#   special case A_r = A_n.) Realisation noise is binomial in the number of moved transcripts.
a_ratio = nuc0["ring_area"].sum() / nuc0["nuc_area"].sum()
for F in (0.15, 0.25):
    nuc1, cnt1 = load(f"{S}/ndr_spike_{F}")
    p1 = ndr.pooled_ndr(nuc1, cnt1).set_index("feature_name")
    g = [x for x in json.load(open(f"{S}/spike_{F}/spike_in.json"))["genes"]]
    r0 = p0.loc[g, "ndr"].to_numpy(); r1 = p1.loc[g, "ndr"].to_numpy()
    obs = np.log(r1 / r0)
    exp = np.log((r0 + F * a_ratio) / ((1 - F) * r0))
    mo, me = float(np.median(obs)), float(np.median(exp))
    report(f"spike-in F={F}: recovered log-shift within 10% of expected", abs(mo - me) / me <= 0.10,
           f"observed={mo:.4f} expected={me:.4f} rel.err={abs(mo-me)/me*100:.2f}% (A_r/A_n={a_ratio:.3f}, {len(g)} genes)")
print("OVERALL: " + ("PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
PYEOF
