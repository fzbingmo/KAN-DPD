import csv, glob, os
from statistics import mean, pstdev

BASE = os.path.join(os.path.dirname(__file__), "log")
# (label, model-id glob fragment)
CFG = [
    ("KAN edge  H8 g3   (627p)",  "KAN_H_8_F_50_P_627"),
    ("KAN base  H128k2g2(246871p)", "KAN_H_128_F_50_P_246871"),
]
SEEDS = [0, 1, 2]

def read(ds, seed, frag):
    pat = os.path.join(BASE, ds, "train_dpd", "*", "best", f"DPD_S_{seed}_M_{frag}.csv")
    fs = glob.glob(pat)
    if not fs:
        return None
    with open(fs[0]) as f:
        r = list(csv.DictReader(f))[-1]
    return float(r["TEST_NMSE"]), float(r["TEST_EVM"]), float(r["TEST_ACLR_AVG"])

def fmt(v):
    return f"{mean(v):.2f} ± {pstdev(v):.2f}"

for ds in ["DPA_200MHz", "APA_200MHz"]:
    print(f"\n=== {ds} (mean ± std, seeds {SEEDS}) ===")
    print(f"{'Config':<28}{'NMSE(dB)':>16}{'EVM(dB)':>16}{'ACLRavg(dBc)':>18}")
    for label, frag in CFG:
        rows = [read(ds, s, frag) for s in SEEDS]
        rows = [r for r in rows if r]
        if len(rows) < len(SEEDS):
            print(f"{label:<28}  (only {len(rows)} seeds)")
        if not rows:
            continue
        nmse = [r[0] for r in rows]; evm = [r[1] for r in rows]; aclr = [r[2] for r in rows]
        print(f"{label:<28}{fmt(nmse):>16}{fmt(evm):>16}{fmt(aclr):>18}")
