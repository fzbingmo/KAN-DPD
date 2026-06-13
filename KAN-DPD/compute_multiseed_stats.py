import csv, glob, os, re
from statistics import mean, pstdev

BASE = os.path.join(os.path.dirname(__file__), "log")
MODELS = [("KAN", "H_8", 735), ("KAN", "H_16", 1799), ("KAN", "H_32", 5079),
          ("TCN", "H_32", 928), ("DGRU", "H_8", 486)]
SEEDS = [0, 1, 2]

def read_best(ds, seed, mfam, hsz):
    pat = os.path.join(BASE, ds, "train_dpd", "*", "best",
                       f"DPD_S_{seed}_M_{mfam}_{hsz}_F_50_P_*.csv")
    files = glob.glob(pat)
    if not files:
        return None
    with open(files[0]) as f:
        row = list(csv.DictReader(f))[-1]
    return (float(row["TEST_NMSE"]), float(row["TEST_EVM"]), float(row["TEST_ACLR_AVG"]))

def fmt(vals):
    return f"{mean(vals):.2f} ± {pstdev(vals):.2f}"

for ds in ["DPA_200MHz", "APA_200MHz"]:
    print(f"\n=== {ds} (mean ± std over seeds {SEEDS}) ===")
    print(f"{'Model':<10}{'Params':>7}  {'NMSE(dB)':>16}{'EVM(dB)':>16}{'ACLRavg(dBc)':>18}")
    for mfam, hsz, params in MODELS:
        rows = [read_best(ds, s, mfam, hsz) for s in SEEDS]
        rows = [r for r in rows if r]
        if not rows:
            print(f"{mfam+'_'+hsz:<10}{params:>7}  (missing)")
            continue
        nmse = [r[0] for r in rows]; evm = [r[1] for r in rows]; aclr = [r[2] for r in rows]
        label = f"{mfam}_{hsz.replace('H_','H')}"
        print(f"{label:<10}{params:>7}  {fmt(nmse):>16}{fmt(evm):>16}{fmt(aclr):>18}")
