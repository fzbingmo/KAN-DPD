"""Aggregate native-OpenDPD DPD results into a per-dataset comparison table
(peer-reviewed baselines + KAN), mean +/- std over available seeds.
Reads best-epoch CSVs under log/<dataset>/train_dpd/*/best/."""
import csv, glob, os, re
from collections import defaultdict
from statistics import mean, pstdev

BASE = os.path.join(os.path.dirname(__file__), "log")
MACS = {  # MACs/sample from compute_macs.py
    "GMP": 495, "RVTDCNN": 932, "GRU": 1104, "LSTM": 1440, "VDLSTM": 1680,
    "PGJANET": 1872, "DVRJANET": 1909, "BOJANET": 1344, "DGRU": 532, "TCN": 896,
}
# Friendly display names + published venue tags
VENUE = {
    "GMP": "IEEE TSP'06", "RVTDCNN": "IEEE Access", "GRU": "RNN baseline",
    "LSTM": "RNN baseline", "VDLSTM": "IEEE Access'20", "PGJANET": "IEEE TMTT'22",
    "DVRJANET": "IEEE TMTT'22", "BOJANET": "OpenDPDv2*", "DGRU": "ISCAS'24",
    "TCN": "IEEE'25", "KAN": "Proposed",
}

def collect(ds):
    rows = defaultdict(lambda: defaultdict(list))  # (model,params) -> metric -> [vals over seeds]
    for f in glob.glob(os.path.join(BASE, ds, "train_dpd", "*", "best", "*.csv")):
        name = os.path.basename(f)
        m = re.match(r"DPD_S_(\d+)_M_([A-Z]+)_H_(\d+)_F_50_P_(\d+)\.csv", name)
        if not m:
            continue
        seed, model, hsz, params = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        with open(f) as fh:
            r = list(csv.DictReader(fh))[-1]
        key = (model, params)
        rows[key]["nmse"].append(float(r["TEST_NMSE"]))
        rows[key]["evm"].append(float(r["TEST_EVM"]))
        rows[key]["aclr"].append(float(r["TEST_ACLR_AVG"]))
        rows[key]["seeds"].append(seed)
    return rows

def fmt(v):
    return f"{mean(v):.2f}±{pstdev(v):.2f}" if len(v) > 1 else f"{mean(v):.2f}"

for ds in ["DPA_200MHz", "APA_200MHz"]:
    rows = collect(ds)
    print(f"\n=== {ds} (test; mean±std over seeds) ===")
    print(f"{'Model':<10}{'Venue':<14}{'Params':>7}{'MACs':>7}{'NMSE':>12}{'EVM':>12}{'ACLRavg':>12}{'seeds':>7}")
    for (model, params), d in sorted(rows.items(), key=lambda kv: kv[0][1]):
        macs = MACS.get(model, params)
        print(f"{model:<10}{VENUE.get(model,'?'):<14}{params:>7}{macs:>7}"
              f"{fmt(d['nmse']):>12}{fmt(d['evm']):>12}{fmt(d['aclr']):>12}{len(d['seeds']):>7}")
