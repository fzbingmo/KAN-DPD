"""Publication-quality figures for the KAN-DPD paper (Tier-1 target).
Reads best-epoch CSVs under log/<ds>/train_dpd/*/best/ and produces:
  fig_pareto_nmse.png, fig_pareto_aclr.png, fig_robustness.png, fig_convergence.png
Output dir: experiments/figures/kan_dpd_paper/
"""
import csv, glob, os, re
from collections import defaultdict
from statistics import mean, pstdev
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
LOG = os.path.join(HERE, "log")
OUT = os.path.join(HERE, "..", "..", "figures", "kan_dpd_paper")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.size": 11, "axes.grid": True,
    "grid.alpha": 0.3, "axes.axisbelow": True, "figure.dpi": 120,
    "savefig.dpi": 300, "savefig.bbox": "tight", "legend.fontsize": 8.5,
    "lines.linewidth": 1.8, "lines.markersize": 7,
})

# Baselines to show (model id in filename -> display label)
BASE_LABELS = {
    "GMP": "GMP", "RVTDCNN": "RVTDCNN", "GRU": "GRU", "LSTM": "LSTM",
    "VDLSTM": "VDLSTM", "PGJANET": "PG-JANET", "DGRU": "DGRU", "TCN": "TCN",
}
KAN_CURVE_PARAMS = [627, 735, 1799, 5079, 16247, 57015, 246871]  # viable range (hidden>=8)

def collect(ds):
    rows = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(os.path.join(LOG, ds, "train_dpd", "*", "best", "*.csv")):
        m = re.match(r"DPD_S_(\d+)_M_([A-Z]+)_H_(\d+)_F_50_P_(\d+)\.csv", os.path.basename(f))
        if not m:
            continue
        model, params = m.group(2), int(m.group(4))
        with open(f) as fh:
            r = list(csv.DictReader(fh))[-1]
        k = (model, params)
        rows[k]["nmse"].append(float(r["TEST_NMSE"]))
        rows[k]["evm"].append(float(r["TEST_EVM"]))
        rows[k]["aclr"].append(float(r["TEST_ACLR_AVG"]))
    return rows

def kan_curve(rows, metric):
    pts = []
    for (model, p), d in rows.items():
        if model == "KAN" and p in KAN_CURVE_PARAMS:
            pts.append((p, mean(d[metric]), (pstdev(d[metric]) if len(d[metric]) > 1 else 0.0)))
    pts.sort()
    return pts

def baseline_pts(rows, metric):
    out = {}
    for (model, p), d in rows.items():
        if model in BASE_LABELS:
            out[model] = (p, mean(d[metric]), (pstdev(d[metric]) if len(d[metric]) > 1 else 0.0))
    return out

MARKERS = {"GMP": "v", "RVTDCNN": "P", "GRU": "s", "LSTM": "D", "VDLSTM": "^",
           "PGJANET": "X", "DGRU": "o", "TCN": "*"}

def pareto_fig(metric, ylabel, fname):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, ds, title in zip(axes, ["DPA_200MHz", "APA_200MHz"], ["DPA-200MHz", "APA-200MHz"]):
        rows = collect(ds)
        # KAN curve
        kc = kan_curve(rows, metric)
        xs = [p for p, _, _ in kc]; ys = [v for _, v, _ in kc]; es = [e for _, _, e in kc]
        ax.errorbar(xs, ys, yerr=es, color="crimson", marker="o", label="KAN-DPD (proposed)",
                    capsize=2, zorder=5)
        # baselines
        for model, (p, v, e) in baseline_pts(rows, metric).items():
            ax.errorbar([p], [v], yerr=[e], marker=MARKERS.get(model, "."), linestyle="none",
                        capsize=2, label=BASE_LABELS[model])
        ax.set_xscale("log")
        ax.set_xlabel("Parameters")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(ncol=2, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname))
    plt.close(fig)
    print("wrote", fname)

def robustness_fig():
    # std of NMSE over seeds for 3-seed models (KAN sizes, DGRU, TCN)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    for ax, ds, title in zip(axes, ["DPA_200MHz", "APA_200MHz"], ["DPA-200MHz", "APA-200MHz"]):
        rows = collect(ds)
        labels, stds, colors = [], [], []
        for (model, p), d in sorted(rows.items(), key=lambda kv: kv[0][1]):
            if len(d["nmse"]) >= 3:
                lab = f"KAN-{p}" if model == "KAN" else model
                labels.append(lab); stds.append(pstdev(d["nmse"]))
                colors.append("crimson" if model == "KAN" else "steelblue")
        ax.bar(range(len(labels)), stds, color=colors)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
        ax.set_ylabel("NMSE std over 3 seeds (dB)")
        ax.set_title(title)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_robustness.png")); plt.close(fig)
    print("wrote fig_robustness.png")

def convergence_fig():
    # NMSE vs epoch for KAN(735) vs PG-JANET, TCN, DGRU on DPA (seed 0 history)
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    want = [("KAN", 735, "KAN-DPD (735)", "crimson"), ("PGJANET", None, "PG-JANET", "darkorange"),
            ("TCN", None, "TCN", "green"), ("DGRU", None, "DGRU", "purple")]
    for model, p, lab, c in want:
        pat = os.path.join(LOG, "DPA_200MHz", "train_dpd", "*", "history",
                           f"DPD_S_0_M_{model}_H_*_F_50_P_*.csv")
        fs = glob.glob(pat)
        if p:
            fs = [x for x in fs if f"P_{p}." in x]
        if not fs:
            continue
        ep, nm = [], []
        with open(fs[0]) as fh:
            for r in csv.DictReader(fh):
                try:
                    v = float(r["VAL_NMSE"]);
                    if v == v:  # not nan
                        ep.append(int(r["EPOCH"])); nm.append(v)
                except (ValueError, KeyError):
                    pass
        ax.plot(ep, nm, label=lab, color=c)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation NMSE (dB)")
    ax.set_title("DPA-200MHz convergence"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_convergence.png")); plt.close(fig)
    print("wrote fig_convergence.png")

if __name__ == "__main__":
    pareto_fig("nmse", "NMSE (dB)", "fig_pareto_nmse.png")
    pareto_fig("aclr", "ACLR avg (dBc)", "fig_pareto_aclr.png")
    robustness_fig()
    convergence_fig()
    print("OUT:", os.path.abspath(OUT))
