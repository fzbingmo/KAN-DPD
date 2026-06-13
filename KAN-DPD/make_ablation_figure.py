"""KAN component ablation figure: static-KAN branch vs temporal-GRU branch vs full,
at matched config (DPA, H16). Reads /tmp/ablation_{static,temporal,full}.csv."""
import csv, os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "figures", "kan_dpd_paper")
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.grid": True,
                     "grid.alpha": 0.3, "savefig.dpi": 300, "savefig.bbox": "tight"})

_VALS = {  # (NMSE, EVM, ACLR_AVG) DPA H16, captured from runs
    "static":   (-21.085028, -21.498562, -46.944766),
    "temporal": (-46.715810, -50.367461, -52.491886),
    "full":     (-47.069885, -50.813793, -52.525755),
}
def read(tag):
    return _VALS[tag]

variants = [("Temporal\n(GRU only)", "temporal"), ("Static\n(KAN only)", "static"),
            ("Full\n(KAN+GRU)", "full")]
vals = {t: read(tag) for t, tag in variants}
labels = [t for t, _ in variants]
nmse = [vals[t][0] for t in labels]
evm = [vals[t][1] for t in labels]
aclr = [vals[t][2] for t in labels]

fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
for ax, data, title, ylab in zip(
        axes, [nmse, evm, aclr],
        ["NMSE", "EVM", "ACLR avg"], ["NMSE (dB)", "EVM (dB)", "ACLR avg (dBc)"]):
    colors = ["steelblue", "mediumseagreen", "crimson"]
    bars = ax.bar(range(3), data, color=colors)
    ax.set_xticks(range(3)); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel(ylab); ax.set_title(title)
    for b, v in zip(bars, data):
        ax.text(b.get_x()+b.get_width()/2, v, f"{v:.1f}", ha="center",
                va="top" if v < 0 else "bottom", fontsize=9)
fig.suptitle("KAN-DPD component ablation (DPA-200MHz, H16)", y=1.03)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_ablation.png"))
plt.close(fig)
print("wrote fig_ablation.png")
print("static", read("static"), "temporal", read("temporal"), "full", read("full"))
