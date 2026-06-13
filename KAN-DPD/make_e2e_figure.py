"""End-to-end DPD training schematic: DPD (trainable) cascaded before a frozen PA model,
optimized so PA(DPD(x)) -> gain*x. Output: figures/kan_dpd_paper/fig_e2e_training.png"""
import os, warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "figures", "kan_dpd_paper")
plt.rcParams.update({"font.family": "serif", "savefig.dpi": 300, "savefig.bbox": "tight"})

fig, ax = plt.subplots(figsize=(11, 4.0))
ax.set_xlim(0, 11); ax.set_ylim(0, 4); ax.axis("off")

def box(x, y, w, h, text, fc, ec="black", fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08",
                                lw=1.5, facecolor=fc, edgecolor=ec))
    ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=fs)
def arr(x1, y1, x2, y2, color="black", ls="-", style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=15,
                                 lw=1.6, color=color, linestyle=ls))

box(0.2, 1.9, 1.5, 0.9, "Input\n$x[n]$", "#eaf2fb")
box(2.3, 1.8, 2.2, 1.1, "DPD model\n(KAN-DPD)\nTRAINABLE", "#fde2e2")
box(5.2, 1.8, 2.4, 1.1, "PA model\n(DGRU surrogate)\nFROZEN (fixed)", "#e2e2e2")
box(8.2, 1.9, 1.6, 0.9, "Output\n$\\hat{y}[n]$", "#eee6fb")
arr(1.7, 2.35, 2.3, 2.35)
ax.text(2.0, 2.55, "$x$", fontsize=10)
arr(4.5, 2.35, 5.2, 2.35)
ax.text(4.75, 2.55, "$z$ (predistorted)", fontsize=8.5)
arr(7.6, 2.35, 8.2, 2.35)

# target and loss
box(8.0, 0.2, 2.0, 0.85, "Loss\n$\\|\\hat{y}-G\\,x\\|^2$", "#fff3d6")
box(5.2, 0.2, 2.0, 0.85, "Target  $G\\cdot x[n]$", "#eaf2fb")
arr(9.0, 1.9, 9.0, 1.05)               # y_hat -> loss
arr(7.2, 0.62, 8.0, 0.62)              # target -> loss
arr(0.95, 1.9, 0.95, 0.62); arr(0.95, 0.62, 5.2, 0.62, ls="--")  # x -> target

# backprop arrow (through frozen PA, into DPD)
arr(8.0, 0.95, 6.4, 1.75, color="crimson", style="-|>")
arr(5.2, 1.95, 4.5, 2.0, color="crimson", ls="--", style="-|>")
ax.text(5.4, 1.35, "gradients (PA frozen,\nupdate DPD only)", fontsize=8, color="crimson")

ax.text(5.5, 3.7, "End-to-end DPD learning through a frozen differentiable PA surrogate",
        ha="center", fontsize=11)
fig.savefig(os.path.join(OUT, "fig_e2e_training.png")); plt.close(fig)
print("wrote fig_e2e_training.png")
