"""Schematic block diagram of the KAN-DPD architecture (matplotlib).
Output: experiments/figures/kan_dpd_paper/fig_architecture.png"""
import os, warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "figures", "kan_dpd_paper")
plt.rcParams.update({"font.family": "serif", "savefig.dpi": 300, "savefig.bbox": "tight"})

fig, ax = plt.subplots(figsize=(12, 5.2))
ax.set_xlim(0, 12); ax.set_ylim(0, 5.6); ax.axis("off")

def box(x, y, w, h, text, fc, ec="black", fs=10, tc="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08",
                                linewidth=1.4, facecolor=fc, edgecolor=ec))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs, color=tc, wrap=True)

def arrow(x1, y1, x2, y2, color="black", style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14,
                                 lw=1.4, color=color))

# Input
box(0.2, 2.4, 1.5, 0.9, "Input\nI/Q  x[n]", "#eaf2fb", fs=10)
# Feature expansion
box(2.1, 2.3, 1.7, 1.1, "Physics feature\nexpansion\n(i, q, |x|, |x|³, sin, cos)", "#fff3d6", fs=9)
arrow(1.7, 2.85, 2.1, 2.85)

# Static KAN branch (top)
box(4.4, 3.5, 3.0, 1.5,
    "Static branch (KAN)\ngrouped RBF-KAN +\nsoftmax gated fusion\n→ interpretable AM-AM/AM-PM", "#fde2e2", fs=9)
# Temporal branch (bottom)
box(4.4, 0.5, 3.0, 1.4, "Temporal branch\nGRU over frame\n(PA memory effects)", "#e2f0e2", fs=9.5)
arrow(3.8, 3.0, 4.4, 4.1, color="crimson")
arrow(3.8, 2.7, 4.4, 1.2, color="seagreen")

# residual heads
box(7.8, 3.7, 1.5, 1.1, "I/Q head\n(zero-init)", "#fde2e2", fs=9)
box(7.8, 0.6, 1.5, 1.1, "I/Q head\n(zero-init)", "#e2f0e2", fs=9)
arrow(7.4, 4.25, 7.8, 4.25, color="crimson")
arrow(7.4, 1.2, 7.8, 1.15, color="seagreen")

# Sum + residual scale + identity
box(9.7, 2.35, 1.4, 1.0, r"$\Sigma$"+"\nidentity +\nα·(KAN+GRU)", "#eee6fb", fs=9)
arrow(9.3, 4.25, 10.4, 3.35, color="crimson")
arrow(9.3, 1.15, 10.4, 2.35, color="seagreen")
arrow(1.0, 2.4, 1.0, 0.3); arrow(1.0, 0.3, 10.4, 0.3); arrow(10.4, 0.3, 10.4, 2.35)  # identity skip
ax.text(5.5, 0.12, "identity (skip)", fontsize=8, color="gray")

# Output -> frozen PA
box(9.55, 4.4, 1.7, 0.8, "Predistorted\nz[n]", "#eee6fb", fs=9)
arrow(10.4, 3.35, 10.4, 4.4)
box(9.55, 4.4, 1.7, 0.8, "Predistorted\nz[n]", "#eee6fb", fs=9)

ax.text(6.0, 5.35, "KAN-DPD (proposed): static KAN nonlinearity + temporal GRU memory, residual around identity",
        ha="center", fontsize=11)
fig.savefig(os.path.join(OUT, "fig_architecture.png"))
plt.close(fig)
print("wrote fig_architecture.png")
