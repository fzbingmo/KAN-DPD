"""KAN interpretability figure: the learned univariate edge functions (RBF activations)
for each physics input feature. This is what KAN offers and black-box GRU/TCN do not.
Output: experiments/figures/kan_dpd_paper/fig_kan_basis.png"""
import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import models as M

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "..", "..", "figures", "kan_dpd_paper")
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "savefig.dpi": 300, "savefig.bbox": "tight"})

DS = "APA_200MHz"
PT = f"save/{DS}/train_dpd/PA_S_0_M_DGRU_H_8_F_50/DPD_S_0_M_KAN_H_16_F_50_P_1799.pt"
FEATS = ["i", "q", "amp", "amp$^3$", "sin", "cos"]

net = M.CoreModel(input_size=2, hidden_size=16, num_layers=1, backbone_type="kan", kan_grid_size=5)
net.load_state_dict(torch.load(os.path.join(HERE, PT), map_location="cpu"))
kan = net.backbone.static_kan
group_size = 2
x = np.linspace(-3, 3, 400)

fig, axes = plt.subplots(2, 3, figsize=(11, 6))
axes = axes.ravel()
for gfeat in range(6):
    g = gfeat // group_size            # group index
    jj = gfeat % group_size            # feature within group
    br = kan.branches[g]
    centers = br.centers.detach().numpy().ravel()        # (grid,)
    gamma = np.exp(br.log_gamma.detach().numpy())        # (gw, grid)
    W = br.proj.weight.detach().numpy()                  # (hidden, gw*grid)
    grid = centers.shape[0]
    hidden = W.shape[0]
    ax = axes[gfeat]
    # RBF basis for this feature across the sweep
    basis = np.exp(-gamma[jj][None, :] * (x[:, None] - centers[None, :])**2)  # (400, grid)
    # learned edge function to each hidden unit h: sum_k W[h, jj*grid+k]*basis_k
    Wj = W[:, jj*grid:(jj+1)*grid]                       # (hidden, grid)
    funcs = basis @ Wj.T                                 # (400, hidden)
    for h in range(hidden):
        ax.plot(x, funcs[:, h], lw=0.8, alpha=0.6)
    # highlight the aggregate (L2 across hidden) as the "effective nonlinearity"
    agg = np.sqrt((funcs**2).mean(axis=1))
    ax.plot(x, agg, color="crimson", lw=2.2, label="RMS over units")
    ax.set_title(f"Feature: {FEATS[gfeat]}")
    ax.set_xlabel("normalized feature value")
    ax.set_ylabel("learned activation")
    if gfeat == 0:
        ax.legend(fontsize=8)
fig.suptitle("KAN-DPD learned univariate edge functions (interpretable RBF activations)", y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_kan_basis.png"))
plt.close(fig)
print("wrote fig_kan_basis.png")
