"""Error-magnitude-vs-sample figure (|error| against target) for No-DPD vs baselines vs KAN,
on the APA test split through the frozen PA. Real inference (matches the comparison table)."""
import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import models as M
from modules.data_collector import load_dataset
from utils.util import set_target_gain

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "..", "..", "figures", "kan_dpd_paper")
plt.rcParams.update({"font.family": "serif", "font.size": 12, "axes.grid": True,
                     "grid.alpha": 0.3, "savefig.dpi": 300, "savefig.bbox": "tight"})
DS = "APA_200MHz"
PA_PT = f"save/{DS}/train_pa/PA_S_0_M_DGRU_H_8_F_50_P_486.pt"
PA_DIR = f"save/{DS}/train_dpd/PA_S_0_M_DGRU_H_8_F_50"

def core(backbone, hidden, **kw):
    return M.CoreModel(input_size=2, hidden_size=hidden, num_layers=kw.pop("num_layers", 1),
                       backbone_type=backbone, **kw)
def load(net, pt):
    net.load_state_dict(torch.load(os.path.join(HERE, pt), map_location="cpu")); net.eval(); return net
def c(a): return a[:, 0] + 1j*a[:, 1]
def run(net, x):
    with torch.no_grad():
        return net(torch.tensor(x, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
def nmse(p, t): return 10*np.log10(np.mean(np.abs(p-t)**2)/np.mean(np.abs(t)**2))

X_tr, y_tr, *_ , X_te, y_te = load_dataset(dataset_name=DS)
gain = set_target_gain(X_tr, y_tr)
pa = load(core("dgru", 8), PA_PT)
dgru = load(core("dgru", 8), f"{PA_DIR}/DPD_S_0_M_DGRU_H_8_F_50_P_486.pt")
pgj  = load(core("pgjanet", 16), f"{PA_DIR}/DPD_S_0_M_PGJANET_H_16_F_50_P_1954.pt")
kan  = load(core("kan", 32, kan_grid_size=5), f"{PA_DIR}/DPD_S_0_M_KAN_H_32_F_50_P_5079.pt")

x = X_te.astype(np.float32)
target = gain * c(x)
series = [
    ("No DPD",          c(run(pa, x)),                     "darkorange"),
    ("DGRU-DPD",        c(run(pa, run(dgru, x))),          "tab:blue"),
    ("PG-JANET-DPD",    c(run(pa, run(pgj, x))),           "green"),
    ("KAN-DPD (Proposed)", c(run(pa, run(kan, x))),        "crimson"),
]
N = min(4200, len(target))
def moving_rms(e, w=64):
    p = np.convolve(np.abs(e)**2, np.ones(w)/w, mode="same")
    return np.sqrt(p)

# Two panels: (a) instantaneous |error| (linear) — dramatic No-DPD vs DPD;
#             (b) moving-RMS error (log) — separates the DPD methods.
fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 6.8))
for lab, sig, col in series:
    err = np.abs(sig - target)
    a1.plot(np.arange(N), err[:N], color=col, lw=0.6, alpha=0.85,
            label=f"{lab} ({nmse(sig, target):.2f} dB)")
    a2.semilogy(np.arange(N), moving_rms(sig - target)[:N], color=col, lw=1.1,
                label=f"{lab} ({nmse(sig, target):.2f} dB)")
a1.set_ylabel("|Error|"); a1.set_title("Error Magnitude Against Target (APA-200MHz)")
a1.legend(ncol=2, fontsize=9)
a2.set_xlabel("Sample"); a2.set_ylabel("Moving-RMS |Error| (log)")
a2.legend(ncol=2, fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_error_magnitude.png")); plt.close(fig)
print("wrote fig_error_magnitude.png")
for lab, sig, _ in series:
    print(f"  {lab}: {nmse(sig, target):.2f} dB")
