"""Demodulated QAM constellation (No-DPD vs KAN-DPD) via the dataset's OFDM demodulator.
Output: experiments/figures/kan_dpd_paper/fig_constellation_demod.png"""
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
from datasets.demodulator import Demodulator

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "..", "..", "figures", "kan_dpd_paper")
plt.rcParams.update({"font.family": "serif", "font.size": 11, "savefig.dpi": 300, "savefig.bbox": "tight"})
DS = "APA_200MHz"
PA_DIR = f"save/{DS}/train_dpd/PA_S_0_M_DGRU_H_8_F_50"

def core(bb, h, **kw): return M.CoreModel(input_size=2, hidden_size=h, num_layers=1, backbone_type=bb, **kw)
def load(net, pt): net.load_state_dict(torch.load(os.path.join(HERE, pt), map_location="cpu")); net.eval(); return net
def cpx(a): return a[:, 0] + 1j*a[:, 1]
def run(net, x):
    with torch.no_grad(): return net(torch.tensor(x, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()

X_tr, y_tr, X_v, y_v, X_te, y_te = load_dataset(dataset_name=DS)
pa  = load(core("dgru", 8), f"save/{DS}/train_pa/PA_S_0_M_DGRU_H_8_F_50_P_486.pt")
kan = load(core("kan", 32, kan_grid_size=5), f"{PA_DIR}/DPD_S_0_M_KAN_H_32_F_50_P_5079.pt")
# Use the full sequence: one OFDM symbol (nfft=fs/scs) is longer than the test split,
# so demodulation needs the full record (train+val+test, in order).
x = np.concatenate([X_tr, X_v, X_te], axis=0).astype(np.float32)
xin = cpx(x)
no_dpd = cpx(run(pa, x))
kan_o  = cpx(run(pa, run(kan, x)))

demod = Demodulator.from_dataset(DS)
try:
    r0, i0 = demod.demodulate(no_dpd, sync_signal=xin, equalize=True)
    r1, i1 = demod.demodulate(kan_o, sync_signal=xin, equalize=True)
    ok = len(r0) > 0 and len(r1) > 0
except Exception as e:
    print("demod failed:", e); ok = False

if ok:
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.2))
    for ax, (re, im), lab in [(axes[0], (r0, i0), "No DPD"), (axes[1], (r1, i1), "KAN-DPD (proposed)")]:
        ax.scatter(re, im, s=3, alpha=0.25, color="crimson")
        ax.set_title(lab); ax.set_xlabel("In-phase"); ax.set_ylabel("Quadrature")
        ax.set_aspect("equal"); ax.grid(alpha=0.3)
        lim = np.percentile(np.abs(np.concatenate([re, im])), 99.5) * 1.2
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    fig.suptitle(f"{DS.replace('_','-')} demodulated constellation (equalized)", y=1.02)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_constellation_demod.png")); plt.close(fig)
    print("wrote fig_constellation_demod.png  (No-DPD pts=%d, KAN pts=%d)" % (len(r0), len(r1)))
else:
    print("constellation demod not produced")
