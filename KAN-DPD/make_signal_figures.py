"""Signal-domain figures: PSD spectra, AM-AM, AM-PM (No-DPD vs DGRU-DPD vs KAN-DPD),
by running trained DPD models through the frozen PA on the test split.
Output: experiments/figures/kan_dpd_paper/"""
import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch
import models as M
from modules.data_collector import load_dataset
from utils.util import set_target_gain

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "..", "..", "figures", "kan_dpd_paper")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.grid": True,
                     "grid.alpha": 0.3, "savefig.dpi": 300, "savefig.bbox": "tight",
                     "lines.linewidth": 1.5, "legend.fontsize": 9})

DS = "APA_200MHz"
FS = 983.04e6
PA_PT = f"save/{DS}/train_pa/PA_S_0_M_DGRU_H_8_F_50_P_486.pt"
PA_DIR = f"save/{DS}/train_dpd/PA_S_0_M_DGRU_H_8_F_50"

def build_pa():
    net = M.CoreModel(input_size=2, hidden_size=8, num_layers=1, backbone_type="dgru")
    net.load_state_dict(torch.load(os.path.join(HERE, PA_PT), map_location="cpu"))
    net.eval()
    return net

def build_dpd(backbone, hidden, pt, **kw):
    net = M.CoreModel(input_size=2, hidden_size=hidden, num_layers=kw.pop("num_layers", 1),
                      backbone_type=backbone, **kw)
    net.load_state_dict(torch.load(os.path.join(HERE, PA_DIR, pt), map_location="cpu"))
    net.eval()
    return net

def to_c(arr):  # (T,2)->complex
    return arr[:, 0] + 1j * arr[:, 1]

def run(net, x):  # x: (T,2) numpy -> (T,2) numpy
    with torch.no_grad():
        xt = torch.tensor(x, dtype=torch.float32).unsqueeze(0)
        return net(xt).squeeze(0).numpy()

# ---- load test data ----
X_tr, y_tr, X_v, y_v, X_te, y_te = load_dataset(dataset_name=DS)
gain = set_target_gain(X_tr, y_tr)
pa = build_pa()
kan = build_dpd("kan", 32, "DPD_S_0_M_KAN_H_32_F_50_P_5079.pt", kan_grid_size=5)
dgru = build_dpd("dgru", 8, "DPD_S_0_M_DGRU_H_8_F_50_P_486.pt")

x = X_te.astype(np.float32)
target_c = gain * to_c(x)
no_dpd_c = to_c(run(pa, x))                     # PA(x)
dgru_c   = to_c(run(pa, run(dgru, x)))          # PA(DGRU(x))
kan_c    = to_c(run(pa, run(kan, x)))           # PA(KAN(x))

def nmse(p):
    return 10*np.log10(np.mean(np.abs(p-target_c)**2)/np.mean(np.abs(target_c)**2))
print(f"check NMSE  no-DPD {nmse(no_dpd_c):.2f}  DGRU {nmse(dgru_c):.2f}  KAN {nmse(kan_c):.2f} dB")

# ===== Figure: PSD =====
fig, ax = plt.subplots(figsize=(6.4, 4.4))
for sig, lab, c in [(target_c, "Target (ideal)", "black"),
                    (no_dpd_c, "No DPD", "gray"),
                    (dgru_c, "DGRU-DPD", "tab:blue"),
                    (kan_c, "KAN-DPD (proposed)", "crimson")]:
    f, p = welch(sig, fs=FS, nperseg=4096, return_onesided=False)
    f = np.fft.fftshift(f); p = np.fft.fftshift(p)
    ax.plot(f/1e6, 10*np.log10(p + 1e-20), label=lab, color=c,
            linestyle="--" if lab.startswith("Target") else "-",
            linewidth=1.2 if lab=="No DPD" else 1.5)
ax.axvspan(-100, 100, color="gray", alpha=0.08)
ax.set_xlabel("Frequency (MHz)"); ax.set_ylabel("PSD (dB/Hz)")
ax.set_title(f"{DS.replace('_','-')} output spectrum")
ax.set_xlim(-300, 300); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_psd.png")); plt.close(fig)
print("wrote fig_psd.png")

# ===== Figure: AM-AM and AM-PM =====
xin = to_c(x)
amp_in = np.abs(xin)
order = np.argsort(amp_in)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
for sig, lab, c in [(no_dpd_c, "No DPD", "gray"),
                    (kan_c, "KAN-DPD", "crimson")]:
    # normalize output to target gain reference
    a1.scatter(amp_in, np.abs(sig), s=1, alpha=0.15, color=c, label=lab)
    dphi = np.angle(sig * np.conj(xin))
    a2.scatter(amp_in, np.unwrap(dphi[order])*0 + np.degrees(dphi), s=1, alpha=0.15, color=c, label=lab)
# ideal AM-AM line
xx = np.linspace(0, amp_in.max(), 50)
a1.plot(xx, np.abs(gain)*xx, "k--", lw=1.2, label="Ideal linear")
a1.set_xlabel("Input |x|"); a1.set_ylabel("Output |y|"); a1.set_title("AM-AM")
a2.set_xlabel("Input |x|"); a2.set_ylabel("Phase shift (deg)"); a2.set_title("AM-PM")
for a in (a1, a2):
    lg = a.legend(markerscale=6);
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_amam_ampm.png")); plt.close(fig)
print("wrote fig_amam_ampm.png")

# ===== Figure: constellation (downsampled) =====
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
for ax, sig, lab in [(axes[0], no_dpd_c, "No DPD"), (axes[1], dgru_c, "DGRU-DPD"),
                     (axes[2], kan_c, "KAN-DPD")]:
    s = sig[::5] / np.sqrt(np.mean(np.abs(sig)**2))
    t = target_c[::5] / np.sqrt(np.mean(np.abs(target_c)**2))
    ax.scatter(t.real, t.imag, s=2, alpha=0.2, color="black", label="Target")
    ax.scatter(s.real, s.imag, s=2, alpha=0.2, color="crimson", label="Output")
    ax.set_title(lab); ax.set_xlabel("I"); ax.set_ylabel("Q"); ax.set_aspect("equal")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_constellation.png")); plt.close(fig)
print("wrote fig_constellation.png")
print("OUT:", os.path.abspath(OUT))
