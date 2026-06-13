"""Gate-weight interpretability analysis for KAN-DPD (reviewer item R6).

Loads the same checkpoint as make_kan_basis_figure.py (APA_200MHz seed 0,
KAN H16 / 1799 params), computes the softmax gate weights beta_m(v) over the
test split, and reports their statistics binned by input envelope amplitude.
Outputs numbers for Sec. V-G of the paper + a CSV for the record.
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch
import models as M

HERE = os.path.dirname(__file__)
DS = "APA_200MHz"
PT = f"save/{DS}/train_dpd/PA_S_0_M_DGRU_H_8_F_50/DPD_S_0_M_KAN_H_16_F_50_P_1799.pt"

net = M.CoreModel(input_size=2, hidden_size=16, num_layers=1, backbone_type="kan", kan_grid_size=5)
net.load_state_dict(torch.load(os.path.join(HERE, PT), map_location="cpu"))
net.eval()
gate = net.backbone.static_kan.gate  # Linear(6 -> 3)

xy = np.loadtxt(os.path.join(HERE, "datasets", DS, "test_input.csv"),
                delimiter=",", skiprows=1)
x = torch.tensor(xy, dtype=torch.float32)            # (N, 2) I/Q
i_x, q_x = x[:, 0:1], x[:, 1:2]
amp = torch.sqrt(i_x**2 + q_x**2 + 1e-12)
feat = torch.cat((i_x, q_x, amp, amp**3, q_x/(amp+1e-12), i_x/(amp+1e-12)), dim=-1)

with torch.no_grad():
    beta = torch.softmax(gate(feat), dim=1).numpy()  # (N, 3): groups (i,q), (a,a^3), (sin,cos)

a = amp.numpy().ravel()
names = ["(i,q)", "(a,a^3)", "(sin,cos)"]
print(f"N = {len(a)}, amplitude range [{a.min():.3f}, {a.max():.3f}]")
print("overall mean beta:", " ".join(f"{n}={m:.3f}" for n, m in zip(names, beta.mean(0))))
print("overall std  beta:", " ".join(f"{n}={s:.3f}" for n, s in zip(names, beta.std(0))))

# decile bins by amplitude
edges = np.quantile(a, np.linspace(0, 1, 11))
print("\nper-amplitude-decile mean gate weights:")
print("decile  amp_range            beta(i,q)  beta(a,a^3)  beta(sin,cos)")
rows = []
for d in range(10):
    m = (a >= edges[d]) & (a <= edges[d+1] if d == 9 else a < edges[d+1])
    bm = beta[m].mean(0)
    rows.append([d+1, edges[d], edges[d+1], *bm])
    print(f"{d+1:>4}    [{edges[d]:.3f}, {edges[d+1]:.3f}]    "
          f"{bm[0]:.3f}      {bm[1]:.3f}        {bm[2]:.3f}")

# correlation of each gate weight with amplitude
for k, n in enumerate(names):
    r = np.corrcoef(a, beta[:, k])[0, 1]
    print(f"corr(amp, beta{n}) = {r:+.3f}")

np.savetxt(os.path.join(HERE, "gate_weight_stats.csv"),
           np.array(rows), delimiter=",",
           header="decile,amp_lo,amp_hi,beta_iq,beta_amp,beta_phase", comments="")
print("\nwrote gate_weight_stats.csv")
