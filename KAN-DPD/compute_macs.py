"""Compute parameters, MACs/sample, and CPU latency for each DPD backbone,
for the Tier-1 complexity/efficiency comparison table."""
import sys, os, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import torch
from thop import profile
import models as M

FRAME = 50
torch.manual_seed(0)

# (label, backbone, hidden, extra kwargs for CoreModel)
CONFIGS = [
    ("GMP",        "gmp",     16, {}),
    ("RVTDCNN",    "rvtdcnn", 16, {}),
    ("GRU",        "gru",     16, {}),
    ("LSTM",       "lstm",    16, {}),
    ("VDLSTM",     "vdlstm",  16, {}),
    ("PG-JANET",   "pgjanet", 16, {}),
    ("DVR-JANET",  "dvrjanet",16, {"num_dvr_units": 3}),
    ("BO-JANET",   "bojanet", 16, {}),
    ("DGRU",       "dgru",     8, {}),
    ("TCN",        "tcn",     32, {}),
    ("KAN edge H8g3", "kan",   8, {"kan_grid_size": 3}),
    ("KAN H8 g5",  "kan",      8, {"kan_grid_size": 5}),
    ("KAN H16",    "kan",     16, {"kan_grid_size": 5}),
    ("KAN H32",    "kan",     32, {"kan_grid_size": 5}),
    ("KAN base H128k2", "kan",128, {"kan_grid_size": 5, "kan_layers": 2, "kan_hidden_group_size": 4}),
]

def latency_ms(net, x, reps=30):
    net.eval()
    with torch.no_grad():
        for _ in range(5):
            net(x)
        t0 = time.perf_counter()
        for _ in range(reps):
            net(x)
        return (time.perf_counter() - t0) / reps * 1e3

print(f"{'Model':<18}{'Params':>9}{'MACs/sample':>14}{'CPU lat/frame(ms)':>20}")
x = torch.randn(1, FRAME, 2)
for label, bb, h, extra in CONFIGS:
    try:
        nl = 2 if bb == "kan" and extra.get("kan_layers") == 2 else 1
        net = M.CoreModel(input_size=2, hidden_size=h, num_layers=nl, backbone_type=bb, **extra)
        params = sum(p.numel() for p in net.parameters())
        try:
            macs, _ = profile(net, inputs=(x,), verbose=False)
            macs_per_sample = int(macs / FRAME)
        except Exception as e:
            macs_per_sample = -1
        lat = latency_ms(net, x)
        print(f"{label:<18}{params:>9}{macs_per_sample:>14}{lat:>20.3f}")
    except Exception as e:
        print(f"{label:<18}  ERROR: {e}")
