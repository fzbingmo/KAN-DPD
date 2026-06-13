import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from backbones.kan_dpd import KANDPD


def n_params(**kw):
    m = KANDPD(**kw)
    return sum(p.numel() for p in m.parameters())


print("=== Edge (low-param) candidates ===")
for h in [4, 5, 6, 8]:
    for grid in [3, 5]:
        p = n_params(hidden_size=h, grid_size=grid, group_size=2, kan_layers=1)
        print(f"  hidden={h:3d} grid={grid} groups=2 layers=1 -> {p:6d} params")

print("\n=== Reference: TCN-DPD ~500, DGRU H8 486 ===")

print("\n=== Base-station (high-param) candidates ===")
for h in [32, 64, 96, 128]:
    p1 = n_params(hidden_size=h, grid_size=5, group_size=2, kan_layers=1, num_layers=1)
    p2 = n_params(hidden_size=h, grid_size=5, group_size=2, kan_layers=2, num_layers=1, hidden_group_size=4)
    p3 = n_params(hidden_size=h, grid_size=5, group_size=2, kan_layers=2, num_layers=2, hidden_group_size=4)
    print(f"  hidden={h:3d} L1/g5         -> {p1:7d} | +kan_layers2 -> {p2:7d} | +kan2+gru2 -> {p3:7d}")
