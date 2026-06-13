__author__ = "KAN-DPD port"
__license__ = "Apache-2.0 License"

"""Structured-KAN Digital Predistortion backbone for the native OpenDPD framework.

This ports the proven ``structured_kan_temporal`` architecture from the in-house
DLA lab into the OpenDPD ``CoreModel`` interface so the KAN predistorter can be
trained end-to-end through a frozen PA model and compared head-to-head with
DGRU / TCN / TRes-DeltaGRU baselines under identical settings.

Design
------
* Input  : (batch, time, 2) raw I/Q (the framework feeds raw I/Q; backbones do
           their own feature expansion, same convention as ``tcn.py`` / ``dgru.py``).
* Features: raw I/Q expanded to 6 physics features (i, q, amp, amp^3, sin, cos).
* Static branch : grouped RBF-KAN with softmax gated fusion (the nonlinear core),
           optionally stacked ``kan_layers`` deep with residual connections.
* Temporal branch: lightweight GRU over the frame for PA memory effects.
* Output : identity + residual_scale * (static_residual + temporal_residual),
           with both residual heads zero-initialised so the DPD starts at the
           identity map (standard predistortion inductive bias).

Configurability (for accuracy/complexity sweeps)
------------------------------------------------
* ``hidden_size``    : width of KAN hidden and GRU hidden (main param knob).
* ``num_layers``     : number of stacked GRU layers (temporal depth).
* ``group_size``     : feature group width for the first KAN layer.
* ``grid_size``      : number of RBF centers per feature (KAN resolution).
* ``kan_layers``     : depth of the static KAN branch (>=1).
* ``residual_scale`` : scale of the additive predistortion residual.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RBFKANBranch(nn.Module):
    """Maps a small group of features through a learnable RBF (KAN) basis."""

    def __init__(self, group_width: int, hidden: int, grid_size: int):
        super().__init__()
        centers = torch.linspace(-3.0, 3.0, steps=grid_size).view(1, 1, grid_size)
        self.register_buffer("centers", centers)
        self.log_gamma = nn.Parameter(torch.zeros(group_width, grid_size))
        self.proj = nn.Linear(group_width * grid_size, hidden)

    def forward(self, group_features: torch.Tensor) -> torch.Tensor:
        # group_features: (M, group_width)
        expanded = group_features.unsqueeze(-1)                       # (M, gw, 1)
        gamma = torch.exp(self.log_gamma).unsqueeze(0)                # (1, gw, grid)
        basis = torch.exp(-gamma * (expanded - self.centers) ** 2)   # (M, gw, grid)
        return F.silu(self.proj(basis.flatten(start_dim=1)))         # (M, hidden)


class StructuredKAN(nn.Module):
    """Grouped RBF-KAN branches fused by a softmax gate over groups."""

    def __init__(self, n_features: int, hidden: int, group_size: int, grid_size: int):
        super().__init__()
        group_size = max(1, min(group_size, n_features))
        self.groups = [
            (start, min(start + group_size, n_features))
            for start in range(0, n_features, group_size)
        ]
        self.branches = nn.ModuleList(
            [RBFKANBranch(stop - start, hidden, grid_size) for start, stop in self.groups]
        )
        self.gate = nn.Linear(n_features, len(self.groups))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (M, n_features)
        outs = torch.stack(
            [branch(x[:, start:stop]) for branch, (start, stop) in zip(self.branches, self.groups)],
            dim=1,
        )                                                            # (M, n_groups, hidden)
        weights = F.softmax(self.gate(x), dim=1).unsqueeze(-1)        # (M, n_groups, 1)
        return torch.sum(weights * outs, dim=1)                       # (M, hidden)


class KANDPD(nn.Module):
    """Structured-KAN + GRU temporal DPD backbone (OpenDPD CoreModel interface)."""

    def __init__(
        self,
        hidden_size: int,
        output_size: int = 2,
        num_layers: int = 1,
        group_size: int = 2,
        grid_size: int = 5,
        kan_layers: int = 1,
        hidden_group_size: int = 4,
        residual_scale: float = 0.2,
        batch_first: bool = True,
        bias: bool = True,
        ablation: str = "full",
        static_type: str = "kan",
    ):
        super().__init__()
        self.in_features = 6
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.num_layers = num_layers
        self.kan_layers = max(1, kan_layers)
        self.residual_scale = residual_scale
        # ablation: 'full' (both branches), 'static' (static only), 'temporal' (GRU only)
        self.ablation = ablation
        # static_type: 'kan' (structured RBF-KAN) or 'mlp' (param-matched MLP baseline)
        self.static_type = static_type

        if static_type == "kan":
            # Static nonlinear core (the KAN contribution).
            self.static_kan = StructuredKAN(self.in_features, hidden_size, group_size, grid_size)
            # Optional deeper KAN refinement layers (hidden -> hidden) with residual.
            self.kan_refine = nn.ModuleList(
                [StructuredKAN(hidden_size, hidden_size, hidden_group_size, grid_size)
                 for _ in range(self.kan_layers - 1)]
            )
        else:  # MLP static branch, parameter-matched (~1.5*hidden inner width)
            mh = max(4, int(round(1.5 * hidden_size)))
            self.static_mlp = nn.Sequential(
                nn.Linear(self.in_features, mh), nn.SiLU(),
                nn.Linear(mh, hidden_size), nn.SiLU(),
            )
        self.static_out = nn.Linear(hidden_size, output_size)

        # Lightweight temporal branch for PA memory effects.
        self.gru = nn.GRU(
            input_size=self.in_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=batch_first,
            bias=bias,
        )
        self.temporal_out = nn.Linear(hidden_size, output_size)

    def reset_parameters(self):
        # Zero-init both residual heads -> DPD starts at identity.
        nn.init.zeros_(self.static_out.weight)
        nn.init.zeros_(self.static_out.bias)
        nn.init.zeros_(self.temporal_out.weight)
        nn.init.zeros_(self.temporal_out.bias)

    @staticmethod
    def _expand_features(x: torch.Tensor) -> torch.Tensor:
        i_x = x[..., 0:1]
        q_x = x[..., 1:2]
        amp = torch.sqrt(i_x ** 2 + q_x ** 2 + 1e-12)
        amp3 = amp ** 3
        cos = i_x / (amp + 1e-12)
        sin = q_x / (amp + 1e-12)
        return torch.cat((i_x, q_x, amp, amp3, sin, cos), dim=-1)

    def forward(self, x: torch.Tensor, h_0) -> torch.Tensor:
        identity = x[..., :2]
        feat = self._expand_features(x)                              # (B, T, 6)
        batch, time, fdim = feat.shape

        static_res = 0.0
        if self.ablation in ("full", "static"):
            flat = feat.reshape(batch * time, fdim)
            if self.static_type == "kan":
                static_hidden = self.static_kan(flat)
                for layer in self.kan_refine:
                    static_hidden = static_hidden + layer(static_hidden)  # residual refinement
            else:
                static_hidden = self.static_mlp(flat)
            static_res = self.static_out(static_hidden).reshape(batch, time, self.output_size)

        temporal_res = 0.0
        if self.ablation in ("full", "temporal"):
            gru_out, _ = self.gru(feat, h_0)
            temporal_res = self.temporal_out(gru_out)

        return identity + self.residual_scale * (static_res + temporal_res)
