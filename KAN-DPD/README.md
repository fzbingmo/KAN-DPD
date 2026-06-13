# KAN-DPD: Interpretable Wideband Power Amplifier Digital Predistortion Based on Kolmogorov-Arnold Networks

This repository provides the source code, training scripts, and reproduction configurations for the KAN-DPD architecture. KAN-DPD combines a physics-informed group-gated RBF-KAN static branch with a GRU temporal branch for wideband PA digital predistortion.

All experiments are conducted on the [OpenDPD](https://github.com/lab-emi/OpenDPD) end-to-end framework with two public datasets (DPA\_200MHz and APA\_200MHz).

## Requirements

- Python >= 3.8
- PyTorch >= 1.12
- NumPy, SciPy, matplotlib
- thop (for MACs computation)

```bash
pip install torch numpy scipy matplotlib thop
```

## Quick Start

### 1. Download Datasets

Follow the instructions in `datasets/README.md` to download the DPA\_200MHz and APA\_200MHz datasets from the official OpenDPD repository.

### 2. Train KAN-DPD

```bash
# Train a single KAN-DPD model (H16, grid 5) on DPA_200MHz
python main.py --dataset DPA_200MHz --DPD_backbone kan --DPD_hidden_size 16 --kan_grid_size 5

# Train on APA_200MHz
python main.py --dataset APA_200MHz --DPD_backbone kan --DPD_hidden_size 16 --kan_grid_size 5
```

### 3. Reproduce Full Experiments

Shell scripts in `scripts/` reproduce all experiments reported in the paper:

```bash
# Full parameter sweep (7 configurations, both datasets)
bash scripts/run_kan_sweep.sh

# Multi-seed evaluation (3 seeds, both datasets)
bash scripts/run_kan_multiseed.sh

# All baseline models
bash scripts/run_baselines.sh

# KAN vs MLP ablation
bash scripts/run_kanmlp_ablation.sh
```

### 4. Analysis

```bash
# Compute MACs per sample
python compute_macs.py

# Count KAN parameters
python count_kan_params.py

# Analyze gating weights
python analyze_gate_weights.py

# Aggregate multi-seed statistics
python compute_multiseed_stats.py

# Generate figures
python make_figures.py
python make_kan_basis_figure.py
python make_signal_figures.py
```

## KAN-DPD Configuration Family

| Configuration | Hidden Width | Grid Size | Layers | Params | Target |
|---|---|---|---|---|---|
| KAN H8 g3 (Edge) | 8 | 3 | 1 | 627 | Small cells, gateways |
| KAN H8 g5 | 8 | 5 | 1 | 735 | Edge (recommended) |
| KAN H16 g5 | 16 | 5 | 1 | 1,799 | Mid-tier |
| KAN H32 g5 | 32 | 5 | 1 | 5,079 | Mid-tier |
| KAN H64 g5 | 64 | 5 | 1 | 16,247 | Base station |
| KAN H128 g5 | 128 | 5 | 1 | 57,015 | Base station |
| KAN H128 k2 (Base Stn.) | 128 | 5 | 2 | 246,871 | Macro station |

## Repository Structure

```
KAN-DPD/
├── backbones/
│   ├── kan_dpd.py          # KAN-DPD model implementation
│   ├── dgru.py             # DGRU baseline
│   ├── gru.py              # GRU baseline
│   ├── lstm.py             # LSTM baseline
│   ├── pgjanet.py          # PG-JANET baseline
│   ├── tcn.py              # TCN baseline
│   ├── rvtdcnn.py          # RVTDCNN baseline
│   ├── vdlstm.py           # VDLSTM baseline
│   ├── gmp.py              # GMP baseline
│   └── ...
├── modules/                # Training utilities
├── datasets/               # Dataset loading
├── steps/                  # Train/eval steps
├── utils/                  # Metrics, plotting
├── scripts/                # Reproduction shell scripts
├── results/                # Raw experimental outputs
│   ├── ablation_out/       # Ablation experiment CSVs
│   └── gate_weight_stats.csv
├── main.py                 # Entry point
├── models.py               # Model registry
├── arguments.py            # CLI arguments
├── compute_macs.py         # Complexity analysis
├── count_kan_params.py     # Parameter counting
├── analyze_gate_weights.py # Gating weight analysis
├── make_figures.py         # Figure generation
└── make_kan_basis_figure.py # Edge function visualization
```

## Training Protocol

All models are trained under a unified protocol:
- Frozen DGRU surrogate (H8, 486 parameters)
- Frame length 50, batch size 64
- AdamW optimizer, initial learning rate 1e-3
- Validation-NMSE-driven learning rate decay (factor 0.5, patience 10)
- 100 training epochs

## Acknowledgments

This codebase is built on the [OpenDPD](https://github.com/lab-emi/OpenDPD) framework. We thank the OpenDPD authors for providing the public datasets and evaluation infrastructure.

## License

This project inherits the license from the OpenDPD framework. See [LICENSE](LICENSE) for details.
