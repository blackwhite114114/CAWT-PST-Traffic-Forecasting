# CAWT-PST: Traffic Speed Forecasting with Strictly Causal Wavelet Features

Official implementation and reproducible experimental suite for the manuscript submitted to *The Journal of Supercomputing*:

> **Exposing Non-Causal Wavelet Leakage: A Strictly Causal and Computationally Efficient Multi-Scale Framework for Traffic Speed Forecasting**

## Overview

This repository provides the code, data, figures, and raw result logs needed to reproduce every experiment reported in the paper. The study makes three contributions:

1. **Quantifying non-causal DWT leakage.** Full-series offline DWT with bidirectional filters leaks future observations into input features, fabricating **14.5%–38.4% MAE reductions**; under strictly causal windowed DWT the real gain collapses to **0.1%–1.8%**.
2. **Causal À Trous Wavelet Transform (CAWT).** A one-sided, undecimated wavelet front-end with zero future leakage, exact invertibility, no right-boundary artifacts, and O(J) per-node online updates.
3. **CAWT-PST framework.** CAWT fused with causal diurnal anchoring and a training-only sparse Top-K spatial graph, fed to an L1-loss XGBoost predictor. The CPU-only model achieves the reported accuracy–efficiency trade-off against full-data GPU baselines.

All preprocessing — normalization, LOCF imputation, wavelet decomposition, and spatial graph construction — obeys a strict causality constraint: no feature at time *t* uses any observation at time ≥ *t*. Ground-truth labels and evaluation masks are left unmodified.

## Repository Structure

```text
CAWT-PST-Traffic-Forecasting/
├── code/
│   ├── experiment_causal_sci.py       # Main experiments: leakage quantification, causal baselines,
│   │                                  # CAWT-PST benchmark, ablation, J/K sensitivity, timing (CPU)
│   ├── experiment_gpu_baselines.py    # GPU deep baselines: LSTM, GRU, DLinear, CAWT-DLinear,
│   │                                  # STGCN, Graph WaveNet (STRIDE=1 and STRIDE=12 protocols)
│   ├── dl_univariate.py               # Shared univariate NumPy LSTM/GRU implementation
│   ├── make_figures_sci.py            # Regenerate figures from raw result logs (framework,
│   │                                  # leakage mechanism, main comparison, sensitivity)
│   └── make_fig5_fig6.py              # Regenerate qualitative forecast curves and the
│                                      # accuracy–efficiency Pareto / feature-importance figures
├── data/
│   ├── metr-la.npz                    # METR-LA: 207 sensors, 5-min average speed
│   ├── pems04.npz                     # PeMS04: 307 sensors, 5-min speed channel
│   └── adj_pems04.npy                 # PeMS04 sensor adjacency matrix
├── results/
│   ├── result_causal_sci.json         # Raw outputs: all CPU/causal experiments, 3 seeds
│   ├── result_causal_sci.txt          # Human-readable run log
│   ├── result_gpu_baselines.json      # Raw outputs: GPU deep baselines
│   └── result_gpu_baselines.txt       # Human-readable GPU run log
├── figures/                           # Six publication-ready figures (300 DPI)
├── requirements.txt
└── README.md
```

## Reproducing the Experiments

### 1. Environment

```bash
python -m venv .venv
# Windows:   .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The CPU experiments (`experiment_causal_sci.py`) need only NumPy, SciPy, scikit-learn, XGBoost, and PyWavelets. PyTorch (`torch>=2.4`) is required only for the GPU baselines and is optional otherwise.

### 2. Main experiments (CPU)

```bash
python code/experiment_causal_sci.py
```

Reproduces the leakage quantification, strictly causal baselines, CAWT-PST full-network benchmark, three-seed ablation, J/K sensitivity, and runtime measurements. Outputs are written to `results/result_causal_sci.{json,txt}`.

### 3. GPU deep baselines (optional, CUDA)

```bash
python code/experiment_gpu_baselines.py
```

Reproduces the LSTM, GRU, DLinear, CAWT-DLinear, STGCN and Graph WaveNet baselines under the full-data STRIDE=1 + time-of-day protocol and the reduced STRIDE=12 protocol. Outputs are written to `results/result_gpu_baselines.{json,txt}`.

### 4. Figures

```bash
python code/make_figures_sci.py
python code/make_fig5_fig6.py
```

Both scripts read the raw result logs in `results/` and write the six figures to `figures/`. Run steps 2 and 3 first so the logs reflect the current environment.

## Data

METR-LA and PeMS04 are public traffic-forecasting benchmarks. Both are split chronologically 6:2:2 into training, validation, and test sets; the history window is 12 steps (1 h) and the forecasting horizons are 3, 6, and 12 steps (15, 30, and 60 min). MAPE computation excludes near-zero ground-truth speeds, and METR-LA zero-valued sensor dropouts are masked out of both training targets and evaluation.

## Citation

If you use this code or the CAWT-PST framework, please cite the corresponding manuscript:

> Guanglan Gao, Chaoyun Wang. *Exposing Non-Causal Wavelet Leakage: A Strictly Causal and Computationally Efficient Multi-Scale Framework for Traffic Speed Forecasting.* Submitted to The Journal of Supercomputing.
