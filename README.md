# CAWT-PST-Traffic-Forecasting

Official implementation and reproducible experimental suite for the paper:

> **Exposing Non-Causal Wavelet Leakage and Building a Strictly Causal Multi-Scale Framework for Short-Term Traffic Speed Forecasting**  
> **非因果小波分解泄漏分析与严格因果多尺度短时交通速度预测框架**

---

## Highlights

- **Exposing Data Leakage**: Quantifies look-ahead bias caused by non-causal offline DWT preprocessing (`9.9%–38.5%` inflated MAE drops on full-network METR-LA and PeMS04, collapsing to `0.1%–1.8%` under strictly causal windowed DWT).
- **Causal À Trous Wavelet Transform (CAWT)**: Strictly one-sided, exact-reconstruction multi-resolution front-end with zero right-boundary artifacts and $O(J)$ incremental online updates (`0.22–0.32 s` for all 207/307 sensors).
- **CAWT-PST Framework**: Integrates short-term CAWT (`5–80 min`), causal diurnal periodic anchoring (`24 h`), and a training-only sparse Top-$K$ spatial graph into L1-regularized XGBoost.
- **Strong Accuracy–Efficiency Trade-off**: Runs purely on CPU (`17.7–24.3 s`), outperforms GPU-trained `DLinear` and `STGCN` across both datasets, beats GPU-trained `Graph WaveNet` across all horizons on PeMS04 (`3.1%–6.0%` lower MAE, `5.5–5.7×` faster), and even surpasses leaky offline DWT at the `60-min` horizon.

---

## Main Results (Full Nodes, Strictly Zero Leakage)

| Method | Device | METR-LA 15m / 30m / 60m MAE (mph) | PeMS04 15m / 30m / 60m MAE (mph) |
|--------|--------|-----------------------------------|----------------------------------|
| HA | CPU | 5.013 / 5.855 / 7.341 | 2.025 / 2.401 / 2.956 |
| Ridge | CPU | 4.239 / 5.274 / 6.857 | 1.713 / 2.197 / 2.844 |
| DLinear | GPU | 3.904 / 4.792 / 6.294 | 1.662 / 2.096 / 2.644 |
| GRU | CPU | 3.760 / 4.632 / 6.115 | 1.618 / 2.066 / 2.667 |
| STGCN | GPU | 3.141 / 3.805 / 4.782 | 1.586 / 1.958 / 2.447 |
| XGBoost | CPU | 3.114 / 3.890 / 4.975 | 1.549 / 1.967 / 2.502 |
| Graph WaveNet | GPU | **2.884** / **3.372** / **4.054** | 1.453 / 1.785 / 2.198 |
| **CAWT-PST (Ours)** | **CPU** | 2.924 / 3.449 / 4.070 *(60m RMSE 7.857)* | **1.408** / **1.719** / **2.066** |
| *Offline-DWT [LEAKY ref.]* | *CPU* | *2.312 / 3.093 / 4.481* | *0.953 / 1.387 / 2.139* |

---

## Repository Structure

```text
CAWT-PST-Traffic-Forecasting/
├── SCI_Paper_因果小波多尺度交通速度预测.md   # Main manuscript (with English abstract & highlights)
├── code/
│   ├── experiment_causal_sci.py            # Main leakage, benchmark, ablation & sensitivity experiments
│   ├── experiment_gpu_baselines.py         # PyTorch GPU baselines (DLinear, STGCN, Graph WaveNet)
│   ├── dl_univariate.py                    # Univariate shared LSTM/GRU implementation
│   ├── make_figures_sci.py                 # Generate Fig. 1–3 & Fig. 5 (300 DPI)
│   └── make_fig5_fig6.py                   # Generate Fig. 4 & Fig. 6 (300 DPI)
├── data/
│   ├── metr-la.npz                         # METR-LA (207 nodes, 5-min speed)
│   ├── pems04.npz                          # PeMS04 (307 nodes, 5-min speed channel)
│   └── adj_pems04.npy                      # PeMS04 adjacency matrix
├── results/
│   ├── result_causal_sci.json              # Full CPU/causal experiment outputs (3 seeds)
│   ├── result_gpu_baselines.json           # Full GPU deep baseline outputs
│   └── result_gpu_baselines.txt            # GPU experiment log
├── figures/                                # 6 publication-ready 300 DPI figures
├── requirements.txt
└── .gitignore
```

---

## Quick Start

```bash
# 1. Create virtual environment and install dependencies
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. Run main strictly causal experiments (CPU)
python code/experiment_causal_sci.py

# 3. Run GPU deep spatio-temporal baselines (requires PyTorch + CUDA)
python code/experiment_gpu_baselines.py

# 4. Regenerate all 6 publication-quality 300 DPI figures
python code/make_figures_sci.py
python code/make_fig5_fig6.py
```

---

## Data & License

- **Datasets**: METR-LA and PeMS04 are public traffic benchmark datasets.
- **Reproducibility**: All preprocessing, normalization, and Top-$K$ spatial graph construction strictly adhere to $\tau \le t-1$ (or training-set-only) causality constraints.
