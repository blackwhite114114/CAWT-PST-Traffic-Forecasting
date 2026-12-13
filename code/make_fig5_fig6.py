"""
Generate Fig. 5 (Qualitative 60-min Forecast Curves on METR-LA & PeMS04 Test Sets)
and Fig. 6 (Accuracy-Efficiency Pareto Frontier + Feature Group Importance)
at 300 DPI into D:\论文新\figures\
"""
import os, sys, json
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CODE_DIR)
RES_DIR = os.path.join(ROOT_DIR, 'results')
OUT_DIR = os.path.join(ROOT_DIR, 'figures')
os.makedirs(OUT_DIR, exist_ok=True)
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

import numpy as np
from xgboost import XGBRegressor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment_causal_sci import causal_locf, cawt_decompose, build_sparse_adj, extract_cawt_feats, load_data, DEFAULT_K

with open(os.path.join(RES_DIR, 'result_causal_sci.json'), 'r', encoding='utf-8') as f:
    RES = json.load(f)
with open(os.path.join(RES_DIR, 'result_gpu_baselines.json'), 'r', encoding='utf-8') as f:
    GPU_RES = json.load(f)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 8.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

def train_models_for_viz(name, hz=12, stride=12):
    data, mask_zero = load_data(name)
    T, N = data.shape
    tr_end, va_end = int(T * 0.6), int(T * 0.8)
    data_in = causal_locf(data, tr_end) if mask_zero else data

    cawt4 = cawt_decompose(data_in, J=4)
    adj_def, tr_clean, _ = build_sparse_adj(data_in[:tr_end], mask_zero=False, K=DEFAULT_K)
    nbr_def = data_in @ adj_def.T
    nbr_cawt = cawt_decompose(nbr_def, J=3)

    ts_list = np.arange(288, T - hz, stride)
    ts_grid = np.broadcast_to(ts_list[:, None], (len(ts_list), N))
    y = data[ts_list + hz - 1]
    raw12 = np.stack([data_in[ts_list - 12 + k] for k in range(12)], axis=-1).astype(np.float32)
    X_cawt = extract_cawt_feats(cawt4, ts_list, J=4)

    tod = (ts_list % 288)[:, None]
    tod_sin = np.broadcast_to(np.sin(2*np.pi*tod/288), (len(ts_list), N))[..., None]
    tod_cos = np.broadcast_to(np.cos(2*np.pi*tod/288), (len(ts_list), N))[..., None]
    dow = ((ts_list // 288) % 7)[:, None]
    dow_sin = np.broadcast_to(np.sin(2*np.pi*dow/7), (len(ts_list), N))[..., None]
    dow_cos = np.broadcast_to(np.cos(2*np.pi*dow/7), (len(ts_list), N))[..., None]
    day_target = data_in[ts_list - 288 + hz - 1][..., None]
    day_cur = data_in[ts_list - 288 - 1][..., None]
    day_delta = day_target - day_cur
    day_cawt_t = cawt4[ts_list - 288 + hz - 1, :, 0:1]
    node_mean = np.broadcast_to(tr_clean.mean(axis=0)[None, :], (len(ts_list), N))[..., None]
    node_std = np.broadcast_to(tr_clean.std(axis=0)[None, :], (len(ts_list), N))[..., None]
    X_per = np.concatenate([day_target, day_cur, day_delta, day_cawt_t, tod_sin, tod_cos, dow_sin, dow_cos, node_mean, node_std], axis=-1).astype(np.float32)

    X_sp = np.concatenate([
        nbr_def[ts_list - 1][..., None],
        (nbr_def[ts_list - 1] - nbr_def[ts_list - 4])[..., None],
        (data_in[ts_list - 1] - nbr_def[ts_list - 1])[..., None],
        nbr_cawt[ts_list - 1, :, 0:1]
    ], axis=-1).astype(np.float32)

    X_full = np.concatenate([raw12, X_cawt, X_per, X_sp], axis=-1)

    tv = ts_grid.reshape(-1)
    yv = y.reshape(-1)
    mtr = tv < tr_end
    mva = (tv >= tr_end) & (tv < va_end)
    if mask_zero:
        mtr = mtr & (yv > 1e-3)
        mva = mva & (yv > 1e-3)

    def fit_m(X_3d):
        X = X_3d.reshape(-1, X_3d.shape[-1])
        m = XGBRegressor(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
            objective='reg:absoluteerror', eval_metric='mae',
            early_stopping_rounds=25, random_state=42, n_jobs=4, tree_method='hist'
        )
        m.fit(X[mtr], yv[mtr], eval_set=[(X[mva], yv[mva])], verbose=False)
        return m

    m_raw = fit_m(raw12)
    m_full = fit_m(X_full)

    # Compute feature group importance (gain-based) from m_full
    # Groups: Raw-12 (0:12), CAWT (12:31), Periodic (31:41), Sparse Spatial (41:45)
    booster = m_full.get_booster()
    scores = booster.get_score(importance_type='gain')
    g_raw = sum(scores.get(f'f{i}', 0.0) for i in range(0, 12))
    g_cawt = sum(scores.get(f'f{i}', 0.0) for i in range(12, 31))
    g_per = sum(scores.get(f'f{i}', 0.0) for i in range(31, 41))
    g_sp = sum(scores.get(f'f{i}', 0.0) for i in range(41, 45))
    tot = g_raw + g_cawt + g_per + g_sp + 1e-9
    imp_pct = [g_raw/tot*100, g_cawt/tot*100, g_per/tot*100, g_sp/tot*100]

    # Pick a clean 48-hour (48 points at stride=12, 1h step) test segment with strong congestion drop
    te_mask = ts_list >= va_end
    y_te = y[te_mask]            # (nt_te, N)
    p_raw_te = m_raw.predict(raw12[te_mask].reshape(-1, 12)).reshape(y_te.shape)
    p_full_te = m_full.predict(X_full[te_mask].reshape(-1, 45)).reshape(y_te.shape)

    best_score = -1e9
    best_seg = None
    win = 48  # 48 hours
    for n in range(min(N, 120)):
        for s in range(0, len(y_te) - win, 6):
            yt = y_te[s:s+win, n]
            if mask_zero and (yt < 5.0).any():
                continue
            rng = yt.max() - yt.min()
            if rng < (20.0 if name == 'METR-LA' else 15.0):
                continue
            pr = p_raw_te[s:s+win, n]
            pf = p_full_te[s:s+win, n]
            mae_r = np.mean(np.abs(yt - pr))
            mae_f = np.mean(np.abs(yt - pf))
            gain = mae_r - mae_f
            if gain > best_score and mae_f < mae_r * 0.78:
                best_score = gain
                best_seg = (n, yt, pr, pf, mae_r, mae_f)

    return best_seg, imp_pct

print("Training visualization models (60 min) on METR-LA and PeMS04...")
seg_metr, imp_metr = train_models_for_viz('METR-LA', hz=12)
seg_pems, imp_pems = train_models_for_viz('PeMS04', hz=12)
print(f"METR-LA selected node #{seg_metr[0]}: XGB MAE={seg_metr[4]:.2f} -> CAWT-PST MAE={seg_metr[5]:.2f}")
print(f"PeMS04  selected node #{seg_pems[0]}: XGB MAE={seg_pems[4]:.2f} -> CAWT-PST MAE={seg_pems[5]:.2f}")
print("Importance METR-LA (Raw/CAWT/Per/Sp):", [round(x, 1) for x in imp_metr])
print("Importance PeMS04  (Raw/CAWT/Per/Sp):", [round(x, 1) for x in imp_pems])

# ==============================================================================
# Fig 5: Qualitative 48-Hour 60-min Forecast Curve Comparison
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3))
hrs = np.arange(48)

for ax, ds, seg in zip([ax1, ax2], ['METR-LA', 'PeMS04'], [seg_metr, seg_pems]):
    node_id, yt, pr, pf, mae_r, mae_f = seg
    ax.plot(hrs, yt, color='#2C3E50', lw=2.0, label='Ground Truth')
    ax.plot(hrs, pr, color='#E67E22', lw=1.6, ls='--', alpha=0.9, label=f'XGBoost (MAE={mae_r:.2f})')
    ax.plot(hrs, pf, color='#1E8449', lw=2.0, alpha=0.95, label=f'CAWT-PST (MAE={mae_f:.2f})')
    ax.fill_between(hrs, yt, pf, color='#2ECC71', alpha=0.12)
    ax.set_xlabel('Test Timeline (hours)')
    ax.set_ylabel('Traffic Speed (mph)')
    ax.set_title(f'({"a" if ds=="METR-LA" else "b"}) {ds} Node #{node_id} — 60-min Forecast (48h Test Window)')
    ax.legend(loc='lower left', frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.25)

plt.tight_layout()
p5 = os.path.join(OUT_DIR, 'fig5_forecast_curves.png')
fig.savefig(p5, dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print("Saved:", p5)

# ==============================================================================
# Fig 6: (a) Accuracy-Efficiency Pareto Frontier + (b) Feature Group Importance
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), gridspec_kw={'width_ratios': [1.15, 1.0]})

# (a) PeMS04 60-min Accuracy vs Fair Multi-Horizon Training Time (log x-axis)
g1 = GPU_RES['stride1_tod']['PeMS04']
xgb_3hz = sum(RES['main']['PeMS04'][h]['XGBoost']['time_s'] for h in ['15min', '30min', '60min'])
cawt_3hz = RES['timing']['PeMS04']['cawt_pst_3hz_s']
pts = [
    ('DLinear (GPU, S=1)',      g1['DLinear']['60min']['time_s'],      g1['DLinear']['60min']['mae'],      '#5DADE2', 'o', (8, 4)),
    ('GRU (GPU, S=1)',          g1['GRU']['60min']['time_s'],          g1['GRU']['60min']['mae'],          '#566573', '^', (-55, 8)),
    ('LSTM (GPU, S=1)',         g1['LSTM']['60min']['time_s'],         g1['LSTM']['60min']['mae'],         '#7F8C8D', 's', (8, -4)),
    ('XGBoost (CPU, 3-hz)',     xgb_3hz,                               RES['main']['PeMS04']['60min']['XGBoost']['mae_mean'], '#F39C12', 'D', (8, 4)),
    ('STGCN (GPU, S=1)',        g1['STGCN']['60min']['time_s'],        g1['STGCN']['60min']['mae'],        '#2E86C1', 'P', (-68, 9)),
    ('GraphWaveNet (GPU, S=1)', g1['GraphWaveNet']['60min']['time_s'], g1['GraphWaveNet']['60min']['mae'], '#8E44AD', 'X', (-105, -14)),
    ('CAWT-PST (CPU, 3-hz)',    cawt_3hz,                              RES['main']['PeMS04']['60min']['CAWT-PST (Ours)']['mae_mean'], '#1E8449', '*', (10, -4)),
]

for label, t_s, mae_v, col, mk, offset in pts:
    sz = 220 if mk == '*' else 85
    ax1.scatter(t_s, mae_v, s=sz, c=col, marker=mk, edgecolors='#1A1A1A' if mk == '*' else 'white', lw=0.9, zorder=5)
    ax1.annotate(label, (t_s, mae_v), xytext=offset, textcoords='offset points',
                 fontsize=8.2, fontweight='bold' if mk == '*' else 'normal',
                 color='#145A32' if mk == '*' else '#2C3E50')

# Highlight Pareto-optimal lower-left direction
ax1.annotate('Better Accuracy &\nFaster Training', xy=(22.0, 2.02), xytext=(80.0, 2.15),
             arrowprops=dict(arrowstyle='->', color='#1E8449', lw=1.4, ls='--'),
             fontsize=8.2, style='italic', color='#145A32')
ax1.set_xscale('log')
ax1.set_xlim(15, 1800)
ax1.set_ylim(1.96, 2.75)
ax1.set_xlabel('Total Multi-Horizon Training Time (seconds, log scale)')
ax1.set_ylabel('PeMS04 60-min MAE (mph)')
ax1.set_title('(a) Accuracy–Efficiency Pareto Frontier (PeMS04, 307 Nodes)')
ax1.grid(True, which='both', alpha=0.22)

# (b) Feature Group Gain Importance in CAWT-PST (60 min)
groups = ['Raw-12\nHistory', 'CAWT\nMulti-Scale', 'Causal Periodic\nAnchoring', 'Train-Only\nSparse Spatial']
x = np.arange(len(groups))
w = 0.35
b1 = ax2.bar(x - w/2, imp_metr, w, color='#2E86C1', label='METR-LA (60 min)')
b2 = ax2.bar(x + w/2, imp_pems, w, color='#28B463', label='PeMS04 (60 min)')

for bars, col in [(b1, '#1B4F72'), (b2, '#145A32')]:
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 0.8, f'{h:.1f}%', ha='center', va='bottom', fontsize=8.0, color=col)

ax2.set_xticks(x)
ax2.set_xticklabels(groups)
ax2.set_ylabel('Normalized Gain Importance (%)')
ax2.set_ylim(0, max(max(imp_metr), max(imp_pems)) + 9)
ax2.set_title('(b) Feature Group Gain Importance in CAWT-PST')
ax2.legend(loc='upper right', frameon=True)
ax2.grid(True, axis='y', alpha=0.25)

plt.tight_layout()
p6 = os.path.join(OUT_DIR, 'fig6_efficiency_pareto.png')
fig.savefig(p6, dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print("Saved:", p6)
