"""
Generate 4 publication-quality 300 DPI SCI figures directly from result_causal_sci.json
and real METR-LA data into D:\论文新\figures\
"""
import os, sys, json
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CODE_DIR)
DATA_DIR = os.path.join(ROOT_DIR, 'data')
RES_DIR = os.path.join(ROOT_DIR, 'results')
OUT_DIR = os.path.join(ROOT_DIR, 'figures')
os.makedirs(OUT_DIR, exist_ok=True)

import numpy as np
import pywt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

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

# ==============================================================================
# Fig 1: Non-Causal Leakage vs Strictly Causal CAWT-PST Framework
# ==============================================================================
def make_fig1():
    fig, ax = plt.subplots(figsize=(11.6, 5.9))
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 5.9)
    ax.axis('off')

    PAD = 0.03

    def box(x, y, w, h, text, fc, ec='#333333', fs=9.2, bold=False, ls='-'):
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad={PAD},rounding_size=0.1",
                           fc=fc, ec=ec, lw=1.4, linestyle=ls, zorder=2)
        ax.add_patch(p)
        ax.text(x + w/2, y + h/2, text, ha='center', va='center',
                fontsize=fs, fontweight='bold' if bold else 'normal', color='#1A1A1A', zorder=3)

    def arr(x1, y1, x2, y2, col='#333333', ls='-', lw=1.45):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                            mutation_scale=13, lw=lw, linestyle=ls, color=col,
                            shrinkA=0, shrinkB=0, zorder=4)
        ax.add_patch(a)

    # Top panel: Common Leaky Pipeline
    bg_top = FancyBboxPatch((0.15, 4.10), 11.3, 1.60, boxstyle="round,pad=0.05,rounding_size=0.12",
                            fc='#FFF5F5', ec='#D9534F', lw=1.3, linestyle='--', zorder=1)
    ax.add_patch(bg_top)
    ax.text(0.35, 5.47, '(a) Pitfall in Prior Literature: Non-Causal Offline DWT Pipeline (Look-Ahead Leakage)',
            fontsize=10, fontweight='bold', color='#B52B27', zorder=3)

    b1 = (0.35, 4.35, 1.85, 0.84)
    b2 = (2.68, 4.35, 2.28, 0.84)
    b3 = (5.44, 4.35, 2.32, 0.84)
    b4 = (8.24, 4.35, 3.00, 0.84)
    box(*b1, 'Full Traffic Series\n(Train + Val + Test)', '#FCE4E4', '#C9302C')
    box(*b2, 'Offline Bidirectional DWT\n(Non-Causal Filtering)', '#F8CECC', '#C9302C', bold=True)
    box(*b3, 'Chronological Split &\nWindow Feature Extraction', '#FCE4E4', '#C9302C')
    box(*b4, 'Future Target Info Leaks into\n$t-1$ Features (+14.5%–38.4% Fake Gain)', '#FADBD8', '#A93226', fs=8.5, bold=True)

    ym_top = 4.35 + 0.84 / 2
    arr(b1[0] + b1[2] + PAD + 0.02, ym_top, b2[0] - PAD - 0.02, ym_top, '#C9302C')
    arr(b2[0] + b2[2] + PAD + 0.02, ym_top, b3[0] - PAD - 0.02, ym_top, '#C9302C')
    arr(b3[0] + b3[2] + PAD + 0.02, ym_top, b4[0] - PAD - 0.02, ym_top, '#C9302C')

    # Bottom panel: Proposed Strictly Causal CAWT-PST Framework
    bg_bot = FancyBboxPatch((0.15, 0.15), 11.3, 3.70, boxstyle="round,pad=0.05,rounding_size=0.12",
                            fc='#F4F9FD', ec='#2C6E9B', lw=1.4, zorder=1)
    ax.add_patch(bg_bot)
    ax.text(0.35, 3.63, '(b) Proposed Strictly Causal Multi-Scale Framework (CAWT-PST, Zero Future Leakage)',
            fontsize=10, fontweight='bold', color='#1B4F72', zorder=3)

    # Left input box
    binp = (0.35, 1.38, 1.68, 1.12)
    box(*binp, 'Strictly Causal\nHistory Input\n' + r'$\{x(\tau) : \tau \leq t-1\}$', '#E3F2FD', '#1F618D', fs=8.9, bold=True)

    # Three well-spaced parallel causal branches
    bc1 = (2.60, 2.48, 3.08, 0.68)
    bc2 = (2.60, 1.60, 3.08, 0.68)
    bc3 = (2.60, 0.72, 3.08, 0.68)
    box(*bc1, '1. Causal À Trous Wavelet (CAWT)\n' + r'$c_j(t) = \frac{1}{2}[c_{j-1}(t)+c_{j-1}(t-2^{j-1})]$', '#D6EAF8', '#2471A3', fs=8.6)
    box(*bc2, '2. Causal Periodic Anchoring\nDaily Lag ($t-P+H-1$), Cyclical Time, Stats', '#D5F5E3', '#1E8449', fs=8.5)
    box(*bc3, '3. Train-Only Sparse Spatial Graph\nTop-$K$ Neighbors + CAWT Neighbor Trend', '#FCF3CF', '#B7950B', fs=8.6)

    # Right pipeline boxes
    bcat = (6.28, 1.38, 1.68, 1.12)
    bxgb = (8.42, 1.38, 1.62, 1.12)
    bout = (10.46, 1.48, 0.80, 0.92)
    box(*bcat, 'Multi-Scale\nCausal Feature\nConcatenation', '#EBF5FB', '#2471A3', fs=9.0, bold=True)
    box(*bxgb, 'XGBoost\n(L1 Objective +\nEarly Stopping)', '#FEF9E7', '#B7950B', fs=9.0, bold=True)
    box(*bout, 'Forecast\n' + r'$\hat{x}_{t+H-1}$', '#D4EFDF', '#1E8449', bold=True, fs=9.1)

    # Exact edge-to-edge arrows: Input -> 3 branches
    x_in_r = binp[0] + binp[2] + PAD + 0.02
    x_br_l = bc1[0] - PAD - 0.02
    arr(x_in_r, 2.26, x_br_l, bc1[1] + bc1[3] / 2, '#2471A3')
    arr(x_in_r, 1.94, x_br_l, bc2[1] + bc2[3] / 2, '#1E8449')
    arr(x_in_r, 1.62, x_br_l, bc3[1] + bc3[3] / 2, '#B7950B')

    # Exact edge-to-edge arrows: 3 branches -> Concatenation (separated anchor points, no collision)
    x_br_r = bc1[0] + bc1[2] + PAD + 0.02
    x_cat_l = bcat[0] - PAD - 0.02
    arr(x_br_r, bc1[1] + bc1[3] / 2, x_cat_l, 2.26, '#2471A3')
    arr(x_br_r, bc2[1] + bc2[3] / 2, x_cat_l, 1.94, '#1E8449')
    arr(x_br_r, bc3[1] + bc3[3] / 2, x_cat_l, 1.62, '#B7950B')

    # Direct shortcut arrow for Raw-12 history features (top routing)
    x_in_mid = binp[0] + binp[2] / 2
    y_in_top = binp[1] + binp[3] + PAD + 0.02
    x_cat_mid = bcat[0] + bcat[2] / 2
    y_cat_top = bcat[1] + bcat[3] + PAD + 0.02
    y_route = 3.36
    ax.plot([x_in_mid, x_in_mid, x_cat_mid], [y_in_top, y_route, y_route],
            color='#566573', lw=1.35, ls='--', zorder=3)
    arr(x_cat_mid, y_route, x_cat_mid, y_cat_top, '#566573', ls='--', lw=1.35)
    ax.text((x_in_mid + x_cat_mid) / 2, y_route + 0.07,
            'Direct Residual Connection: Raw-12 History Window',
            ha='center', va='bottom', fontsize=8.3, color='#34495E', fontweight='bold', zorder=4)

    # Concatenation -> XGBoost -> Forecast
    ym_bot = bcat[1] + bcat[3] / 2
    arr(bcat[0] + bcat[2] + PAD + 0.02, ym_bot, bxgb[0] - PAD - 0.02, ym_bot, '#1F618D')
    arr(bxgb[0] + bxgb[2] + PAD + 0.02, ym_bot, bout[0] - PAD - 0.02, ym_bot, '#1F618D')

    ax.text(5.80, 0.36, r'Guaranteed Causality: All decomposition, graph construction, and normalization strictly use $\tau \leq t-1$ (or training set only).',
            ha='center', va='center', fontsize=8.5, style='italic', color='#34495E', zorder=3)

    plt.tight_layout()
    p = os.path.join(OUT_DIR, 'fig1_framework.png')
    fig.savefig(p, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved:', p)

# ==============================================================================
# Fig 2: Leakage Mechanism & Quantified Fake vs True Gains
# ==============================================================================
def make_fig2():
    d = np.load(os.path.join(DATA_DIR, 'metr-la.npz'), allow_pickle=True)['data'][:, :, 0].astype(np.float32)
    # Find a clean sharp congestion drop segment without zeros
    series = d[:, 0]
    best_idx = 1000
    best_drop = 0
    for i in range(500, 15000, 10):
        seg = series[i:i+96]
        if (seg > 5.0).all():
            drop = seg[:48].max() - seg[48:].min()
            if drop > best_drop and seg[45] > 55 and seg[55] < 35:
                best_drop = drop
                best_idx = i
                if drop > 35:
                    break

    # Compute Offline DWT (db4, J=3) on full series vs CAWT (J=4) on full series
    cf = pywt.wavedec(series, 'db4', level=3, mode='periodization')
    a3_offline = pywt.waverec([cf[0]] + [np.zeros_like(x) for x in cf[1:]], 'db4', mode='periodization')[:len(series)]

    c = series.copy()
    for j in range(1, 4):
        sh = 2 ** (j - 1)
        cp = np.empty_like(c); cp[:sh] = c[:sh]; cp[sh:] = c[:-sh]
        c = 0.5 * (c + cp)
    c3_cawt = c

    seg_x = np.arange(72) * 5 / 60.0  # 6 hours
    s0 = best_idx + 12
    raw_seg = series[s0:s0+72]
    off_seg = a3_offline[s0:s0+72]
    cawt_seg = c3_cawt[s0:s0+72]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={'width_ratios': [1.15, 1.0]})

    # (a) Signal-level leakage illustration
    ax1.plot(seg_x, raw_seg, color='#4A4A4A', lw=1.4, alpha=0.8, label='Raw Speed (METR-LA Node #0)')
    ax1.plot(seg_x, off_seg, color='#D9534F', lw=2.0, ls='--', label='Offline DWT Approx. A3 (Non-Causal)')
    ax1.plot(seg_x, cawt_seg, color='#1F77B4', lw=2.0, label='CAWT Approx. c3 (Strictly Causal)')
    # Mark onset of drop
    drop_t = int(np.argmin(np.diff(raw_seg)))
    ax1.axvline(seg_x[drop_t], color='#7F8C8D', ls=':', lw=1.2)
    ax1.annotate('Offline DWT reacts BEFORE\nthe actual speed drop\n(future leakage)',
                 xy=(seg_x[max(drop_t-2, 0)], off_seg[max(drop_t-2, 0)]),
                 xytext=(0.18, 39.0),
                 arrowprops=dict(arrowstyle='->', color='#C0392B', lw=1.4, connectionstyle='arc3,rad=-0.12'),
                 fontsize=8.4, color='#A93226', bbox=dict(boxstyle='round,pad=0.3', fc='#FDEDEC', ec='#E6B0AA'))
    ax1.set_xlabel('Time (hours)')
    ax1.set_ylabel('Traffic Speed (mph)')
    ax1.set_title('(a) Signal-Level Proof of Non-Causal Look-Ahead Leakage')
    ax1.legend(loc='lower left', frameon=True, framealpha=0.9)
    ax1.grid(True, alpha=0.25)

    # (b) Quantified MAE Reduction: Fake (Offline DWT) vs True (Raw-21, Window-DWT, CAWT)
    labels = ['METR\n15m', 'METR\n30m', 'METR\n60m', 'PeMS04\n15m', 'PeMS04\n30m', 'PeMS04\n60m']
    fake_gains, r21_gains, wdwt_gains, cawt_gains = [], [], [], []
    for ds in ['METR-LA', 'PeMS04']:
        for hz in ['15min', '30min', '60min']:
            blk = RES['leakage'][ds][hz]
            base = blk['Raw-12-XGB']['mae']
            fake_gains.append((base - blk['Offline-DWT-XGB [LEAKY]']['mae']) / base * 100)
            r21_gains.append((base - blk['Raw-21-XGB']['mae']) / base * 100)
            wdwt_gains.append((base - blk['Window-DWT-XGB [Causal]']['mae']) / base * 100)
            cawt_gains.append((base - blk['CAWT-XGB [Causal]']['mae']) / base * 100)

    x = np.arange(len(labels))
    w = 0.20
    b1 = ax2.bar(x - 1.5*w, fake_gains, w, color='#E74C3C', alpha=0.88, label='Offline DWT [LEAKY]')
    b2 = ax2.bar(x - 0.5*w, r21_gains, w, color='#F5B041', alpha=0.9, label='Raw-21 [Causal, Equal RF]')
    b3 = ax2.bar(x + 0.5*w, wdwt_gains, w, color='#95A5A6', alpha=0.9, label='Window DWT [Causal]')
    b4 = ax2.bar(x + 1.5*w, cawt_gains, w, color='#2980B9', alpha=0.92, label='CAWT [Causal, Ours]')

    for bar in b1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 0.6, f'{h:.1f}%', ha='center', va='bottom', fontsize=7.3, color='#A93226', fontweight='bold')
    for bar in b4:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 0.6, f'{h:.1f}%', ha='center', va='bottom', fontsize=7.0, color='#1B4F72')

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel('Relative MAE Reduction vs. Raw-12 XGB (%)')
    ax2.set_ylim(0, 44)
    ax2.set_title('(b) Inflated Leakage Gain vs. Genuine Causal Gain')
    ax2.legend(loc='upper right', frameon=True, fontsize=7.6)
    ax2.grid(True, axis='y', alpha=0.25)

    plt.tight_layout()
    p = os.path.join(OUT_DIR, 'fig2_leakage_mechanism.png')
    fig.savefig(p, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved:', p)

# ==============================================================================
# Fig 3: Main Dual-Dataset Benchmark Comparison (Full Nodes, 3 Horizons)
# ==============================================================================
def make_fig3():
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.7))
    horizons = ['15min', '30min', '60min']
    methods = [
        ('HA', '#BDC3C7', 'main', 'mae'),
        ('DLinear (GPU, S=1)', '#A9CCE3', 'gpu', 'DLinear'),
        ('GRU (GPU, S=1)', '#7FB3D5', 'gpu', 'GRU'),
        ('STGCN (GPU, S=1)', '#5499C7', 'gpu', 'STGCN'),
        ('XGBoost (CPU)', '#F5B041', 'main', 'mae_mean'),
        ('GraphWaveNet (GPU, S=1)', '#8E44AD', 'gpu', 'GraphWaveNet'),
        ('CAWT-PST (Ours, CPU)', '#1E8449', 'main', 'mae_mean'),
    ]

    for ax, ds, title in zip(axes, ['METR-LA', 'PeMS04'],
                             ['(a) METR-LA (All 207 Nodes, Masked MAE)', '(b) PeMS04 (All 307 Nodes, Speed MAE)']):
        x = np.arange(len(horizons))
        n_m = len(methods)
        w = 0.115
        offsets = (np.arange(n_m) - (n_m - 1) / 2) * w

        for idx, (mname, col, src, key) in enumerate(methods):
            if src == 'main':
                orig_key = 'CAWT-PST (Ours)' if mname.startswith('CAWT-PST') else ('XGBoost' if mname.startswith('XGBoost') else mname)
                vals = [RES['main'][ds][hz][orig_key][key] for hz in horizons]
            else:
                vals = [GPU_RES['stride1_tod'][ds][key][hz]['mae'] for hz in horizons]
            bars = ax.bar(x + offsets[idx], vals, w, color=col, edgecolor='white', lw=0.5, label=mname)
            if mname.startswith('CAWT-PST'):
                xgb_vals = [RES['main'][ds][hz]['XGBoost']['mae_mean'] for hz in horizons]
                leaky_vals = [RES['leakage'][ds][hz]['Offline-DWT-XGB [LEAKY]']['mae'] for hz in horizons]
                for bar, v, xv, lv in zip(bars, vals, xgb_vals, leaky_vals):
                    imp = (xv - v) / xv * 100
                    y_pos = v + (0.08 if ds == 'METR-LA' else 0.04)
                    if abs(y_pos - lv) < (0.28 if ds == 'METR-LA' else 0.12):
                        y_pos = max(v, lv) + (0.12 if ds == 'METR-LA' else 0.06)
                    ax.text(bar.get_x() + bar.get_width()/2, y_pos,
                            f'-{imp:.1f}%', ha='center', va='bottom', fontsize=7.8, fontweight='bold', color='#145A32',
                            bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.8))

        # Overlay horizontal dashed reference lines for [LEAKY] Offline-DWT at each horizon
        for hi, hz in enumerate(horizons):
            lv = RES['leakage'][ds][hz]['Offline-DWT-XGB [LEAKY]']['mae']
            ax.plot([hi - 0.43, hi + 0.43], [lv, lv], color='#C0392B', ls='--', lw=1.4,
                    label='Offline DWT [LEAKY ref.]' if hi == 0 else None)

        ax.set_xticks(x)
        ax.set_xticklabels(['15 min', '30 min', '60 min'])
        ax.set_ylabel('MAE (mph)')
        ax.set_title(title)
        ax.grid(True, axis='y', alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.07), frameon=True)
    plt.tight_layout()
    p = os.path.join(OUT_DIR, 'fig3_main_comparison.png')
    fig.savefig(p, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved:', p)

# ==============================================================================
# Fig 4: Ablation Study & Parameter Sensitivity (J and K up to All)
# ==============================================================================
def make_fig4():
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.1))

    # (a) Ablation at 60min (3-seed mean, normalized relative to Raw-12 = 100%)
    ab_keys = ['Raw-12', '+CAWT', '+CAWT+SparseSp (w/o Per)', '+CAWT+Per (w/o Sp)', '+Per+SparseSp (w/o CAWT)', 'CAWT-PST (Full)']
    ab_short = ['Raw-12', '+CAWT', 'w/o Per', 'w/o Sp', 'w/o CAWT', 'Full']
    metr_raw = RES['ablation']['METR-LA']['60min']['Raw-12']['mae_mean']
    pems_raw = RES['ablation']['PeMS04']['60min']['Raw-12']['mae_mean']
    metr_rel = [RES['ablation']['METR-LA']['60min'][k]['mae_mean'] / metr_raw * 100 for k in ab_keys]
    pems_rel = [RES['ablation']['PeMS04']['60min'][k]['mae_mean'] / pems_raw * 100 for k in ab_keys]

    x = np.arange(len(ab_short))
    w = 0.35
    ax1.bar(x - w/2, metr_rel, w, color='#2E86C1', label='METR-LA (60m)')
    ax1.bar(x + w/2, pems_rel, w, color='#28B463', label='PeMS04 (60m)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(ab_short, rotation=22, ha='right')
    ax1.set_ylabel('Relative MAE (% of Raw-12)')
    ax1.set_ylim(75, 103)
    ax1.set_title('(a) Component Ablation (60 min, 3-Seed)')
    ax1.legend(loc='upper right', fontsize=8)
    ax1.grid(True, axis='y', alpha=0.25)

    # (b) Sensitivity to CAWT level J (60min)
    Js = [1, 2, 3, 4, 5]
    j_metr = [RES['sensitivity']['METR-LA']['J'][str(j)]['mae'] for j in Js]
    j_pems = [RES['sensitivity']['PeMS04']['J'][str(j)]['mae'] for j in Js]
    ax2_r = ax2.twinx()
    l1 = ax2.plot(Js, j_metr, 'o-', color='#2E86C1', lw=2, ms=6, label='METR-LA (left)')
    l2 = ax2_r.plot(Js, j_pems, 's--', color='#28B463', lw=2, ms=6, label='PeMS04 (right)')
    ax2.set_xticks(Js)
    ax2.set_xlabel('CAWT Decomposition Level J')
    ax2.set_ylabel('METR-LA MAE (mph)', color='#2E86C1')
    ax2_r.set_ylabel('PeMS04 MAE (mph)', color='#28B463')
    ax2_r.spines['top'].set_visible(False)
    ax2.set_title('(b) Sensitivity to CAWT Level J')
    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], loc='upper right', fontsize=8)
    ax2.grid(True, alpha=0.25)

    # (c) Sensitivity to Sparse Spatial Top-K (60min, full U-curve up to All)
    Ks = ['0', '3', '5', '10', '20', '30', '50', '100', 'All']
    kx = np.arange(len(Ks))
    k_metr = [RES['sensitivity']['METR-LA']['K'][k]['mae'] for k in Ks]
    k_pems = [RES['sensitivity']['PeMS04']['K'][k]['mae'] for k in Ks]
    ax3_r = ax3.twinx()
    l3 = ax3.plot(kx, k_metr, 'o-', color='#2E86C1', lw=2, ms=5.5, label='METR-LA (left)')
    l4 = ax3_r.plot(kx, k_pems, 's--', color='#28B463', lw=2, ms=5.5, label='PeMS04 (right)')
    ax3.axvline(4, color='#7F8C8D', ls=':', lw=1.2)  # K=20 default
    ax3.set_xticks(kx)
    ax3.set_xticklabels(Ks, fontsize=8.2)
    ax3.set_xlabel('Sparse Spatial Neighbors K (Default: K=20)')
    ax3.set_ylabel('METR-LA MAE (mph)', color='#2E86C1')
    ax3_r.set_ylabel('PeMS04 MAE (mph)', color='#28B463')
    ax3_r.spines['top'].set_visible(False)
    ax3.set_title('(c) U-Shaped Over-Smoothing Curve of K')
    lines2 = l3 + l4
    ax3.legend(lines2, [l.get_label() for l in lines2], loc='upper right', fontsize=8)
    ax3.grid(True, alpha=0.25)

    plt.tight_layout()
    p = os.path.join(OUT_DIR, 'fig5_ablation_sensitivity.png')
    fig.savefig(p, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved:', p)

if __name__ == '__main__':
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print('All 4 SCI figures generated successfully.')
