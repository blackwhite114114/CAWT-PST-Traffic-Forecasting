"""
SCI-Grade Strictly Causal Multi-Scale Traffic Speed Forecasting Experiments
Datasets: METR-LA (207 nodes, masked y>0) & PeMS04 (307 nodes, speed)
All experiments strictly prevent future data leakage (except the explicitly labeled
[LEAKY] Offline-DWT baseline used solely to expose and quantify the leakage trap).
"""
import os, sys, time, json, warnings
warnings.filterwarnings('ignore')

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CODE_DIR)
DATA_DIR = os.path.join(ROOT_DIR, 'data')
RES_DIR = os.path.join(ROOT_DIR, 'results')
os.makedirs(RES_DIR, exist_ok=True)
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

import numpy as np
import pywt
from xgboost import XGBRegressor
from sklearn.linear_model import Ridge
from dl_univariate import UniRNN

OUT_TXT = os.path.join(RES_DIR, 'result_causal_sci.txt')
OUT_JSON = os.path.join(RES_DIR, 'result_causal_sci.json')

HISTORY = 12
HORIZONS = [3, 6, 12]  # 15, 30, 60 min
STRIDE = 12
TR, VA = 0.6, 0.8
SEEDS = [42, 102, 202]
DL_TRAIN_CAP = 30000
DL_EPOCHS = 25

def log(msg=''):
    print(msg, flush=True)
    with open(OUT_TXT, 'a', encoding='utf-8') as f:
        f.write(str(msg) + '\n')

def masked_metrics(yt, yp, mask_zero=True):
    m = (yt > 1e-3) if mask_zero else np.ones_like(yt, dtype=bool)
    yt_m, yp_m = yt[m], yp[m]
    mae = float(np.mean(np.abs(yt_m - yp_m)))
    rmse = float(np.sqrt(np.mean((yt_m - yp_m) ** 2)))
    m_mape = yt_m > 1.0
    mape = float(np.mean(np.abs((yt_m[m_mape] - yp_m[m_mape]) / yt_m[m_mape])) * 100.0)
    return {'mae': mae, 'rmse': rmse, 'mape': mape}

def cawt_decompose(data, J=4):
    """
    Strictly Causal A Trous Wavelet Transform (CAWT).
    At time t, c_j(t) = 0.5 * (c_{j-1}(t) + c_{j-1}(t - 2^{j-1})), d_j(t) = c_{j-1}(t) - c_j(t).
    Depends strictly on tau <= t. Exact reconstruction: c_J + sum d_j == data.
    """
    c = data.astype(np.float32).copy()
    details = []
    for j in range(1, J + 1):
        shift = 2 ** (j - 1)
        c_prev = np.empty_like(c)
        c_prev[:shift] = c[:shift]
        c_prev[shift:] = c[:-shift]
        c_next = 0.5 * (c + c_prev)
        details.append(c - c_next)
        c = c_next
    return np.stack([c] + details, axis=-1)

def offline_noncausal_dwt(data, wavelet='db4', J=3):
    """Non-causal full-series DWT (LEAKY baseline to expose the data leakage trap)."""
    T, N = data.shape
    out = np.zeros((T, N, J + 1), dtype=np.float32)
    for n in range(N):
        cf = pywt.wavedec(data[:, n], wavelet, level=J, mode='periodization')
        out[:, n, 0] = pywt.waverec([cf[0]] + [np.zeros_like(x) for x in cf[1:]], wavelet, mode='periodization')[:T]
        for j in range(1, J + 1):
            c2 = [np.zeros_like(x) for x in cf]
            c2[j] = cf[j]
            out[:, n, j] = pywt.waverec(c2, wavelet, mode='periodization')[:T]
    return out

def windowed_causal_dwt_feats(raw12, wavelet='db4', J=2, mode='symmetric'):
    """
    Strictly causal windowed DWT applied independently inside each 12-step history window.
    raw12: (nt, N, 12) -> returns (nt, N, (J+1)*5)
    Vectorized across (nt, N) using pywt.wavedec along axis=-1!
    """
    cf = pywt.wavedec(raw12, wavelet, level=J, mode=mode, axis=-1)
    feats = []
    # Approximation
    ca = pywt.waverec([cf[0]] + [np.zeros_like(x) for x in cf[1:]], wavelet, mode=mode, axis=-1)[..., :12]
    feats.append(np.stack([ca[..., -1], ca.mean(-1), ca.std(-1), ca[..., -1] - ca[..., 0], ca[..., -3:].mean(-1)], axis=-1))
    for j in range(1, J + 1):
        c2 = [np.zeros_like(x) for x in cf]
        c2[j] = cf[j]
        dj = pywt.waverec(c2, wavelet, mode=mode, axis=-1)[..., :12]
        feats.append(np.stack([dj[..., -1], dj.mean(-1), dj.std(-1), dj[..., -1] - dj[..., 0], dj[..., -3:].mean(-1)], axis=-1))
    return np.concatenate(feats, axis=-1).astype(np.float32)

def build_sparse_adj(tr_data, mask_zero=True, K=5, dense_thr=None):
    """Build spatial adjacency matrix STRICTLY on training set."""
    if mask_zero:
        col_mean = np.where(tr_data.sum(0) > 0, tr_data.sum(0) / np.maximum((tr_data > 0).sum(0), 1), 0.0)
        tr_clean = np.where(tr_data > 0, tr_data, col_mean[None, :])
    else:
        tr_clean = tr_data
    corr = np.nan_to_num(np.corrcoef(tr_clean.T), nan=0.0)
    N = corr.shape[0]
    np.fill_diagonal(corr, -1.0)
    adj = np.zeros((N, N), dtype=np.float32)
    if dense_thr is not None:
        mask = corr > dense_thr
        adj[mask] = corr[mask]
        rs = adj.sum(axis=1, keepdims=True)
        adj = np.divide(adj, rs, out=np.zeros_like(adj), where=rs > 0)
        density = float(mask.mean())
        return adj, tr_clean, density
    if K == 0:
        return adj, tr_clean, 0.0
    for i in range(N):
        idx = np.argsort(corr[i])[-K:]
        w = np.maximum(corr[i, idx], 0.0)
        if w.sum() > 0:
            adj[i, idx] = w / w.sum()
    density = float((adj > 0).mean())
    return adj, tr_clean, density

def extract_cawt_feats(cawt, ts_list, J=4):
    """Extract strictly causal multi-scale features at t-1 from CAWT tensor (T, N, J+1)."""
    cur = cawt[ts_list - 1]
    prev1 = cawt[ts_list - 2]
    prev3 = cawt[ts_list - 4]
    diff1 = cur - prev1
    diff3 = cur - prev3
    energy = np.stack([
        np.mean(np.stack([cawt[ts_list - 6 + k, :, s] ** 2 for k in range(6)], axis=-1), axis=-1)
        for s in range(1, J + 1)
    ], axis=-1)
    return np.concatenate([cur, diff1, diff3, energy], axis=-1).astype(np.float32)

def fit_eval_xgb(X_3d, y_2d, ts_grid, tr_end, va_end, mask_zero=True, seed=42):
    X = X_3d.reshape(-1, X_3d.shape[-1]).astype(np.float32)
    yv = y_2d.reshape(-1).astype(np.float32)
    tv = ts_grid.reshape(-1)
    mtr = tv < tr_end
    mva = (tv >= tr_end) & (tv < va_end)
    mte = tv >= va_end
    if mask_zero:
        mtr = mtr & (yv > 1e-3)
        mva = mva & (yv > 1e-3)
    t0 = time.time()
    m = XGBRegressor(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        objective='reg:absoluteerror', eval_metric='mae',
        early_stopping_rounds=25, random_state=seed, n_jobs=4, tree_method='hist'
    )
    m.fit(X[mtr], yv[mtr], eval_set=[(X[mva], yv[mva])], verbose=False)
    p = m.predict(X[mte])
    elapsed = time.time() - t0
    res = masked_metrics(yv[mte], p, mask_zero=mask_zero)
    res['time_s'] = round(elapsed, 2)
    res['best_iter'] = int(m.best_iteration)
    return res

def fit_eval_ridge(X_3d, y_2d, ts_grid, tr_end, va_end, mask_zero=True):
    X = X_3d.reshape(-1, X_3d.shape[-1]).astype(np.float32)
    yv = y_2d.reshape(-1).astype(np.float32)
    tv = ts_grid.reshape(-1)
    mtr = tv < tr_end
    mte = tv >= va_end
    if mask_zero:
        mtr = mtr & (yv > 1e-3)
    t0 = time.time()
    mu, sd = X[mtr].mean(0), X[mtr].std(0) + 1e-6
    m = Ridge(alpha=10.0)
    m.fit((X[mtr] - mu) / sd, yv[mtr])
    p = m.predict((X[mte] - mu) / sd)
    elapsed = time.time() - t0
    res = masked_metrics(yv[mte], p, mask_zero=mask_zero)
    res['time_s'] = round(elapsed, 2)
    return res

def fit_eval_rnn(raw12, y_2d, ts_grid, tr_end, va_end, mask_zero=True, cell='lstm', seed=42):
    X = raw12.reshape(-1, HISTORY, 1).astype(np.float32)
    yv = y_2d.reshape(-1).astype(np.float32)
    last = raw12[:, :, -1].reshape(-1).astype(np.float32)
    tv = ts_grid.reshape(-1)
    mtr = tv < tr_end
    mva = (tv >= tr_end) & (tv < va_end)
    mte = tv >= va_end
    if mask_zero:
        mtr = mtr & (yv > 1e-3) & (last > 1e-3)
        mva = mva & (yv > 1e-3) & (last > 1e-3)
    idx_tr = np.where(mtr)[0]
    if len(idx_tr) > DL_TRAIN_CAP:
        idx_tr = np.sort(np.random.default_rng(seed).choice(idx_tr, DL_TRAIN_CAP, replace=False))
    idx_va = np.where(mva)[0]
    if len(idx_va) > DL_TRAIN_CAP // 2:
        idx_va = np.sort(np.random.default_rng(seed + 1).choice(idx_va, DL_TRAIN_CAP // 2, replace=False))
    t0 = time.time()
    model = UniRNN(hidden_dim=32, seed=seed, cell=cell)
    model.fit(X[idx_tr], yv[idx_tr] - last[idx_tr], X[idx_va], yv[idx_va] - last[idx_va],
              epochs=DL_EPOCHS, batch=256, lr=0.005, patience=6)
    pred = model.predict(X[mte]) + last[mte]
    elapsed = time.time() - t0
    res = masked_metrics(yv[mte], pred, mask_zero=mask_zero)
    res['time_s'] = round(elapsed, 2)
    return res

def load_data(name):
    if name == 'METR-LA':
        d = np.load(os.path.join(DATA_DIR, 'metr-la.npz'), allow_pickle=True)
        return d['data'][:, :, 0].astype(np.float32), True
    else:
        d = np.load(os.path.join(DATA_DIR, 'pems04.npz'), allow_pickle=True)
        return (d['data'][:, :, 2].astype(np.float32) / float(d['scale'])), False

def main():
    with open(OUT_TXT, 'w', encoding='utf-8') as f:
        f.write('')
    all_res = {'main': {}, 'leakage': {}, 'ablation': {}, 'sensitivity': {}, 'timing': {}}
    log('=' * 78)
    log('SCI-Grade Strictly Causal Multi-Scale Traffic Speed Forecasting Experiments')
    log(f'Start: {time.strftime("%Y-%m-%d %H:%M:%S")} | STRIDE={STRIDE} | SEEDS={SEEDS}')
    log('=' * 78)

    for name in ['METR-LA', 'PeMS04']:
        data, mask_zero = load_data(name)
        T, N = data.shape
        tr_end, va_end = int(T * TR), int(T * VA)
        log(f'\n>>> Dataset: {name} | Shape={data.shape} | mask_zero={mask_zero} | split=({tr_end}, {va_end})')

        # 1. Precompute CAWT (strictly causal) and Offline DWT (leaky baseline)
        t0 = time.time()
        cawt4 = cawt_decompose(data, J=4)
        t_cawt = time.time() - t0

        t0 = time.time()
        nc_dwt = offline_noncausal_dwt(data, 'db4', 3)
        t_nc = time.time() - t0

        # 2. Build sparse Top-K=5 adjacency strictly on training set
        adj_k5, tr_clean, dens_k5 = build_sparse_adj(data[:tr_end], mask_zero=mask_zero, K=5)
        nbr_k5 = data @ adj_k5.T
        nbr_cawt = cawt_decompose(nbr_k5, J=3)

        # Also build dense adjacency (thr=0.6) strictly on training set for ablation comparison
        adj_dense, _, dens_dense = build_sparse_adj(data[:tr_end], mask_zero=mask_zero, dense_thr=0.6)
        nbr_dense = data @ adj_dense.T
        nbr_dense_cawt = cawt_decompose(nbr_dense, J=3)

        all_res['timing'][name] = {
            'cawt_s': round(t_cawt, 3),
            'offline_dwt_s': round(t_nc, 3),
            'adj_k5_density': round(dens_k5, 4),
            'adj_dense_density': round(dens_dense, 4),
        }
        log(f'  Precompute: CAWT={t_cawt:.3f}s | Offline-DWT={t_nc:.3f}s | dens(K=5)={dens_k5:.4f} | dens(thr=0.6)={dens_dense:.4f}')

        all_res['main'][name] = {}
        all_res['leakage'][name] = {}
        all_res['ablation'][name] = {}

        for hz in HORIZONS:
            hz_key = f'{hz*5}min'
            log(f'\n  --- {name} | Horizon {hz_key} ---')
            ts_list = np.arange(288, T - hz, STRIDE)
            ts_grid = np.broadcast_to(ts_list[:, None], (len(ts_list), N))
            y = data[ts_list + hz - 1]

            # Raw 12 steps
            raw12 = np.stack([data[ts_list - 12 + k] for k in range(12)], axis=-1).astype(np.float32)

            # HA baseline (test set)
            mte = ts_grid.reshape(-1) >= va_end
            ha_pred = raw12.mean(axis=-1).reshape(-1)[mte]
            res_ha = masked_metrics(y.reshape(-1)[mte], ha_pred, mask_zero=mask_zero)

            # Offline-DWT [LEAKY]
            leaky_feats = []
            for s in range(4):
                w = np.stack([nc_dwt[ts_list - 12 + k, :, s] for k in range(12)], axis=-1)
                leaky_feats.append(np.stack([w[..., -1], w.mean(-1), w.std(-1), w[..., -1]-w[..., 0], w[..., -3:].mean(-1)], axis=-1))
            X_leaky = np.concatenate(leaky_feats, axis=-1).astype(np.float32)

            # Windowed Causal DWT (strictly inside 12-step window)
            t0 = time.time()
            X_wdwt = windowed_causal_dwt_feats(raw12, 'db4', 2, 'symmetric')
            t_wdwt = time.time() - t0
            X_raw_wdwt = np.concatenate([raw12, X_wdwt], axis=-1)

            # CAWT features
            X_cawt = extract_cawt_feats(cawt4, ts_list, J=4)
            X_raw_cawt = np.concatenate([raw12, X_cawt], axis=-1)

            # Periodic + Time + Node identity (strictly causal)
            tod = (ts_list % 288)[:, None]
            tod_sin = np.broadcast_to(np.sin(2*np.pi*tod/288), (len(ts_list), N))[..., None]
            tod_cos = np.broadcast_to(np.cos(2*np.pi*tod/288), (len(ts_list), N))[..., None]
            dow = ((ts_list // 288) % 7)[:, None]
            dow_sin = np.broadcast_to(np.sin(2*np.pi*dow/7), (len(ts_list), N))[..., None]
            dow_cos = np.broadcast_to(np.cos(2*np.pi*dow/7), (len(ts_list), N))[..., None]
            day_target = data[ts_list - 288 + hz - 1][..., None]
            day_cur = data[ts_list - 288 - 1][..., None]
            day_delta = day_target - day_cur
            day_cawt_t = cawt4[ts_list - 288 + hz - 1, :, 0:1]
            node_mean = np.broadcast_to(tr_clean.mean(axis=0)[None, :], (len(ts_list), N))[..., None]
            node_std = np.broadcast_to(tr_clean.std(axis=0)[None, :], (len(ts_list), N))[..., None]

            X_per = np.concatenate([day_target, day_cur, day_delta, day_cawt_t, tod_sin, tod_cos, dow_sin, dow_cos, node_mean, node_std], axis=-1).astype(np.float32)

            # Sparse spatial features (K=5)
            X_sp_k5 = np.concatenate([
                nbr_k5[ts_list - 1][..., None],
                (nbr_k5[ts_list - 1] - nbr_k5[ts_list - 4])[..., None],
                (data[ts_list - 1] - nbr_k5[ts_list - 1])[..., None],
                nbr_cawt[ts_list - 1, :, 0:1]
            ], axis=-1).astype(np.float32)

            # Dense spatial features (thr=0.6)
            X_sp_dense = np.concatenate([
                nbr_dense[ts_list - 1][..., None],
                (nbr_dense[ts_list - 1] - nbr_dense[ts_list - 4])[..., None],
                (data[ts_list - 1] - nbr_dense[ts_list - 1])[..., None],
                nbr_dense_cawt[ts_list - 1, :, 0:1]
            ], axis=-1).astype(np.float32)

            X_full = np.concatenate([raw12, X_cawt, X_per, X_sp_k5], axis=-1)
            X_no_cawt = np.concatenate([raw12, X_per, X_sp_k5], axis=-1)
            X_no_sp = np.concatenate([raw12, X_cawt, X_per], axis=-1)
            X_no_per = np.concatenate([raw12, X_cawt, X_sp_k5], axis=-1)
            X_dense_full = np.concatenate([raw12, X_cawt, X_per, X_sp_dense], axis=-1)

            # --- Leakage comparison ---
            res_leaky = fit_eval_xgb(X_leaky, y, ts_grid, tr_end, va_end, mask_zero, seed=42)
            res_wdwt = fit_eval_xgb(X_raw_wdwt, y, ts_grid, tr_end, va_end, mask_zero, seed=42)
            res_wdwt['prep_s'] = round(t_wdwt, 2)

            # --- Multi-seed for Raw-XGB, CAWT-XGB, CAWT-PST ---
            ms_raw, ms_cawt, ms_full = [], [], []
            for sd in SEEDS:
                ms_raw.append(fit_eval_xgb(raw12, y, ts_grid, tr_end, va_end, mask_zero, seed=sd))
                ms_cawt.append(fit_eval_xgb(X_raw_cawt, y, ts_grid, tr_end, va_end, mask_zero, seed=sd))
                ms_full.append(fit_eval_xgb(X_full, y, ts_grid, tr_end, va_end, mask_zero, seed=sd))

            def agg(lst):
                return {
                    'mae_mean': float(np.mean([x['mae'] for x in lst])),
                    'mae_std': float(np.std([x['mae'] for x in lst])),
                    'rmse_mean': float(np.mean([x['rmse'] for x in lst])),
                    'rmse_std': float(np.std([x['rmse'] for x in lst])),
                    'mape_mean': float(np.mean([x['mape'] for x in lst])),
                    'mape_std': float(np.std([x['mape'] for x in lst])),
                    'time_s': float(np.mean([x['time_s'] for x in lst])),
                }

            res_raw_agg = agg(ms_raw)
            res_cawt_agg = agg(ms_cawt)
            res_full_agg = agg(ms_full)

            # --- Linear & Deep baselines ---
            res_ridge = fit_eval_ridge(raw12, y, ts_grid, tr_end, va_end, mask_zero)
            res_cawt_ridge = fit_eval_ridge(X_raw_cawt, y, ts_grid, tr_end, va_end, mask_zero)
            res_full_ridge = fit_eval_ridge(X_full, y, ts_grid, tr_end, va_end, mask_zero)
            res_lstm = fit_eval_rnn(raw12, y, ts_grid, tr_end, va_end, mask_zero, cell='lstm', seed=42)
            res_gru = fit_eval_rnn(raw12, y, ts_grid, tr_end, va_end, mask_zero, cell='gru', seed=42)

            # --- Ablations (seed=42) ---
            res_ab_no_cawt = fit_eval_xgb(X_no_cawt, y, ts_grid, tr_end, va_end, mask_zero, seed=42)
            res_ab_no_sp = fit_eval_xgb(X_no_sp, y, ts_grid, tr_end, va_end, mask_zero, seed=42)
            res_ab_no_per = fit_eval_xgb(X_no_per, y, ts_grid, tr_end, va_end, mask_zero, seed=42)
            res_ab_dense = fit_eval_xgb(X_dense_full, y, ts_grid, tr_end, va_end, mask_zero, seed=42)

            all_res['leakage'][name][hz_key] = {
                'Raw-XGB': ms_raw[0],
                'Offline-DWT-XGB [LEAKY]': res_leaky,
                'Window-DWT-XGB [Causal]': res_wdwt,
                'CAWT-XGB [Causal]': ms_cawt[0],
            }
            all_res['main'][name][hz_key] = {
                'HA': res_ha,
                'Ridge': res_ridge,
                'CAWT-Ridge': res_cawt_ridge,
                'CAWT-PST-Ridge': res_full_ridge,
                'LSTM': res_lstm,
                'GRU': res_gru,
                'XGBoost': res_raw_agg,
                'CAWT-XGB': res_cawt_agg,
                'CAWT-PST (Ours)': res_full_agg,
            }
            all_res['ablation'][name][hz_key] = {
                'Raw-12': ms_raw[0],
                '+CAWT': ms_cawt[0],
                '+CAWT+SparseSp (w/o Per)': res_ab_no_per,
                '+CAWT+Per (w/o Sp)': res_ab_no_sp,
                '+Per+SparseSp (w/o CAWT)': res_ab_no_cawt,
                '+CAWT+Per+DenseSp(0.6)': res_ab_dense,
                'CAWT-PST (Full)': ms_full[0],
            }

            log(f"    [LEAKY] Offline-DWT  MAE={res_leaky['mae']:.3f}  RMSE={res_leaky['rmse']:.3f}  MAPE={res_leaky['mape']:.2f}%")
            log(f"    HA                   MAE={res_ha['mae']:.3f}  RMSE={res_ha['rmse']:.3f}  MAPE={res_ha['mape']:.2f}%")
            log(f"    Ridge                MAE={res_ridge['mae']:.3f}  RMSE={res_ridge['rmse']:.3f}  MAPE={res_ridge['mape']:.2f}%")
            log(f"    CAWT-Ridge           MAE={res_cawt_ridge['mae']:.3f}  RMSE={res_cawt_ridge['rmse']:.3f}  MAPE={res_cawt_ridge['mape']:.2f}%")
            log(f"    LSTM                 MAE={res_lstm['mae']:.3f}  RMSE={res_lstm['rmse']:.3f}  MAPE={res_lstm['mape']:.2f}% ({res_lstm['time_s']}s)")
            log(f"    GRU                  MAE={res_gru['mae']:.3f}  RMSE={res_gru['rmse']:.3f}  MAPE={res_gru['mape']:.2f}% ({res_gru['time_s']}s)")
            log(f"    XGBoost (3-seed)     MAE={res_raw_agg['mae_mean']:.3f}±{res_raw_agg['mae_std']:.3f}  RMSE={res_raw_agg['rmse_mean']:.3f}  MAPE={res_raw_agg['mape_mean']:.2f}%")
            log(f"    Window-DWT [Causal]  MAE={res_wdwt['mae']:.3f}  RMSE={res_wdwt['rmse']:.3f}  (prep={res_wdwt['prep_s']}s)")
            log(f"    CAWT-XGB (3-seed)    MAE={res_cawt_agg['mae_mean']:.3f}±{res_cawt_agg['mae_std']:.3f}  RMSE={res_cawt_agg['rmse_mean']:.3f}  MAPE={res_cawt_agg['mape_mean']:.2f}%")
            log(f"    CAWT-PST (3-seed)    MAE={res_full_agg['mae_mean']:.3f}±{res_full_agg['mae_std']:.3f}  RMSE={res_full_agg['rmse_mean']:.3f}  MAPE={res_full_agg['mape_mean']:.2f}% ({res_full_agg['time_s']:.1f}s)")
            log(f"    Ablation: w/o CAWT={res_ab_no_cawt['mae']:.3f} | w/o Sp={res_ab_no_sp['mae']:.3f} | w/o Per={res_ab_no_per['mae']:.3f} | DenseSp={res_ab_dense['mae']:.3f}")

        # --- Parameter Sensitivity on 60min (where multi-scale & spatial effects are clearest) ---
        log(f'\n  --- {name} | Parameter Sensitivity (60min) ---')
        hz = 12
        ts_list = np.arange(288, T - hz, STRIDE)
        ts_grid = np.broadcast_to(ts_list[:, None], (len(ts_list), N))
        y = data[ts_list + hz - 1]
        raw12 = np.stack([data[ts_list - 12 + k] for k in range(12)], axis=-1).astype(np.float32)

        sens_J = {}
        for J_val in [1, 2, 3, 4, 5]:
            c_j = cawt_decompose(data, J=J_val)
            x_j = np.concatenate([raw12, extract_cawt_feats(c_j, ts_list, J=J_val)], axis=-1)
            r_j = fit_eval_xgb(x_j, y, ts_grid, tr_end, va_end, mask_zero, seed=42)
            sens_J[str(J_val)] = r_j
            log(f"    Sensitivity J={J_val}: MAE={r_j['mae']:.3f} RMSE={r_j['rmse']:.3f}")

        # Sensitivity K on CAWT-PST (60min)
        tod = (ts_list % 288)[:, None]
        tod_sin = np.broadcast_to(np.sin(2*np.pi*tod/288), (len(ts_list), N))[..., None]
        tod_cos = np.broadcast_to(np.cos(2*np.pi*tod/288), (len(ts_list), N))[..., None]
        dow = ((ts_list // 288) % 7)[:, None]
        dow_sin = np.broadcast_to(np.sin(2*np.pi*dow/7), (len(ts_list), N))[..., None]
        dow_cos = np.broadcast_to(np.cos(2*np.pi*dow/7), (len(ts_list), N))[..., None]
        day_target = data[ts_list - 288 + hz - 1][..., None]
        day_cur = data[ts_list - 288 - 1][..., None]
        day_delta = day_target - day_cur
        day_cawt_t = cawt4[ts_list - 288 + hz - 1, :, 0:1]
        node_mean = np.broadcast_to(tr_clean.mean(axis=0)[None, :], (len(ts_list), N))[..., None]
        node_std = np.broadcast_to(tr_clean.std(axis=0)[None, :], (len(ts_list), N))[..., None]
        X_per = np.concatenate([day_target, day_cur, day_delta, day_cawt_t, tod_sin, tod_cos, dow_sin, dow_cos, node_mean, node_std], axis=-1).astype(np.float32)
        X_cawt = extract_cawt_feats(cawt4, ts_list, J=4)

        sens_K = {}
        for K_val in [0, 3, 5, 10, 20]:
            if K_val == 0:
                x_k = np.concatenate([raw12, X_cawt, X_per], axis=-1)
            else:
                ak, _, _ = build_sparse_adj(data[:tr_end], mask_zero=mask_zero, K=K_val)
                nk = data @ ak.T
                nkc = cawt_decompose(nk, J=3)
                x_sp = np.concatenate([
                    nk[ts_list - 1][..., None],
                    (nk[ts_list - 1] - nk[ts_list - 4])[..., None],
                    (data[ts_list - 1] - nk[ts_list - 1])[..., None],
                    nkc[ts_list - 1, :, 0:1]
                ], axis=-1).astype(np.float32)
                x_k = np.concatenate([raw12, X_cawt, X_per, x_sp], axis=-1)
            r_k = fit_eval_xgb(x_k, y, ts_grid, tr_end, va_end, mask_zero, seed=42)
            sens_K[str(K_val)] = r_k
            log(f"    Sensitivity K={K_val}: MAE={r_k['mae']:.3f} RMSE={r_k['rmse']:.3f}")

        all_res['sensitivity'][name] = {'J': sens_J, 'K': sens_K}

    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(all_res, f, indent=2, ensure_ascii=False)
    log(f'\nAll experiments finished at {time.strftime("%Y-%m-%d %H:%M:%S")}. Saved to {OUT_JSON}')

if __name__ == '__main__':
    main()
