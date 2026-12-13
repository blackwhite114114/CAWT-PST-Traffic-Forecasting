"""
Fair GPU Deep Spatio-Temporal & Time-Series Baselines on RTX 2060:
  - METR-LA (all 207 nodes, causal LOCF input, raw masked y > 0)
  - PeMS04 (all 307 nodes, speed channel)
  - Chronological 6:2:2 split, HISTORY=12, HORIZONS=[3, 6, 12]
  - Strict zero future leakage (LOCF, normalization & spatial graph on training set ONLY)

Part A — Full-Data Fair Protocol (STRIDE=1 + Time-of-Day sin/cos channels):
  1. LSTM (PyTorch GPU, full training data, NO subsampling cap)
  2. GRU  (PyTorch GPU, full training data, NO subsampling cap)
  3. DLinear (STRIDE=1 + ToD)
  4. CAWT-DLinear (STRIDE=1 + ToD + CAWT)
  5. STGCN (STRIDE=1 + ToD, train-only sparse Top-10 graph)
  6. Graph WaveNet (STRIDE=1 + ToD, train-only sparse Top-10 + adaptive adjacency)

Part B — Small-Sample Robustness Protocol (STRIDE=12 + Time-of-Day):
  - STGCN (STRIDE=12 + ToD)
  - Graph WaveNet (STRIDE=12 + ToD)

All models are evaluated on the EXACT same test timestamps as experiment_causal_sci.py
and report training time + single-step online inference latency (ms).
"""
import os, sys, time, json, warnings
warnings.filterwarnings('ignore')

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CODE_DIR)
DATA_DIR = os.path.join(ROOT_DIR, 'data')
RES_DIR = os.path.join(ROOT_DIR, 'results')
os.makedirs(RES_DIR, exist_ok=True)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

OUT_TXT = os.path.join(RES_DIR, 'result_gpu_baselines.txt')
OUT_JSON = os.path.join(RES_DIR, 'result_gpu_baselines.json')

HISTORY = 12
HORIZONS = [3, 6, 12]
TEST_STRIDE = 12
TR, VA = 0.6, 0.8
SEED = 42

with open(OUT_TXT, 'w', encoding='utf-8') as f:
    f.write('')

def log(msg=''):
    print(msg, flush=True)
    with open(OUT_TXT, 'a', encoding='utf-8') as f:
        f.write(str(msg) + '\n')

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def causal_locf(data, tr_end):
    """Strictly causal LOCF for missing zeros on input features ONLY."""
    T, N = data.shape
    tr = data[:tr_end]
    valid_cnt = (tr > 1e-3).sum(0)
    col_mean = np.where(valid_cnt > 0, tr.sum(0) / np.maximum(valid_cnt, 1), 0.0).astype(np.float32)
    out = data.astype(np.float32).copy()
    cur = col_mean.copy()
    for t in range(T):
        v = out[t] > 1e-3
        cur = np.where(v, out[t], cur)
        out[t] = cur
    return out

def masked_metrics(yt, yp, mask_zero=True):
    m = (yt > 1e-3) if mask_zero else np.ones_like(yt, dtype=bool)
    yt_m, yp_m = yt[m], yp[m]
    mae = float(np.mean(np.abs(yt_m - yp_m)))
    rmse = float(np.sqrt(np.mean((yt_m - yp_m) ** 2)))
    m_mape = yt_m > 1.0
    mape = float(np.mean(np.abs((yt_m[m_mape] - yp_m[m_mape]) / yt_m[m_mape])) * 100.0)
    return {'mae': mae, 'rmse': rmse, 'mape': mape}

def masked_mae_loss(pred, target, mask_zero=True):
    if mask_zero:
        mask = (target > 1e-3).float()
        denom = torch.clamp(mask.sum(), min=1.0)
        return (torch.abs(pred - target) * mask).sum() / denom
    return torch.mean(torch.abs(pred - target))

def cawt_decompose(data, J=4):
    """Strictly Causal A Trous Wavelet Transform: (T, N) -> (T, N, J+1)."""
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

def build_sparse_adj(tr_data, mask_zero=True, K=10):
    """Build normalized sparse Top-K adjacency matrix STRICTLY on training set."""
    if mask_zero:
        col_mean = np.where(tr_data.sum(0) > 0, tr_data.sum(0) / np.maximum((tr_data > 0).sum(0), 1), 0.0)
        tr_clean = np.where(tr_data > 0, tr_data, col_mean[None, :])
    else:
        tr_clean = tr_data
    corr = np.nan_to_num(np.corrcoef(tr_clean.T), nan=0.0)
    N = corr.shape[0]
    adj = np.eye(N, dtype=np.float32)
    np.fill_diagonal(corr, -1.0)
    for i in range(N):
        idx = np.argsort(corr[i])[-K:]
        w = np.maximum(corr[i, idx], 0.0)
        adj[i, idx] = w
    # Symmetric / row normalization
    deg = adj.sum(axis=1, keepdims=True)
    adj_norm = np.divide(adj, deg, out=np.zeros_like(adj), where=deg > 0)
    return adj_norm.astype(np.float32)

def load_data(name):
    if name == 'METR-LA':
        d = np.load(os.path.join(DATA_DIR, 'metr-la.npz'), allow_pickle=True)
        return d['data'][:, :, 0].astype(np.float32), True
    else:
        d = np.load(os.path.join(DATA_DIR, 'pems04.npz'), allow_pickle=True)
        return (d['data'][:, :, 2].astype(np.float32) / float(d['scale'])), False

# ==============================================================================
# Model 0: Shared PyTorch GPU LSTM / GRU (Full Training Data, NO Subsampling)
# ==============================================================================
class SharedRNNNet(nn.Module):
    def __init__(self, in_c=3, hid_c=64, pred_len=12, cell='lstm'):
        super().__init__()
        rnn_cls = nn.LSTM if cell == 'lstm' else nn.GRU
        self.rnn = rnn_cls(input_size=in_c, hidden_size=hid_c, num_layers=1, batch_first=True)
        self.head = nn.Linear(hid_c, pred_len)

    def forward(self, x):
        # x: (B, T, N, C) -> (B*N, T, C)
        B, T, N, C = x.shape
        xf = x.permute(0, 2, 1, 3).reshape(B * N, T, C)
        h_seq, _ = self.rnn(xf)
        delta = self.head(h_seq[:, -1, :])  # (B*N, pred_len)
        last_speed = xf[:, -1, 0:1]         # residual anchor on normalized speed
        out = (last_speed + delta).reshape(B, N, -1).permute(0, 2, 1)  # (B, pred_len, N)
        return out

# ==============================================================================
# Model 1: DLinear (Trend-Seasonal Decomposition Linear Model)
# ==============================================================================
class DLinearNet(nn.Module):
    def __init__(self, seq_len=12, pred_len=12, in_channels=1, kernel_size=3):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg_pool = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)
        self.linear_seasonal = nn.Linear(seq_len * in_channels, pred_len)
        self.linear_trend = nn.Linear(seq_len * in_channels, pred_len)

    def forward(self, x):
        # x: (B, T, N, C)
        B, T, N, C = x.shape
        x_flat = x.permute(0, 2, 3, 1).reshape(B * N, C, T)
        pad_left = (self.kernel_size - 1) // 2
        pad_right = self.kernel_size - 1 - pad_left
        x_pad = F.pad(x_flat, (pad_left, pad_right), mode='replicate')
        trend = self.avg_pool(x_pad)
        seasonal = x_flat - trend
        out = self.linear_seasonal(seasonal.reshape(B * N, -1)) + self.linear_trend(trend.reshape(B * N, -1))
        return out.reshape(B, N, -1).permute(0, 2, 1)  # (B, pred_len, N)

# ==============================================================================
# Model 2: STGCN (Spatio-Temporal Graph Convolutional Network)
# ==============================================================================
class STConvBlock(nn.Module):
    def __init__(self, in_c, hid_c, out_c, kt=3):
        super().__init__()
        self.tconv1 = nn.Conv2d(in_c, 2 * hid_c, kernel_size=(kt, 1), padding=(kt // 2, 0))
        self.gconv = nn.Linear(hid_c, hid_c)
        self.tconv2 = nn.Conv2d(hid_c, 2 * out_c, kernel_size=(kt, 1), padding=(kt // 2, 0))
        self.res = nn.Conv2d(in_c, out_c, kernel_size=(1, 1)) if in_c != out_c else nn.Identity()
        self.norm = nn.LayerNorm(out_c)

    def forward(self, x, adj):
        # x: (B, C, T, N)
        res = self.res(x)
        h = self.tconv1(x)
        p, q = torch.chunk(h, 2, dim=1)
        h = p * torch.sigmoid(q)
        # Spatial graph convolution: A * H * W
        h = torch.einsum('nm,bctm->bctn', adj, h)
        h = F.relu(self.gconv(h.permute(0, 2, 3, 1))).permute(0, 3, 1, 2)
        h = self.tconv2(h)
        p2, q2 = torch.chunk(h, 2, dim=1)
        h = p2 * torch.sigmoid(q2)
        out = h + res
        out = self.norm(out.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return out

class STGCNNet(nn.Module):
    def __init__(self, num_nodes, in_c=1, hid_c=32, pred_len=12, adj=None):
        super().__init__()
        self.register_buffer('adj', torch.tensor(adj, dtype=torch.float32))
        self.block1 = STConvBlock(in_c, hid_c, hid_c, kt=3)
        self.block2 = STConvBlock(hid_c, hid_c, hid_c, kt=3)
        self.out_conv = nn.Conv2d(hid_c, pred_len, kernel_size=(12, 1))

    def forward(self, x):
        # x: (B, T, N, C) -> (B, C, T, N)
        h = x.permute(0, 3, 1, 2)
        h = self.block1(h, self.adj)
        h = self.block2(h, self.adj)
        out = self.out_conv(h)  # (B, pred_len, 1, N)
        return out.squeeze(2)   # (B, pred_len, N)

# ==============================================================================
# Model 3: Graph WaveNet (Dilated Gated TCN + Learnable Adaptive Adjacency)
# ==============================================================================
class GraphWaveNet(nn.Module):
    def __init__(self, num_nodes, in_c=1, hid_c=32, skip_c=64, pred_len=12, adj=None, emb_dim=10):
        super().__init__()
        self.register_buffer('adj', torch.tensor(adj, dtype=torch.float32))
        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, emb_dim) * 0.1)
        self.nodevec2 = nn.Parameter(torch.randn(emb_dim, num_nodes) * 0.1)
        self.start_conv = nn.Conv2d(in_c, hid_c, kernel_size=(1, 1))

        self.dilations = [1, 2, 4, 1]
        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.gconvs = nn.ModuleList()
        self.bns = nn.ModuleList()

        for d in self.dilations:
            self.filter_convs.append(nn.Conv2d(hid_c, hid_c, kernel_size=(2, 1), dilation=(d, 1)))
            self.gate_convs.append(nn.Conv2d(hid_c, hid_c, kernel_size=(2, 1), dilation=(d, 1)))
            self.skip_convs.append(nn.Conv2d(hid_c, skip_c, kernel_size=(1, 1)))
            # Support 3 graphs: I, A_static, A_adp
            self.gconvs.append(nn.Conv2d(hid_c * 3, hid_c, kernel_size=(1, 1)))
            self.bns.append(nn.BatchNorm2d(hid_c))

        self.end_conv1 = nn.Conv2d(skip_c, skip_c, kernel_size=(1, 1))
        self.end_conv2 = nn.Conv2d(skip_c, pred_len, kernel_size=(1, 1))

    def forward(self, x):
        # x: (B, T, N, C) -> (B, C, T, N)
        h = self.start_conv(x.permute(0, 3, 1, 2))
        adp = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)
        skip = 0
        for d, fconv, gconv, sconv, gc, bn in zip(
            self.dilations, self.filter_convs, self.gate_convs, self.skip_convs, self.gconvs, self.bns
        ):
            res = h
            # Strictly causal left padding along time axis
            h_pad = F.pad(h, (0, 0, d, 0))
            filt = torch.tanh(fconv(h_pad))
            gate = torch.sigmoid(gconv(h_pad))
            z = filt * gate
            skip = skip + sconv(z)
            # Graph diffusion with I, static adj, adaptive adj
            g1 = torch.einsum('nm,bctm->bctn', self.adj, z)
            g2 = torch.einsum('nm,bctm->bctn', adp, z)
            z = gc(torch.cat([z, g1, g2], dim=1))
            h = bn(z + res)

        out = F.relu(skip[:, :, -1:, :])  # last time step (B, skip_c, 1, N)
        out = F.relu(self.end_conv1(out))
        out = self.end_conv2(out).squeeze(2)  # (B, pred_len, N)
        return out

def train_and_eval(model, X_tr, Y_tr, X_va, Y_va, X_te, Y_te, mean, std, mask_zero, device,
                   epochs=60, batch_size=32, lr=2e-3, patience=10):
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=4)

    ds_tr = TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(Y_tr, dtype=torch.float32))
    ds_va = TensorDataset(torch.tensor(X_va, dtype=torch.float32), torch.tensor(Y_va, dtype=torch.float32))
    ds_te = TensorDataset(torch.tensor(X_te, dtype=torch.float32))

    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)
    dl_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False)
    dl_te = DataLoader(ds_te, batch_size=batch_size, shuffle=False)

    best_va = float('inf')
    best_state = None
    wait = 0
    t0 = time.time()

    for ep in range(epochs):
        model.train()
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            pred = model(xb) * std + mean
            loss = masked_mae_loss(pred, yb, mask_zero=mask_zero)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        model.eval()
        va_preds = []
        with torch.no_grad():
            for xb, _ in dl_va:
                xb = xb.to(device)
                va_preds.append((model(xb) * std + mean).cpu().numpy())
        va_pred = np.concatenate(va_preds, axis=0)
        va_mae = masked_metrics(Y_va.reshape(-1), va_pred.reshape(-1), mask_zero=mask_zero)['mae']
        sched.step(va_mae)

        if va_mae < best_va - 1e-4:
            best_va = va_mae
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    elapsed = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    te_preds = []
    with torch.no_grad():
        for (xb,) in dl_te:
            xb = xb.to(device)
            te_preds.append((model(xb) * std + mean).cpu().numpy())
    te_pred = np.concatenate(te_preds, axis=0)  # (M_te, 12, N)

    # Measure single-step online inference latency (1 timestamp, all N nodes)
    x_one = torch.tensor(X_te[:1], dtype=torch.float32, device=device)
    with torch.no_grad():
        for _ in range(20):
            _ = model(x_one)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t_inf0 = time.perf_counter()
        n_rep = 100
        for _ in range(n_rep):
            _ = model(x_one)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        infer_ms = round((time.perf_counter() - t_inf0) * 1000.0 / n_rep, 3)

    res = {}
    for hz in HORIZONS:
        m = masked_metrics(Y_te[:, hz - 1, :].reshape(-1), te_pred[:, hz - 1, :].reshape(-1), mask_zero=mask_zero)
        m['time_s'] = round(elapsed, 2)
        m['infer_ms'] = infer_ms
        res[f'{hz*5}min'] = m
    return res

def build_seq_samples(feat_3d, raw_2d, ts_tr_va, ts_te, tr_end, va_end):
    """
    feat_3d: (T, N, C), raw_2d: (T, N)
    Train/Val use ts_tr_va (STRIDE=1 or STRIDE=12); Test ALWAYS uses ts_te (TEST_STRIDE=12)
    so test evaluation is 100% identical to experiment_causal_sci.py.
    """
    def slice_ts(ts):
        X = np.stack([feat_3d[ts - HISTORY + k] for k in range(HISTORY)], axis=1).astype(np.float32)
        Y = np.stack([raw_2d[ts + k] for k in range(12)], axis=1).astype(np.float32)
        return X, Y

    ts_tr = ts_tr_va[ts_tr_va < tr_end]
    ts_va = ts_tr_va[(ts_tr_va >= tr_end) & (ts_tr_va < va_end)]
    ts_t = ts_te[ts_te >= va_end]
    return slice_ts(ts_tr), slice_ts(ts_va), slice_ts(ts_t)

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    log('=' * 78)
    log(f'Fair GPU Deep Baselines (STRIDE=1 + ToD & STRIDE=12 + ToD) | Device: {device} ({gpu_name})')
    log(f'Start: {time.strftime("%Y-%m-%d %H:%M:%S")} | SEED={SEED}')
    log('=' * 78)

    all_res = {'stride1_tod': {}, 'stride12_tod': {}}
    for name in ['METR-LA', 'PeMS04']:
        data, mask_zero = load_data(name)
        T, N = data.shape
        tr_end, va_end = int(T * TR), int(T * VA)
        log(f'\n>>> Dataset: {name} | Shape={data.shape} | mask_zero={mask_zero}')

        # Strictly causal LOCF on input features ONLY (raw data kept for labels & masked eval)
        data_in = causal_locf(data, tr_end) if mask_zero else data

        # Normalization strictly on training set
        tr_in = data_in[:tr_end]
        mean, std = float(tr_in.mean()), float(tr_in.std() + 1e-6)

        # Build sparse Top-10 adjacency strictly on training set
        adj = build_sparse_adj(tr_in, mask_zero=False, K=10)

        # Time-of-Day sin/cos channels (24h = 288 steps)
        t_idx = np.arange(T, dtype=np.float32)[:, None]
        tod_sin = np.broadcast_to(np.sin(2.0 * np.pi * (t_idx % 288.0) / 288.0), (T, N))[..., None].astype(np.float32)
        tod_cos = np.broadcast_to(np.cos(2.0 * np.pi * (t_idx % 288.0) / 288.0), (T, N))[..., None].astype(np.float32)

        raw_norm = ((data_in - mean) / std)[..., None].astype(np.float32)
        feat_tod = np.concatenate([raw_norm, tod_sin, tod_cos], axis=-1)  # 3 channels

        # CAWT 5-channel normalized input (strictly causal)
        cawt4 = cawt_decompose(data_in, J=4)  # (T, N, 5)
        cawt_tr = cawt4[:tr_end]
        c_mean = cawt_tr.mean(axis=(0, 1), keepdims=True)
        c_std = cawt_tr.std(axis=(0, 1), keepdims=True) + 1e-6
        cawt_norm = ((cawt4 - c_mean) / c_std).astype(np.float32)
        feat_tod_cawt = np.concatenate([feat_tod, cawt_norm], axis=-1)  # 8 channels

        ts_s1 = np.arange(288, T - 12, 1)
        ts_s12 = np.arange(288, T - 12, TEST_STRIDE)

        # ---- Part A: Full-Data Fair Protocol (STRIDE=1 + ToD) ----
        (Xtr, Ytr), (Xva, Yva), (Xte, Yte) = build_seq_samples(feat_tod, data, ts_s1, ts_s12, tr_end, va_end)
        (Xtr_c, Ytr_c), (Xva_c, Yva_c), (Xte_c, Yte_c) = build_seq_samples(feat_tod_cawt, data, ts_s1, ts_s12, tr_end, va_end)
        log(f'  [Part A: STRIDE=1 + ToD] Samples: train={len(Xtr)}, val={len(Xva)}, test={len(Xte)}')

        all_res['stride1_tod'][name] = {}

        # 1. LSTM (GPU, full training data)
        set_seed(SEED)
        m_lstm = SharedRNNNet(in_c=3, hid_c=64, pred_len=12, cell='lstm')
        r_lstm = train_and_eval(m_lstm, Xtr, Ytr, Xva, Yva, Xte, Yte, mean, std, mask_zero, device, epochs=40, batch_size=64, lr=2e-3, patience=8)
        all_res['stride1_tod'][name]['LSTM'] = r_lstm
        log(f"  LSTM (GPU,S=1)      | 15m={r_lstm['15min']['mae']:.3f}/{r_lstm['15min']['rmse']:.3f} | 30m={r_lstm['30min']['mae']:.3f}/{r_lstm['30min']['rmse']:.3f} | 60m={r_lstm['60min']['mae']:.3f}/{r_lstm['60min']['rmse']:.3f} ({r_lstm['15min']['time_s']}s, {r_lstm['15min']['infer_ms']}ms)")

        # 2. GRU (GPU, full training data)
        set_seed(SEED)
        m_gru = SharedRNNNet(in_c=3, hid_c=64, pred_len=12, cell='gru')
        r_gru = train_and_eval(m_gru, Xtr, Ytr, Xva, Yva, Xte, Yte, mean, std, mask_zero, device, epochs=40, batch_size=64, lr=2e-3, patience=8)
        all_res['stride1_tod'][name]['GRU'] = r_gru
        log(f"  GRU (GPU,S=1)       | 15m={r_gru['15min']['mae']:.3f}/{r_gru['15min']['rmse']:.3f} | 30m={r_gru['30min']['mae']:.3f}/{r_gru['30min']['rmse']:.3f} | 60m={r_gru['60min']['mae']:.3f}/{r_gru['60min']['rmse']:.3f} ({r_gru['15min']['time_s']}s, {r_gru['15min']['infer_ms']}ms)")

        # 3. DLinear (GPU, STRIDE=1 + ToD)
        set_seed(SEED)
        m1 = DLinearNet(seq_len=HISTORY, pred_len=12, in_channels=3, kernel_size=3)
        r1 = train_and_eval(m1, Xtr, Ytr, Xva, Yva, Xte, Yte, mean, std, mask_zero, device, epochs=50, batch_size=64, lr=5e-3, patience=8)
        all_res['stride1_tod'][name]['DLinear'] = r1
        log(f"  DLinear (S=1+ToD)   | 15m={r1['15min']['mae']:.3f}/{r1['15min']['rmse']:.3f} | 30m={r1['30min']['mae']:.3f}/{r1['30min']['rmse']:.3f} | 60m={r1['60min']['mae']:.3f}/{r1['60min']['rmse']:.3f} ({r1['15min']['time_s']}s, {r1['15min']['infer_ms']}ms)")

        # 4. CAWT-DLinear (GPU, STRIDE=1 + ToD + CAWT)
        set_seed(SEED)
        m2 = DLinearNet(seq_len=HISTORY, pred_len=12, in_channels=8, kernel_size=3)
        r2 = train_and_eval(m2, Xtr_c, Ytr_c, Xva_c, Yva_c, Xte_c, Yte_c, mean, std, mask_zero, device, epochs=50, batch_size=64, lr=3e-3, patience=8)
        all_res['stride1_tod'][name]['CAWT-DLinear'] = r2
        log(f"  CAWT-DLinear (S=1)  | 15m={r2['15min']['mae']:.3f}/{r2['15min']['rmse']:.3f} | 30m={r2['30min']['mae']:.3f}/{r2['30min']['rmse']:.3f} | 60m={r2['60min']['mae']:.3f}/{r2['60min']['rmse']:.3f} ({r2['15min']['time_s']}s, {r2['15min']['infer_ms']}ms)")

        # 5. STGCN (GPU, STRIDE=1 + ToD)
        set_seed(SEED)
        m3 = STGCNNet(num_nodes=N, in_c=3, hid_c=32, pred_len=12, adj=adj)
        r3 = train_and_eval(m3, Xtr, Ytr, Xva, Yva, Xte, Yte, mean, std, mask_zero, device, epochs=50, batch_size=64, lr=2e-3, patience=8)
        all_res['stride1_tod'][name]['STGCN'] = r3
        log(f"  STGCN (S=1+ToD)     | 15m={r3['15min']['mae']:.3f}/{r3['15min']['rmse']:.3f} | 30m={r3['30min']['mae']:.3f}/{r3['30min']['rmse']:.3f} | 60m={r3['60min']['mae']:.3f}/{r3['60min']['rmse']:.3f} ({r3['15min']['time_s']}s, {r3['15min']['infer_ms']}ms)")

        # 6. Graph WaveNet (GPU, STRIDE=1 + ToD)
        set_seed(SEED)
        m4 = GraphWaveNet(num_nodes=N, in_c=3, hid_c=32, skip_c=64, pred_len=12, adj=adj, emb_dim=10)
        r4 = train_and_eval(m4, Xtr, Ytr, Xva, Yva, Xte, Yte, mean, std, mask_zero, device, epochs=50, batch_size=64, lr=2e-3, patience=8)
        all_res['stride1_tod'][name]['GraphWaveNet'] = r4
        log(f"  GraphWaveNet (S=1)  | 15m={r4['15min']['mae']:.3f}/{r4['15min']['rmse']:.3f} | 30m={r4['30min']['mae']:.3f}/{r4['30min']['rmse']:.3f} | 60m={r4['60min']['mae']:.3f}/{r4['60min']['rmse']:.3f} ({r4['15min']['time_s']}s, {r4['15min']['infer_ms']}ms)")

        # ---- Part B: Small-Sample Robustness Protocol (STRIDE=12 + ToD) ----
        (Xtr12, Ytr12), (Xva12, Yva12), (Xte12, Yte12) = build_seq_samples(feat_tod, data, ts_s12, ts_s12, tr_end, va_end)
        log(f'  [Part B: STRIDE=12 + ToD] Samples: train={len(Xtr12)}, val={len(Xva12)}, test={len(Xte12)}')
        all_res['stride12_tod'][name] = {}

        set_seed(SEED)
        m3_s12 = STGCNNet(num_nodes=N, in_c=3, hid_c=32, pred_len=12, adj=adj)
        r3_s12 = train_and_eval(m3_s12, Xtr12, Ytr12, Xva12, Yva12, Xte12, Yte12, mean, std, mask_zero, device, epochs=60, batch_size=32, lr=2e-3, patience=10)
        all_res['stride12_tod'][name]['STGCN'] = r3_s12
        log(f"  STGCN (S=12+ToD)    | 15m={r3_s12['15min']['mae']:.3f}/{r3_s12['15min']['rmse']:.3f} | 30m={r3_s12['30min']['mae']:.3f}/{r3_s12['30min']['rmse']:.3f} | 60m={r3_s12['60min']['mae']:.3f}/{r3_s12['60min']['rmse']:.3f} ({r3_s12['15min']['time_s']}s)")

        set_seed(SEED)
        m4_s12 = GraphWaveNet(num_nodes=N, in_c=3, hid_c=32, skip_c=64, pred_len=12, adj=adj, emb_dim=10)
        r4_s12 = train_and_eval(m4_s12, Xtr12, Ytr12, Xva12, Yva12, Xte12, Yte12, mean, std, mask_zero, device, epochs=60, batch_size=32, lr=2e-3, patience=10)
        all_res['stride12_tod'][name]['GraphWaveNet'] = r4_s12
        log(f"  GraphWaveNet (S=12) | 15m={r4_s12['15min']['mae']:.3f}/{r4_s12['15min']['rmse']:.3f} | 30m={r4_s12['30min']['mae']:.3f}/{r4_s12['30min']['rmse']:.3f} | 60m={r4_s12['60min']['mae']:.3f}/{r4_s12['60min']['rmse']:.3f} ({r4_s12['15min']['time_s']}s)")

    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(all_res, f, indent=2, ensure_ascii=False)
    log(f'\nFinished at {time.strftime("%Y-%m-%d %H:%M:%S")}. Saved to {OUT_JSON}')

if __name__ == '__main__':
    main()
