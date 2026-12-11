"""
单变量共享 LSTM/GRU：所有节点的历史窗口混在一起训练一个模型
输入 X:(M, T, 1) -> 残差 y:(M,)（相对历史末值的变化）
这是交通流短时预测文献中最标准的深度基线设置。
"""
import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


class UniRNN:
    def __init__(self, hidden_dim=32, seed=42, cell='lstm'):
        rng = np.random.default_rng(seed)
        H = hidden_dim
        self.H, self.cell = H, cell
        ngate = 3 if cell == 'gru' else 4
        self.ngate = ngate
        self.Wx = rng.normal(0, 1.0, (ngate * H, 1)) * 0.1
        self.Wh = rng.normal(0, 1.0 / np.sqrt(H), (ngate * H, H))
        self.b = np.zeros(ngate * H)
        if cell == 'lstm':
            self.b[H:2 * H] = 1.0
        self.Wout = rng.normal(0, 1.0 / np.sqrt(H), (1, H))
        self.bout = np.zeros(1)
        self.params = ['Wx', 'Wh', 'b', 'Wout', 'bout']
        self._init_adam()

    def _init_adam(self):
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.t = 0

    def _adam(self, grads, lr):
        self.t += 1
        for k in self.params:
            g = np.clip(grads[k], -5, 5)
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            mh = self.m[k] / (1 - 0.9 ** self.t)
            vh = self.v[k] / (1 - 0.999 ** self.t)
            setattr(self, k, getattr(self, k) - lr * mh / (np.sqrt(vh) + 1e-8))

    def forward(self, X, cache=False):
        B, T, _ = X.shape
        H = self.H
        h = np.zeros((B, H)); c = np.zeros((B, H))
        steps = []
        for t in range(T):
            xt = X[:, t, :]
            z = xt @ self.Wx.T + h @ self.Wh.T + self.b
            if self.cell == 'lstm':
                i = sigmoid(z[:, :H]); f = sigmoid(z[:, H:2*H])
                o = sigmoid(z[:, 2*H:3*H]); gg = np.tanh(z[:, 3*H:])
                c = f * c + i * gg; tc = np.tanh(c); h = o * tc
                steps.append((xt, h.copy(), c.copy(), i, f, o, gg, tc))
            else:
                i = sigmoid(z[:, :H]); r = sigmoid(z[:, H:2*H]); n = np.tanh(z[:, 2*H:])
                h = (1 - i) * h + i * (r * n)
                steps.append((xt, h.copy(), i, r, n))
        out = (h @ self.Wout.T + self.bout)[:, 0]
        return (out, steps) if cache else out

    def backward(self, y, steps, out):
        B = len(y); H = self.H
        dy = 2.0 * (out - y) / B
        grads = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        grads['Wout'] = dy[:, None].T @ steps[-1][1]
        grads['bout'] = np.array([dy.sum()])
        dh = dy[:, None] @ self.Wout
        dc = np.zeros((B, H)); zero = np.zeros((B, H))
        for t in range(len(steps) - 1, -1, -1):
            s = steps[t]; xt = s[0]
            hp = steps[t-1][1] if t > 0 else zero
            if self.cell == 'lstm':
                _, h, c, i, f, o, gg, tc = s
                cp = steps[t-1][2] if t > 0 else zero
                do = dh * tc
                dc = dh * o * (1 - tc**2) + dc
                df = dc * cp; di = dc * gg; dg = dc * i
                dc_prev = dc * f
                dz = np.concatenate([di*i*(1-i), df*f*(1-f), do*o*(1-o), dg*(1-gg**2)], axis=1)
                dh = dz @ self.Wh
                dc = dc_prev
            else:
                _, h, i, r, n = s
                dhp = dh * (1 - i)
                di = dh * (r * n - hp); dr = dh * i * n; dn = dh * i * r
                dz = np.concatenate([di*i*(1-i), dr*r*(1-r), dn*(1-n**2)], axis=1)
                dh = dz @ self.Wh + dhp
            grads['Wx'] += dz.T @ xt
            grads['Wh'] += dz.T @ hp
            grads['b'] += dz.sum(axis=0)
        return grads

    def fit(self, Xtr, ytr, Xva, yva, epochs=50, batch=256, lr=0.005, patience=10):
        self.xm, self.xs = Xtr.mean(), Xtr.std() + 1e-6
        self.ym, self.ys = ytr.mean(), ytr.std() + 1e-6
        Xn = (Xtr - self.xm) / self.xs; yn = (ytr - self.ym) / self.ys
        Xvn = (Xva - self.xm) / self.xs
        best, bp, wait = np.inf, None, 0
        rng = np.random.default_rng(7 + self.t)
        n = len(Xn)
        for ep in range(epochs):
            idx = rng.permutation(n)
            for st in range(0, n, batch):
                b = idx[st:st+batch]
                out, steps = self.forward(Xn[b], cache=True)
                self._adam(self.backward(yn[b], steps, out), lr)
            pv = self.forward(Xvn) * self.ys + self.ym
            mae = np.mean(np.abs(pv - yva))
            if mae < best - 1e-4:
                best = mae; bp = {k: getattr(self, k).copy() for k in self.params}; wait = 0
            else:
                wait += 1
                if wait >= patience: break
        if bp:
            for k, v in bp.items(): setattr(self, k, v)
        return self

    def predict(self, X):
        return self.forward((X - self.xm) / self.xs) * self.ys + self.ym


def build_univariate(data2d, horizon, history=12, stride=6):
    """data2d:(T,N) -> X:(M,T,1) y:(M,) last:(M,) times:(M,)"""
    T, N = data2d.shape
    Xs, ys, ls, ts = [], [], [], []
    for t in range(history, T - horizon, stride):
        for n in range(N):
            Xs.append(data2d[t-history:t, n])
            ls.append(data2d[t-1, n])
            ys.append(data2d[t+horizon-1, n])
            ts.append(t)
    X = np.array(Xs, dtype=np.float32).reshape(-1, history, 1)
    return X, np.array(ys, dtype=np.float32), np.array(ls, dtype=np.float32), np.array(ts)
