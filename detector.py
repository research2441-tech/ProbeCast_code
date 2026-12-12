"""Temporal depthwise-separable detector (trained in float, deployed as an
integer-only int8 network) and the snapshot CNN used by the LTECNN-style
baseline."""
import numpy as np
import torch
import torch.nn as nn
import config as C

F_IN = 14


class TDSNet(nn.Module):
    """Two causal depthwise-separable temporal blocks + last-step/mean pooled head."""

    def __init__(self, f=F_IN, h=16):
        super().__init__()
        self.dw1 = nn.Conv1d(f, f, 3, groups=f, dilation=1)
        self.pw1 = nn.Conv1d(f, h, 1)
        self.dw2 = nn.Conv1d(h, h, 3, groups=h, dilation=2)
        self.pw2 = nn.Conv1d(h, h, 1)
        self.head = nn.Linear(2 * h, 1)

    def forward(self, x):                      # x: (B, L, F)
        x = x.transpose(1, 2)
        x = nn.functional.pad(x, (2, 0))
        x = torch.relu(self.pw1(self.dw1(x)))
        x = nn.functional.pad(x, (4, 0))
        x = torch.relu(self.pw2(self.dw2(x)))
        z = torch.cat([x[:, :, -1], x.mean(-1)], 1)
        return self.head(z).squeeze(-1)


def _q(w, bits=8):
    s = np.abs(w).max() / (2 ** (bits - 1) - 1) + 1e-12
    return np.clip(np.round(w / s), -127, 127).astype(np.float32), np.float32(s)


class Int8TDS:
    """Integer-arithmetic-only inference: int8 weights and activations,
    int32 accumulation (emulated exactly in float32), per-tensor scales."""

    def __init__(self, net, calib_x, mean, std, temp=1.0):
        self.mean, self.std, self.temp = mean.astype(np.float32), std.astype(np.float32), np.float32(temp)
        p = {k: v.detach().numpy().astype(np.float32) for k, v in net.state_dict().items()}
        self.W = {}
        for name in ["dw1", "pw1", "dw2", "pw2"]:
            self.W[name] = _q(p[name + ".weight"]) + (p[name + ".bias"],)
        self.W["head"] = _q(p["head.weight"]) + (p["head.bias"],)
        # activation scales from calibration data (float forward)
        acts = self._float_acts(self._norm(calib_x))
        self.sa = {k: np.float32(np.percentile(np.abs(v), 99.9) / 127 + 1e-9) for k, v in acts.items()}
        self.n_params = sum(int(np.prod(v.shape)) for v in p.values())

    def _norm(self, x):
        return (x - self.mean) / self.std

    @staticmethod
    def _dw(x, w, b, dil):                    # x: (B, Cc, L), w: (Cc,1,3)
        L = x.shape[2]
        xp = np.pad(x, ((0, 0), (0, 0), (2 * dil, 0)))
        out = sum(w[None, :, 0, k, None] * xp[:, :, k * dil:k * dil + L] for k in range(3))
        return out + b[None, :, None]

    @staticmethod
    def _pw(x, w, b):
        return np.einsum("oc,bcl->bol", w[:, :, 0], x) + b[None, :, None]

    def _float_acts(self, x):
        W = {k: (v[0] * v[1], v[2]) for k, v in self.W.items()}
        a = {"in": x}
        x = x.transpose(0, 2, 1)
        x = self._dw(x, *W["dw1"], 1); a["dw1"] = x
        x = np.maximum(self._pw(x, *W["pw1"]), 0); a["pw1"] = x
        x = self._dw(x, *W["dw2"], 2); a["dw2"] = x
        x = np.maximum(self._pw(x, *W["pw2"]), 0); a["pw2"] = x
        return a

    def _qa(self, x, key):
        s = self.sa[key]
        return np.clip(np.round(x / s), -127, 127), s

    def logits(self, x):
        x = self._norm(x).astype(np.float32)
        xi, s = self._qa(x, "in")
        xi = xi.transpose(0, 2, 1)
        for name, dil, relu in [("dw1", 1, False), ("pw1", None, True), ("dw2", 2, False), ("pw2", None, True)]:
            wq, sw, b = self.W[name]
            bq = np.round(b / (s * sw))                                  # int32 bias
            acc = self._dw(xi, wq, bq, dil) if dil else self._pw(xi, wq, bq)
            y = acc * (s * sw)                                           # requantise
            if relu:
                y = np.maximum(y, 0)
            xi, s = self._qa(y, name)
        z = np.concatenate([xi[:, :, -1], xi.mean(-1)], 1)               # pooled int8 codes
        wq, sw, b = self.W["head"]
        return (z @ wq.T)[:, 0] * (s * sw) + b[0]

    def predict(self, hist, mask=None):
        L, n, _, f = hist.shape
        X = hist.transpose(1, 2, 0, 3).reshape(n * n, L, f)
        out = np.zeros(n * n, np.float64)
        idx = np.where(X[:, -1, :].any(1) | X[:, -2, :].any(1))[0]
        if len(idx):
            a, b = getattr(self, "platt", (1.0 / self.temp, 0.0))
            out[idx] = 1 / (1 + np.exp(-(a * self.logits(X[idx]).astype(np.float64) + b)))
        return out.reshape(n, n)

    def macs(self, L=C.HIST, f=F_IN, h=16):
        return L * (f * 3 + f * h + h * 3 + h * h) + 2 * h


class SnapCNN(nn.Module):
    """Snapshot depthwise-separable CNN over the 8 per-window behaviour features
    (32 and 64 filters, adaptive pooling, FC 64-1), following the lightweight
    malicious-node CNN design used as a baseline."""

    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv1d(1, 32, 3, padding=1)
        self.dw = nn.Conv1d(32, 32, 3, padding=1, groups=32)
        self.pw = nn.Conv1d(32, 64, 1)
        self.bn1 = nn.BatchNorm1d(32); self.bn2 = nn.BatchNorm1d(64)
        self.fc = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):                       # (B, 8)
        x = torch.relu(self.bn1(self.c1(x[:, None, :])))
        x = torch.relu(self.bn2(self.pw(self.dw(x))))
        return self.fc(x.mean(-1)).squeeze(-1)


class SnapWrap:
    def __init__(self, net, mean, std, temp=1.0):
        self.net, self.mean, self.std, self.temp = net.eval(), mean, std, temp

    def predict_snapshot(self, F):
        n = F.shape[0]
        X = torch.tensor(((F.reshape(n * n, -1) - self.mean) / self.std).astype(np.float32))
        with torch.no_grad():
            a, b = getattr(self, "platt", (1.0 / self.temp, 0.0))
            p = torch.sigmoid(a * self.net(X) + b).numpy()
        return p.reshape(n, n)
