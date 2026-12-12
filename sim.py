"""Slot-level MANET simulator with watchdog evidence, Hello verification,
second-hand digests and pluggable relay-scheduling / detection policies.

One call to `run(...)` simulates one network realisation for one method.
All methods sharing a seed see the same mobility, traffic and attacker set
(common random numbers), so paired statistics are meaningful.
"""
import numpy as np
from scipy.sparse.csgraph import shortest_path
from scipy.special import ndtr
import config as C
import fusion
import policies


def _pl(d):
    return C.PL0 + 10.0 * C.N_PL * np.log10(np.maximum(d, 1.0))


class World:
    def __init__(self, seed, attack, frac, n=C.N_NODES, speed=C.SPEED, npl_true=C.N_PL,
                 gps_std=C.GPS_STD, horizon=C.T_SLOTS):
        self.rng = np.random.default_rng(seed)
        self.erng = np.random.default_rng(seed + 7919)       # traffic / channel draws
        r = self.rng
        self.n, self.T, self.npl_true, self.gps_std = n, horizon, npl_true, gps_std
        self.pos = r.uniform(0, C.AREA, (n, 2))
        self.wp = r.uniform(0, C.AREA, (n, 2))
        self.spd = r.uniform(*speed, n)
        self.pause = np.zeros(n)
        self.speed_rng = speed
        b = r.normal(0, C.SIGMA_STATIC, (n, n))
        self.B = np.triu(b, 1) + np.triu(b, 1).T
        # attackers
        n_mal = int(round(frac * n))
        self.mal = np.zeros(n, bool)
        idx = r.choice(n, n_mal, replace=False)
        self.mal[idx] = True
        kinds = C.ATTACKS
        self.atype = np.array(["honest"] * n, dtype=object)
        for k, i in enumerate(idx):
            self.atype[i] = attack if attack != "mixed" else kinds[k % len(kinds)]
        self.phase = r.uniform(0, 180, n)
        self.ptx = np.full(n, C.P_TX)
        self.spoof_off = np.zeros((n, 2))
        for i in idx:
            if self.atype[i] == "spoof":
                self.ptx[i] = C.P_TX + 6.0
                ang = r.uniform(0, 2 * np.pi)
                self.spoof_off[i] = 200.0 * np.array([np.cos(ang), np.sin(ang)])
        self.energy = np.zeros(n)          # J consumed
        self.e_init = 100.0
        # flows between honest nodes
        self.honest = np.where(~self.mal)[0]
        self._new_flows()

    def _new_flows(self):
        h = self.honest
        self.flows = [tuple(self.erng.choice(h, 2, replace=False)) for _ in range(C.N_FLOWS)]

    # ------------------------------------------------------------ mobility
    def move(self):
        d = self.wp - self.pos
        dist = np.linalg.norm(d, axis=1)
        moving = self.pause <= 0
        step = np.minimum(self.spd, dist)
        arrive = moving & (dist <= self.spd)
        u = np.where(dist[:, None] > 1e-9, d / np.maximum(dist[:, None], 1e-9), 0)
        self.pos = np.where(moving[:, None], self.pos + u * step[:, None], self.pos)
        self.pause = np.where(moving, self.pause, self.pause - 1)
        k = np.where(arrive)[0]
        if len(k):
            self.wp[k] = self.rng.uniform(0, C.AREA, (len(k), 2))
            self.spd[k] = self.rng.uniform(*self.speed_rng, len(k))
            self.pause[k] = self.rng.uniform(*C.PAUSE, len(k))

    def channel(self):
        diff = self.pos[:, None, :] - self.pos[None, :, :]
        self.D = np.sqrt((diff ** 2).sum(-1))
        pl = C.PL0 + 10.0 * self.npl_true * np.log10(np.maximum(self.D, 1.0))
        mean_rx = self.ptx[None, :] - pl + self.B           # rx at i from j: row i, col j
        self.mean_rx = mean_rx
        q = ndtr((mean_rx - C.SENS) / C.SIGMA_FAST)
        np.fill_diagonal(q, 0.0)
        self.q = q                                          # q[i, j]: i hears j
        adj = (q > C.Q_NEIGH) & (q.T > C.Q_NEIGH)
        self.adj = adj
        self.H = shortest_path(adj.astype(float), unweighted=True, directed=False)
        self.H[np.isinf(self.H)] = 99

    def claims(self):
        """positions, power and energy advertised in Hello messages"""
        cp = self.pos + self.rng.normal(0, self.gps_std, self.pos.shape) + self.spoof_off
        cpow = np.full(self.n, C.P_TX)
        ce = np.clip(1.0 - self.energy / self.e_init, 0, 1)
        return cp, cpow, ce

    # ------------------------------------------------------------ attacker behaviour
    def drop(self, j, kind, t, q_up=1.0):
        a = self.atype[j]
        if a == "honest":
            return C.HONEST_DROP if kind == "data" else 0.0
        if a == "blackhole":
            return 1.0 if kind == "data" else 0.0
        if a == "grayhole":
            return 0.5
        if a == "onoff":
            on = ((t + self.phase[j]) % 180.0) < 60.0
            return 0.9 if on else C.HONEST_DROP
        if a == "mimicry":
            if kind == "bcast":
                return 0.0
            return 0.6 if q_up < 0.75 else C.HONEST_DROP
        if a == "spoof":
            return 0.7 if kind == "data" else 0.0
        if a == "coalition":
            return 0.3 if kind == "data" else 0.0
        return 0.0

    def h_adv(self, dst):
        h = self.H[:, dst].copy()
        bh = self.atype == "blackhole"
        h[bh] = 1.0
        sp = self.atype == "spoof"
        h[sp] = np.maximum(1.0, h[sp] - 1.0)
        h[dst] = 0.0
        return h

    def e_tx(self, nbytes, d):
        k = 8 * nbytes
        return C.E_ELEC * k + C.EPS_FS * k * d * d

    def e_rx(self, nbytes):
        return C.E_ELEC * 8 * nbytes


class Evidence:
    """Per-observer evidence about each neighbour, kept separately for data
    forwarding duties and broadcast rebroadcast duties."""

    def __init__(self, n):
        G = len(C.GRID)
        self.n = n
        self.LLd = np.zeros((n, n, G))                   # loss-corrected log-likelihood, data
        self.LLb = np.zeros((n, n, G))                   # loss-corrected log-likelihood, broadcast
        self.NA = np.zeros((n, n))                       # naive watchdog (data): heard
        self.NB = np.zeros((n, n))                       # naive watchdog (data): not heard
        self.NDd = np.zeros((n, n)); self.NDb = np.zeros((n, n))
        self.NAb = np.zeros((n, n)); self.NBb = np.zeros((n, n))       # naive counts, rebroadcasts
        self.lossc = True
        self.HRs = np.zeros((n, n)); self.HRc = np.zeros((n, n))
        self.qhat = np.zeros((n, n))
        self.hello_rssi = np.full((n, n), -95.0)
        self.cpos = np.zeros((n, 2)); self.cpos_prev = np.zeros((n, 2))
        self.cE = np.ones(n)
        g = np.clip(C.GRID, 1e-3, 1 - 1e-3)
        self.logprior = C.PRIOR_B * np.log(1 - g)        # most neighbours are honest
        self.reset_window()

    @property
    def ND(self):
        return self.NDd + self.NDb

    def reset_window(self):
        n = self.n
        z = lambda: np.zeros((n, n))
        self.dd, self.dh, self.de, self.dv = z(), z(), z(), z()
        self.bd, self.bh, self.be, self.bv = z(), z(), z(), z()
        self.hc, self.rreq = z(), z()

    def observe(self, ws, j, d, o, qe, kind):
        ws = np.asarray(ws); d = np.asarray(d, float); o = np.asarray(o, float)
        qe = np.clip(np.asarray(qe, float), 0.02, 0.999)
        m = d > 0
        if not m.any():
            return
        ws, d, o, qe = ws[m], d[m], o[m], qe[m]
        p = (1 - C.GRID)[None, :] * qe[:, None]
        ll = o[:, None] * np.log(np.clip(p, 1e-9, 1)) + (d - o)[:, None] * np.log(np.clip(1 - p, 1e-9, 1))
        if kind == "data":
            self.LLd[ws, j] += ll
            self.NA[ws, j] += o; self.NB[ws, j] += d - o
            self.NDd[ws, j] += d
            self.dd[ws, j] += d; self.dh[ws, j] += o
            self.de[ws, j] += d * qe; self.dv[ws, j] += d * qe * (1 - qe)
        else:
            self.LLb[ws, j] += ll
            self.NAb[ws, j] += o; self.NBb[ws, j] += d - o
            self.NDb[ws, j] += d
            self.bd[ws, j] += d; self.bh[ws, j] += o
            self.be[ws, j] += d * qe; self.bv[ws, j] += d * qe * (1 - qe)

    def forget(self):
        f = C.FORGET
        for a in (self.LLd, self.LLb, self.NA, self.NB, self.NAb, self.NBb, self.NDd, self.NDb, self.HRs, self.HRc):
            a *= f

    def _post(self, L):
        L = L + self.logprior
        L = L - L.max(-1, keepdims=True)
        P = np.exp(L); P /= P.sum(-1, keepdims=True)
        mu = (P * C.GRID).sum(-1)
        var = (P * C.GRID ** 2).sum(-1) - mu ** 2
        pmal = P[..., C.GRID > C.DELTA0 + 1e-9].sum(-1)
        return mu, np.sqrt(np.maximum(var, 0)), pmal

    def posterior(self, extra=None):
        """returns (mu, sd, pmal) for data and broadcast duties"""
        Ld = self.LLd if extra is None else self.LLd + extra
        Lb = self.LLb if extra is None else self.LLb + extra
        return self._post(Ld), self._post(Lb)


# ===================================================================== run
def run(seed, attack, frac, method, tau=None, n=C.N_NODES, speed=C.SPEED, npl_true=C.N_PL,
        gps_std=C.GPS_STD, horizon=C.T_SLOTS, log_features=False, detector=None,
        params=None):
    """Simulate one realisation. `method` is a dict of flags (see methods.py)."""
    P = dict(lam=1.0, budget=0.10, detour=1.0, kappa=3.0, extra_relays=1, min_wit=2)
    if params:
        P.update(params)
    W = World(seed, attack, frac, n=n, speed=speed, npl_true=npl_true, gps_std=gps_std, horizon=horizon)
    E = Evidence(n)
    rng = W.erng
    M = method
    nwin = horizon // C.WIN
    S = np.zeros((n, n))                 # current suspicion score used by routing
    acc = np.zeros((n, n), bool)         # accusations (sticky)
    acc_t = np.full((n, n), np.inf)
    smax = np.zeros((n, n))
    ever_nb = np.zeros((n, n))
    tokens = np.full(n, 2.0)
    fus = fusion.FusionState(n)
    W._fus = fus
    cal = np.tile([C.P_TX * 0 - C.PL0, -C.N_PL], (n, 1)).astype(float); cal_init = np.zeros(n, bool)
    E.lossc = M.get("lossc", True)
    if M.get("witness", "multi") != "multi":
        P["multi_wit"] = False; P["min_wit"] = 1
    E.mu_cd = np.full((n, n), 0.17); E.var_cd = np.full((n, n), 0.02); E.mu_cb = E.mu_cd.copy(); E.var_cb = E.var_cd.copy()
    feat_hist = np.zeros((C.HIST, n, n, policies.N_FEAT), np.float32)
    n_floods = 0
    logs = []
    stats = dict(sent=0, deliv=0, flood_reach=[], tx=0, probe_tx=0, digest_bytes=0, hops=0)
    det_state = {}
    for t in range(horizon):
        if t % C.FLOW_REASSIGN == 0 and t > 0:
            W._new_flows()
        W.move(); W.channel()
        ever_nb += W.adj
        # -------------------------------------------------- Hello exchange
        if t % C.HELLO_EVERY == 0:
            cp, cpow, ce = W.claims()
            heard = rng.random((n, n)) < W.q
            np.fill_diagonal(heard, False)
            rssi = W.mean_rx + rng.normal(0, C.SIGMA_FAST, (n, n))
            own = W.pos + rng.normal(0, gps_std, W.pos.shape)
            dcl = np.linalg.norm(own[:, None, :] - cp[None, :, :], axis=-1)
            res = rssi - (cpow[None, :] - _pl(dcl))
            if M.get("hello_cal"):
                # self-calibrating residual: each witness fits its own log-distance model to the
                # Hello messages it hears (two-pass trimmed least squares, smoothed over time)
                X = 10.0 * np.log10(np.maximum(dcl, 1.0)); Y = rssi - cpow[None, :]
                for w in range(n):
                    m = heard[w]
                    if m.sum() >= 6:
                        x, y = X[w, m], Y[w, m]
                        A_ = np.vstack([np.ones_like(x), x]).T
                        coef = np.linalg.lstsq(A_, y, rcond=None)[0]
                        r = np.abs(y - A_ @ coef); keep = r <= np.quantile(r, 0.8)
                        if keep.sum() >= 4:
                            coef = np.linalg.lstsq(A_[keep], y[keep], rcond=None)[0]
                        cal[w] = 0.9 * cal[w] + 0.1 * coef if cal_init[w] else coef
                        cal_init[w] = True
                res = np.where(cal_init[:, None], Y - (cal[:, 0:1] + cal[:, 1:2] * X), res)
            E.HRs += np.where(heard, res, 0.0)
            E.HRc += heard
            E.hc += heard
            E.qhat = 0.8 * E.qhat + 0.2 * heard
            E.hello_rssi = np.where(heard, 0.7 * E.hello_rssi + 0.3 * rssi, E.hello_rssi)
            E.cpos_prev = E.cpos.copy(); E.cpos = cp; E.cE = ce
            W.energy += W.e_tx(C.HELLO_BYTES, 250.0)
            W.energy += heard.sum(1) * W.e_rx(C.HELLO_BYTES)
        nb_known = E.qhat > C.Q_NEIGH
        # -------------------------------------------------- broadcast floods
        nf = rng.poisson(C.FLOOD_RATE)
        n_floods += nf
        for _ in range(nf):
            reach = policies.flood(W, E, M, P, S, acc, rng, t, stats)
            stats["flood_reach"].append(reach)
        # -------------------------------------------------- unicast data
        for (src, dst) in W.flows:
            policies.forward(W, E, M, P, S, acc, rng, t, stats, src, dst, tokens)
        tokens = np.minimum(tokens + P["budget"], 3.0)
        # -------------------------------------------------- window close
        if (t + 1) % C.WIN == 0:
            k = (t + 1) // C.WIN - 1
            E.forget()
            m2, w2, spoof, dig_bytes = fus.step(W, E, M, nb_known, rng)
            stats["digest_bytes"] += dig_bytes
            feats = policies.features(E, m2, w2, spoof)
            feat_hist = np.roll(feat_hist, -1, axis=0); feat_hist[-1] = feats
            det_state["floods"] = float(n_floods); n_floods = 0
            S_new = policies.score(M, E, m2, w2, spoof, feat_hist, detector, det_state, W, nb_known)
            S = S_new
            valid = (E.ND + w2 > 1.0) | (E.HRc > 8)
            smax = np.maximum(smax, np.where(valid, S, 0))
            if tau is not None:
                newacc = (S > tau) & valid & ~acc
                if M.get("blacklist"):
                    # accept neighbours' blacklists (shared blacklist, union)
                    shared = (nb_known.astype(float) @ acc.astype(float)) > 0
                    newacc |= shared & ~acc
                acc_t[newacc] = t
                acc |= newacc
                np.fill_diagonal(acc, False)
            if log_features:
                logs.append((k, feats.copy(), valid.copy(),
                             policies.lt_features(E, det_state["floods"]) if log_features == "lt" else None))
            E.reset_window()
    # -------------------------------------------------------------- metrics
    out = dict(stats=stats, mal=W.mal.copy(), atype=W.atype.copy(), acc=acc, acc_t=acc_t,
               smax=smax, S_final=S, ever_nb=ever_nb, energy=W.energy.copy(), horizon=horizon)
    if log_features:
        out["logs"] = logs
    if params and params.get("debug"):
        out["dbg"] = dict(E=E, m2=m2, w2=w2, spoof=spoof, fus=fus, W=W)
    return out
