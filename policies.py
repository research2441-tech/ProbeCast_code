"""Relay scheduling (broadcast designation and unicast next-hop choice),
uncertainty-directed probing, feature extraction and per-method scoring."""
from collections import deque
import numpy as np
from scipy.stats import beta as beta_dist
import config as C

N_FEAT = 14
LT_FEAT = 8


# ---------------------------------------------------------------- information gain
def _beta_var(a, b):
    s = a + b
    return a * b / (s * s * (s + 1.0))


def info_gain(E, i, cand, fus, P, k_duty, kind="data"):
    """Expected reduction of the posterior variance of each candidate's drop
    probability if it receives k_duty duties that the witness set can verify."""
    mu_c, var_c = (E.mu_cd, E.var_cd) if kind == "data" else (E.mu_cb, E.var_cb)
    mu = np.clip(mu_c[i, cand], 0.01, 0.99)
    var = np.maximum(var_c[i, cand], 1e-5)
    nu = np.maximum(mu * (1 - mu) / var - 1.0, 0.5)
    a, b = mu * nu, (1 - mu) * nu
    nbk = E.qhat > C.Q_NEIGH
    own = E.qhat[i, cand]
    if P.get("multi_wit", True):
        M = nbk[i][:, None] & nbk[:, cand]                      # (n, k) co-witness mask
        M[i, :] = False
        M[cand, np.arange(len(cand))] = False
        cw = np.where(M, fus.cred[i][:, None] * E.qhat[:, cand], 0.0)
        nwit = (cw > 0.3).sum(0) + (own > 0.3)
        miss = np.prod(1.0 - np.clip(cw, 0, 0.99), axis=0) * (1.0 - np.clip(own, 0, 0.99))
    else:
        nwit = (own > 0.3).astype(int)
        miss = 1.0 - np.clip(own, 0, 0.99)
    neff = k_duty * (1.0 - miss)
    ig = _beta_var(a, b) - _beta_var(a + neff * mu, b + neff * (1 - mu))
    return np.where(nwit >= P["min_wit"], ig, 0.0)


# ---------------------------------------------------------------- broadcast flood
def flood(W, E, M, P, S, acc, rng, t, stats):
    n = W.n
    origin = rng.choice(W.honest)
    has = np.zeros(n, bool); has[origin] = True
    sent = np.zeros(n, bool)
    nbk = E.qhat > C.Q_NEIGH
    multi = M.get("witness", "multi") == "multi"
    queue = deque([(origin, -1)])
    while queue:
        i, prev = queue.popleft()
        if sent[i]:
            continue
        sent[i] = True
        stats["tx"] += 1
        W.energy[i] += W.e_tx(C.CTRL_BYTES, 250.0)
        rec = rng.random(n) < W.q[:, i]
        rec[i] = False
        W.energy[rec] += W.e_rx(C.CTRL_BYTES)
        E.rreq[rec, i] += 1
        has |= rec
        mode = M["bcast"]
        if mode == "nkb":
            for j in np.where(rec & ~sent)[0]:
                nj = nbk[j].sum()
                unc = (nbk[j] & ~nbk[i]).sum() / max(1, nj)
                pr = min(1.0, 0.25 + 0.75 * unc)
                if acc[i, j]:
                    pr *= 0.2
                if rng.random() < pr * (1 - W.drop(j, "bcast", t)):
                    queue.append((j, i))
            continue
        # designated relays (MPR-style greedy cover)
        Ni = np.where(nbk[i] & ~acc[i])[0]
        Ni = Ni[Ni != i]
        if len(Ni) == 0:
            continue
        U = nbk[Ni].any(0) & ~nbk[i]
        U[i] = False
        if prev >= 0:
            U &= ~nbk[prev]
        cov = nbk[Ni] & U[None, :]
        chosen = []
        remaining = U.copy()
        ig = info_gain(E, i, Ni, W._fus, P, 1.0, "bcast") if mode == "ids" else np.zeros(len(Ni))
        while remaining.any():
            gain = (cov & remaining[None, :]).sum(1).astype(float)
            if gain.max() <= 0:
                break
            gain = gain + 0.01 * ig / (ig.max() + 1e-12)
            gain[chosen] = -1
            j = int(np.argmax(gain)); chosen.append(j)
            remaining &= ~cov[j]
        if mode == "ids" and P["extra_relays"] > 0:
            order = np.argsort(-ig)
            added = 0
            for j in order:
                if added >= P["extra_relays"] or ig[j] <= 1e-4:
                    break
                if j not in chosen:
                    chosen.append(int(j)); added += 1
                    stats["probe_tx"] += 1
        for jj in chosen:
            j = Ni[jj]
            fwd = False
            if rec[j] and not sent[j]:
                fwd = rng.random() >= W.drop(j, "bcast", t)
                if fwd:
                    queue.append((j, i))
            elif sent[j]:
                continue
            # witnesses of the designated duty
            if multi:
                ws = np.where(rec & nbk[:, j])[0]
                ws = ws[(ws != j)]
                ws = np.concatenate([[i], ws[ws != i]])
            else:
                ws = np.array([i])
            o = fwd & (rng.random(len(ws)) < W.q[ws, j])
            qe = E.qhat[i, j] * E.qhat[ws, j]
            E.observe(ws, j, np.ones(len(ws)), o.astype(float), qe, "bcast")
    return has.mean()


# ---------------------------------------------------------------- unicast forwarding
def forward(W, E, M, P, S, acc, rng, t, stats, src, dst, tokens):
    k = C.PKT_PER_SLOT
    stats["sent"] += k
    i = src
    hadv = W.h_adv(dst)
    nbk = E.qhat > C.Q_NEIGH
    visited = {src}
    multi = M.get("witness", "multi") == "multi"
    for _ in range(C.MAX_HOPS):
        if k <= 0 or i == dst:
            break
        hi = W.H[i, dst]
        if hi >= 99:
            break
        cand = np.where(nbk[i] & (hadv < hi) & ~acc[i])[0]
        cand = np.array([c for c in cand if c not in visited and c != i], int)
        if len(cand) == 0:
            # detour: sideways neighbours (same advertised distance) when every
            # progressing neighbour is accused or already visited
            cand = np.where(nbk[i] & (hadv <= hi) & ~acc[i])[0]
            cand = np.array([c for c in cand if c not in visited and c != i], int)
        if len(cand) == 0:
            break
        q = E.qhat[i, cand]
        if W.mal[i]:
            cost = hadv[cand] + 0.5 * (1 - q)
            j = cand[int(np.argmin(cost))]
        else:
            pol = M["data"]
            if pol == "thompson":
                samp = rng.beta(E.NB[i, cand] + 1, E.NA[i, cand] + 1)
                cost = hadv[cand] + 0.5 * (1 - q) + P["kappa"] * samp
            else:
                cost = hadv[cand] + 0.5 * (1 - q) + P["kappa"] * S[i, cand]
            jbest = int(np.argmin(cost))
            j = cand[jbest]
            if pol == "ids" and tokens[i] >= 1.0:
                elig = np.where(cost <= cost[jbest] + P["detour"])[0]
                if len(elig) > 1:
                    ig = info_gain(E, i, cand[elig], W._fus, P, float(k), "data")
                    if ig.max() > 1e-4:
                        regret = cost[elig] - cost[jbest] + 0.05
                        psi = np.where(ig > 0, regret ** 2 / np.maximum(ig, 1e-12), np.inf)
                        pick = elig[int(np.argmin(psi * P.get("lam_inv", 1.0)))]
                        if pick != jbest:
                            tokens[i] -= 1.0
                            stats["probe_tx"] += 1
                        j = cand[pick]
        qij = W.q[j, i]
        att = 1 + (1 - qij) + (1 - qij) ** 2
        W.energy[i] += k * att * W.e_tx(C.PKT_BYTES, W.D[i, j])
        r = rng.binomial(k, 1 - (1 - qij) ** C.ARQ)
        W.energy[j] += r * W.e_rx(C.PKT_BYTES)
        stats["tx"] += k
        stats["hops"] += 1
        if j == dst:
            stats["deliv"] += r
            return
        f = rng.binomial(r, 1 - W.drop(j, "data", t, q_up=qij))
        if r > 0:
            ws = [i]; d = [r]; o = [rng.binomial(f, W.q[i, j])]; qe = [E.qhat[i, j]]
            if multi:
                oth = np.where(nbk[:, i] & nbk[:, j])[0]
                oth = oth[(oth != i) & (oth != j)]
                if len(oth):
                    dw = rng.binomial(r, W.q[oth, i])
                    ow = rng.binomial(dw, np.clip((f / r) * W.q[oth, j], 0, 1))
                    ws += list(oth); d += list(dw); o += list(ow); qe += list(E.qhat[oth, j])
            E.observe(np.array(ws), j, d, o, qe, "data")
        visited.add(j)
        i, k = j, f


# ---------------------------------------------------------------- features
def _naive_post(NB, NA):
    a = NB + 1.0; b = NA + 1.0
    mu = a / (a + b)
    sd = np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
    return mu, sd, beta_dist.sf(C.DELTA0, a, b)


def features(E, m2, w2, spoof):
    if E.lossc:
        (mud, sdd, pmd), (mub, sdb, pmb) = E.posterior()
        zd = (E.de - E.dh) / np.sqrt(E.dv + 1.0)
        zb = (E.be - E.bh) / np.sqrt(E.bv + 1.0)
    else:
        # ablation: every unheard forward counts as a drop (no link-quality correction)
        mud, sdd, pmd = _naive_post(E.NB, E.NA)
        mub, sdb, pmb = _naive_post(E.NBb, E.NAb)
        zd = (E.dd - E.dh) / np.sqrt(E.dd + 1.0)
        zb = (E.bd - E.bh) / np.sqrt(E.bd + 1.0)
    E.mu_cd, E.var_cd, E.mu_cb, E.var_cb = mud, sdd ** 2, mub, sdb ** 2
    E.pm_c = np.maximum(pmd, pmb)
    F = np.stack([np.log1p(E.dd), np.clip(zd, -5, 10), np.log1p(E.bd), np.clip(zb, -5, 10),
                  pmd, mud, sdd, pmb, mub, np.log1p(E.ND), m2, np.log1p(w2),
                  np.clip(spoof, 0, 8) / 4.0, E.qhat], -1).astype(np.float32)
    return F


def lt_features(E, n_floods):
    tot = E.NA + E.NB
    pfr = np.where(tot > 0.5, E.NA / np.maximum(tot, 1e-9), 1.0)
    rreq = E.rreq / max(1.0, n_floods)
    ce = np.broadcast_to(E.cE[None, :], pfr.shape)
    vel = np.linalg.norm(E.cpos - E.cpos_prev, axis=1) / C.HELLO_EVERY
    vel = np.broadcast_to(np.clip(vel / 15.0, 0, 2)[None, :], pfr.shape)
    rs = np.clip((E.hello_rssi + 90.0) / 20.0, -1, 2)
    dcl = np.linalg.norm(E.cpos[:, None, :] - E.cpos[None, :, :], axis=-1)
    let = np.clip((280.0 - dcl) / 280.0, 0, 1)
    F = np.stack([pfr, 1 - pfr, np.clip(rreq, 0, 3), ce, vel, rs, let, let * ce], -1)
    return F.astype(np.float32)


def _spoofp(sp):
    return 1.0 / (1.0 + np.exp(-3.0 * (sp - 2.5)))


# ---------------------------------------------------------------- scoring
def score(M, E, m2, w2, spoof, hist, detector, st, W, nbk):
    dec = M["decision"]
    if dec == "posterior":
        g = np.clip(C.GRID, 0.01, 0.99)
        extra = w2[..., None] * (m2[..., None] * np.log(g) + (1 - m2[..., None]) * np.log(1 - g))
        if not M.get("lossc", True):
            a = E.NB + w2 * m2 + 1; b = E.NA + w2 * (1 - m2) + 1
            pm = beta_dist.sf(C.DELTA0, a, b)
        else:
            (_, _, pmd), (_, _, pmb) = E.posterior(extra)
            pm = np.maximum(pmd, pmb)
        return np.maximum(pm, _spoofp(spoof))
    if dec == "tcn":
        return detector.predict(hist)
    if dec == "beta":
        return (E.NB + w2 * m2 + 1.0) / (E.NA + E.NB + w2 + 2.0)
    if dec == "rules":
        tot = E.NA + E.NB
        fr = np.where(tot >= 3, E.NA / np.maximum(tot, 1e-9), 1.0)
        vel = np.linalg.norm(E.cpos - E.cpos_prev, axis=1) / C.HELLO_EVERY
        fails = (E.hello_rssi < -87.0).astype(float) + (vel[None, :] > 12.0) + (E.cE[None, :] < 0.3) + (fr < 0.7)
        s = (fails + 2.0 * (1.0 - fr) + w2 * m2 / (w2 + 5.0)) / 6.0
        return np.clip(s, 0, 1)
    if dec == "ltecnn":
        F = lt_features(E, st.get("floods", 1.0))
        p = detector.predict_snapshot(F)
        return p
    raise ValueError(dec)
