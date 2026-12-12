"""Second-hand digest exchange, report fusion (naive, deviation test,
clustering filter, witness-overlap-weighted robust fusion) and Hello-claim
verification scores."""
import numpy as np
import config as C


def _wmedian(vals, w):
    """weighted median along axis 0; vals, w: (R, J). Returns (J,), nan where w sums to 0."""
    o = np.argsort(vals, axis=0)
    v = np.take_along_axis(vals, o, 0)
    ww = np.take_along_axis(w, o, 0)
    cw = np.cumsum(ww, 0)
    tot = cw[-1]
    idx = (cw >= 0.5 * tot[None, :]).argmax(0)
    out = v[idx, np.arange(v.shape[1])]
    return np.where(tot > 0, out, np.nan)


class FusionState:
    def __init__(self, n):
        self.n = n
        self.alpha = np.zeros((n, n))
        self.beta_ = np.zeros((n, n))
        self.cred = np.full((n, n), 0.5)
        self.opp = np.zeros((n, n))

    def step(self, W, E, M, nbk, rng):
        n = self.n
        mode = M.get("fusion", "none")
        hv = M.get("hello", "none")
        # own opinions
        if M.get("lossc", True) or M.get("decision") == "tcn":
            mu_own = np.maximum(E.mu_cd, E.mu_cb)
        else:
            mu_own = (E.NB + 1.0) / (E.NA + E.NB + 2.0)
        n_own = E.ND
        Rmu = mu_own.copy()
        Rn = np.where(n_own > 0.5, n_own, 0.0)
        Rh = np.where(E.HRc > 2, E.HRs / np.maximum(E.HRc, 1e-9), np.nan)
        # coalition members forge digests (bad-mouthing + ballot stuffing + framing)
        col = np.where(W.atype == "coalition")[0]
        mal = W.mal
        for r in col:
            nb = np.where(nbk[r])[0]
            hon = nb[~mal[nb]]; bad = nb[mal[nb]]
            Rmu[r, hon] = 0.9; Rn[r, hon] = 200.0; Rh[r, hon] = 8.0
            Rmu[r, bad] = 0.02; Rn[r, bad] = 200.0; Rh[r, bad] = 0.0
        np.fill_diagonal(Rn, 0.0)
        entries = (Rn > 0).sum(1)
        dig_bytes = float((C.DIGEST_HDR + C.DIGEST_ENTRY * entries).sum()) if mode != "none" or hv == "multi" else 0.0
        if dig_bytes:
            for r in range(n):
                W.energy[r] += W.e_tx(C.DIGEST_HDR + C.DIGEST_ENTRY * entries[r], 250.0)
        A = nbk.astype(float)
        np.fill_diagonal(A, 0.0)
        m2 = np.zeros((n, n)); w2 = np.zeros((n, n))
        # opportunity (claimed co-location) used for plausibility
        dcl = np.linalg.norm(E.cpos[:, None, :] - E.cpos[None, :, :], axis=-1)
        self.opp = C.FORGET * self.opp + (dcl < 300.0)
        if mode == "naive" or mode == "blacklist":
            s = A @ Rn
            m2 = np.where(s > 0, (A @ (Rn * Rmu)) / np.maximum(s, 1e-9), 0.0)
            w2 = C.W_SECOND * s
        elif mode == "naive_capped":
            # ablation of the robust rule: same saturation and mass bound as the proposed fusion,
            # but no credibility, no co-location gate and a mean instead of a weighted median
            nr = np.minimum(Rn, 60.0)
            wt = nr / (nr + 10.0) * (Rn > 0)
            s = A @ wt
            m2 = np.where(s > 0, (A @ (wt * Rmu)) / np.maximum(s, 1e-9), 0.0)
            w2 = np.minimum(4.0 * s, 12.0)
        elif mode == "deviation":
            for i in range(n):
                r = np.where(A[i] > 0)[0]
                if len(r) == 0:
                    continue
                dev = np.abs(Rmu[r] - mu_own[i][None, :])
                ok = (dev < 0.25) | (n_own[i][None, :] < 2.0)
                wr = Rn[r] * ok
                s = wr.sum(0)
                m2[i] = np.where(s > 0, (wr * Rmu[r]).sum(0) / np.maximum(s, 1e-9), 0)
                w2[i] = C.W_SECOND * s
        elif mode == "cluster":
            for i in range(n):
                r = np.where(A[i] > 0)[0]
                if len(r) == 0:
                    continue
                v = Rmu[r]; wr = Rn[r]
                hi = (v >= 0.5) & (wr > 0); lo = (v < 0.5) & (wr > 0)
                mh = (v * wr * hi).sum(0) / np.maximum((wr * hi).sum(0), 1e-9)
                ml = (v * wr * lo).sum(0) / np.maximum((wr * lo).sum(0), 1e-9)
                own_ok = n_own[i] >= 2.0
                pick_hi = np.where(own_ok, np.abs(mh - mu_own[i]) < np.abs(ml - mu_own[i]), hi.sum(0) > lo.sum(0))
                pick_hi &= hi.sum(0) > 0
                pick_hi |= lo.sum(0) == 0
                sel = np.where(pick_hi[None, :], hi, lo)
                s = (wr * sel).sum(0)
                m2[i] = np.where(pick_hi, mh, ml) * (s > 0)
                w2[i] = C.W_SECOND * s
        elif mode == "wow":
            # reporter credibility from agreement with own strong first-hand evidence
            strong = n_own >= 3.0
            rep = Rn >= 1.0
            for i in range(n):
                r = np.where(A[i] > 0)[0]
                if len(r) == 0:
                    continue
                both = strong[i][None, :] & rep[r]
                both[:, i] = False
                dev = np.abs(Rmu[r] - mu_own[i][None, :])
                self.alpha[i, r] = 0.9 * self.alpha[i, r] + (both & (dev < 0.3)).sum(1)
                self.beta_[i, r] = 0.9 * self.beta_[i, r] + (both & (dev >= 0.3)).sum(1)
            self.cred = (self.alpha + 1.0) / (self.alpha + self.beta_ + 2.0)
            plaus = self.opp > 1.0
            for i in range(n):
                r = np.where(A[i] > 0)[0]
                if len(r) == 0:
                    continue
                nr = np.minimum(Rn[r], 60.0)
                om = (self.cred[i, r][:, None] ** 2) * nr / (nr + 10.0) * plaus[r]
                om[:, i] = 0
                med = _wmedian(Rmu[r], om)
                tot = om.sum(0)
                m2[i] = np.nan_to_num(med)
                w2[i] = np.minimum(4.0 * tot, 12.0)
        # ---------------------------------------------- Hello verification
        own = np.where(E.HRc > 3, E.HRs / np.maximum(E.HRc, 1e-9), np.nan)
        if hv == "none":
            spoof = np.zeros((n, n))
        elif hv == "single":
            sig = np.sqrt(C.SIGMA_STATIC ** 2 + C.SIGMA_FAST ** 2 / np.maximum(E.HRc, 1))
            spoof = np.nan_to_num(np.abs(own) / sig)
        else:
            spoof = np.zeros((n, n))
            plaus = self.opp > 1.0
            for i in range(n):
                r = np.where((A[i] > 0) & (self.cred[i] > 0.5))[0]
                vals = np.abs(Rh[r]) if len(r) else np.zeros((0, n))
                wts = np.where(np.isnan(vals), 0.0, 1.0) * plaus[r]
                vals = np.nan_to_num(vals)
                ownv = np.abs(own[i])
                vals = np.vstack([vals, np.nan_to_num(ownv)[None, :]])
                wts = np.vstack([wts, (~np.isnan(ownv)).astype(float)[None, :]])
                med = _wmedian(vals, wts)
                m = wts.sum(0)
                sig = np.sqrt(C.SIGMA_STATIC ** 2 + C.SIGMA_FAST ** 2 / np.maximum(E.HRc[i], 1))
                spoof[i] = np.nan_to_num(med / sig) * (m >= 2)
        return m2, w2, spoof, dig_bytes
