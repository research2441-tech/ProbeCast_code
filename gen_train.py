"""Generate training/validation data for the temporal detector (from runs that
use directed scheduling with the posterior decision) and for the snapshot CNN
baseline (from passive watchdog runs). Seeds are disjoint from test seeds."""
import numpy as np, sys, pickle
from multiprocessing import Pool
import sim, methods, config as C

SCEN = C.ATTACKS + ["mixed"]
FRACS = [0.1, 0.2, 0.3, 0.4]


def job(args):
    seed, kind = args
    att = SCEN[seed % len(SCEN)]; frac = FRACS[(seed // 7) % 4]
    rng = np.random.default_rng(seed)
    if kind in ("tds", "nolossc"):
        M = dict(methods.PROBECAST, decision="posterior", lossc=(kind == "tds"))
        o = sim.run(seed, att, frac, M, log_features=True)
    else:
        M = dict(methods.BASELINES["LTECNN-snap"], decision="beta", blacklist=False)
        o = sim.run(seed, att, frac, M, log_features="lt")
    mal = o["mal"]; atype = o["atype"]
    feats = np.stack([l[1] for l in o["logs"]])          # (K, n, n, F)
    valid = np.stack([l[2] for l in o["logs"]])
    K, n = feats.shape[0], feats.shape[1]
    hon_obs = ~mal
    X, Y, A = [], [], []
    for k in range(C.HIST - 1, K, 2):
        m = valid[k] & hon_obs[:, None]
        np.fill_diagonal(m, False)
        ii, jj = np.where(m)
        keep = (rng.random(len(jj)) < np.where(mal[jj], 0.3, 0.12))
        ii, jj = ii[keep], jj[keep]
        if kind in ("tds", "nolossc"):
            X.append(feats[k - C.HIST + 1:k + 1][:, ii, jj].transpose(1, 0, 2))
        else:
            lt = o["logs"][k][3]
            X.append(lt[ii, jj])
        Y.append(mal[jj]); A.append(atype[jj])
    return np.concatenate(X).astype(np.float32), np.concatenate(Y), np.concatenate(A)


if __name__ == "__main__":
    kind = sys.argv[1]
    tr = list(range(1000, 1028)); va = list(range(2000, 2007))
    with Pool(2) as p:
        R = p.map(job, [(s, kind) for s in tr + va])
    Xtr = np.concatenate([r[0] for r in R[:len(tr)]]); Ytr = np.concatenate([r[1] for r in R[:len(tr)]])
    Xva = np.concatenate([r[0] for r in R[len(tr):]]); Yva = np.concatenate([r[1] for r in R[len(tr):]])
    Ava = np.concatenate([r[2] for r in R[len(tr):]]); Atr = np.concatenate([r[2] for r in R[:len(tr)]])
    pickle.dump(dict(Xtr=Xtr, Ytr=Ytr, Atr=Atr, Xva=Xva, Yva=Yva, Ava=Ava), open(f"train_{kind}.pkl", "wb"), protocol=4)
    print(kind, Xtr.shape, Ytr.mean(), Xva.shape, Yva.mean())
