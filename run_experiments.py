"""Experiment driver: threshold calibration on validation seeds, then the
test-seed experiments E1-E6. Results are appended to results.jsonl."""
import json, os, sys, pickle, time
import numpy as np
from multiprocessing import Pool
from sklearn.metrics import roc_auc_score, average_precision_score
import sim, methods, config as C

TEST = list(range(1, 11))
VAL = list(range(2000, 2007))
VAL_SCEN = C.ATTACKS + ["mixed"]
_DET = {}


def detectors():
    if not _DET:
        _DET["tcn"] = pickle.load(open("tds_int8.pkl", "rb"))
        _DET["ltecnn"] = pickle.load(open("snap.pkl", "rb"))
        if os.path.exists("tds_int8_loao_mimicry.pkl"):
            _DET["loao_mimicry"] = pickle.load(open("tds_int8_loao_mimicry.pkl", "rb"))
        if os.path.exists("tds_int8_nolossc.pkl"):
            _DET["nolossc"] = pickle.load(open("tds_int8_nolossc.pkl", "rb"))
        if os.path.exists("tds_int8_loao_coalition.pkl"):
            _DET["loao_coalition"] = pickle.load(open("tds_int8_loao_coalition.pkl", "rb"))
    return _DET


def method_cfg(name):
    return methods.ALL[name]


def ece(p, y, bins=10):
    e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b) if b < 1 else (p >= a)
        if m.sum():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def metrics(o, M):
    mal, acc, acc_t, T = o["mal"], o["acc"], o["acc_t"], o["horizon"]
    hon = ~mal
    inter = (o["ever_nb"] >= 60)
    np.fill_diagonal(inter, False)
    ph = inter & hon[:, None] & hon[None, :]
    pm = inter & hon[:, None] & mal[None, :]
    st = o["stats"]
    r = dict(FAR=float(acc[ph].mean()), DR=float(acc[pm].mean()) if pm.any() else np.nan,
             PDR=float(st["deliv"] / max(1, st["sent"])), reach=float(np.mean(st["flood_reach"])),
             E_node_h=float(o["energy"].sum() / len(mal) / (T / 3600.0)),
             probe=int(st["probe_tx"]), tx=int(st["tx"]), digest_kB=float(st["digest_bytes"] / 1e3))
    # node level
    ttd = []
    det_frac = []
    for j in np.where(mal)[0]:
        obs = hon & inter[:, j]
        if not obs.any():
            continue
        tj = acc_t[obs, j].min()
        ttd.append(min(tj, T))
        det_frac.append(acc[obs, j].mean() >= 0.25)
    framed = []
    for j in np.where(hon)[0]:
        obs = hon & inter[:, j]
        if obs.sum() >= 2:
            framed.append(acc[obs, j].mean() >= 0.25)
    r["TTD_med"] = float(np.median(ttd)) if ttd else np.nan
    r["TTD_mean"] = float(np.mean(ttd)) if ttd else np.nan
    r["det_any"] = float(np.mean(np.array(ttd) < T)) if ttd else np.nan
    r["isolated"] = float(np.mean(det_frac)) if det_frac else np.nan
    r["framed"] = float(np.mean(framed)) if framed else np.nan
    # threshold-free ranking quality on final scores and on max scores
    s = o["smax"]; y = mal[None, :].repeat(len(mal), 0)
    m = ph | pm
    if m.any() and pm.any():
        r["AUROC"] = float(roc_auc_score(y[m], s[m])); r["AUPRC"] = float(average_precision_score(y[m], s[m]))
        sf = o["S_final"]
        r["ECE"] = ece(np.clip(sf[m], 0, 1), y[m].astype(float))
    # per attack type detection (pairs)
    for a in C.ATTACKS:
        cm = inter & hon[:, None] & (o["atype"] == a)[None, :]
        if cm.any():
            r["DR_" + a] = float(acc[cm].mean())
            tt = [min(acc_t[hon & inter[:, j], j].min(), T) for j in np.where(o["atype"] == a)[0] if (hon & inter[:, j]).any()]
            r["TTD_" + a] = float(np.median(tt)) if tt else np.nan
    # witness availability per malicious node vs its detection time (failure analysis)
    deg = (o["ever_nb"] / T)
    r["mal_deg"] = [float(deg[hon, j].sum()) for j in np.where(mal)[0]]
    r["mal_ttd"] = [float(min(acc_t[hon & inter[:, j], j].min(), T)) if (hon & inter[:, j]).any() else float(T)
                    for j in np.where(mal)[0]]
    r["mal_type"] = [str(a) for a in o["atype"][mal]]
    return r


def job(spec):
    exp, scen, frac, name, seed, tau, kw = spec
    M = dict(method_cfg(name)) if not name.startswith("LOAO") else dict(methods.PROBECAST)
    det = None
    D = detectors()
    if M["decision"] == "tcn":
        det = D["loao_" + kw.pop("loao")] if "loao" in kw else D["tcn"]
        if not M.get("lossc", True):
            det = D["nolossc"]
    elif M["decision"] == "ltecnn":
        det = D["ltecnn"]
    params = kw.pop("params", None)
    t0 = time.time()
    o = sim.run(seed, scen, frac, M, tau=tau, detector=det, params=params, **kw)
    if tau is None:
        mal = o["mal"]; inter = o["ever_nb"] >= 60; np.fill_diagonal(inter, False)
        ph = inter & ~mal[:, None] & ~mal[None, :]
        return dict(exp=exp, name=name, seed=seed, scen=scen, hon_smax=o["smax"][ph].tolist())
    r = metrics(o, M)
    r.update(exp=exp, scen=scen, frac=frac, name=name, seed=seed, tau=tau, sec=time.time() - t0,
             kw={k: v for k, v in kw.items()}, params=params)
    return r


def calibrate(names, far=0.02):
    specs = [("cal", VAL_SCEN[s % 7], 0.2, nm, s, None, {}) for nm in names for s in VAL]
    with Pool(2) as p:
        R = p.map(job, specs)
    taus = {}
    for nm in names:
        v = np.concatenate([r["hon_smax"] for r in R if r["name"] == nm])
        taus[nm] = float(np.quantile(v, 1 - far))
    return taus


if __name__ == "__main__":
    stage = sys.argv[1]
    names = list(methods.BASELINES) + ["ProbeCast"] + ["Abl: " + k for k in methods.ABLATIONS if k != "Full"]
    if stage == "cal":
        taus = calibrate(names)
        json.dump(taus, open("taus.json", "w"), indent=1)
        print(taus)
        sys.exit()
    taus = json.load(open("taus.json"))
    main = list(methods.BASELINES) + ["ProbeCast"]
    specs = []
    if stage in ("E1", "all"):
        for scen in C.ATTACKS + ["mixed"]:
            for nm in main:
                for s in TEST:
                    specs.append(("E1", scen, 0.2, nm, s, taus[nm], {}))
    if stage in ("E2", "all"):
        for frac in [0.1, 0.3, 0.4]:
            for nm in main:
                for s in TEST:
                    specs.append(("E2", "mixed", frac, nm, s, taus[nm], {}))
    if stage in ("E3", "all"):
        for scen in ["mixed", "coalition", "mimicry", "spoof"]:
            for k in methods.ABLATIONS:
                if k == "Full":
                    continue
                for s in TEST:
                    specs.append(("E3", scen, 0.2, "Abl: " + k, s, taus["Abl: " + k], {}))
    if stage in ("E4", "all"):
        for b in [0.02, 0.05, 0.2, 0.4]:
            for s in TEST[:5]:
                specs.append(("E4b", "mixed", 0.2, "ProbeCast", s, taus["ProbeCast"], {"params": {"budget": b}}))
        for x in [0, 2, 3]:
            for s in TEST[:5]:
                specs.append(("E4x", "mixed", 0.2, "ProbeCast", s, taus["ProbeCast"], {"params": {"extra_relays": x}}))
        for w in [1, 3]:
            for s in TEST[:5]:
                specs.append(("E4w", "mixed", 0.2, "ProbeCast", s, taus["ProbeCast"], {"params": {"min_wit": w}}))
    if stage in ("E5", "all"):
        for cond, kw in [("npl2.5", {"npl_true": 2.5}), ("npl3.1", {"npl_true": 3.1}), ("gps15", {"gps_std": 15.0})]:
            for nm in ["ProbeCast", "Watchdog-Beta", "RecFilter", "Passive-TDS"]:
                for s in TEST[:5]:
                    specs.append(("E5:" + cond, "mixed", 0.2, nm, s, taus[nm], dict(kw)))
    if stage in ("E6", "all"):
        for cond, kw in [("N100", {"n": 100}), ("fast", {"speed": (10.0, 20.0)})]:
            for nm in ["ProbeCast", "Watchdog-Beta", "RecFilter", "Passive-TDS", "LTECNN-snap"]:
                for s in TEST[:5]:
                    specs.append(("E6:" + cond, "mixed", 0.2, nm, s, taus[nm], dict(kw)))
    if stage == "CAL":
        for cond, kw in [("npl2.5", {"npl_true": 2.5}), ("npl3.1", {"npl_true": 3.1}), ("gps15", {"gps_std": 15.0})]:
            for s in TEST[:5]:
                specs.append(("E5:" + cond, "mixed", 0.2, "ProbeCast-cal", s, taus["ProbeCast"], dict(kw)))
        for s in TEST:
            specs.append(("E1", "mixed", 0.2, "ProbeCast-cal", s, taus["ProbeCast"], {}))
    if stage in ("LOAO",):
        for a in ["mimicry", "coalition"]:
            for s in TEST:
                specs.append(("LOAO", a, 0.2, "LOAO-" + a, s, taus["ProbeCast"], {"loao": a}))
    done = set()
    if os.path.exists("results.jsonl"):
        for line in open("results.jsonl"):
            d = json.loads(line)
            done.add((d["exp"], d["scen"], d["frac"], d["name"], d["seed"], json.dumps(d.get("params")), json.dumps(d.get("kw"), sort_keys=True)))
    def key(sp):
        kw = dict(sp[6]); params = kw.pop("params", None); kw.pop("loao", None)
        return (sp[0], sp[1], sp[2], sp[3], sp[4], json.dumps(params), json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()}, sort_keys=True))
    specs = [sp for sp in specs if key(sp) not in done]
    print("jobs", len(specs), flush=True)
    t0 = time.time()
    with Pool(2) as p, open("results.jsonl", "a") as f:
        for i, r in enumerate(p.imap_unordered(job, specs)):
            if "kw" in r:
                r["kw"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in r["kw"].items()}
            f.write(json.dumps(r) + "\n"); f.flush()
            if i % 20 == 0:
                print(i, len(specs), round(time.time() - t0), flush=True)
