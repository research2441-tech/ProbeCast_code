"""Train the temporal depthwise-separable detector (then convert it to int8)
and the snapshot CNN baseline. Model selection uses validation AUPRC;
temperature scaling is fitted on the validation split."""
import sys, pickle, json, time
import numpy as np, torch, torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
import detector as D

torch.manual_seed(0); np.random.seed(0)


def fit_temp(logits, y):
    best, bt = 1e9, 1.0
    for T in np.linspace(0.3, 4.0, 75):
        p = np.clip(1 / (1 + np.exp(-logits / T)), 1e-6, 1 - 1e-6)
        nll = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
        if nll < best:
            best, bt = nll, T
    return bt


def train(net, Xtr, Ytr, Xva, Yva, epochs=20, lr=3e-3, bs=1024):
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    pw = torch.tensor((1 - Ytr.mean()) / Ytr.mean())
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    Xt, Yt = torch.tensor(Xtr), torch.tensor(Ytr.astype(np.float32))
    Xv = torch.tensor(Xva)
    best, state, hist = -1, None, []
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Xt))
        tot = 0.0
        for b in range(0, len(Xt), bs):
            idx = perm[b:b + bs]
            opt.zero_grad(); l = lossf(net(Xt[idx]), Yt[idx]); l.backward(); opt.step()
            tot += l.item() * len(idx)
        sched.step()
        net.eval()
        with torch.no_grad():
            lv = net(Xv).numpy()
        ap = average_precision_score(Yva, lv)
        hist.append((ep, tot / len(Xt), ap))
        if ap > best:
            best, state = ap, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    return net, hist


def train_tds(out, tag="", exclude=None, data="train_tds.pkl"):
    d = pickle.load(open(data, "rb"))
    Xtr, Ytr, Xva, Yva = d["Xtr"], d["Ytr"].astype(int), d["Xva"], d["Yva"].astype(int)
    if exclude:
        k = d["Atr"] != exclude
        Xtr, Ytr = Xtr[k], Ytr[k]
    mean = Xtr.reshape(-1, Xtr.shape[-1]).mean(0); std = Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-6
    nz = lambda X: ((X - mean) / std).astype(np.float32)
    net = D.TDSNet()
    t0 = time.time()
    net, hist = train(net, nz(Xtr), Ytr, nz(Xva), Yva)
    net.eval()
    with torch.no_grad():
        lv = net(torch.tensor(nz(Xva))).numpy()
    T = fit_temp(lv, Yva)
    calib = Xtr[np.random.default_rng(0).choice(len(Xtr), 20000, replace=False)]
    q8 = D.Int8TDS(net, calib, mean, std, temp=T)
    l8 = q8.logits(Xva)
    out["tds" + tag] = dict(n_train=len(Xtr), n_val=len(Xva), pos_rate=float(Ytr.mean()), temp=float(T),
                      ap_float=float(average_precision_score(Yva, lv)), ap_int8=float(average_precision_score(Yva, l8)),
                      auc_float=float(roc_auc_score(Yva, lv)), auc_int8=float(roc_auc_score(Yva, l8)),
                      params=int(q8.n_params), macs=int(q8.macs()), hist=hist, train_s=time.time() - t0,
                      agree=float(np.mean((lv > 0) == (l8 > 0))))
    torch.save(net.state_dict(), f"tds_float{tag}.pt")
    pickle.dump(q8, open(f"tds_int8{tag}.pkl", "wb"))
    # latency of the int8 path (this CPU, single sequence and batch of 64)
    xs = Xva[:64]
    t0 = time.perf_counter()
    for _ in range(200):
        q8.logits(xs[:1])
    out["tds" + tag]["lat_single_ms"] = (time.perf_counter() - t0) / 200 * 1e3
    t0 = time.perf_counter()
    for _ in range(50):
        q8.logits(xs)
    out["tds" + tag]["lat_batch64_ms"] = (time.perf_counter() - t0) / 50 * 1e3
    print(json.dumps({k: v for k, v in out["tds" + tag].items() if k != "hist"}, indent=1))


def train_snap(out):
    d = pickle.load(open("train_lt.pkl", "rb"))
    Xtr, Ytr, Xva, Yva = d["Xtr"], d["Ytr"].astype(int), d["Xva"], d["Yva"].astype(int)
    mean = Xtr.mean(0); std = Xtr.std(0) + 1e-6
    snet = D.SnapCNN()
    snet, sh = train(snet, ((Xtr - mean) / std).astype(np.float32), Ytr, ((Xva - mean) / std).astype(np.float32), Yva)
    snet.eval()
    with torch.no_grad():
        lv = snet(torch.tensor(((Xva - mean) / std).astype(np.float32))).numpy()
    T = fit_temp(lv, Yva)
    pickle.dump(D.SnapWrap(snet, mean, std, T), open("snap.pkl", "wb"))
    out["snap"] = dict(n_train=len(Xtr), ap=float(average_precision_score(Yva, lv)), auc=float(roc_auc_score(Yva, lv)),
                       params=int(sum(p.numel() for p in snet.parameters())), temp=float(T), hist=sh)
    print(json.dumps({k: v for k, v in out["snap"].items() if k != "hist"}, indent=1))


if __name__ == "__main__":
    out = json.load(open("train_results.json")) if len(sys.argv) > 1 else {}
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "tds"):
        train_tds(out)
    if what in ("all", "snap"):
        train_snap(out)
    if what == "nolossc":
        train_tds(out, tag="_nolossc", data="train_nolossc.pkl")
    if what.startswith("loao_"):
        train_tds(out, tag="_" + what, exclude=what.split("_", 1)[1])
    json.dump(out, open("train_results.json", "w"), indent=1)
