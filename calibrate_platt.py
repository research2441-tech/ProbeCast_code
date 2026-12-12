"""Platt scaling on validation logits with a prior-shift correction for the
class subsampling used when the training/validation sets were built."""
import pickle, json, numpy as np, torch
from sklearn.linear_model import LogisticRegression
import detector as D
q8 = pickle.load(open("tds_int8.pkl", "rb"))
d = pickle.load(open("train_tds.pkl", "rb"))
l = q8.logits(d["Xva"]); y = d["Yva"].astype(int)
lr = LogisticRegression(C=1e6).fit(l[:, None], y)
a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0]) - np.log(0.30 / 0.12)
q8.platt = (a, b); pickle.dump(q8, open("tds_int8.pkl", "wb"))
sw = pickle.load(open("snap.pkl", "rb"))
d2 = pickle.load(open("train_lt.pkl", "rb"))
X = torch.tensor(((d2["Xva"] - sw.mean) / sw.std).astype(np.float32))
with torch.no_grad():
    l2 = sw.net(X).numpy()
lr2 = LogisticRegression(C=1e6).fit(l2[:, None], d2["Yva"].astype(int))
sw.platt = (float(lr2.coef_[0, 0]), float(lr2.intercept_[0]) - np.log(0.30 / 0.12))
pickle.dump(sw, open("snap.pkl", "wb"))
r = json.load(open("train_results.json")); r["tds"]["platt"] = q8.platt; r["snap"]["platt"] = sw.platt
json.dump(r, open("train_results.json", "w"), indent=1)
print(q8.platt, sw.platt)
