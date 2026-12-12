"""Re-run the two ablations whose definitions were made input-consistent:
loss correction removed throughout (detector retrained on naive evidence) and
the robust fusion rule replaced by a capped weighted mean."""
import json, pickle, numpy as np, subprocess, sys
from sklearn.linear_model import LogisticRegression
import run_experiments as RE
names = ["Abl: w/o loss correction", "Abl: w/o robust fusion"]
d = pickle.load(open("train_nolossc.pkl", "rb"))
q8 = pickle.load(open("tds_int8_nolossc.pkl", "rb"))
l = q8.logits(d["Xva"]); y = d["Yva"].astype(int)
lr = LogisticRegression(C=1e6).fit(l[:, None], y)
q8.platt = (float(lr.coef_[0, 0]), float(lr.intercept_[0]) - np.log(0.30 / 0.12))
pickle.dump(q8, open("tds_int8_nolossc.pkl", "wb"))
taus = json.load(open("taus.json"))
taus.update(RE.calibrate(names))
json.dump(taus, open("taus.json", "w"), indent=1)
print({k: taus[k] for k in names})
rows = [l for l in open("results.jsonl") if not (json.loads(l)["exp"] == "E3" and json.loads(l)["name"] in names)]
open("results.jsonl", "w").writelines(rows)
