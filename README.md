# ProbeCast: uncertainty-directed relay scheduling as active witness testing

Code for the manuscript on collusion-resilient malicious-neighbour detection in mobile ad hoc
networks. Every file sits in this one folder; run the scripts from inside it.

## Contents

| File | Purpose |
|---|---|
| `config.py` | network, channel, traffic, energy and evidence constants |
| `sim.py` | slot-level MANET simulator (mobility, log-distance channel with static and fast shadowing, Hello exchange, floods, unicast forwarding, attackers, evidence store, accusation logic) |
| `policies.py` | broadcast relay designation, next-hop selection (shortest, Thompson sampling, information-directed), information gain, window features, per-method scoring |
| `fusion.py` | digest exchange, forged coalition digests, naive / deviation-test / clustering / witness-overlap-weighted fusion, multi-witness Hello-claim statistic |
| `detector.py` | temporal depthwise-separable network, integer-only int8 inference, snapshot CNN baseline |
| `methods.py` | flag sets for ProbeCast, its ablations and the six baselines |
| `gen_train.py` | training / validation sequence generation from disjoint seeds |
| `train_detectors.py` | training, int8 conversion, leave-one-attack-out variants |
| `calibrate_platt.py` | Platt calibration with prior-shift correction |
| `run_experiments.py` | threshold calibration (`cal`) and experiments `E1`-`E6`, `LOAO` |
| `analyze.py` | statistics (Wilcoxon, Holm, Cliff's delta, bootstrap CIs) and result figures |
| `make_diagrams.py` | schematic figures 1 and 2 |
| `taus.json`, `train_results.json`, `results.jsonl`, `summary.json` | thresholds, training log, raw per-run results and summary used in the paper |
| `redo_ablations.py` | Platt map for the detector trained without loss correction, and thresholds for the two ablations whose inputs change (loss correction, robust fusion) |
| `tds_int8.pkl`, `tds_float.pt`, `snap.pkl`, `tds_int8_loao_*.pkl`, `tds_int8_nolossc.pkl` | trained detectors |
| `fig*.png` | the figures of the paper as generated (the scripts write fresh copies into `figs/`) |

## Reproducing

```
pip install -r requirements.txt
python gen_train.py tds          # temporal-detector sequences (seeds 1000-1027, 2000-2006)
python gen_train.py lt           # snapshot-baseline features
python gen_train.py nolossc      # sequences without loss correction (ablation)
python train_detectors.py all    # float training + int8 conversion
python train_detectors.py loao_mimicry
python train_detectors.py loao_coalition
python train_detectors.py nolossc
python calibrate_platt.py
python run_experiments.py cal    # thresholds at 2% honest-pair false accusation on validation seeds
python redo_ablations.py         # Platt map and thresholds for the two input-changing ablations
for e in E1 E3 E2 LOAO E4 E5 E6 CAL; do python run_experiments.py $e; done
python analyze.py
python make_diagrams.py
```

Test seeds are 1-10. All methods share mobility, channel and attacker draws for a given seed, so
comparisons are paired. A full run of all experiments takes a few hours on two CPU cores.

## Notes

* Energy is computed from the first-order radio model; it is not measured on hardware.
* `CAL` runs ProbeCast-cal, in which every witness fits its own log-distance model to the Hello
  messages it hears (trimmed least squares) before computing residuals; it uses the ProbeCast
  detector and threshold unchanged.
* Suspicion scores are kept in float64 so that saturated sigmoids do not tie at 1.0 when a
  threshold is placed at the 98th percentile of honest maxima.
* The int8 path emulates integer arithmetic exactly in float32 (products of int8 values summed over
  at most 48 terms are exact) and is the path used for every reported result.
