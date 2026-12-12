"""Statistics, tables (as JSON for the manuscript builder) and black-and-white
result figures from results.jsonl."""
import json, itertools
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C

plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 7.5,
                     "axes.linewidth": 0.7, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False})
MAIN = ["ProbeCast", "Passive-TDS", "Watchdog-Beta", "RecFilter", "Bandit-TS", "GNDA-rules", "LTECNN-snap"]
STY = {"ProbeCast": dict(color="black", ls="-", marker="o", lw=1.6),
       "Passive-TDS": dict(color="0.35", ls="--", marker="s", lw=1.2),
       "Watchdog-Beta": dict(color="0.25", ls=":", marker="^", lw=1.1),
       "RecFilter": dict(color="0.5", ls="-.", marker="v", lw=1.1),
       "Bandit-TS": dict(color="0.6", ls=(0, (5, 1)), marker="D", lw=1.0),
       "GNDA-rules": dict(color="0.4", ls=(0, (1, 1)), marker="x", lw=1.0),
       "LTECNN-snap": dict(color="0.7", ls=(0, (3, 1, 1, 1)), marker="*", lw=1.0)}
SCEN = C.ATTACKS + ["mixed"]
SCEN_LBL = {"blackhole": "Black hole", "grayhole": "Gray hole", "onoff": "On–off", "mimicry": "Mimicry",
            "spoof": "Hello spoof", "coalition": "Coalition", "mixed": "Mixed"}
T = C.T_SLOTS


def load():
    R = [json.loads(l) for l in open("results.jsonl")]
    return pd.DataFrame(R)


def cliff(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = (a[:, None] > b[None, :]).sum(); lt = (a[:, None] < b[None, :]).sum()
    return (gt - lt) / (len(a) * len(b))


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float); r = np.random.default_rng(seed)
    bs = r.choice(x, (n, len(x)), replace=True).mean(1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def paired_tests(df, scen, metric, ref="ProbeCast", others=None, exp="E1", frac=0.2):
    d = df[(df.exp == exp) & (df.scen == scen) & (df.frac == frac)]
    a = d[d.name == ref].set_index("seed")[metric]
    out = []
    for o in others:
        b = d[d.name == o].set_index("seed")[metric]
        s = a.index.intersection(b.index)
        x, y = a.loc[s].values, b.loc[s].values
        try:
            p = wilcoxon(x, y, zero_method="zsplit").pvalue if np.any(x != y) else 1.0
        except ValueError:
            p = 1.0
        out.append(dict(other=o, p=float(p), delta=float(cliff(x, y)), n=len(s)))
    adj = holm([o["p"] for o in out])
    for o, a_ in zip(out, adj):
        o["p_holm"] = float(a_)
    return out


def summarise(df):
    S = {}
    metrics = ["FAR", "DR", "TTD_med", "TTD_mean", "det_any", "isolated", "framed", "PDR", "reach", "E_node_h",
               "AUROC", "AUPRC", "ECE", "probe", "digest_kB", "tx"] + ["DR_" + a for a in C.ATTACKS] + ["TTD_" + a for a in C.ATTACKS]
    for keys, g in df.groupby(["exp", "scen", "frac", "name"]):
        e = {}
        for m in metrics:
            if m in g and g[m].notna().any():
                v = g[m].dropna().values.astype(float)
                lo, hi = boot_ci(v) if len(v) > 1 else (float(v[0]), float(v[0]))
                e[m] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0, lo=lo, hi=hi, n=len(v))
        S["|".join(map(str, keys))] = e
    return S


def g(S, exp, scen, frac, name, m, f="mean"):
    return S.get(f"{exp}|{scen}|{frac}|{name}", {}).get(m, {}).get(f, np.nan)


# ------------------------------------------------------------------ figures
def fig_survival(df, path):
    d = df[(df.exp == "E1") & (df.scen == "mixed")]
    fig, ax = plt.subplots(figsize=(3.45, 2.45))
    tgrid = np.arange(0, T, 10)
    for nm in MAIN:
        tt = np.concatenate([np.array(x) for x in d[d.name == nm].mal_ttd])
        surv = [(tt > t).mean() for t in tgrid]
        st = STY[nm]
        ax.step(tgrid / 60.0, surv, where="post", color=st["color"], ls=st["ls"], lw=st["lw"], label=nm)
        ax.plot(tgrid[::12] / 60.0, np.array(surv)[::12], ls="none", marker=st["marker"], ms=3.2,
                color=st["color"], mfc="white" if nm != "ProbeCast" else "black")
    ax.set_xlabel("Time since start of attack (min)")
    ax.set_ylabel("Fraction of malicious nodes\nnot yet accused")
    ax.set_xlim(0, T / 60.0); ax.set_ylim(-0.02, 1.02)
    from matplotlib.lines import Line2D
    h = [Line2D([0], [0], color=STY[n]["color"], ls=STY[n]["ls"], lw=STY[n]["lw"], marker=STY[n]["marker"], ms=3.2,
                mfc="white" if n != "ProbeCast" else "black") for n in MAIN]
    ax.set_xticks([0, 5, 10, 15, 20])
    fig.legend(h, MAIN, loc="upper center", ncol=3, fontsize=6.0, bbox_to_anchor=(0.56, 1.0), columnspacing=1.0,
               handlelength=2.6)
    fig.subplots_adjust(left=0.19, right=0.95, bottom=0.16, top=0.76)
    fig.savefig(path, dpi=600); plt.close(fig)


def fig_heat(S, path):
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.6))
    for ax, (m, title, fmt, rev) in zip(axs, [("DR", "(a) Detection rate DR", "{:.2f}", False),
                                               ("TTD_med", "(b) Median TTD (s)", "{:.0f}", True),
                                               ("FAR", "(c) False-accusation rate FAR", "{:.2f}", False)]):
        A = np.array([[g(S, "E1", s, 0.2, n, m) for s in SCEN] for n in MAIN])
        vmax = np.nanmax(A)
        disp = (vmax - A) / vmax if rev else A / vmax
        ax.imshow(disp, cmap="Greys", vmin=0, vmax=1.25, aspect="auto")
        for i in range(len(MAIN)):
            for j in range(len(SCEN)):
                v = A[i, j]
                col = "white" if (disp[i, j] > 0.62) else "black"
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=5.6, color=col)
        ax.set_xticks(range(len(SCEN))); ax.set_xticklabels([SCEN_LBL[s] for s in SCEN], rotation=40, ha="right", fontsize=6.3)
        ax.set_yticks(range(len(MAIN))); ax.set_yticklabels(MAIN if ax is axs[0] else [""] * len(MAIN), fontsize=6.5)
        ax.set_title(title, fontsize=7.5, pad=4)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.6)
        ax.tick_params(length=0)
    fig.subplots_adjust(left=0.115, right=0.995, bottom=0.24, top=0.91, wspace=0.05)
    fig.savefig(path, dpi=600); plt.close(fig)


def fig_sweep(S, path):
    fr = [0.1, 0.2, 0.3, 0.4]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.25))
    for ax, (m, lab) in zip(axs, [("TTD_mean", "Mean time to accusation (s)"), ("framed", "Honest nodes framed"),
                                  ("PDR", "Packet delivery ratio")]):
        for nm in MAIN:
            ys = [g(S, "E1" if f == 0.2 else "E2", "mixed", f, nm, m) for f in fr]
            lo = [g(S, "E1" if f == 0.2 else "E2", "mixed", f, nm, m, "lo") for f in fr]
            hi = [g(S, "E1" if f == 0.2 else "E2", "mixed", f, nm, m, "hi") for f in fr]
            st = STY[nm]
            ax.errorbar([100 * f for f in fr], ys, yerr=[np.array(ys) - np.array(lo), np.array(hi) - np.array(ys)],
                        color=st["color"], ls=st["ls"], marker=st["marker"], ms=3.2, lw=st["lw"], capsize=1.5,
                        elinewidth=0.6, mfc="white" if nm != "ProbeCast" else "black", label=nm)
        ax.set_xlabel("Malicious nodes (%)"); ax.set_ylabel(lab); ax.set_xticks([10, 20, 30, 40])
    axs[0].legend(loc="upper center", ncol=7, fontsize=6.0, bbox_to_anchor=(1.75, 1.27), columnspacing=0.9,
                  handlelength=2.4)
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.18, top=0.83, wspace=0.38)
    fig.savefig(path, dpi=600); plt.close(fig)


def fig_sens(df, S, path):
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.2))
    base = df[(df.exp == "E1") & (df.scen == "mixed") & (df.name == "ProbeCast") & (df.seed <= 5)]
    def agg(sub, m):
        return sub[m].mean(), sub[m].std(ddof=1) / np.sqrt(len(sub))
    # (a) budget
    xs = [0.02, 0.05, 0.1, 0.2, 0.4]
    t, e, pr = [], [], []
    for b in xs:
        sub = base if b == 0.1 else df[(df.exp == "E4b") & (df.params.apply(lambda p: p and p.get("budget") == b))]
        t.append(agg(sub, "TTD_mean")); e.append(agg(sub, "E_node_h")); pr.append(agg(sub, "PDR"))
    ax = axs[0]
    ax.errorbar(xs, [a for a, _ in t], yerr=[b for _, b in t], color="black", marker="o", ms=3, lw=1.2, capsize=1.5, label="mean TTD")
    ax.set_xscale("log"); ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.4]); ax.set_xticklabels(["0.02", "0.05", "0.1", "0.2", "0.4"]); ax.xaxis.set_minor_locator(__import__("matplotlib").ticker.NullLocator()); ax.set_xlabel(r"Token rate $r_B$ (per slot)"); ax.set_ylabel("Mean time to accusation (s)")
    ax2 = ax.twinx(); ax2.errorbar(xs, [a for a, _ in pr], yerr=[b for _, b in pr], color="0.5", ls="--", marker="s",
                                   ms=3, lw=1.0, capsize=1.5, mfc="white")
    ax2.set_ylabel("PDR", color="0.4"); ax2.spines["right"].set_visible(True)
    ax.set_title("(a) probing budget", fontsize=7.5)
    # (b) extra relays
    xs = [0, 1, 2, 3]
    t, rc = [], []
    for x in xs:
        sub = base if x == 1 else df[(df.exp == "E4x") & (df.params.apply(lambda p: p and p.get("extra_relays") == x))]
        t.append(agg(sub, "TTD_mean")); rc.append(agg(sub, "reach"))
    ax = axs[1]
    ax.errorbar(xs, [a for a, _ in t], yerr=[b for _, b in t], color="black", marker="o", ms=3, lw=1.2, capsize=1.5)
    ax.set_xlabel("Extra designated relays $x$"); ax.set_ylabel("Mean time to accusation (s)"); ax.set_xticks(xs)
    ax2 = ax.twinx(); ax2.errorbar(xs, [a for a, _ in rc], yerr=[b for _, b in rc], color="0.5", ls="--", marker="s",
                                   ms=3, lw=1.0, capsize=1.5, mfc="white")
    ax2.set_ylabel("Broadcast reach", color="0.4"); ax2.spines["right"].set_visible(True)
    ax.set_title("(b) rebroadcast probing", fontsize=7.5)
    # (c) minimum witnesses
    xs = [1, 2, 3]
    t, fa = [], []
    for w in xs:
        sub = base if w == 2 else df[(df.exp == "E4w") & (df.params.apply(lambda p: p and p.get("min_wit") == w))]
        t.append(agg(sub, "TTD_mean")); fa.append(agg(sub, "framed"))
    ax = axs[2]
    ax.errorbar(xs, [a for a, _ in t], yerr=[b for _, b in t], color="black", marker="o", ms=3, lw=1.2, capsize=1.5)
    ax.set_xlabel("Minimum witnesses $m$"); ax.set_ylabel("Mean time to accusation (s)"); ax.set_xticks(xs)
    ax2 = ax.twinx(); ax2.errorbar(xs, [a for a, _ in fa], yerr=[b for _, b in fa], color="0.5", ls="--", marker="s",
                                   ms=3, lw=1.0, capsize=1.5, mfc="white")
    ax2.set_ylabel("Honest nodes framed", color="0.4"); ax2.spines["right"].set_visible(True)
    ax.set_title("(c) witness requirement", fontsize=7.5)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([0], [0], color="black", marker="o", ms=3), Line2D([0], [0], color="0.5", ls="--", marker="s", ms=3, mfc="white")],
               ["left axis", "right axis"], loc="upper center", ncol=2, fontsize=6.3, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.07, right=0.93, bottom=0.19, top=0.82, wspace=0.72)
    fig.savefig(path, dpi=600); plt.close(fig)


def fig_tradeoff(S, path):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.35))
    ax = axs[0]
    for nm in MAIN:
        x = g(S, "E1", "mixed", 0.2, nm, "E_node_h"); y = g(S, "E1", "mixed", 0.2, nm, "TTD_mean")
        xe = g(S, "E1", "mixed", 0.2, nm, "E_node_h", "sd"); ye = g(S, "E1", "mixed", 0.2, nm, "TTD_mean", "sd")
        st = STY[nm]
        ax.errorbar(x, y, xerr=xe, yerr=ye, color=st["color"], marker=st["marker"], ms=4.5, capsize=1.5, elinewidth=0.6,
                    mfc="white" if nm != "ProbeCast" else "black", ls="none")
        dx, dy = {"ProbeCast": (0.35, -75), "Passive-TDS": (0.35, 45), "LTECNN-snap": (-1.2, 55),
                  "Watchdog-Beta": (-0.35, 55), "RecFilter": (0.35, 50), "Bandit-TS": (0.35, 50),
                  "GNDA-rules": (0.35, 50)}[nm]
        ax.text(x + dx, y + dy, nm, fontsize=6.0, ha="right" if nm == "Watchdog-Beta" else "left", va="center")
    ax.set_xlabel("Energy per node (J/h)"); ax.set_ylabel("Mean TTD (s)"); ax.set_ylim(-20, 1180); ax.set_xlim(23.0, 37.6)
    ax.set_title("(a) detection speed versus energy, mixed 20%", fontsize=7.5)
    ax = axs[1]
    xs = np.arange(len(MAIN))
    a = [g(S, "E1", "mixed", 0.2, n, "AUROC") for n in MAIN]
    b = [g(S, "E1", "mixed", 0.2, n, "AUPRC") for n in MAIN]
    ae = [g(S, "E1", "mixed", 0.2, n, "AUROC", "sd") for n in MAIN]
    be = [g(S, "E1", "mixed", 0.2, n, "AUPRC", "sd") for n in MAIN]
    ax.bar(xs - 0.2, a, 0.38, yerr=ae, color="0.85", edgecolor="black", lw=0.6, capsize=1.5, error_kw=dict(lw=0.6), label="AUROC")
    ax.bar(xs + 0.2, b, 0.38, yerr=be, color="0.35", edgecolor="black", lw=0.6, capsize=1.5, error_kw=dict(lw=0.6), label="AUPRC")
    ax.set_xticks(xs); ax.set_xticklabels(MAIN, rotation=30, ha="right"); ax.set_ylim(0, 1.12)
    ax.legend(loc="upper right", ncol=2, fontsize=6.3)
    ax.set_title("(b) threshold-free ranking quality, mixed 20%", fontsize=7.5)
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.27, top=0.90, wspace=0.28)
    fig.savefig(path, dpi=600); plt.close(fig)


def fig_failure(df, path):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
    for ax, (nm, title) in zip(axs, [("ProbeCast", "(a) ProbeCast"), ("Passive-TDS", "(b) Passive-TDS")]):
        d = df[(df.exp == "E1") & (df.scen == "mixed") & (df.name == nm)]
        deg = np.concatenate([np.array(x) for x in d.mal_deg]); tt = np.concatenate([np.array(x) for x in d.mal_ttd])
        ty = np.concatenate([np.array(x) for x in d.mal_type])
        mk = {"blackhole": "o", "grayhole": "s", "onoff": "^", "mimicry": "D", "spoof": "v", "coalition": "x"}
        for a in C.ATTACKS:
            m = ty == a
            ax.scatter(deg[m], tt[m], marker=mk[a], s=12, facecolors="none" if a != "coalition" else "black",
                       edgecolors="black", linewidths=0.6, label=SCEN_LBL[a])
        ax.axhline(T, color="0.5", lw=0.6, ls=":")
        ax.set_xlabel("Mean number of honest neighbours"); ax.set_title(title, fontsize=7.5)
    axs[0].set_ylabel("Time to first accusation (s)")
    axs[0].text(0.02, T * 0.965, "never accused", fontsize=6.0, color="0.35", va="top", transform=axs[0].get_yaxis_transform())
    axs[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=6.3, handletextpad=0.3)
    fig.subplots_adjust(left=0.08, right=0.86, bottom=0.18, top=0.90, wspace=0.08)
    fig.savefig(path, dpi=600); plt.close(fig)


ABL = ["Full", "w/o directed scheduling", "w/o co-witnesses", "w/o Hello verification", "w/o robust fusion",
       "w/o loss correction", "w/o temporal detector"]


def abl_name(a):
    return "ProbeCast" if a == "Full" else "Abl: " + a


def abl_get(S, scen, a, m, f="mean"):
    if a == "Full":
        return g(S, "E1", scen, 0.2, "ProbeCast", m, f)
    return g(S, "E3", scen, 0.2, "Abl: " + a, m, f)


def fig_ablation(S, path):
    scen = ["mixed", "coalition", "mimicry", "spoof"]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    y = np.arange(len(ABL))
    hat = ["", "////", "....", "xxxx"]
    shade = ["0.15", "0.45", "0.75", "1.0"]
    for ax, (m, lab) in zip(axs, [("TTD_mean", "Mean time to accusation (s)"), ("framed", "Honest nodes framed")]):
        for k, sc in enumerate(scen):
            v = [abl_get(S, sc, a, m) for a in ABL]
            e = [abl_get(S, sc, a, m, "sd") for a in ABL]
            ax.barh(y + (k - 1.5) * 0.2, v, 0.19, xerr=e, color=shade[k], edgecolor="black", hatch=hat[k], lw=0.5,
                    error_kw=dict(lw=0.5, capsize=1.0), label=SCEN_LBL[sc])
        ax.set_xlabel(lab); ax.invert_yaxis()
    axs[0].set_yticks(y); axs[0].set_yticklabels(ABL)
    axs[0].legend(loc="upper center", ncol=4, fontsize=6.3, bbox_to_anchor=(1.05, 1.17))
    fig.subplots_adjust(left=0.215, right=0.99, bottom=0.16, top=0.86, wspace=0.06)
    fig.savefig(path, dpi=600); plt.close(fig)


if __name__ == "__main__":
    import os, sys
    df = load()
    S = summarise(df)
    tests = {}
    others = [m for m in MAIN if m != "ProbeCast"]
    for scen in SCEN:
        for m in ["TTD_mean", "DR", "FAR", "framed", "PDR", "AUROC"]:
            if len(df[(df.exp == "E1") & (df.scen == scen)]):
                tests[f"{scen}|{m}"] = paired_tests(df, scen, m, others=others)
    json.dump(dict(S=S, tests=tests), open("summary.json", "w"), indent=0)
    os.makedirs("figs", exist_ok=True)
    have = set(df.exp)
    if "E1" in have:
        fig_survival(df, "figs/fig3_survival.png"); fig_heat(S, "figs/fig4_heat.png")
        fig_tradeoff(S, "figs/fig8_tradeoff.png"); fig_failure(df, "figs/fig9_failure.png")
    if "E3" in have:
        fig_ablation(S, "figs/fig6_ablation.png")
    if "E2" in have:
        fig_sweep(S, "figs/fig5_sweep.png")
    if {"E4b", "E4x", "E4w"} <= have:
        fig_sens(df, S, "figs/fig7_sens.png")
    print("ok", sorted(have))

