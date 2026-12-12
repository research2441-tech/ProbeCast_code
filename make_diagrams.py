"""Black-and-white schematic figures: Fig. 1 (framework) and Fig. 2
(active witness testing)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 7.2})


def box(ax, x, y, w, h, text, fill="white", lw=0.9, bold=False, fs=7.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                                fc=fill, ec="black", lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.15)
    p = 0.0065  # outer edge of the rounded pad, so that arrows touch the drawn border
    return dict(l=(x - p, y + h / 2), r=(x + w + p, y + h / 2), t=(x + w / 2, y + h + p), b=(x + w / 2, y - p),
                x=x, y=y, w=w, h=h)


def arrow(ax, p, q, ls="-", lw=0.9, rad=0.0, label=None, lpos=0.5, loff=(0, 0.012), fs=6.3, head=7):
    a = FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head, lw=lw, color="black",
                        linestyle=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1)
    ax.add_patch(a)
    if label:
        x = p[0] + (q[0] - p[0]) * lpos + loff[0]; y = p[1] + (q[1] - p[1]) * lpos + loff[1]
        ax.text(x, y, label, ha="center", va="bottom", fontsize=fs, style="italic")


def poly_arrow(ax, pts, ls="-", lw=0.9, head=7):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color="black", lw=lw, ls=ls, solid_capstyle="butt")
    arrow(ax, pts[-2], pts[-1], ls=ls, lw=lw, head=head)


def fig1(path):
    fig = plt.figure(figsize=(7.16, 4.05))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    # frames
    ax.add_patch(FancyBboxPatch((0.012, 0.30), 0.976, 0.685, boxstyle="round,pad=0.004,rounding_size=0.01",
                                fc="none", ec="black", lw=0.7, ls="--"))
    ax.text(0.022, 0.962, "On-node pipeline at every MANET node (per slot / per window of W slots)", fontsize=7.4,
            fontweight="bold", ha="left", va="center")
    ax.add_patch(FancyBboxPatch((0.012, 0.015), 0.976, 0.255, boxstyle="round,pad=0.004,rounding_size=0.01",
                                fc="none", ec="black", lw=0.7, ls="--"))
    ax.text(0.022, 0.245, "Offline training on disjoint simulation seeds", fontsize=7.4, fontweight="bold",
            ha="left", va="center")
    g = "#e6e6e6"
    # row 1: Hello claims
    h1 = box(ax, 0.045, 0.800, 0.165, 0.110, "Hello beacons\nclaimed position,\npower, energy")
    v1 = box(ax, 0.255, 0.800, 0.190, 0.110, "Multi-witness claim check\nmedian RSSI residual\n" + r"$\rho_{ij}$ (Section III-E)", fill=g)
    # row 2: evidence chain
    d1 = box(ax, 0.045, 0.585, 0.165, 0.135, "Co-witness overhearing\nof designated duties\n" + r"$(d_{wj}, o_{wj}, \hat q_{wj})$")
    p1 = box(ax, 0.255, 0.585, 0.190, 0.135, "Loss-corrected grid\nposteriors\n" + r"$\pi_{ij}(\delta^{\mathrm{d}}),\ \pi_{ij}(\delta^{\mathrm{b}})$", fill=g)
    f1 = box(ax, 0.495, 0.585, 0.140, 0.135, "Window features\n" + r"$\mathbf{x}_{ij,k}\in\mathbb{R}^{14}$" + "\n(history of L)")
    n1 = box(ax, 0.672, 0.585, 0.168, 0.135, "Int8 temporal\ndepthwise-separable\ndetector", fill=g)
    s1 = box(ax, 0.872, 0.585, 0.088, 0.135, "Suspicion\n" + r"$s_{ij,k}$" + "\naccusation\n" + r"$s>\tau$")
    # row 3: digests, fusion, scheduler
    g1 = box(ax, 0.045, 0.360, 0.165, 0.120, "Digest exchange\n(neighbour opinions,\nresidual means)")
    w1 = box(ax, 0.255, 0.360, 0.190, 0.120, "Witness-overlap-weighted\nrobust fusion\n" + r"$(\tilde m_{ij}, \tilde\omega_{ij})$", fill=g)
    r1 = box(ax, 0.565, 0.360, 0.275, 0.120, "Uncertainty-directed relay scheduler\nbroadcast designation and next hop\n"
             + r"$\min\ \Delta_{j}^{2}/g_{j}$  s.t. budget, $n^{\mathrm{w}}_{ij}\geq m$", fill=g)
    # row 1 arrows
    arrow(ax, h1["r"], v1["l"])
    poly_arrow(ax, [v1["r"], (0.472, v1["r"][1]), (0.472, 0.690), (f1["l"][0], 0.690)])
    # row 2 chain
    arrow(ax, d1["r"], p1["l"])
    arrow(ax, (p1["r"][0], 0.640), (f1["l"][0], 0.640))
    arrow(ax, f1["r"], n1["l"])
    arrow(ax, n1["r"], s1["l"])
    # digests -> fusion -> features; own posteriors -> credibility
    arrow(ax, g1["r"], w1["l"])
    poly_arrow(ax, [w1["r"], (0.520, w1["r"][1]), (0.520, f1["b"][1])])
    arrow(ax, (0.350, p1["b"][1]), (0.350, w1["t"][1]), label="credibility", lpos=0.5, loff=(-0.045, -0.012))
    # posterior moments and suspicion feed the scheduler
    arrow(ax, (0.605, f1["b"][1]), (0.605, r1["t"][1]))
    ax.text(0.612, 0.532, "posterior\nmoments", fontsize=6.0, style="italic", ha="left", va="center")
    poly_arrow(ax, [s1["b"], (s1["b"][0], 0.420), (r1["r"][0], 0.420)])
    # feedback: duties handed to uncertain neighbours are overheard (active witness testing)
    poly_arrow(ax, [(0.700, r1["b"][1]), (0.700, 0.322), (0.024, 0.322), (0.024, d1["l"][1]), d1["l"]])
    ax.text(0.36, 0.328, "duties assigned to uncertain neighbours (active witness testing)", fontsize=6.3,
            style="italic", ha="center", va="bottom")
    # offline row
    e1 = box(ax, 0.045, 0.045, 0.150, 0.150, "Training episodes\nseeds 1000-1027\nvalidation 2000-2006")
    e2 = box(ax, 0.265, 0.045, 0.130, 0.150, "Float network\n" + r"$f_{\theta}(\mathbf{X}_{ij,k})$", fill=g)
    e3 = box(ax, 0.520, 0.045, 0.150, 0.150, "Weighted cross-\nentropy loss\n" + r"$\mathcal{L}(\theta)$")
    e4 = box(ax, 0.735, 0.045, 0.150, 0.150, "Per-tensor int8\nquantisation and\nPlatt calibration", fill=g)
    arrow(ax, e1["r"], e2["l"], label=r"$\mathbf{X}_{ij,k}$", lpos=0.5)
    arrow(ax, (e2["r"][0], 0.150), (e3["l"][0], 0.150), label="logits", lpos=0.5)
    arrow(ax, (e3["l"][0], 0.095), (e2["r"][0], 0.095), ls="--")
    ax.text(0.4575, 0.085, r"$\nabla_{\theta}\mathcal{L}$" + "\n(reverse mode)", fontsize=6.3, style="italic",
            ha="center", va="top")
    arrow(ax, e3["r"], e4["l"], label=r"$\theta^{\star}$", lpos=0.5)
    poly_arrow(ax, [e4["r"], (0.978, e4["r"][1]), (0.978, 0.757), (0.756, 0.757), (0.756, n1["t"][1])], ls=":")
    ax.text(0.86, 0.764, "deploy int8 model", fontsize=6.3, style="italic", ha="center", va="bottom")
    fig.savefig(path, dpi=600); plt.close(fig)


def fig2(path):
    fig = plt.figure(figsize=(3.45, 2.55))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 0.74); ax.axis("off")
    P = dict(i=(0.12, 0.40), j1=(0.40, 0.62), j2=(0.42, 0.33), w1=(0.30, 0.12), w2=(0.58, 0.13), k=(0.72, 0.42),
             d=(0.93, 0.42))
    fills = dict(i="#cfcfcf", j1="white", j2="#8c8c8c", w1="white", w2="white", k="white", d="white")
    lab = dict(i="$i$", j1="$j_1$", j2="$j_2$", w1="$w_1$", w2="$w_2$", k="$k$", d="dst")
    r = 0.045
    # radio range of i (dotted)
    for key, (x, y) in P.items():
        ax.add_patch(Circle((x, y), r, fc=fills[key], ec="black", lw=0.9, zorder=3))
        ax.text(x, y, lab[key], ha="center", va="center", fontsize=7.5, zorder=4,
                color="white" if key == "j2" else "black")

    def link(a, b, ls="-", lw=0.9, rad=0.0):
        (x1, y1), (x2, y2) = P[a], P[b]
        import numpy as np
        v = np.array([x2 - x1, y2 - y1]); v = v / np.linalg.norm(v)
        p = (x1 + v[0] * r, y1 + v[1] * r); q = (x2 - v[0] * r, y2 - v[1] * r)
        arrow(ax, p, q, ls=ls, lw=lw, rad=rad, head=6)

    link("i", "j1", ls=(0, (1, 2)))
    link("i", "j2", lw=1.4)
    link("j2", "k", lw=1.4)
    link("k", "d", lw=1.0)
    link("j2", "w1", ls="--", lw=0.8)
    link("j2", "w2", ls="--", lw=0.8)
    link("j2", "i", ls="--", lw=0.8, rad=0.35)
    ax.text(0.205, 0.565, "lowest cost,\nwell known", fontsize=6.0, ha="center", style="italic")
    ax.text(0.275, 0.325, "duty", fontsize=6.3, ha="center", style="italic")
    ax.text(0.565, 0.425, "forward", fontsize=6.3, ha="center", style="italic")
    ax.text(0.44, 0.150, "overheard", fontsize=6.0, ha="center", style="italic")
    # legend panel (kept clear of the graph)
    lx, ly = 0.70, 0.705
    ax.text(lx - 0.02, ly, r"$\Psi_j=\Delta_j^{2}/g_j$", fontsize=7.0, ha="left", va="top")
    ax.text(lx - 0.02, ly - 0.055, r"$j_2$: small $\Delta$, large $g$", fontsize=6.3, ha="left", va="top")
    ax.text(lx - 0.02, ly - 0.105, r"$w_1, w_2 \in \mathcal{N}_i\cap\mathcal{N}_{j_2}$", fontsize=6.3, ha="left", va="top")
    yy = 0.235
    for ls, t in [("-", "duty / forwarding"), ("--", "overheard"), ((0, (1, 2)), "not chosen")]:
        ax.plot([0.680, 0.745], [yy, yy], color="black", lw=0.9, ls=ls)
        ax.text(0.760, yy, t, fontsize=5.9, va="center")
        yy -= 0.05
    fig.savefig(path, dpi=600); plt.close(fig)


if __name__ == "__main__":
    import os
    os.makedirs("figs", exist_ok=True)
    fig1("figs/fig1_framework.png")
    fig2("figs/fig2_witness.png")
