"""Figures of the revised manuscript (journal round 1), from results/r1/.

Run:  .venv/bin/python analysis/make_figures_r1.py [1 2 ...]
"""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import config as C
import engine_r1 as E
import figstyle as FS

R1, FIG = C.RESULTS / "r1", C.RESULTS.parent / "figures"
TOPO = dict(cyl="Castilla y León", spain="Mainland Spain", sanet="SANET", iris="IRIS", germany50="Germany50")
SYM = dict(tech="$T$", u_eta=r"$u_\eta$", u_dc=r"$u_{\mathrm{dc}}$", u_tau=r"$u_\tau$", u_ap=r"$u_{\mathrm{ap}}$",
           e_d=r"$e_{\mathrm{d}}$", mu=r"$\mu$", f_EC=r"$f_{\mathrm{EC}}$", alpha=r"$\alpha$", L0="$L_0$",
           eta_det=r"$\eta_{\mathrm{det}}$", p_dc=r"$p_{\mathrm{dc}}$", tau_s=r"$\tau$", p_ap=r"$p_{\mathrm{ap}}$")
ORDER = ("tech", "u_eta", "u_dc", "u_tau", "u_ap", "e_d", "mu", "f_EC", "alpha", "L0")


def load(a, k):
    p = R1 / f"{a}_{k}.json"
    return json.load(open(p)) if p.exists() else []


def pick(a, k, out):
    return sorted((q for q in load(a, k) if q["output"] == out and q["r_min"]), key=lambda q: q["r_min"])


def resolved(q):
    st = q.get("ST")
    if not st or st[0] is None:
        return False
    i = int(np.argmax(st))
    return 0 < st[i] < 1.5 and q["ST_hw"][i] is not None and q["ST_hw"][i] <= 0.25 * st[i]


def fig1():
    fig, ax = plt.subplots(figsize=(FS.W2, 2.5))
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 36); ax.grid(False)
    top = ["Inputs\ntechnology,\n4 detector\nquantiles,\n$e_{\\mathrm{d}}$, $\\mu$, $f_{\\mathrm{EC}}$,\n$\\alpha$, $L_0$",
           "Link model\ndecoy-state BB84\n+ afterpulsing\n+ dead time",
           "Network\nrate of each link;\nkeep those with\n$R \\geq R_{\\min}$",
           "Outputs\nlink rate,\nconnectivity,\ncapacity",
           "Sensitivity\nSobol indices;\nShapley effects\nfor dependent\ninputs"]
    w, gap, x = 17.0, 3.3, 0.9
    for i, s in enumerate(top):
        head, body = s.split("\n", 1)
        ax.add_patch(FancyBboxPatch((x, 13), w, 20, boxstyle="round,pad=0.3,rounding_size=0.8",
                                    linewidth=0.8, edgecolor=FS.BLUE, facecolor=FS.SEQ_BLUE[0]))
        ax.text(x + w / 2, 30, head, ha="center", va="center", fontsize=9.5, fontweight="bold", color=FS.INK)
        ax.text(x + w / 2, 20.5, body, ha="center", va="center", fontsize=8, color=FS.INK, linespacing=1.35)
        if i < 4:
            ax.add_patch(FancyArrowPatch((x + w + .3, 23), (x + w + gap - .3, 23), arrowstyle="-|>",
                                         mutation_scale=9, linewidth=1, color=FS.INK_2))
        x += w + gap
    ax.text(50, 6, "Repeated for 5 topologies and 15 rate requirements.   Controls: links that differ, priors, "
            "insertion-loss\nranges, route length, interaction-free link model, finite key",
            ha="center", va="center", fontsize=8.5, color=FS.INK, linespacing=1.4)
    return FS.save(fig, FIG / "figure1_pipeline.pdf")


def fig2():
    fig, axes = plt.subplots(2, 3, figsize=(FS.W2, 4.9))
    for ax, k in zip(axes.flat, TOPO):
        t = E.topology(k)
        ax.grid(False)
        seg = np.stack([np.column_stack([t.lon[i], t.lat[i]]) for i in (t.edge_u, t.edge_v)], 1)
        dense = t.n_edges > 1000
        ax.add_collection(LineCollection(seg, linewidths=.15 if dense else 1, colors=FS.BLUE, alpha=.3 if dense else .9,
                                         rasterized=dense))
        ax.scatter(t.lon, t.lat, s={True: .8, False: 9}[dense], color=FS.INK, zorder=2, linewidths=0)
        ax.set_aspect(1 / np.cos(np.radians(t.lat.mean())), adjustable="datalim")
        ax.set_title(f"{TOPO[k]}\n{t.n_nodes} nodes, {t.n_edges:,} links", fontsize=9)
        ax.tick_params(labelsize=8)
    ax = axes.flat[5]
    for k, c, ls in zip(TOPO, (FS.BLUE, FS.BLUE, FS.ORANGE, FS.AQUA, FS.INK), ("-", ":", "-", "-", "--")):
        d = np.sort(E.topology(k).edge_km)
        ax.step(np.r_[0, d], np.arange(len(d) + 1) / len(d), color=c, ls=ls, lw=1.4, label=TOPO[k])
    ax.set_xlim(0, 260); ax.set_xlabel("Link length (km)", fontsize=9); ax.set_ylabel("Cumulative fraction", fontsize=9)
    ax.legend(fontsize=7.5, loc="lower right", handlelength=2); ax.tick_params(labelsize=8)
    fig.supxlabel("Longitude (deg)", fontsize=9, x=.35, y=.01); fig.supylabel("Latitude (deg)", fontsize=9)
    fig.tight_layout()
    return FS.save(fig, FIG / "figure2_topologies.pdf")


def fig3():
    fig, axes = plt.subplots(2, 5, figsize=(FS.W2, 3.3), sharex=True, sharey=True)
    for j, k in enumerate(TOPO):
        for i, what in enumerate(("mean", "full")):
            ax = axes[i, j]
            for a, c, ls, lab in (("Gi", FS.BLUE, "-", "InGaAs/InP"), ("Gs", FS.ORANGE, "--", "SNSPD")):
                q = pick(a, k, "lcc_frac")
                if q:
                    ax.plot([x["r_min"] for x in q], [x[what] for x in q], color=c, ls=ls, lw=1.6, label=lab)
                    if what == "mean":
                        ax.fill_between([x["r_min"] for x in q], [x["q"][2] for x in q], [x["q"][4] for x in q],
                                        color=c, alpha=.18, lw=0)
            ax.set_xscale("log"); ax.set_ylim(-.03, 1.03); ax.set_xticks([1e3, 1e5, 1e7]); ax.tick_params(labelsize=8)
            if i == 0:
                ax.set_title(TOPO[k], fontsize=9)
    axes[0, 0].set_ylabel("Mean $S_{\\mathrm{LCC}}$", fontsize=9)
    axes[1, 0].set_ylabel("Share fully connected", fontsize=9)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8.5, bbox_to_anchor=(.5, -.02))
    fig.supxlabel("Required rate per link, $R_{\\min}$ (bit/s)", fontsize=9, y=.06)
    fig.tight_layout(w_pad=.4, rect=(0, .05, 1, 1))
    return FS.save(fig, FIG / "figure3_connectivity_rate.pdf")


def fig4():
    fig, axes = plt.subplots(3, 5, figsize=(FS.W2, 6.0), sharex=True, gridspec_kw=dict(height_ratios=(10, 9, 9)))
    cm = FS.sequential_cmap(); cm.set_bad("#dddcd6")
    for i, (a, lab) in enumerate((("P", "Both technologies"), ("Gi", "InGaAs/InP"), ("Gs", "SNSPD"))):
        names = ORDER if a == "P" else ORDER[1:]
        for j, k in enumerate(TOPO):
            ax = axes[i, j]; ax.grid(False)
            q = pick(a, k, "lcc_frac")
            if not q:
                continue
            M = np.full((len(names), len(q)), np.nan)
            for c, x in enumerate(q):
                if resolved(x):
                    M[:, c] = [x["ST"][x["inputs"].index(n)] for n in names]
            im = ax.pcolormesh(np.arange(len(q) + 1), np.arange(len(names) + 1), np.ma.masked_invalid(M),
                               cmap=cm, vmin=0, vmax=1, edgecolors="white", linewidth=.3)
            for c in range(len(q)):
                if not np.isnan(M[:, c]).all():
                    ax.plot(c + .5, int(np.argmax(M[:, c])) + .5, "o", ms=2.6, mfc="white", mec=FS.INK, mew=.5)
            ax.invert_yaxis()
            ax.set_yticks(np.arange(len(names)) + .5, [SYM[n] for n in names] if j == 0 else [], fontsize=9)
            ax.set_xticks([.5, 6.5, 12.5], ["$10^3$", "$10^5$", "$10^7$"], fontsize=8)
            ax.tick_params(length=0)
            if i == 0:
                ax.set_title(TOPO[k], fontsize=9)
            if j == 0:
                ax.set_ylabel(lab, fontsize=9.5)
    fig.supxlabel("Required rate per link, $R_{\\min}$ (bit/s)", fontsize=9, y=.075)
    fig.tight_layout(w_pad=.4, rect=(0, .07, 1, 1))
    cax = fig.add_axes([.3, .045, .4, .014])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.ax.tick_params(labelsize=8, length=2)
    fig.text(.29, .052, "$S_{T_i}$", ha="right", va="center", fontsize=9)
    return FS.save(fig, FIG / "figure4_indices_rate.pdf")


def fig5():
    d = json.load(open(R1 / "M_map.json"))
    fig, axes = plt.subplots(1, 3, figsize=(FS.W2, 2.6))
    ax = axes[0]
    x = np.array(d["ingaas_centre"])
    for c, col, ls, lab in ((4, FS.BLUE, "-", "full model"), (7, FS.ORANGE, "--", r"$\tau=p_{\mathrm{ap}}=0$")):
        ax.plot(x[:, 0], x[:, c] / 1e6, color=col, ls=ls, lw=1.6, marker="o", ms=3, label=lab)
    ax.set_xlabel(r"InGaAs/InP efficiency $\eta_{\mathrm{det}}$", fontsize=9); ax.set_ylabel("Rate at 28 km (Mbit/s)", fontsize=9)
    ax.set_title("(a) Rate of one link", fontsize=9); ax.legend(fontsize=8); ax.tick_params(labelsize=8)
    for ax, n, t in zip(axes[1:], ("low", "ingaas"), ("(b) SNSPD-level noise", "(c) InGaAs/InP-level noise")):
        ax.grid(False)
        Z = np.array(d["map"][f"cyl_{n}_5e+06"]).T
        im = ax.pcolormesh(d["eta"], d["tau_ns"], Z, cmap=FS.sequential_cmap(), vmin=0, vmax=1, shading="nearest", rasterized=True)
        if Z.max() > .5:
            cs = ax.contour(d["eta"], d["tau_ns"], Z, levels=[.5, .9], colors=[FS.INK], linewidths=.8)
            ax.clabel(cs, fontsize=7.5)
        ax.set_yscale("log"); ax.set_xlabel(r"$\eta_{\mathrm{det}}$", fontsize=9); ax.set_title(t, fontsize=9); ax.tick_params(labelsize=8)
    axes[1].set_ylabel(r"Dead time $\tau$ (ns)", fontsize=9)
    fig.tight_layout(w_pad=.8)
    cb = fig.colorbar(im, ax=axes[1:], fraction=.05, pad=.02); cb.set_label("$S_{\\mathrm{LCC}}$", fontsize=9); cb.ax.tick_params(labelsize=8)
    return FS.save(fig, FIG / "figure5_efficiency_deadtime.pdf")


def fig6():
    """Interaction share of S_LCC against the rate requirement, physical model and surrogate."""
    fig, axes = plt.subplots(3, 5, figsize=(FS.W2, 4.6), sharex=True, sharey=True)
    for i, (p, s, lab) in enumerate((("P", "S", "Both technologies"), ("Gi", "Si", "InGaAs/InP"), ("Gs", "Ss", "SNSPD"))):
        for j, k in enumerate(TOPO):
            ax = axes[i, j]
            for a, c, m, off, l in ((p, FS.BLUE, "o", .95, "physical model"), (s, FS.ORANGE, "s", 1.05, "additive surrogate")):
                q = [x for x in pick(a, k, "lcc_frac") if resolved(x)]
                if q:
                    y = np.array([(x["I"], x["I_lo"], x["I_hi"]) for x in q])
                    ax.errorbar([x["r_min"] * off for x in q], y[:, 0], yerr=[y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], color=c,
                                marker=m, ms=3, lw=1, elinewidth=.7, mfc=c if m == "o" else "white", label=l)
            ax.set_xscale("log"); ax.set_xlim(7e2, 4.5e7); ax.set_ylim(-.05, 1.05); ax.set_xticks([1e3, 1e5, 1e7]); ax.tick_params(labelsize=8)
            if i == 0:
                ax.set_title(TOPO[k], fontsize=9)
        axes[i, 0].set_ylabel(lab, fontsize=9)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8.5, bbox_to_anchor=(.5, -.005))
    fig.supxlabel("Required rate per link, $R_{\\min}$ (bit/s)", fontsize=9, y=.055)
    fig.supylabel("Interaction share $I$ of $S_{\\mathrm{LCC}}$", fontsize=9)
    fig.tight_layout(w_pad=.4, rect=(0, .05, 1, 1))
    return FS.save(fig, FIG / "figure6_interaction_shares.pdf")


def fig7():
    """Identical links against links that differ: mean of five fields and their range."""
    keys = [k for k in TOPO if k != "spain"]
    fig, axes = plt.subplots(2, 4, figsize=(FS.W2, 3.9), sharex=True, sharey=True)
    names = ORDER
    for i, r in enumerate((1e6, 5e6)):
        for j, k in enumerate(keys):
            ax = axes[i, j]
            base = [q for q in pick("P", k, "lcc_frac") if q["r_min"] == r][0]
            y = np.arange(len(names))
            get = lambda q: np.array([q["ST"][q["inputs"].index(n)] for n in names])
            hw = [base["ST_hw"][base["inputs"].index(n)] for n in names]
            ax.errorbar(get(base), y - .22, xerr=hw, fmt="o", ms=3.5, color=FS.BLUE, elinewidth=.8, label="identical links")
            for tag, c, m, off, lab in (("H10", FS.ORANGE, "s", 0, "deviation 10%"), ("H25", FS.AQUA, "D", .22, "deviation 25%")):
                S = [get(q) for f in range(5) for q in pick(f"{tag}_f{f}", k, "lcc_frac") if q["r_min"] == r]
                if S:
                    S = np.array(S)
                    ax.errorbar(S.mean(0), y + off, xerr=[S.mean(0) - S.min(0), S.max(0) - S.mean(0)], fmt=m, ms=3.2, color=c,
                                elinewidth=.8, label=lab)
            ax.set_yticks(y, [SYM[n] for n in names], fontsize=9); ax.tick_params(axis="x", labelsize=8); ax.set_xlim(-.03, 1.05)
            if i == 0:
                ax.set_title(TOPO[k], fontsize=9)
        axes[i, 0].set_ylabel("$R_{\\min}=$ " + ("$10^6$" if r == 1e6 else r"$5\times10^6$") + " bit/s", fontsize=9)
    axes[0, 0].invert_yaxis()
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(.5, -.005))
    fig.supxlabel("Total-order index of $S_{\\mathrm{LCC}}$", fontsize=9, y=.06)
    fig.tight_layout(w_pad=.4, rect=(0, .055, 1, 1))
    return FS.save(fig, FIG / "figure7_heterogeneity.pdf")


def fig8():
    """Existence of a usable link and capacity given existence, within each technology."""
    keys = list(TOPO)
    fig, axes = plt.subplots(2, 5, figsize=(FS.W2, 3.9), sharex=True, sharey=True)
    names = ORDER[1:]
    for i, (e, lab) in enumerate((("Ei", "InGaAs/InP"), ("Es", "SNSPD"))):
        for j, k in enumerate(keys):
            ax = axes[i, j]; y = np.arange(len(names))
            for r, c, m, off in ((1e6, FS.BLUE, "o", -.15), (5e6, FS.ORANGE, "s", .15)):
                q = [x for x in load(e, k) if x["r_min"] == r and x.get("sh")]
                if q:
                    q = q[0]; g = lambda f: np.array([q[f][q["inputs"].index(n)] for n in names])
                    ax.errorbar(g("sh"), y + off, xerr=[g("sh") - g("lo"), g("hi") - g("sh")], fmt=m, ms=3.5, color=c, elinewidth=.8,
                                label="$R_{\\min}=$ " + ("$10^6$" if r == 1e6 else r"$5\times10^6$") + " bit/s")
            ax.set_yticks(y, [SYM[n] for n in names], fontsize=9); ax.tick_params(axis="x", labelsize=8)
            if i == 0:
                ax.set_title(TOPO[k], fontsize=9)
        axes[i, 0].set_ylabel(lab, fontsize=9.5)
    axes[0, 0].invert_yaxis()
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8.5, bbox_to_anchor=(.5, -.005))
    fig.supxlabel("Shapley effect on bottleneck capacity, given that a usable link exists", fontsize=9, y=.06)
    fig.tight_layout(w_pad=.4, rect=(0, .055, 1, 1))
    return FS.save(fig, FIG / "figure8_conditional_capacity.pdf")


if __name__ == "__main__":
    FS.apply()
    for n in "".join(sys.argv[1:]) or "12345678":
        print(globals()[f"fig{n}"]())
