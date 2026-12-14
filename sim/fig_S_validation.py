#!/usr/bin/env python3
"""SI figure: validation of the lattice GCMC (stage A). Reads results/*.jsonl, writes fig_S_validation.png/.pdf."""
import json, os, sys, glob as _glob, pathlib
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lattice_mc import R
from figstyle import apply_figure_style, panel_letter, set_frame, goodness_arrow, panel_crops, render_check
apply_figure_style(sizes=(9, 8, 7))
EMAX, T0, RT = 50.0, 300.0, R*300.0
load = lambda p: [json.loads(l) for l in open(f"results/{p}.jsonl")] if os.path.exists(f"results/{p}.jsonl") else []
A1, A2, A3, FS = load("A1"), load("A2"), load("A3"), load("FS")
CK = {1: "#1b6ca8", 2: "#d1495b", 3: "#3a9d5d"}

fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6)); (a, b), (c, d) = axs
fig.subplots_adjust(hspace=0.55, wspace=0.38)

# (a) linear law, independent sites: MC vs exact on the same lattice
for k in (1, 2, 3):
    r = sorted([x for x in A1 if x["k"] == k], key=lambda x: x["theta"])
    th = np.array([x["theta"] for x in r])
    law = np.array([x["Q"] + k*RT/x["m"] - EMAX for x in r])
    se = np.array([np.hypot(x["Q_se"], k*RT*x["m_se"]/x["m"]**2) for x in r])
    ex = np.array([x["exact"]["Q"] + k*RT/x["exact"]["m"] - EMAX for x in r])
    a.plot(th, ex, color=CK[k], lw=1.2, zorder=1)
    a.errorbar(th, law, se, fmt="o", ms=3, color=CK[k], elinewidth=0.8, capsize=0, zorder=2, label=f"$k$ = {k}")
a.axhline(0, color="0.6", lw=0.6, zorder=0)
a.set_xscale("log"); a.set_ylim(-0.3, 1.0)
a.set_xlabel(r"coverage $\theta$"); a.set_ylabel(r"$Q_z + kRT/m - E_{\max}$ (kJ/mol)")
a.set_title("Independent sites: MC = exact")
a.legend(loc="upper left", fontsize=7, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.25)
# the k = 1, 2 curves leave the window at theta = 0.5 (2.1 kJ/mol for k = 2): say so in the caption

# (b) fluctuation heat vs Clausius-Clapeyron
for sname, col, mk, lab in (("hom05", "0.25", "s", r"homogeneous, $\varepsilon/RT$ = 0.5"), ("k2w1", CK[2], "o", r"edge $k$ = 2, $\omega/RT$ = 1")):
    rows = []
    for th in sorted(set(x["theta_target"] for x in A2 if x["sys"] == sname)):
        rr = sorted([x for x in A2 if x["sys"] == sname and x["theta_target"] == th and x["pass_"] == 2], key=lambda x: x["T"])
        if len(rr) < 3: continue
        u = np.array([1/x["T"] for x in rr]); y = np.array([-(x["lnz"] + np.log(th/x["theta"])/x["m"]) for x in rr])
        ys = np.array([x["theta_se"]/(x["theta"]*x["m"]) for x in rr])
        A = np.linalg.inv(np.vander(u - 1/T0, 3)); coef = A @ y; cov = A @ np.diag(ys**2) @ A.T
        x3 = rr[1]; Qf = x3["Q"] - x3["tau_n"]*RT/x3["m"]*np.log(th/x3["theta"])
        rows.append((th, Qf - R*coef[1], np.hypot(x3["Q_se"], R*np.sqrt(cov[1, 1]))))
    rows = np.array(rows)
    b.errorbar(rows[:, 0], 1e3*rows[:, 1], 1e3*rows[:, 2], fmt=mk, ms=3.5, color=col, elinewidth=0.8, capsize=0, label=lab)
b.axhline(0, color="0.6", lw=0.6, zorder=0)
b.set_ylim(-60, 60); b.set_xlim(0, 0.45)
b.set_xlabel(r"coverage $\theta$"); b.set_ylabel(r"$Q_{\rm fluct} - Q_{\rm CC}$ (J/mol)")
b.set_title("Fluctuation heat = Clausius–Clapeyron")
b.legend(loc="upper left", fontsize=7, handletextpad=0.3)

# (c) homogeneous lattice gas: isotherms, mean field, exact coexistence
def mf_x(th, bb): return np.log(th/(1 - th)) - 4*bb*th
cols = {0.5: "#9ecae1", 1.0: "#4292c6", 1.5: "#08519c", 2.0: "#08306b"}
for bb in (0.5, 1.0, 1.5, 2.0):
    for start, fc in ((("empty", None), ("full", "white")) if bb == 2.0 else (("empty", None),)):
        r = sorted([x for x in A3 if x["beta_eps"] == bb and x["start"] == start], key=lambda x: x["delta"])
        dl = np.array([x["delta"] for x in r]); th = np.array([x["theta"] for x in r])
        c.plot(dl, th, "o" if start == "empty" else "D", ms=3 if start == "empty" else 3.4, color=cols[bb],
               mfc=cols[bb] if fc is None else fc, mew=0.8, lw=0, zorder=3 if start == "empty" else 2,
               label=fr"$\varepsilon/RT$ = {bb}" if start == "empty" else None)
    if bb < 2:
        r = sorted([x for x in A3 if x["beta_eps"] == bb and x["start"] == "empty"], key=lambda x: x["delta"])
        c.plot([x["delta"] for x in r], [x["theta"] for x in r], color=cols[bb], lw=0.8, zorder=1)
g = np.linspace(1e-4, 1 - 1e-4, 2000)
c.plot(mf_x(g, 1.5) + 3.0, g, ":", color=cols[1.5], lw=1.0, zorder=1)
c.annotate("mean field, $\\varepsilon/RT$ = 1.5", xy=(mf_x(0.3, 1.5) + 3.0, 0.3), xytext=(0.7, 0.2), fontsize=7,
           color=cols[1.5], arrowprops=dict(arrowstyle="-", lw=0.6, color=cols[1.5]))
K = 0.5; M = (1 - np.sinh(2*K)**-4)**0.125
for v in ((1 - M)/2, (1 + M)/2):
    c.plot([-0.45, 0.45], [v, v], color="#e07b00", lw=1.4, zorder=4)
c.text(0.55, (1 - M)/2, "exact coexistence", color="#e07b00", fontsize=7, ha="left", va="center")
c.set_xlim(-4.3, 4.3); c.set_ylim(-0.03, 1.03)
c.set_xlabel(r"$\ln z + E_0/RT - x_0$"); c.set_ylabel(r"coverage $\theta$")
c.set_title("Homogeneous lattice: exact 2D behavior")
c.legend(loc="upper left", fontsize=7, handletextpad=0.2, borderaxespad=0.2, labelspacing=0.25)

# (d) finite size and topography (omega/RT = 2)
if FS:
    tcol = {"random": CK[2], "4": "#7b3294", "16": "#e07b00"}; tlab = {"random": "random", "4": r"correlated, $\ell$ = 4", "16": r"patchwise, $\ell$ = 16"}
    mk = {64: "v", 128: "o", 256: "s"}; off = {64: 0.94, 128: 1.0, 256: 1.06}
    for topo in ("random", "4", "16"):
        for L in (64, 128, 256):
            rr = [x for x in FS if x["omega_RT"] == 2.0 and str(x["topo"]) == topo and x["L"] == L]
            if not rr: continue
            ths = sorted(set(x["theta_target"] for x in rr)); mean = []; spr = []; tm = []
            for th in ths:
                q = [x for x in rr if x["theta_target"] == th]; v = np.array([x["Q"] + 2*RT/x["m"] - EMAX for x in q])
                se = v.std(ddof=1)/np.sqrt(len(v)) if len(v) > 1 else np.hypot(q[0]["Q_se"], 2*RT*q[0]["m_se"]/q[0]["m"]**2)
                tm.append(np.mean([x["theta"] for x in q])); mean.append(v.mean()); spr.append(se)
            d.errorbar(np.array(tm)*off[L], mean, spr, fmt=mk[L], ms=3, color=tcol[topo], mfc="white" if L == 64 else tcol[topo],
                       elinewidth=0.7, capsize=0, lw=0.6, ls="-" if L == 256 else "none",
                       label=tlab[topo] if L == 256 else None)
    d.axhline(0, color="0.6", lw=0.6, zorder=0); d.set_ylim(-1.1, 3.6)
    d.set_xscale("log"); d.set_xlim(0.007, 0.7); d.set_xlabel(r"coverage $\theta$"); d.set_ylabel(r"$Q_z + 2RT/m - E_{\max}$ (kJ/mol)")
    d.set_title(r"Size and topography, $\omega/RT$ = 2")
    h = [plt.Line2D([], [], color="0.3", marker=mk[L], ms=3, lw=0, mfc="white" if L == 64 else "0.3") for L in (64, 128, 256)]
    l1 = d.legend(loc="upper left", fontsize=7, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.25)
    d.add_artist(l1); d.legend(h, ["$L$ = 64", "128", "256"], loc="center right", fontsize=7, handletextpad=0.2, ncol=1, borderaxespad=0.2, labelspacing=0.25)
for ax, L in zip((a, b, c, d), "abcd"):
    panel_letter(ax, L); ax.margins(0.04)
fig.savefig("fig_S_validation.png"); fig.savefig("fig_S_validation.pdf")
found = render_check(fig, final_width_in=7.2, min_pt=7); print({k: v for k, v in found.items() if v} or "layout: nothing found")
from PIL import Image
scr = pathlib.Path(".cache"); scr.mkdir(parents=True, exist_ok=True)
im = Image.open("fig_S_validation.png"); w = 720; im.resize((w, round(im.height*w/im.width))).save(scr/"whole.png")
for letter, box in panel_crops(fig).items(): Image.open("fig_S_validation.png").crop(box).save(scr/f"crop_{letter}.png")
