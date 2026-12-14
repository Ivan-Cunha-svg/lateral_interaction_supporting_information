#!/usr/bin/env python3
"""Figures of stage B: fig_B_residual (r vs theta, k = 2, omega/RT = 1 and 2, three topographies, MC vs the two mean
fields) and fig_B_summary (deviation from mean field vs omega; largest slope vs omega). Reads results/stageB_points.csv."""
import os, sys, csv, glob as _glob, pathlib
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stageA as A, mf
from lattice_mc import R
from figstyle import apply_figure_style, panel_letter, set_frame, goodness_arrow, panel_crops, render_check
apply_figure_style(sizes=(9, 8, 7))
T0, EMAX = 300.0, 50.0; RT = R*T0
D = list(csv.DictReader(open("results/stageB_points.csv")))
for d in D:
    for q in d:
        if q != "topography": d[q] = float(d[q])
TOPO = {"random": "random", "1": r"correlated, $\ell$ = 1", "4": r"correlated, $\ell$ = 4", "16": r"patchwise, $\ell$ = 16"}
CMC = {"random": "#d1495b", "1": "#3a9d5d", "4": "#7b3294", "16": "#e07b00"}
scr = pathlib.Path(".cache"); scr.mkdir(exist_ok=True)

def mf_curves(k, w, topo):
    E = A.surface("edge", 128, k, topo if topo == "random" else int(topo), 0)
    th = np.geomspace(8e-4, 0.45, 60)
    rr = [(lambda d: d["Q"] + k*RT/d["m"] - EMAX)(mf.random_mf_at_theta(E, t, T0, w*RT)) for t in th]
    r0 = [(lambda d: d["Q"] + k*RT/d["m"] - EMAX)(mf.random_mf_at_theta(E, t, T0, 0.0)) for t in th]
    xs = np.linspace(-34, -12, 90); tp, rp = mf.patch_mf_curve(E, T0, w*RT, k, EMAX, xs)
    sel = (tp > 8e-4) & (tp < 0.45)
    ts, rs = mf.site_mf_curve(E, T0, w*RT, k, EMAX, np.linspace(-EMAX/RT - 9, -EMAX/RT + 12, 160))
    ss = (ts > 8e-4) & (ts < 0.45)
    return th, np.array(rr), np.array(r0), tp[sel], rp[sel], ts[ss], rs[ss]

# ---------------- figure 1: residual vs coverage
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True, sharey="row")
fig.subplots_adjust(wspace=0.08, hspace=0.22)
for i, w in enumerate((1.0, 2.0)):
    for j, topo in enumerate(("random", "1", "16")):
        ax = axs[i, j]
        v = sorted([d for d in D if d["k"] == 2 and d["omega_RT"] == w and d["topography"] == topo], key=lambda d: d["theta"])
        th, rr, r0, tp, rp, ts, rs = mf_curves(2, w, topo)
        ax.plot(th, r0, color="0.65", lw=1.0, label="no interaction")
        ax.plot(th, rr, color="#1b6ca8", lw=1.2, label="mean field, random")
        ax.plot(tp, rp, color="#1b6ca8", lw=1.2, ls="--", label="mean field, local")
        ax.plot(ts, rs, color="0.15", lw=1.0, ls=":", label="mean field, site by site")
        if v:
            ax.errorbar([d["theta"] for d in v], [d["r_MC"] for d in v], [1.96*d["se"] for d in v], fmt="o", ms=3.2,
                        color=CMC[topo], elinewidth=0.8, capsize=0, zorder=3, label="Monte Carlo")
        ax.axhline(0, color="0.85", lw=0.6, zorder=0)
        ax.set_xscale("log"); ax.set_xlim(8e-4, 0.5)
        if i == 0: ax.set_title(TOPO[topo])
        if j == 0: ax.set_ylabel(r"$Q_z + 2RT/m - E_{\max}$ (kJ/mol)")
        if i == 1: ax.set_xlabel(r"coverage $\theta$")
        ax.text(0.04, 0.93, fr"$\omega/RT$ = {w:g}", transform=ax.transAxes, fontsize=8, va="top")
axs[0, 0].set_ylim(-1.6, 3.6); axs[1, 0].set_ylim(-2.6, 5.4)
h, l = axs[0, 2].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.08), handletextpad=0.4, columnspacing=1.0)
for ax, L_ in zip(axs.ravel(), "abcdef"): panel_letter(ax, L_, dx=-0.1)
fig.savefig("fig_B_residual.png"); fig.savefig("fig_B_residual.pdf")
print({k: v for k, v in render_check(fig, final_width_in=7.2, min_pt=7).items() if v} or "fig1 ok")
from PIL import Image
im = Image.open("fig_B_residual.png"); im.resize((720, round(im.height*720/im.width))).save(scr/"B1_whole.png")

# ---------------- figure 2: deviation from mean field and largest slope vs omega
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9)); fig.subplots_adjust(wspace=0.32)
MK = {1: "s", 2: "o", 3: "^"}
for topo in ("random", "1", "4", "16"):
    for k in (1, 2, 3):
        ws = sorted(set(d["omega_RT"] for d in D if d["k"] == k and d["topography"] == topo))
        dev = [max(abs(d["r_MC"] - d["r_MF_site"]) for d in D if d["k"] == k and d["omega_RT"] == w and d["topography"] == topo and d["theta"] <= 0.32) for w in ws]
        if ws: a.plot(ws, dev, MK[k], ls="-" if k == 2 else "none", color=CMC[topo], ms=4, mfc=CMC[topo] if k == 2 else "white",
                      label=TOPO[topo] if k == 2 else None, lw=1.0)
for topo, ref, lab in (("random", "r_MF_random", "random vs random mean field"), ("1", "r_MF_local", r"$\ell$ = 1 vs local mean field")):
    ws = sorted(set(d["omega_RT"] for d in D if d["k"] == 2 and d["topography"] == topo))
    dev = [max(abs(d["r_MC"] - d[ref]) for d in D if d["k"] == 2 and d["omega_RT"] == w and d["topography"] == topo and d["theta"] <= 0.32) for w in ws]
    a.plot(ws, dev, ls="--", lw=0.9, color=CMC[topo], alpha=0.7)
a.axhspan(0, 0.5, color="0.92", zorder=0); a.set_xlim(-1.3, 3.3); a.text(-1.2, 0.47, "0.5 kJ/mol", fontsize=7, va="top", color="0.4")
a.set_xlabel(r"$\omega/RT$"); a.set_ylabel(r"max $|r_{\rm MC}-r_{\rm MF}|$, $\theta\leq 0.3$ (kJ/mol)")
a.set_title("Site-by-site mean field, all topographies"); a.legend(loc="upper left", fontsize=7, handletextpad=0.3, borderaxespad=0.2)
for topo in ("random", "1", "4", "16"):
    ws = sorted(set(d["omega_RT"] for d in D if d["k"] == 2 and d["topography"] == topo))
    mm = [max((d["m_MC"], d["m_se"]) for d in D if d["k"] == 2 and d["omega_RT"] == w and d["topography"] == topo) for w in ws]
    if ws: b.errorbar(ws, [x[0] for x in mm], [1.96*x[1] for x in mm], fmt="o-", ms=4, color=CMC[topo], lw=1.0, capsize=0, label=TOPO[topo])
b.axhline(1, color="0.5", lw=0.8, ls=":"); b.set_xlabel(r"$\omega/RT$"); b.set_ylabel(r"largest slope $m_{\max}$ ($k$ = 2)")
b.set_title(r"$m>1$ only with attraction"); b.legend(loc="upper left", fontsize=7, handletextpad=0.3, borderaxespad=0.2)
for ax, L_ in zip((a, b), "ab"): panel_letter(ax, L_); ax.margins(0.05)
fig.savefig("fig_B_summary.png"); fig.savefig("fig_B_summary.pdf")
print({k: v for k, v in render_check(fig, final_width_in=7.2, min_pt=7).items() if v} or "fig2 ok")
im = Image.open("fig_B_summary.png"); im.resize((720, round(im.height*720/im.width))).save(scr/"B2_whole.png")
