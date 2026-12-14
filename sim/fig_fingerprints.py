#!/usr/bin/env python3
"""Figure fig_fingerprints: how the line of the heat-slope plot fails. (a) patchwise form: interaction part of the
residual against a_rec/RT, complete-edge QC curves and stage B MC (l = 16); (b) random form, same axes; (c) stage D MC
heat-slope plot (l = 16, omega = 2RT at 300 K) with the true line, the line shifted by omega_H/2 and the fits.
Reads results/stageB_points.csv, results/D.jsonl, results/fingerprints_summary.txt."""
import os, sys, re, json, glob as _glob, pathlib
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fp_lib import R, local_curve, random_curve
from figstyle import apply_figure_style, panel_letter, set_frame, goodness_arrow, panel_crops, render_check
apply_figure_style(sizes=(9, 8, 7))
T0 = 300.0; RT = R*T0; WRT = 22/RT
CW = {-1.0: "#3b6fb6", 1.0: "#f2a541", 2.0: "#d9731a", 3.0: "#8c2d04"}
d = pd.read_csv("results/stageB_points.csv"); d["a"] = 1/d.m_MC; d = d[(d.k == 2) & (d.theta <= 0.25)]
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.55), gridspec_kw=dict(wspace=0.48))
xs = np.linspace(-16, 12, 900)
for w, c in CW.items():
    A, L = local_curve(2, w, xs, "qc"); s = A < 2.45
    ax[0].plot(A[s], L[s], color=c, lw=1.3, zorder=2)
    g = d[(d.omega_RT == w) & (d.topography == "16")]
    ax[0].plot(g.a, (g.r_MC - g.r_omega0)/(w*RT), "o", ms=3.2, mfc="white", mec=c, mew=1.0, zorder=3)
    ax[0].plot([], [], color=c, lw=1.3, label=("$-1$" if w < 0 else "%d" % w))
    At, TH = random_curve(2, w, WRT, np.linspace(-14, 4, 300)); s = (At < 2.45) & (TH < 0.3)
    ax[1].plot(At[s], -TH[s], color=c, lw=1.3, zorder=2)                 # (omega_H - k omega) theta / omega = (1 - k) theta
    g = d[(d.omega_RT == w) & (d.topography == "random")]
    ax[1].plot(g.a, (g.r_MC - g.r_omega0)/(w*RT), "o", ms=3.2, mfc="white", mec=c, mew=1.0, zorder=3)
for a_ in ax[:2]:
    a_.axhline(0.5, color="0.55", lw=0.8, ls=":"); a_.axhline(0, color="0.75", lw=0.6)
    a_.set_xlim(0.75, 2.6); a_.set_ylim(-0.42, 0.95); a_.set_xlabel(r"$a_\mathrm{rec}/RT$")
ax[0].text(0.78, 0.53, r"$\omega_H/2$", color="0.4", fontsize=7)
ax[0].set_ylabel(r"$(r - r_{\omega=0})/\omega$")
ax[0].set_title("Patchwise: a step of $\\omega_H/2$", fontsize=9)
ax[1].set_title("Random: small, other sign", fontsize=9)
ax[0].legend(title=r"$\omega/RT$", loc="lower right", fontsize=7, title_fontsize=7, handlelength=1.2, ncol=2, columnspacing=0.8)
ax[1].plot([], [], "o", ms=3.2, mfc="white", mec="0.3", label="Monte Carlo"); ax[1].plot([], [], color="0.3", lw=1.3, label="theory")
ax[1].legend(loc="upper left", fontsize=7, handlelength=1.4)
# (c) heat-slope plot, stage D, l = 16, omega = 2RT(300 K)
txt = open("results/fingerprints_summary.txt").read()
mm = re.search(r"w=2 \(4.99 kJ/mol\) 16 .*?line\s+\S+ E (\S+) k (\S+) \| step\s+\S+ E (\S+) k (\S+) omega_H (\S+)", txt)
E0, k0, E1, k1, om1 = map(float, mm.groups())
rows = [json.loads(l) for l in open("results/D.jsonl")]
D = pd.DataFrame([{k: r[k] for k in ("topo", "omega_RT", "T", "theta", "m", "Q", "Q_se", "m_se")} for r in rows])
D = D[(D.topo.astype(str) == "16") & (D.omega_RT == 2.0) & (D.theta <= 0.15)]
CT = {282.0: "#4c72b0", 300.0: "#6b6b6b", 318.0: "#c44e52"}
aa = np.linspace(1.8, 5.3, 50)
ax[2].plot(aa, 50 - 2*aa, color="k", lw=1.0, zorder=1, label="true line")
ax[2].plot(aa, 50 + 2.5 - 2*aa, color="k", lw=0.8, ls="--", zorder=1, label=r"true line $+\,\omega_H/2$")
ax[2].plot(aa, E0 - k0*aa, color="0.6", lw=0.9, ls="-.", zorder=1, label="line fit, $k$ = %.2f" % k0)
ax[2].plot([], [], color="0.3", lw=1.0, label="step fit, $k$ = %.2f" % k1)
for T, g in D.groupby("T"):
    rt = R*T; A, L = local_curve(k1, om1/rt, xs, "qc"); s = (A*rt > 1.8) & (A*rt < 5.3)
    ax[2].plot(A[s]*rt, E1 - k1*A[s]*rt + om1*L[s], color=CT[T], lw=1.0, zorder=2)
    ax[2].plot(rt/g.m, g.Q, "o", ms=3.0, mfc="white", mec=CT[T], mew=1.0, zorder=3, label="%d K" % T)
ax[2].set_xlabel(r"$a_\mathrm{rec}$ (kJ mol$^{-1}$)"); ax[2].set_ylabel(r"$Q_z$ (kJ mol$^{-1}$)")
ax[2].set_title("Fitting the step restores $k$", fontsize=9)
h, l = ax[2].get_legend_handles_labels()
lg = ax[2].legend(h[:4], l[:4], loc="lower left", fontsize=7, handlelength=1.6, borderaxespad=0.1)
ax[2].add_artist(lg); ax[2].legend(h[4:], l[4:], loc="upper right", fontsize=7, handlelength=0.8, borderaxespad=0.1)
ax[2].set_xlim(1.8, 5.3); ax[2].set_ylim(37.2, 47.6)
for a_, l in zip(ax, "abc"): panel_letter(a_, l, dx=-0.26)
out = "../fig_fingerprints.pdf"; fig.savefig(out)
scr = pathlib.Path(".cache"); scr.mkdir(parents=True, exist_ok=True)
fig.savefig(scr/"figure.png")
from PIL import Image
found = render_check(fig, final_width_in=7.2, min_pt=7); print({k: v for k, v in found.items() if v} or "nothing found")
im = Image.open(scr/"figure.png"); dpi = round(im.info.get("dpi", (400,))[0]) or 400; print("width in", im.size[0]/dpi)
im.resize((720, round(im.height*720/im.width))).save(scr/"whole.png")
for k_, box in panel_crops(fig, dpi=dpi).items(): Image.open(scr/"figure.png").crop(box).save(scr/f"crop_{k_}.png")
print("fits shown: M0 E %.2f k %.2f | MP-QC E %.2f k %.2f omega_H %.1f" % (E0, k0, E1, k1, om1))
