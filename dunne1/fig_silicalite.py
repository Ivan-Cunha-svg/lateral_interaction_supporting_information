#!/usr/bin/env python3
"""Heat-slope plot of SF6 and C2H6 on silicalite (Dunne et al. 1996, Part 1), with the curves of the homogeneous mean-field
model drawn from the two readings of the interaction (no fit in this plane)."""
import os, pathlib, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figs"))
import style  # common style of the figures of the paper
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lib1 import *
from fits1 import iso, fitB, calo, COMMON
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9})
FOCAL = "#1f5fa8"; GREY = "#8a8a8a"; DATA = "#333333"
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(wspace=0.28))
SPEC = {"SF6": dict(xlim=(0.45, 3.05), title=r"SF$_6$: enthalpy $\gg$ free energy"),
        "C2H6": dict(xlim=(0.6, 8.3), title=r"C$_2$H$_6$: enthalpy $\approx$ free energy")}
for ax, letter, gas in zip(axes, "ab", SPEC):
    sp = SPEC[gas]; T, P, n, tb = iso(gas); ks, x, e, sB = fitB(T, P, n, tb, COMMON[gas]); c = calo(gas); RT = R*c["Tc"]
    E = c["c1"][1]; oH = c["c1"][0]*x[0]; oG = x[3 + 2*[k[1] for k in ks].index(5)]*RT
    print("%s: E = %.2f, omega_H(cal) = %.2f, omega_G(isotherm) = %.2f kJ/mol, RT = %.3f, doses = %d" % (gas, E, oH, oG, RT, len(c["Q"])))
    th = np.linspace(0, 0.9, 600)
    _, a1, Q1 = curve(E, oH, oG, RT, th); _, a2, Q2 = curve(E, oH, oH, RT, th)
    ax.axhline(E + oH, color=GREY, lw=0.7, ls=":", zorder=1)
    k1 = a1/RT <= sp["xlim"][1] - 0.05; k2 = a2/RT <= sp["xlim"][1] - 0.05
    ax.plot(a2[k2]/RT, Q2[k2], color=GREY, lw=1.2, ls="--", zorder=2); ax.plot(a1[k1]/RT, Q1[k1], color=FOCAL, lw=1.8, zorder=3)
    ax.errorbar(c["a"]/RT, c["Q"], xerr=c["sa"]/RT, yerr=c["sQ"], fmt="o", ms=3.2, color=DATA, mfc="white", mew=0.8, elinewidth=0.5, ecolor="#b5b5b5", zorder=4)
    ax.plot([1], [E], marker="D", ms=5, color=FOCAL, zorder=5)
    ax.set_xlim(*sp["xlim"]); ax.set_xlabel(r"isotherm scale $a_{\mathrm{rec}}/RT = 1/m$"); ax.set_title(sp["title"], loc="left"); ax.text(-0.16, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    sp.update(E=E, oH=oH, oG=oG, RT=RT)
axes[0].set_ylabel("differential heat (kJ/mol)")
a0, a1 = axes; s0, s1 = SPEC["SF6"], SPEC["C2H6"]
a0.set_ylim(31.4, 42.8); a1.set_ylim(29.6, 34.3)
kw = dict(fontsize=8)
a0.text(3.0, s0["E"] + s0["oH"] + 0.3, r"$E+\omega_H$", color=GREY, ha="right", va="bottom", **kw)
a0.text(1.5, 33.1, "enthalpy from the heats,\nfree energy from the isotherm", color=FOCAL, ha="left", va="top", **kw)
a0.text(0.52, 39.6, "if the attraction\ncost no entropy", color=GREY, ha="left", va="bottom", **kw)
a0.text(0.93, 33.3, "Henry\nanchor", color=FOCAL, ha="right", va="top", **kw)
a1.text(8.2, s1["E"] + s1["oH"] + 0.12, r"$E+\omega_H$", color=GREY, ha="right", va="bottom", **kw)
a1.text(1.5, 34.2, "enthalpy from the heats,\nfree energy from the isotherm", color=FOCAL, ha="left", va="top", **kw)
a1.text(2.3, 30.2, "dashed: no entropy\n(nearly the same curve)", color=GREY, ha="left", va="center", **kw)
# Methods:
# 1. Data: Tables 5 of Dunne et al. (1996, Part 1), adsorption doses only; the three C2H6 runs are pooled.
# 2. Slope m of each isotherm from a local quadratic in ln P over five points; a_rec = RT/m, averaged over the two ends of each dose.
# 3. Horizontal bars: error of a_rec for independent errors of 1% in P and 1.5% in n; vertical bars: scatter of the heats about a straight line in the loading.
# 4. Blue curve: one kind of site with a mean-field interaction, intercept and enthalpy from the heats against the loading, free energy from a Fowler-Guggenheim fit of the isotherm; it is not fitted in this plane.
# 5. Dashed curve: the same with the free energy set equal to the enthalpy; dotted line: its common limit at full coverage.
fig.savefig("fig_silicalite.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig("fig_silicalite.png", dpi=400, bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
