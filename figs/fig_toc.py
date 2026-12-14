#!/usr/bin/env python3
"""TOC graphic (3.25 in x 1.75 in): departure from the line of the heat-slope plot caused by lateral interactions.
Schematic curves: zero for independent sites, a step to omega_H/2 for sites grouped in patches, a departure that grows
with the coverage and has the other sign for sites mixed at random."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
                     "mathtext.fontset": "dejavusans", "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False})
x = np.linspace(1.0, 5.0, 400)
step = 0.5*(1 - np.exp(-(x - 1)/0.5))
rand = -0.30*((x - 1)/4.0)**1.5
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#555555"
fig = plt.figure(figsize=(3.25, 1.75)); ax = fig.add_axes([0.20, 0.25, 0.77, 0.70])
ax.axhline(0.5, color=BLUE, lw=0.6, ls=":")
ax.plot(x, 0*x, color=GREY, lw=1.2); ax.plot(x, step, color=BLUE, lw=1.8); ax.plot(x, rand, color=ORANGE, lw=1.8)
ax.plot([1], [0], "D", ms=4.5, color=GREY, clip_on=False, zorder=5)
ax.text(2.2, 0.36, "sites in patches: a step,\nthen parallel to the line", color=BLUE, fontsize=6.8, va="top")
ax.text(1.45, 0.07, "independent sites: the line", color=GREY, fontsize=6.8, va="bottom")
ax.text(1.95, -0.33, "sites at random: no step", color=ORANGE, fontsize=6.8, va="center")
ax.text(1.06, -0.1, "Henry\nanchor", color=GREY, fontsize=6.2, va="top", ha="left")
ax.set_xlim(0.9, 5.1); ax.set_ylim(-0.42, 0.62)
ax.set_yticks([0, 0.5]); ax.set_yticklabels(["0", r"$\omega_H/2$"])
ax.set_xlabel(r"inverse slope of the isotherm, $1/m$", fontsize=7, labelpad=1.5)
ax.set_ylabel("departure of the heat\nfrom the line", fontsize=7, labelpad=2)
ax.tick_params(labelsize=6.8, width=0.6, length=2.5)
fig.savefig("fig_toc.pdf"); fig.savefig("fig_toc.png", dpi=600, facecolor="white")
Image.open("fig_toc.png").convert("RGB").save("fig_toc.png", dpi=(600, 600))
Image.open("fig_toc.png").save("fig_toc.tif", dpi=(600, 600), compression="tiff_lzw")
