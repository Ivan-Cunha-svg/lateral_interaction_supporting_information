#!/usr/bin/env python3
"""Figure 3: the affinity criterion on measured isotherms (Dunne et al. 1996, Parts 1 and 2).
ln K_ap = ln[(1 - m)/(m P)] against the loading, in the resolved window of each isotherm, shifted by the intercept
of its own straight-line fit, so that every isotherm passes through the origin with its own trend.
Symbols: filled circles, calorimeter; open squares, volumetric apparatus. Within a system, each temperature has its own
tone, from light (lowest temperature) to dark (highest).
Usage: python3 fig_criteria_data.py [output.pdf]   (run from the folder criteria/ of the archive)"""
import csv, os, runpy, sys, pathlib
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sim"))
from figstyle import apply_figure_style, panel_letter, render_check, panel_crops

# Methods:
# 1. Adsorption points of each isotherm; local slope m from a quadratic in ln P over five points.
# 2. Errors from 4000 noisy copies (1 % in P, 1.5 % in n, independent); points kept after the last one with (1 - m)/error < 5.
# 3. ln K_ap = ln[(1 - m)/(m P)]; each isotherm is shifted by the intercept of its own least-squares line in the loading.
# 4. Lines: weighted mean of the trends of the isotherms of each system, with its standard error (band).
# The points and trends are those of criteria_measured.py (same random numbers), so that the figure and Table 5 agree.
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    RES = runpy.run_path(str(HERE / "criteria_measured.py"), init_globals={"PASTA_P": str(HERE.parent)})["res"]


def system(prefix, solid):
    """isotherms of one system: (calorimeter?, temperature rounded to 1 C, (n, ln K_ap shifted by its intercept, error,
    trend, error of the trend))"""
    out = []
    for sol, name, o in RES:
        if sol == solid and name.startswith(prefix) and "pts" in o:
            nk, lk, sk = o["pts"]
            T = round(float(name.split(" C")[0].split()[-1]))
            out.append(("(vol)" not in name, T, (nk, lk - np.polyfit(nk, lk, 1)[1], sk, o["tend"], o["etend"])))
    return out


def mean_trend(iso):
    t = np.array([i[2][3] for i in iso]); e = np.array([i[2][4] for i in iso]); w = 1 / e ** 2
    return (w * t).sum() / w.sum(), 1 / np.sqrt(w.sum())

BLUE, ORANGE, GREEN, PURPLE = "#2b6cb0", "#c05621", "#2f855a", "#6b46c1"
# tones of each hue, from light to dark; the temperatures of a system take them in increasing order
TONES = {BLUE: ("#7fb2e5", "#2b6cb0", "#0f2a4d"), ORANGE: ("#f2a873", "#c05621", "#5c2408"),
         GREEN: ("#2f855a",), PURPLE: ("#b09ae6", "#43288a")}
apply_figure_style()
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.55), gridspec_kw={"wspace": 0.34})

def draw(ax, iso, color, label=None, prefix=None):
    tb, eb = mean_trend(iso)
    nmax = max(i[2][0].max() for i in iso)
    xx = np.linspace(0, nmax * 1.03, 50)
    ax.fill_between(xx, (tb - eb) * xx, (tb + eb) * xx, color=color, alpha=0.15, lw=0)
    ax.plot(xx, tb * xx, color=color, lw=1.4)
    temps = sorted({T for _, T, _ in iso}); tone = dict(zip(temps, TONES[color])); assert len(temps) <= len(TONES[color])
    seen = set()
    for cal, T, (nk, y, s, t, e) in iso:
        c = tone[T]
        ax.errorbar(nk, y, yerr=s, fmt="o" if cal else "s", ms=3.6, mfc=c if cal else "white", mec=c, mew=1.0, ecolor=c, elinewidth=0.7, capsize=0, ls="none", zorder=3)
        if (cal, T) not in seen:                           # one legend entry per apparatus and temperature
            seen.add((cal, T)); nrun = sum(1 for a, b, _ in iso if (a, b) == (cal, T))
            txt = (prefix or "") + ("calorimeter" if cal else "volumetric") * (prefix is None) + ("" if prefix else ", ") + f"{T} $^\\circ$C" + (f" ({nrun} runs)" if nrun > 1 else "")
            ax.plot([], [], "o" if cal else "s", ms=3.6, mfc=c if cal else "white", mec=c, mew=1.0, ls="none", label=txt)
    print(f"{label}: {len(iso)} isotherms, mean trend {tb:+.3f} +- {eb:.3f} per mmol/g; individual " + ", ".join(f"{i[2][3]:+.3f}" for i in iso))
    return tb, nmax

a = system("C2H6", "silicalite"); tb, nmax = draw(axs[0], a, BLUE, "C2H6/silicalite")
axs[0].set_title("C$_2$H$_6$ on silicalite", loc="left")
axs[0].set_ylim(-0.25, 1.15); axs[0].legend(loc="upper left", handletextpad=0.3, borderaxespad=0.2)
b = system("SF6", "silicalite"); draw(axs[1], b, ORANGE, "SF6/silicalite")
axs[1].set_title("SF$_6$ on silicalite", loc="left")
axs[1].set_ylim(-1.85, 0.15); axs[1].legend(loc="lower left", handletextpad=0.3, borderaxespad=0.2)
c1 = system("C2H6", "NaX"); t1, n1 = draw(axs[2], c1, GREEN, "C2H6/NaX", prefix="NaX, ")
c2 = system("C2H6", "Na-ZSM-5"); t2, n2 = draw(axs[2], c2, PURPLE, "C2H6/Na-ZSM-5", prefix="Na-ZSM-5, ")
axs[2].set_title("C$_2$H$_6$ on NaX and Na-ZSM-5", loc="left")
axs[2].legend(loc="upper left", handletextpad=0.3, borderaxespad=0.2)
for ax, L in zip(axs, "abc"):
    ax.axhline(0, color="0.6", lw=0.6, zorder=0)
    ax.set_xlabel("loading (mmol/g)"); ax.margins(0.05); ax.set_xlim(left=0)
    panel_letter(ax, L, dx=-0.2, dy=1.08)
axs[0].set_ylabel("ln $K_{\\mathrm{ap}}$, shifted")
out = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "fig_criteria_data.pdf")
fig.savefig(out)
scr = pathlib.Path(os.environ.get("CS_WORKDIR", ".")).absolute() / ".cache"; scr.mkdir(parents=True, exist_ok=True)
fig.savefig(scr / "figure.png")
from PIL import Image
found = render_check(fig, final_width_in=7.2, min_pt=7)
im = Image.open(scr / "figure.png"); dpi = round(im.info.get("dpi", (400,))[0]) or 400
print("layout check:", round(im.size[0] / dpi, 2), "in wide;", {k: v for k, v in found.items() if v} or "nothing found")
im.resize((720, round(im.height * 720 / im.width))).save(scr / "whole.png")
for k_, box in panel_crops(fig, dpi=dpi).items(): Image.open(scr / "figure.png").crop(box).save(scr / f"crop_{k_}.png")
plt.close(fig)
