"""Common style of the figures made in this folder (stands in for the layout helpers used while the figures were
developed, so that the scripts run with matplotlib alone)."""
import matplotlib
import matplotlib.pyplot as plt

def apply_figure_style(sizes=(9, 8, 7), **_):
    title, label, tick = sizes
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": label, "axes.titlesize": title, "axes.labelsize": label, "legend.fontsize": tick,
        "xtick.labelsize": tick, "ytick.labelsize": tick, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "lines.linewidth": 1.4, "mathtext.fontset": "dejavusans", "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03, "pdf.fonttype": 42})

def panel_letter(ax, letter, dx=-0.16, dy=1.04, **_):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=plt.rcParams["axes.titlesize"] + 1, fontweight="bold", va="bottom")

def set_frame(*a, **k): pass
def goodness_arrow(*a, **k): pass
def panel_crops(*a, **k): return {}
def render_check(*a, **k): return {}
