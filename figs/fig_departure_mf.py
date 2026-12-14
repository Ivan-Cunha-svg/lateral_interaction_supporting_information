#!/usr/bin/env python3
"""Figure S1 of Online Resource 1: departure from the line of the heat-slope plot on a patchwise surface with a mean-field
(Fowler-Guggenheim) local isotherm, in units of omega_H: the mean local coverage <theta_loc>_F~ of Eq. (13) of the
article, for omega/RT = 1, for complete power-law edges with k = 1, 2, 3, against x = (E_max - E_c)/RT."""
import numpy as np
from style import *
th = np.concatenate([np.logspace(-14, -3, 400), np.linspace(1e-3, 1-1e-3, 20001)[1:], 1-np.logspace(-3, -14, 400)[1:]])
def local(lny, w):
    g = np.log(th/(1-th)) - w*th; t = np.interp(lny, g, th, left=0.0, right=1.0)
    return t, t*(1-t)/(1 - w*t*(1-t))
tg = np.linspace(0, 120, 120001)
def psi(x, w, k):
    t, f = local(x - tg, w); wt = k*tg**(k-1) if k != 1 else np.full_like(tg, float(k))
    return np.trapezoid(t*wt, tg), np.trapezoid(f*wt, tg), np.trapezoid(t*f*wt, tg)
xs = np.linspace(-6, 14, 161)
fig, ax = plt.subplots(figsize=(3.6, 3.0))
for k, ls in ((1, "-"), (2, "--"), (3, ":")):
    ax.plot(xs, [psi(x, 1.0, k)[2]/psi(x, 1.0, k)[1] for x in xs], ls, color="k", label=f"$k={k}$")
ax.axhline(0.5, color="0.6", lw=0.6); ax.set_xlabel(r"$x=(E_{\max}-E_c)/RT$"); ax.set_ylabel(r"$\langle\theta_{\rm loc}\rangle_{\tilde F}$")
ax.set_ylim(0, 0.55); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig("fig_departure_mf.pdf"); fig.savefig("fig_departure_mf.png", dpi=200); print("ok")
