#!/usr/bin/env python3
"""Dunne 1996 Part 2: shape of the heat after the fall at low loading. (a) Slope of the heat-slope plot, k = -dQ/da_rec,
before and after the end of the fall (article II: after a patchwise step the plot runs parallel to the line, same k; at the
lower end of a finite population of strong sites k drops to about zero). (b) In the rising segments, Q(theta) fitted by
a line and by a quadratic: the slope (omega_H in a Bragg-Williams reading) and the curvature (random mean field: zero;
patchwise step: negative, saturating)."""
import numpy as np
from survey import prep
from dunne_data import nsat
R = 8.314462618e-3
def kfit(a, Q):
    s = ~np.isnan(Q); c, cov = np.polyfit(a[s], Q[s], 1, cov=True) if s.sum() > 2 else (np.polyfit(a[s], Q[s], 1), np.full((2, 2), np.nan))
    return -c[0], np.sqrt(cov[0, 0]), s.sum()
out = ["(a) k = -dQ/da_rec before | after the end of the fall (a/RT ranges)"]
SEG = {("CO2","NaX",31.4): (1.6, 4.5), ("CO2","NaX",32.8): (1.6, 4.5), ("C2H6","Na-ZSM-5",22.6): (1.2, 1.75), ("C2H6","H-ZSM-5",21.3): (1.1, 1.2),
       ("SF6","Na-ZSM-5",22.2): (1.3, 1.6), ("CH4","Na-ZSM-5",23.3): (0, 9), ("CO2","H-ZSM-5",23.9): (0, 9)}
for key, (lo, hi) in SEG.items():
    T, P, n, Q, m, a = prep(key); RT = R*T; x = a/RT
    b = kfit(a[(x >= lo) & (x <= hi + 1e-9)], Q[(x >= lo) & (x <= hi + 1e-9)]); f = (x > hi + 1e-9)
    s = "after: k = %+.2f +- %.2f (n=%d, a/RT %.1f-%.1f)" % (*kfit(a[f], Q[f]), x[f].min(), x[f].max()) if f.sum() > 2 else "after: -"
    out.append("  %-22s before: k = %.2f +- %.2f (n=%d, a/RT %.2f-%.2f) | %s" % ("%s/%s %.1f" % key, *b, lo, hi, s))
out.append("(b) rising segments: Q(theta) linear slope dQ/dtheta and quadratic curvature d2Q/dtheta2 (sigma_Q = 0.5 kJ/mol)")
RISE = {("SF6","NaX",31.6): (0.09, 1.0), ("C2H6","NaX",32.4): (0.14, 0.92), ("SF6","H-ZSM-5",21.7): (0.07, 0.84), ("SF6","Na-ZSM-5",22.2): (0.31, 0.97)}
for key, (lo, hi) in RISE.items():
    T, P, n, Q, m, a = prep(key); th = n/nsat(key[0], key[1]); s = (th >= lo - 1e-9) & (th <= hi + 1e-9) & ~np.isnan(Q)
    l, cl = np.polyfit(th[s], Q[s], 1, cov=True); q, cq = np.polyfit(th[s], Q[s], 2, w=np.full(s.sum(), 1/0.5), cov="unscaled")
    chil = np.sum((Q[s] - np.polyval(l, th[s]))**2)/0.25; chiq = np.sum((Q[s] - np.polyval(q, th[s]))**2)/0.25
    out.append("  %-22s theta %.2f-%.2f n=%d: dQ/dtheta = %.1f kJ/mol; curvature 2a = %+.1f +- %.1f kJ/mol; chi2 line %.1f, quadratic %.1f"
               % ("%s/%s %.1f" % key, lo, hi, s.sum(), l[0], 2*q[0], 2*np.sqrt(cq[0, 0]), chil, chiq))
open("shape_output.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
