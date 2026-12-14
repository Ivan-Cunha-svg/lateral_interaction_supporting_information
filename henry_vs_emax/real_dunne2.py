#!/usr/bin/env python3
"""The same question on measured data (Dunne et al. 1996, Part 2, CO2 on NaX and H-ZSM-5): how do the end point
of the heat-slope line, the Henry heat read on the line (E - k RT) and the usual zero-coverage heats (first heat; linear
extrapolation of the first five heats in the loading) change when the lowest j doses are left out? Line: Q = E - k a_rec
over theta <= 0.5, errors in both coordinates (sigma_Q = 0.5 kJ/mol; sigma_a from 1% in P and 1.5% in n); heats at the
tabulated loadings, as in dunne_lateral/forms.py. Errors of E, k and the anchor: bootstrap over the points (300)."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dunne_lateral"))
from dunne_data import DATA, nsat
from survey import slope
R = 8.314462618e-3; rng = np.random.default_rng(7)
def sig_m(P, n, N=300): return np.std([slope(np.log(P*(1+0.01*rng.standard_normal(len(P)))), np.log(n*(1+0.015*rng.standard_normal(len(n))))) for _ in range(N)], axis=0)
def line(a, Q, sa, sQ=0.5):
    k = 1.0
    for _ in range(40):
        w = 1/(sQ**2 + (k*sa)**2); X = np.c_[np.ones_like(a), -a]; b = np.linalg.solve(X.T @ (X*w[:, None]), X.T @ (w*Q)); k = b[1]
    return b
out = []
# CO2/Na-ZSM-5 is left out: with theta <= 0.5 the window runs into the flat segment (a_rec constant), where a line has no meaning
for key in [("CO2", "NaX", 31.4), ("CO2", "NaX", 32.8), ("CO2", "H-ZSM-5", 23.9), ("CO2", "H-ZSM-5", 22.5)]:
    d = DATA[key]; T = key[2] + 273.15; RT = R*T; P, n, Q = d.T; m = slope(np.log(P), np.log(n)); sm = sig_m(P, n); th = n/nsat(key[0], key[1])
    s = ~np.isnan(Q) & (th <= 0.5); a, q, sa, t, nn = (R*T/m)[s], Q[s], (R*T/m*sm/m)[s], th[s], n[s]
    out.append("%s/%s %.1f C: %d heats with theta <= 0.5, a_rec/RT %.2f-%.2f" % (*key, s.sum(), a.min()/RT, a.max()/RT))
    for j in range(0, min(5, len(a) - 4)):
        b = line(a[j:], q[j:], sa[j:]); bs = []
        while len(bs) < 300:
            i = rng.integers(0, len(a) - j, len(a) - j)
            if len(np.unique(i)) >= 3: bs.append(line(a[j:][i], q[j:][i], sa[j:][i]))
        bs = np.array(bs)
        e = np.std(bs, axis=0); ea = np.std(bs[:, 0] - bs[:, 1]*RT); c = np.polyfit(nn[j:j+5], q[j:j+5], 1)
        out.append("   lowest theta %.3f (N=%2d): E = %.1f +- %.1f, k = %.2f +- %.2f, anchor E - kRT = %.1f +- %.1f | first heat %.1f | 5-heat extrapolation %.1f"
                   % (t[j], len(a) - j, b[0], e[0], b[1], e[1], b[0] - b[1]*RT, ea, q[j], c[1]))
open("real_dunne2_output.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
