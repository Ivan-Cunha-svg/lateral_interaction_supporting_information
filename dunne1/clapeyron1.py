#!/usr/bin/env python3
"""Dunne Part 1: isosteric heat from the isotherms at three temperatures without a model of the surface, against the
calorimetric heat. Virial form ln(P/n) = sum_j (a_j + b_j/T) n^j, j = 0..J (least squares in ln P, adsorption points with
n <= nmax), so that Qst(n) = -R sum_j b_j n^j. Reported: Qst(0) and the mean slope dQst/dn over the calorimetric range,
with errors from the covariance scaled by the residual variance, for J = 1, 2, 3; calorimetry: straight line in n."""
import numpy as np
from lib1 import *
from fits1 import iso
rng = np.random.default_rng(14)
NMAX = {"SF6": 1.30, "C2H6": 1.40, "CO2": 1.40, "CH4": 0.65, "N2": 0.20, "Ar": 0.20}
out = []
import sys
TABLE = 6 if "t6" in sys.argv else None       # t6: only the isotherms of the separate volumetric apparatus (as Dunne's Figure 14)
out.append("isotherms used: %s" % ("Table 6 only (volumetric apparatus)" if TABLE else "Tables 5 and 6 together (two apparatuses)"))
for gas, nmax in NMAX.items():
    T, P, n, _ = iso(gas, TABLE); s = n <= nmax; T, P, n = T[s], P[s], n[s]
    C = [calor(g, rng) for g in blocks(gas, 5)]; nm = np.concatenate([c["nmid"] for c in C]); Q = np.concatenate([c["Q"] for c in C]); k = nm <= nmax
    c1, cov1 = np.polyfit(nm[k], Q[k], 1, cov=True); n1, n2 = nm[k].min(), nm[k].max()
    out.append("%-5s T = %s K, n <= %.2f (%d isotherm points); calorimetry (%d doses, n %.3f-%.3f): Q(0) = %.2f +- %.2f, slope %+.2f +- %.2f kJ/mol per mmol/g"
               % (gas, ", ".join("%.0f" % t for t in np.unique(np.round(T))), nmax, len(P), k.sum(), n1, n2, c1[1], np.sqrt(cov1[1, 1]), c1[0], np.sqrt(cov1[0, 0])))
    for J in (1, 2, 3):
        X = np.column_stack([n**j for j in range(J+1)] + [n**j/T for j in range(J+1)]); y = np.log(P/n)
        beta, res, rk, sv = np.linalg.lstsq(X, y, rcond=None); r = y - X @ beta; s2 = r @ r/(len(y) - X.shape[1]); cov = np.linalg.inv(X.T @ X)*s2
        b = beta[J+1:]; cb = cov[J+1:, J+1:]
        # Qst(n) = -R sum b_j n^j ; mean slope over [n1, n2] = (Q(n2) - Q(n1))/(n2 - n1)
        v0 = np.zeros(J+1); v0[0] = 1; vs = np.array([(n2**j - n1**j)/(n2 - n1) for j in range(J+1)]); vm = np.array([(0.5*(n1+n2))**j for j in range(J+1)])
        f = lambda v: (-R*(v @ b), R*np.sqrt(v @ cb @ v))
        out.append("      virial J=%d: rms ln P %.3f | Qst(0) = %.2f +- %.2f | Qst(mid) = %.2f +- %.2f [cal %.2f] | mean slope %+.2f +- %.2f" % (J, np.sqrt(s2), *f(v0), *f(vm), np.polyval(c1, 0.5*(n1+n2)), *f(vs)))
open("clapeyron1_output%s.txt" % ("_t6" if TABLE else ""), "w").write("\n".join(out) + "\n"); print("\n".join(out))
