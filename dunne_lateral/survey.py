#!/usr/bin/env python3
"""Dunne et al. 1996 (Part 2): survey of lateral-interaction signs. Local slope m = dln n/dln P by a local quadratic in
ln P over 5 points (3 at the ends); a_rec = RT/m; heat as tabulated. Per system: theta range, max m (and where),
heat trend (first, min, last), and the heat rise above its minimum."""
import numpy as np
from dunne_data import DATA, nsat
R = 8.314462618e-3
def slope(lnP, lnn, h=2):
    m = np.empty_like(lnP)
    for i in range(len(lnP)):
        j0, j1 = max(0, i-h), min(len(lnP), i+h+1)
        x = lnP[j0:j1]-lnP[i]; c = np.polyfit(x, lnn[j0:j1], 2 if j1-j0 >= 4 else 1)
        m[i] = c[-2]
    return m
def prep(key):
    d = DATA[key]; T = key[2] + 273.15; P, n, Q = d.T
    m = slope(np.log(P), np.log(n)); return T, P, n, Q, m, R*T/m
if __name__ == "__main__":
    print("%-18s %5s  %-13s %-17s %-24s %s" % ("system", "T/K", "theta range", "max m (theta)", "Q first/min/last", "rise"))
    for key in DATA:
        T, P, n, Q, m, a = prep(key); th = n/nsat(key[0], key[1]); ok = ~np.isnan(Q)
        i = np.argmax(m); qq = Q[ok]; imin = np.argmin(qq)
        print("%-18s %5.1f  %.3f-%.3f   %.3f (%.3f)     %5.1f/%5.1f/%5.1f      %+.1f %s" % (key[0]+"/"+key[1], T, th[0], th[-1], m[i], th[i],
              qq[0], qq.min(), qq[-1], qq[-1]-qq.min(), "(min at theta %.2f)" % th[ok][imin]))
