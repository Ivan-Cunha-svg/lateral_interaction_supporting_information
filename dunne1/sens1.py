#!/usr/bin/env python3
"""Sensitivity of the two readings to the capacity: calorimeter isotherm and heats only (Table 5), capacity imposed."""
import numpy as np
from scipy.optimize import least_squares
from lib1 import *
from fits1 import iso, calo
out = []
for gas, Ns0 in (("SF6", 1.90), ("C2H6", 2.08)):
    T, P, n, tb = iso(gas, 5); c = calo(gas); RT = R*c["Tc"]
    for f in (0.9, 1.0, 1.1, 1.25):
        Ns = Ns0*f
        if Ns <= n.max()*1.01: continue
        th = n/Ns; X = np.c_[np.ones_like(th), th]; b, *_ = np.linalg.lstsq(X, np.log(th/(1-th)) - np.log(P), rcond=None)
        oH = c["c1"][0]*Ns; out.append("%-5s Ns x%.2f = %.2f: omega_H = %+.2f, omega_G = %+.2f, difference = %+.2f kJ/mol (omega_S = %+.0f J/mol/K)" % (gas, f, Ns, oH, b[1]*RT, oH - b[1]*RT, 1e3*(oH - b[1]*RT)/c["Tc"]))
open("sens1_output.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
