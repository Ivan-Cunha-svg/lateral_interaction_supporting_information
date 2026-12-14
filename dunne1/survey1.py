#!/usr/bin/env python3
"""Survey of Dunne Part 1: per isotherm, range of the local slope, the largest (m-1)/sigma_m, a_rec/RT range; per
calorimetric block, the heat trend Q = Q0 + s n (least squares, scatter from the residuals)."""
import numpy as np
from lib1 import *
rng = np.random.default_rng(5888)
out = ["(1) isotherms (adsorption points): slope range, largest z = (m-1)/sigma_m, a_rec/RT range"]
for g in blocks():
    a = g[g.desorption == 0]; P = a.P_Torr.values; n = a.n_mmol_g.values; m = slope(np.log(P), np.log(n)); sm = sig_m(P, n, rng); z = (m-1)/sm; i = np.argmax(z)
    out.append("  T%d %-5s %6.2f C N=%2d  n %.4f-%.3f  m %.3f-%.3f  max z %+5.1f (m = %.3f +- %.3f at n = %.4f)  a/RT %.2f-%.2f"
               % (g.table.iloc[0], g.gas.iloc[0], g.T_C.iloc[0], len(a), n[0], n[-1], m.min(), m.max(), z[i], m[i], sm[i], n[i], (1/m).min(), (1/m).max()))
out.append("(2) heats (adsorption doses, heat at mid-dose loading): Q = Q0 + s n")
for gas in ["Ar", "O2", "N2", "CH4", "CO2", "C2H6", "SF6"]:
    nm = np.concatenate([calor(g, rng)["nmid"] for g in blocks(gas, 5)]); Q = np.concatenate([calor(g, rng)["Q"] for g in blocks(gas, 5)])
    c, cov = np.polyfit(nm, Q, 1, cov=True); rms = np.sqrt(np.sum((Q - np.polyval(c, nm))**2)/(len(Q)-2))
    c2, cov2 = np.polyfit(nm, Q, 2, cov=True)
    out.append("  %-5s N=%2d n_mid %.3f-%.3f  Q0 = %.2f +- %.2f  s = %+.2f +- %.2f kJ/mol per mmol/g (%+.1f sigma)  rms %.2f  curvature %+.2f +- %.2f"
               % (gas, len(Q), nm.min(), nm.max(), c[1], np.sqrt(cov[1, 1]), c[0], np.sqrt(cov[0, 0]), c[0]/np.sqrt(cov[0, 0]), rms, 2*c2[0], 2*np.sqrt(cov2[0, 0])))
open("survey1_output.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
