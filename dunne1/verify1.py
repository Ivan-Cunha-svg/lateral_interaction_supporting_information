#!/usr/bin/env python3
"""Check of the pipeline of fits1.py on synthetic data with known parameters: Fowler-Guggenheim isotherm on the loadings
of the calorimetric runs of C2H6 and SF6, heat of each dose = mean of E + omega_H theta over the dose, noise 1% in P,
1.5% in n (independent) and sigma_Q as in the data; 100 replicas. Reported: median [16%, 84%] of the estimates of
(C) with the true capacity, and of (D) (plane, no capacity) with the implied capacity."""
import numpy as np, pandas as pd
from lib1 import *
from fits1 import fitD, plane_res
rng = np.random.default_rng(42)
CASES = {"C2H6-like": ("C2H6", dict(Ns=2.05, E=31.0, oH=1.5, oG=0.65, sQ=0.37)), "SF6-like": ("SF6", dict(Ns=1.90, E=34.4, oH=7.0, oG=-0.9, sQ=0.93)),
         "SF6-like, no entropy": ("SF6", dict(Ns=1.90, E=34.4, oH=2.0, oG=2.0, sQ=0.93))}
out = []
for name, (gas, p) in CASES.items():
    est = []
    for rep in range(100):
        C = []
        for g in blocks(gas, 5):
            a = g[g.desorption == 0]; T = a.T_C.iloc[0] + 273.15; n = a.n_mmol_g.values; th = n/p["Ns"]; RT = R*T
            P = th/(1-th)*np.exp(-p["oG"]*th/RT); th0 = np.r_[0, th[:-1]]; Q = p["E"] + p["oH"]*0.5*(th0 + th) + p["sQ"]*rng.standard_normal(len(n))
            Q[np.isnan(a.Qst_kJ_mol.values)] = np.nan
            gg = pd.DataFrame(dict(T_C=a.T_C.values, P_Torr=P*(1+0.01*rng.standard_normal(len(n))), n_mmol_g=n*(1+0.015*rng.standard_normal(len(n))), Qst_kJ_mol=Q, desorption=0))
            gg = gg.sort_values("P_Torr"); gg = gg[np.r_[True, np.diff(gg.n_mmol_g.values) > 0]]
            C.append(calor(gg, rng))
        nm = np.concatenate([c["nmid"] for c in C]); Q = np.concatenate([c["Q"] for c in C]); a = np.concatenate([c["amid"] for c in C]); sa = np.concatenate([c["sa"] for c in C]); RT = R*np.mean([c["T"] for c in C])
        c1 = np.polyfit(nm, Q, 1); sQ = np.sqrt(np.sum((Q - np.polyval(c1, nm))**2)/(len(Q)-2)); r = fitD(a, Q, sa, sQ, RT, [c1[1], c1[0]*p["Ns"]])
        th = plane_res(r.x, a, Q, sa, sQ, RT)[1]; ok = th > 0.05; est.append([c1[1], c1[0]*p["Ns"], *r.x, np.median(nm[ok]/th[ok]) if ok.sum() else np.nan])
    est = np.array(est); q = lambda j: "%.2f [%.2f, %.2f]" % tuple(np.nanpercentile(est[:, j], [50, 16, 84]))
    out.append("%s: true Ns %.2f, E %.1f, omega_H %.1f, omega_G %.2f, sigma_Q %.2f" % (name, p["Ns"], p["E"], p["oH"], p["oG"], p["sQ"]))
    out.append("   (C) E %s; omega_H %s" % (q(0), q(1)))
    out.append("   (D) E %s; omega_H %s; omega_G %s; implied capacity %s" % (q(2), q(3), q(4), q(5)))
    print("\n".join(out[-3:]), flush=True)
open("verify1_output.txt", "w").write("\n".join(out) + "\n")
