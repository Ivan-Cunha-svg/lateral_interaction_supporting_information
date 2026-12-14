#!/usr/bin/env python3
"""Stage B Monte Carlo against the complete-edge patch curves at the same activity, x = ln z + Emax/RT (exact on the
lattice): interaction part r - r(omega=0) and a_rec/RT, l = 16 and 4, theta <= 0.25. Appends to fingerprints_summary.txt."""
import json, numpy as np, pandas as pd
from fp_lib import R, local_curve
T = 300.0; RT = R*T
d = pd.DataFrame([dict(k=b["k"], w=b["omega_RT"], topo=str(b["topo"]), lnz=b["lnz"], theta=b["theta"], m=b["m"], Q=b["Q"])
                  for b in map(json.loads, open("results/B.jsonl"))]).groupby(["k", "w", "topo", "lnz"], as_index=False).mean(numeric_only=True)
p = pd.read_csv("results/stageB_points.csv"); out = ["\nPART 3b  stage B MC against the complete-edge patch curves at the same activity (theta <= 0.25):",
      "  k  w/RT topo | FG: rms, max |dr| (kJ/mol), max |da/RT| | QC: same"]
for (k, w, topo), g in d.groupby(["k", "w", "topo"]):
    if topo not in ("16", "4"): continue
    g = g.sort_values("theta"); q = p[(p.k == k) & (p.omega_RT == w) & (p.topography == topo)].sort_values("theta")
    r0 = np.interp(g.theta, q.theta, q.r_omega0); sel = (g.theta <= 0.25).values; s = []
    for kind in ("mf", "qc"):
        A, L = local_curve(k, w, (g.lnz + 50/RT).values, kind); dev = (g.Q.values + k*RT/g.m.values - 50 - r0 - w*RT*L)[sel]
        s.append("%.2f %.2f %.3f" % (np.sqrt((dev**2).mean()), np.abs(dev).max(), np.abs(1/g.m.values - A)[sel].max()))
    out.append("  %d %+.1f %-3s | %s | %s" % (k, w, topo, *s))
print("\n".join(out)); open("results/fingerprints_summary.txt", "a").write("\n".join(out) + "\n")
