#!/usr/bin/env python3
"""SI table of stage B (tables/tabS_B.tex) from results/stageB_points.csv."""
import csv, numpy as np
D = list(csv.DictReader(open("results/stageB_points.csv")))
for d in D:
    for q in d:
        if q != "topography": d[q] = float(d[q])
name = {"random": "random", "1": r"$\ell=1$", "4": r"$\ell=4$", "16": r"$\ell=16$"}
order = {"random": 0, "1": 1, "4": 2, "16": 3}
sys_ = sorted(set((d["k"], d["omega_RT"], d["topography"]) for d in D), key=lambda s: (s[0], s[1], order[s[2]]))
L = [r"\begin{tabular}{rrlccccc}", r"\toprule",
     r"$k$ & $\omega/RT$ & topography & $|r-r_0|_{\max}$ & \multicolumn{3}{c}{$|r-r_{\rm MF}|_{\max}$, $\theta\le0.3$} & $m_{\max}$ \\",
     r" & & & $\theta\le0.012$ & random & local & site & MC (site MF) \\",
     r"\midrule"]
prev = None
for s in sys_:
    v = [d for d in D if (d["k"], d["omega_RT"], d["topography"]) == s]
    h1 = max(abs(d["r_MC"] - d["r_omega0"]) for d in v if d["theta"] <= 0.012)
    dr = max(abs(d["r_MC"] - d["r_MF_random"]) for d in v if d["theta"] <= 0.32)
    dl = max(abs(d["r_MC"] - d["r_MF_local"]) for d in v if d["theta"] <= 0.32)
    ds = max(abs(d["r_MC"] - d["r_MF_site"]) for d in v if d["theta"] <= 0.32)
    mm = max(v, key=lambda d: d["m_MC"]); msite = max(d["m_MF_site"] for d in v)
    if prev is not None and prev != s[:2]: L.append(r"\addlinespace")
    L.append(f"{int(s[0])} & {s[1]:+g} & {name[s[2]]} & {h1:.2f} & {dr:.2f} & {dl:.2f} & {ds:.2f} & {mm['m_MC']:.3f}({round(1000*mm['m_se']):d}) ({msite:.3f}) \\\\")
    prev = s[:2]
L += [r"\bottomrule", r"\end{tabular}"]
open("tables/tabS_B.tex", "w").write("\n".join(L) + "\n"); print("\n".join(L))
