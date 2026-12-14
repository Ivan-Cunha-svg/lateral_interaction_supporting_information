#!/usr/bin/env python3
"""Main-text table of stage D (tables/tab_D.tex) from results/stageD_runs.csv.gz: protocol of paper I, realistic noise."""
import gzip, csv, numpy as np
rows = list(csv.DictReader(gzip.open("results/stageD_runs.csv.gz", "rt")))
name = {"none": "none", "random": "random", "1": r"$\ell=1$", "16": r"$\ell=16$"}
keys = [("0.0", "none")] + [(w, t) for w in ("1.0", "2.0") for t in ("random", "1", "16")]
def q(v, f): a = np.array([float(r[f]) for r in v]); return np.nanpercentile(a, [50, 25, 75])
L = [r"\begin{tabular}{llccccc}", r"\toprule",
     r" & & \multicolumn{3}{c}{isosteric route} & \multicolumn{2}{c}{calorimetric route} \\",
     r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
     r"$\omega/RT$ & topography & $\Eiso$ (kJ/mol) & $k$ & end point & $\Eiso$ (kJ/mol) & $k$ \\", r"\midrule"]
for w, t in keys:
    cells = []
    for route in ("iso", "cal"):
        v = [r for r in rows if r["omega_RT"] == w and r["topography"] == t and r["noise"] == "realistic" and r["route"] == route]
        e = [r for r in v if r["verdict"] == "end point"]
        E, k = q(e, "Eiso"), q(e, "k")
        cells += [f"{E[0]:.1f} [{E[1]:.1f}, {E[2]:.1f}]", f"{k[0]:.2f} [{k[1]:.2f}, {k[2]:.2f}]"]
        if route == "iso": cells.append(f"{100*len(e)/len(v):.0f}\\%")
    L.append(f"{float(w):g} & {name[t]} & " + " & ".join(cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open("tables/tab_D.tex", "w").write("\n".join(L) + "\n"); print("\n".join(L))
