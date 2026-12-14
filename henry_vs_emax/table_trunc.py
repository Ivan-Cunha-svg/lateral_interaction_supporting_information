#!/usr/bin/env python3
"""Table S6 of the Supporting Information, from henry_vs_emax_output.txt (protocol with truncated windows)."""
import re, os
here = os.path.dirname(os.path.abspath(__file__))
rows = []
pat = re.compile(r"omega/RT=(\d) (\S+)\s+theta_min ([\d.]+) \(\s*(\d+) points\): end point\s+(\d+)% \| E_max ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\] \| k ([\d.]+) \| "
                 r"anchor E-kRT ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\] \| first dose ([+-][\d.]+) \[.*?\] \| 5-dose extrapolation ([+-][\d.]+)")
for line in open(os.path.join(here, "henry_vs_emax_output.txt")):
    m = pat.match(line)
    if m: rows.append(m.groups())
assert len(rows) == 28, len(rows)
name = {"none": "none", "random": "random", "1": r"$\ell=1$", "16": r"$\ell=16$"}
order = {"none": 0, "random": 1, "1": 2, "16": 3}
rows.sort(key=lambda r: (int(r[0]), order[r[1]], float(r[2])))
f = lambda s: "$%s$" % s.replace("-", "-")
out = [r"\begin{tabular}{llcccccccc}", r"\toprule",
       r"$\omega/RT$ & topography & $\theta_{\min}$ & points & end point & $\Emax$ & $k$ & Henry heat of the line & first dose & five doses \\", r"\midrule"]
prev = None
for w, topo, th, npts, pct, e, e1, e2, k, a, a1, a2, fd, ex in rows:
    lead = (w, name[topo]) if (w, topo) != prev else ("", "")
    prev = (w, topo)
    out.append(r"%s & %s & %s & %s & %s\%% & %s [%s, %s] & %s & %s [%s, %s] & %s & %s \\" % (lead[0], lead[1], th, npts, pct, f(e), f(e1), f(e2), k, f(a), f(a1), f(a2), f(fd), f(ex)))
out += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(here, "tabS_trunc.tex"), "w").write("\n".join(out) + "\n")
print("wrote tabS_trunc.tex with", len(rows), "rows")
