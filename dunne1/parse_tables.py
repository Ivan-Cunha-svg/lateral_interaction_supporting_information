#!/usr/bin/env python3
"""Dunne, Mariwala, Rao, Sircar, Gorte and Myers, Langmuir 12, 5888 (1996), Part 1 (silicalite): rebuild Tables 5 and 6
from the text layer of the PDF (argument: the text file). Table 5 is printed in three column groups (P, n, Qst) and
Table 6 in four (P, n); the text layer gives the rows across. Rules: a loading has three or more decimals (pressures and
heats have at most two); every loading has a pressure before it (a pressure is always measured), so a missing cell is a
missing heat; 'a' marks a desorption point. Output: dunne1_tables.csv (table, gas, T_C, mass_g, block, P_Torr, n_mmol_g,
Qst_kJ_mol, desorption)."""
import re, sys, csv
t = open(sys.argv[1], encoding="utf-8").read()
i5 = t.index("Table 5. Isosteric Heat and Amount Adsorbed"); i6 = t.index("Table 6. Adsorption Isotherms"); iend = t.index("5. Results and Discussion")
head = re.compile(r"^(\S+) on Silicalite \(([\d.]+) g\) at ([\d.]+) °C$")
num = re.compile(r"^(\d+\.\d+)(a?)$")
def blocks(txt):
    out = []; cur = None
    for line in txt.split("\n"):
        line = line.strip(); m = head.match(line)
        if m: cur = [m.group(1), float(m.group(3)), float(m.group(2)), []]; out.append(cur); continue
        if cur is None or not line or line.startswith("a Indicates") or line.startswith("P, Torr") or line.startswith("Table"): continue
        toks = line.split()
        if all(num.match(x) for x in toks): cur[3].append(toks)
        else: cur = None if not line[0].isdigit() else cur
    return out
def is_n(tok): return len(num.match(tok).group(1).split(".")[1]) >= 3
rows = []
for b, (gas, T, mass, lines) in enumerate(blocks(t[i5:i6])):
    cols = {}
    for toks in lines:
        idx = [j for j, x in enumerate(toks) if is_n(x)]
        for c, j in enumerate(idx):
            assert j >= 1 and not is_n(toks[j-1]), (gas, toks)
            nxt = idx[c+1] if c + 1 < len(idx) else len(toks) + 1
            q = toks[j+1] if nxt - j == 3 or (c + 1 == len(idx) and j + 1 < len(toks)) else ""
            assert nxt - j in (2, 3) or c + 1 == len(idx), (gas, toks)
            des = "a" in toks[j] or "a" in toks[j-1]
            cols.setdefault(c, []).append((float(toks[j-1].rstrip("a")), float(toks[j].rstrip("a")), float(q) if q else float("nan"), int(des)))
    for c in sorted(cols):
        for r in cols[c]: rows.append((5, gas, T, mass, b, *r))
for b, (gas, T, mass, lines) in enumerate(blocks(t[i6:iend])):
    pts = []
    for toks in lines:
        assert len(toks) % 2 == 0, (gas, toks)
        for j in range(0, len(toks), 2):
            des = "a" in toks[j] or "a" in toks[j+1]
            pts.append((j//2, float(toks[j].rstrip("a")), float(toks[j+1].rstrip("a")), float("nan"), int(des)))
    for r in sorted(pts, key=lambda r: r[1]): rows.append((6, gas, T, mass, b, *r[1:]))      # by pressure: the last printed row is incomplete, so column order is not recoverable
with open("dunne1_tables.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["table", "gas", "T_C", "mass_g", "block", "P_Torr", "n_mmol_g", "Qst_kJ_mol", "desorption"]); w.writerows(rows)
print(len(rows), "points")
