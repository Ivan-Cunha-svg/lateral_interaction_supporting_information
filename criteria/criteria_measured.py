#!/usr/bin/env python3
"""Apparent affinity K_ap = (1 - m)/(m P) and heat trend on the 44 measured isotherms of Dunne et al. (1996).

Data (folders of this archive):
  Part 1 (silicalite): dunne1/dunne1_tables.csv, Tables 5 (calorimeter) and 6 (volumetric); adsorption points only.
  Part 2 (NaX, Na-ZSM-5, H-ZSM-5): dunne_lateral/dunne_data.py, Tables 4-23.
Conventions (those of the article): m from a local quadratic in ln P over 5 points, complete windows only;
independent errors of 1 % in P and 1.5 % in n, 4000 noisy copies; trend = slope of ln K_ap against n.
K_ap is computed in the resolved window only: after the last point with (1 - m)/error < 5, with at least 5 points.
"Rise" = ln K_ap at its maximum minus ln K_ap at the first resolved point.
Heat: least-squares slope of Q against n, error from the scatter about the line.
Usage: python3 criteria_measured.py [root folder of the archive] > criteria_measured_output.txt   (numpy only)
"""
import csv, os, runpy, sys
import numpy as np

PASTA = globals().get("PASTA_P") or (sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
NREP = 4000


def declive(P, n, half=2):
    x, y = np.log(P), np.log(n)
    m = np.full(len(x), np.nan)
    for i in range(half, len(x) - half):
        m[i] = np.polyfit(x[i - half:i + half + 1] - x[i], y[i - half:i + half + 1], 2)[1]
    return m


def reta(x, y):
    c = np.polyfit(x, y, 1)
    r = y - np.polyval(c, x)
    return c[0], np.sqrt((r ** 2).sum() / max(len(x) - 2, 1) / ((x - x.mean()) ** 2).sum())


def analisa(P, n, Q, rng):
    o = np.argsort(P)
    P, n, Q = P[o], n[o], Q[o]
    keep = np.concatenate([[True], np.diff(P) > 0])
    P, n, Q = P[keep], n[keep], Q[keep]
    out = dict(np_=len(P), n0=n[0], n1=n[-1])
    if len(P) < 7:
        out["curta"] = True
        return out
    m = declive(P, n)
    ok = np.isfinite(m)
    mr = np.array([declive(P * np.exp(0.01 * rng.standard_normal(len(P))), n * np.exp(0.015 * rng.standard_normal(len(n))))[ok] for _ in range(NREP)])
    sm = mr.std(0)
    out.update(mmin=m[ok].min(), mmax=m[ok].max(), z1=((m[ok] - 1) / sm).max(), nok=int(ok.sum()))
    mo = m[ok]
    nr = np.where((1 - mo) / sm < 5)[0]                    # resolved window: after the last point with (1 - m)/error < 5
    res = np.arange(len(mo)) >= (nr.max() + 1 if len(nr) else 0)
    out["nres"] = int(res.sum())
    Pk, nk, mo, mr = P[ok][res], n[ok][res], mo[res], mr[:, res]
    pos = (mr > 0).all(1) & (mr < 1).all(1) if res.sum() else np.zeros(NREP, bool)
    if res.sum() >= 5 and pos.mean() >= 0.95:
        out["nk0"] = nk[0]
        lk = np.log((1 - mo) / (mo * Pk))
        lkr = np.log((1 - mr[pos]) / (mr[pos] * Pk))
        t = np.polyfit(nk, lk, 1)[0]
        tr = np.array([np.polyfit(nk, a, 1)[0] for a in lkr])
        jm = int(np.argmax(lk))
        out.update(tend=t, etend=tr.std(), total=t * (nk[-1] - nk[0]), sub=lk[jm] - lk[0],
                   esub=(lkr[:, jm] - lkr[:, 0]).std() if jm else np.nan, nmax=nk[jm])
        out["pts"] = (nk, lk, lkr.std(0))            # resolved points, for the figure
    q = np.isfinite(Q)
    if q.sum() >= 5:
        a, ea = reta(n[q], Q[q])
        out.update(dq=a, edq=ea, qmin_n=n[q][np.argmin(Q[q])], q0=Q[q][0], qmin=Q[q].min(), q1=Q[q][-1])
    return out


def linha(nome, o):
    if o.get("curta"):
        print(f"  {nome:26s} | {o['np_']:2d} points: too short")
        return
    base = f"  {nome:26s} | {o['np_']:2d} pts, n {o['n0']:.2f}-{o['n1']:.2f} | m {o['mmax']:.2f}-{o['mmin']:.2f}, largest (m-1)/s {o['z1']:+.1f} | "
    if "tend" in o:
        k = f"[{o['nres']} pts from n = {o['nk0']:.2f}] {o['tend']:+7.3f} +- {o['etend']:.3f} ({o['tend'] / o['etend']:+5.1f} s); total {o['total']:+.2f}"
        k += f"; rise {o['sub']:+.2f} ({o['sub'] / o['esub']:+.1f} s) to n = {o['nmax']:.2f}" if o["sub"] > 0 else "; no rise"
    else:
        k = f"not resolved (near Henry's law: {o['nres']} resolved points)"
    h = f" | Q: {o['dq']:+.2f} +- {o['edq']:.2f} ({o['dq'] / o['edq']:+.1f} s); {o['q0']:.1f}/{o['qmin']:.1f}/{o['q1']:.1f}" if "dq" in o else " | no heat"
    print(base + "K_ap: " + k + h)


rng = np.random.default_rng(20261203)
res = []
print("Columns: points and range of loading (mmol/g) | slope m | trend of ln K_ap per mmol/g, total change in the window, rise to the maximum | "
      "slope of the heat (kJ/mol per mmol/g) and Q first/minimum/last. s = standard errors")
print("\n=== Part 1: silicalite (Dunne et al. 1996, Langmuir 12, 5888) ===")
linhas = list(csv.DictReader(open(os.path.join(PASTA, "dunne1", "dunne1_tables.csv"))))
for chave in sorted({(r["table"], r["gas"], r["T_C"], r["block"]) for r in linhas}, key=lambda t: (t[1], t[0], float(t[2]))):
    r = [x for x in linhas if (x["table"], x["gas"], x["T_C"], x["block"]) == chave and x["desorption"] == "0"]
    P, n, Q = (np.array([float(x[c]) for x in r]) for c in ("P_Torr", "n_mmol_g", "Qst_kJ_mol"))
    o = analisa(P, n, Q, rng)
    nome = f"{chave[1]} {float(chave[2]):.1f} C ({'cal' if chave[0] == '5' else 'vol'})"
    res.append(("silicalite", nome, o))
    linha(nome, o)

print("\n=== Part 2: NaX, Na-ZSM-5, H-ZSM-5 (Dunne et al. 1996, Langmuir 12, 5896) ===")
DATA = runpy.run_path(os.path.join(PASTA, "dunne_lateral", "dunne_data.py"))["DATA"]
for (gas, sol, Tc), d in sorted(DATA.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2])):
    o = analisa(d[:, 0], d[:, 1], d[:, 2], rng)
    nome = f"{gas}/{sol} {Tc:.1f} C"
    res.append((sol, nome, o))
    linha(nome, o)

print("\n=== Summary ===")
tot = len(res)
resol = [(s, nm, o) for s, nm, o in res if "tend" in o]
sobe = [(nm, o) for s, nm, o in resol if o["tend"] / o["etend"] >= 2]
cai = [(nm, o) for s, nm, o in resol if o["tend"] / o["etend"] <= -2]
print(f"  {tot} isotherms; {sum(1 for _, _, o in res if o.get('curta'))} too short; {len(resol)} with K_ap resolved; "
      f"m > 1 by 2 standard errors or more in {sum(1 for _, _, o in res if o.get('z1', -9) >= 2)}")
print(f"  K_ap rising (trend >= +2 s): {len(sobe)} -> " + "; ".join(f"{nm} ({o['tend'] / o['etend']:+.1f} s)" for nm, o in sobe))
print(f"  K_ap falling (<= -2 s): {len(cai)}; no definite sign: {len(resol) - len(sobe) - len(cai)}")
print("  K_ap falling with a rising heat (>= +2 s): "
      + "; ".join(f"{nm} (K_ap {o['tend'] / o['etend']:+.1f} s, Q {o['dq'] / o['edq']:+.1f} s)" for nm, o in cai if "dq" in o and o["dq"] / o["edq"] >= 2))
print("  local rise of K_ap of 3 s or more (first point to maximum), outside the rising ones: "
      + ("; ".join(f"{nm} ({o['sub'] / o['esub']:+.1f} s, to n = {o['nmax']:.2f})" for s, nm, o in resol
                   if o["sub"] > 0 and o["sub"] / o["esub"] >= 3 and o["tend"] / o["etend"] < 2) or "none"))

print("\n=== By system: weighted mean of the trends of ln K_ap (per mmol/g) ===")
import collections
grupos = collections.OrderedDict()
for sol, nm, o in resol:
    grupos.setdefault((nm.split()[0].split("/")[0], sol), []).append(o)
for (gas, sol), os_ in grupos.items():
    t = np.array([o["tend"] for o in os_]); e = np.array([o["etend"] for o in os_])
    w = 1 / e ** 2
    tb, eb = (w * t).sum() / w.sum(), 1 / np.sqrt(w.sum())
    chi = ((t - tb) ** 2 * w).sum() / max(len(t) - 1, 1)
    q = [o["dq"] / o["edq"] for o in os_ if "dq" in o]
    print(f"  {gas:5s} on {sol:10s}: {len(t)} isotherms; signs {''.join('+' if x > 0 else '-' for x in t)}; mean {tb:+.3f} +- {eb:.3f} ({tb / eb:+.1f} s)"
          + (f"; chi2/dof {chi:.1f}" if len(t) > 1 else "") + (f"; heat: " + ", ".join(f"{x:+.1f} s" for x in q) if q else ""))
