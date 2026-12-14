#!/usr/bin/env python3
"""Robustness checks of the affinity criterion on the measured isotherms (Dunne et al. 1996a,b).
(1) reproduces the trend of ln K_ap (5-point local quadratic; 1 % in P, 1.5 % in n);
(2) Scatchard curvature without numerical differentiation: quadratic coefficient c2 of n/P against n in the same
    resolved window (c2 >= 0 for independent Langmuir sites, because n/P is then a convex function of n);
(3) the trend with 3-, 5- and 7-point local fits;
(4) empirical scatter of ln n about the local quadratics, compared with the assumed noise.
Online Resource 1, Section S7. Writes tables/tabS_robust_rows.tex (the rows of Table S13).
Usage: python3 robustness_measured.py > robustness_measured_output.txt   (reads ../dunne1 and ../dunne_lateral)"""
import csv, os, runpy, sys, collections
import numpy as np
PASTA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
NREP = 4000
SP, SN = 0.01, 0.015

def declive(P, n, half=2):
    x, y = np.log(P), np.log(n); m = np.full(len(x), np.nan)
    for i in range(half, len(x) - half):
        m[i] = np.polyfit(x[i-half:i+half+1] - x[i], y[i-half:i+half+1], 2)[1]
    return m

def scatter(P, n, half=2):
    """rms residual of ln n about the local quadratic, corrected for the leverage of the central point"""
    x, y = np.log(P), np.log(n); r = []
    for i in range(half, len(x) - half):
        xx = x[i-half:i+half+1] - x[i]; A = np.vander(xx, 3)
        H = A @ np.linalg.pinv(A); res = y[i-half:i+half+1] - H @ y[i-half:i+half+1]
        r.append((res**2).sum() / (2*half + 1 - 3))
    return np.sqrt(np.mean(r))

def prep(P, n):
    o = np.argsort(P); P, n = P[o], n[o]
    keep = np.concatenate([[True], np.diff(P) > 0]); return P[keep], n[keep]

def analyse(P, n, rng, half=2, sp=SP, sn=SN, window=None):
    P, n = prep(P, n)
    if len(P) < 2*half + 3: return None
    m = declive(P, n, half); ok = np.isfinite(m)
    noisy = [(P*np.exp(sp*rng.standard_normal(len(P))), n*np.exp(sn*rng.standard_normal(len(n)))) for _ in range(NREP)]
    mr = np.array([declive(p, q, half)[ok] for p, q in noisy]); sm = mr.std(0); mo = m[ok]
    if window is None:
        nr = np.where((1 - mo)/sm < 5)[0]
        res = np.arange(len(mo)) >= (nr.max() + 1 if len(nr) else 0)
        if res.sum() < 5: return dict(unres=True)
        lo, hi = n[ok][res][0], n[ok][res][-1]
    else:
        lo, hi = window; res = (n[ok] >= lo - 1e-12) & (n[ok] <= hi + 1e-12)
        if res.sum() < 4: return dict(unres=True)
    Pk, nk, mo2, mr2 = P[ok][res], n[ok][res], mo[res], mr[:, res]
    pos = (mr2 > 0).all(1) & (mr2 < 1).all(1)
    if pos.mean() < 0.95: return dict(unres=True)
    lk = np.log((1 - mo2)/(mo2*Pk)); lkr = np.log((1 - mr2[pos])/(mr2[pos]*Pk))
    t = np.polyfit(nk, lk, 1)[0]; tr = np.array([np.polyfit(nk, a, 1)[0] for a in lkr])
    out = dict(win=(lo, hi), npts=int(res.sum()), tend=t, etend=tr.std())
    # Scatchard curvature on the raw points of the same window (no numerical differentiation)
    w = (n >= lo - 1e-12) & (n <= hi + 1e-12)
    def c2(p, q):
        y = q/p; s = y.mean()
        return np.polyfit(q, y/s, 2)[0]            # relative curvature, (mmol/g)^-2
    c = c2(P[w], n[w]); cr = np.array([c2(p[w], q[w]) for p, q in noisy])
    out.update(c2=c, ec2=cr.std(), nraw=int(w.sum()))
    return out

rng = np.random.default_rng(20261214)
sets = []
rows = list(csv.DictReader(open(os.path.join(PASTA, "dunne1", "dunne1_tables.csv"))))
for key in sorted({(r["table"], r["gas"], r["T_C"], r["block"]) for r in rows}, key=lambda t: (t[1], t[0], float(t[2]))):
    r = [x for x in rows if (x["table"], x["gas"], x["T_C"], x["block"]) == key and x["desorption"] == "0"]
    P, n = (np.array([float(x[c]) for x in r]) for c in ("P_Torr", "n_mmol_g"))
    sets.append((key[1], "silicalite", f"{key[1]} {float(key[2]):.1f} C ({'cal' if key[0]=='5' else 'vol'})", P, n))
DATA = runpy.run_path(os.path.join(PASTA, "dunne_lateral", "dunne_data.py"))["DATA"]
for (gas, sol, Tc), d in sorted(DATA.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2])):
    sets.append((gas, sol, f"{gas}/{sol} {Tc:.1f} C", d[:, 0], d[:, 1]))

print("isotherm | window (mmol/g), points | trend of ln K_ap: 5-pt [3-pt, 7-pt in the same window] | Scatchard c2 (rel., per (mmol/g)^2) | scatter of ln n (%), assumed (%)")
groups = collections.OrderedDict(); scat = []; tex = []
for gas, sol, name, P, n in sets:
    a = analyse(P, n, rng)
    Pp, npp = prep(P, n); s5 = 100*scatter(Pp, npp) if len(Pp) >= 7 else np.nan
    mmean = np.nanmean(declive(Pp, npp)) if len(Pp) >= 7 else np.nan
    sass = 100*np.sqrt(SN**2 + (mmean*SP)**2)
    scat.append((name, s5, sass))
    if not a or a.get("unres"):
        print(f"  {name:26s} | unresolved | scatter {s5:.2f} (assumed {sass:.2f})"); continue
    alt = []
    for h in (1, 3):
        b = analyse(P, n, rng, half=h, window=a["win"])
        alt.append(f"{b['tend']:+.3f}+-{b['etend']:.3f} ({b['tend']/b['etend']:+.1f})" if b and not b.get("unres") else "n/a")
        a[f"h{h}"] = b if b and not b.get("unres") else None
    print(f"  {name:26s} | {a['win'][0]:.2f}-{a['win'][1]:.2f}, {a['npts']} | {a['tend']:+.3f}+-{a['etend']:.3f} ({a['tend']/a['etend']:+.1f} s) [{alt[0]}; {alt[1]}] | "
          f"c2 {a['c2']:+.3f}+-{a['ec2']:.3f} ({a['c2']/a['ec2']:+.1f} s; {a['nraw']} pts) | scatter {s5:.2f} (assumed {sass:.2f})")
    groups.setdefault((gas, sol), []).append(a)
    def f(b): return f"${b['tend']:+.2f}\\pm{b['etend']:.2f}$" if b else "---"
    chem = name.replace("C2H6", "C$_2$H$_6$").replace("CO2", "CO$_2$").replace("SF6", "SF$_6$").replace("CH4", "CH$_4$").replace("N2", "N$_2$").replace(" C", "\\,$^\\circ$C")
    if sol == "silicalite": chem = chem.split("\\,")[0].replace(" ", "/silicalite ", 1) + "\\,$^\\circ$C" + (" (cal.)" if "(cal)" in name else " (vol.)")
    tex.append(f"{chem} & {a['win'][0]:.2f}--{a['win'][1]:.2f} & {a['npts']} & {f(a.get('h1'))} & ${a['tend']:+.2f}\\pm{a['etend']:.2f}$ & {f(a.get('h3'))} & ${a['c2']:+.2f}\\pm{a['ec2']:.2f}$ & {s5:.2f} \\\\")

def wmean(v, e):
    v, e = np.array(v), np.array(e); w = 1/e**2; return (w*v).sum()/w.sum(), 1/np.sqrt(w.sum())
print("\nBy system: weighted means")
for (gas, sol), L in groups.items():
    t, et = wmean([a["tend"] for a in L], [a["etend"] for a in L])
    c, ec = wmean([a["c2"] for a in L], [a["ec2"] for a in L])
    s = f"  {gas:5s} on {sol:10s}: {len(L)} isoth.; trend {t:+.3f}+-{et:.3f} ({t/et:+.1f} s); c2 {c:+.3f}+-{ec:.3f} ({c/ec:+.1f} s; signs {''.join('+' if a['c2']>0 else '-' for a in L)})"
    for h in (1, 3):
        Lh = [a[f"h{h}"] for a in L if a.get(f"h{h}")]
        if Lh:
            th, eth = wmean([b["tend"] for b in Lh], [b["etend"] for b in Lh]); s += f"; {2*h+1}-pt trend {th:+.3f}+-{eth:.3f} ({th/eth:+.1f} s, {len(Lh)} isoth.)"
    print(s)
v = np.array([(s5, sa) for _, s5, sa in scat if np.isfinite(s5)])
print(f"\nEmpirical scatter of ln n about local quadratics: median {np.median(v[:,0]):.2f} %, quartiles {np.percentile(v[:,0],25):.2f}-{np.percentile(v[:,0],75):.2f} %, max {v[:,0].max():.2f} %; assumed (median) {np.median(v[:,1]):.2f} %; ratio empirical/assumed median {np.median(v[:,0]/v[:,1]):.2f}")

open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables", "tabS_robust_rows.tex"), "w").write("\n".join(tex) + "\n")
