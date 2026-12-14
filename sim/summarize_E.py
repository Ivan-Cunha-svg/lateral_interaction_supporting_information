#!/usr/bin/env python3
"""Stage E: the two readings of an interaction and the affinity and heat criteria on surfaces with a narrow spread of
site energies, by Monte Carlo, against mean field and against the leading-order expansion (Eqs. 17 and 18).

For each system, in the window 0.02 <= theta <= 0.5 (the window of the readings applied to measured data):
  omega_H read = slope of Q_z against the coverage;
  omega_G read = RT x slope of ln[theta/(1 - theta)] - ln z against the coverage;
  trend of ln K_ap = slope of ln[(1 - m)/(m z)] against the coverage, over the points of the window that follow the
    last one with m >= 1 (n.a. if fewer than five remain; the largest m of the window is given).
Realizations of the disorder are combined at each target coverage by a weighted mean (error enlarged if they disagree).
Errors of the readings: parametric bootstrap (400 samples) on theta, Q_z and m.
Mean field: the same readings on exact mean-field curves (random: Bragg-Williams; correlated: Fowler-Guggenheim patches).
Writes results/stageE_summary.txt, results/stageE_readings.json, tables/tabS_E.tex and tables/tab_E.tex.   Usage: python3 summarize_E.py"""
import sys, os, json, collections
import numpy as np
from statistics import NormalDist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lattice_mc import R
T0 = 300.0; RT = R*T0; E0 = 40.0
out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

U = np.array([NormalDist().inv_cdf((j + 0.5)/4001) for j in range(4001)])
def mf_patch(s, c, cH, lnz):
    X = lnz[:, None] + s*U[None, :]; th = 1/(1 + np.exp(-X))
    for _ in range(300): th = 1/(1 + np.exp(-(X + c*th)))
    F = th*(1 - th)/(1 - c*th*(1 - th)); theta = th.mean(1)
    return theta, F.mean(1)/theta, ((s*U[None, :] + cH*th)*F).sum(1)/F.sum(1)
def mf_random(s, c, cH, lnz):
    theta = np.empty(len(lnz)); m = np.empty(len(lnz)); Q = np.empty(len(lnz))
    for i, x in enumerate(lnz):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5*(lo + hi)
            if (1/(1 + np.exp(-(x + s*U + c*mid)))).mean() > mid: lo = mid
            else: hi = mid
        t = 0.5*(lo + hi); ti = 1/(1 + np.exp(-(x + s*U + c*t))); F = ti*(1 - ti); m0 = F.mean()/t
        theta[i], m[i], Q[i] = t, m0/(1 - c*t*m0), (s*U*F).sum()/F.sum() + cH*t
    return theta, m, Q

def readings(th, x, Q, m):
    """th coverage, x = ln z + E0/RT, Q in units of RT, m slope; window 0.02-0.5"""
    j = (th >= 0.02 - 1e-9) & (th <= 0.5 + 1e-9)
    oH = np.polyfit(th[j], Q[j], 1)[0]
    oG = np.polyfit(th[j], np.log(th[j]/(1 - th[j])) - x[j], 1)[0]
    jj = np.where(j)[0]; bad = [i for i in jj if m[i] >= 1 - 1e-12]
    if bad: jj = jj[jj > max(bad)]                       # K_ap is defined where m < 1: points after the last one with m >= 1
    tk = np.polyfit(th[jj], np.log((1 - m[jj])/m[jj]) - x[jj], 1)[0] if len(jj) >= 5 else np.nan
    return oH, oG, tk

def combine(v, e):
    v, e = np.array(v), np.array(e)
    if len(v) == 1: return v[0], e[0]
    w = 1/e**2; mu = (w*v).sum()/w.sum(); se = 1/np.sqrt(w.sum())
    chi = ((v - mu)**2*w).sum()/(len(v) - 1)
    return mu, se*max(1.0, np.sqrt(chi))

D = [json.loads(l) for l in open("results/E.jsonl")]
P(f"Stage E: {len(D)} state points (L = 128, 2000 + 30000 sweeps, T = 300 K); energies in units of RT = {RT:.3f} kJ/mol")

# ---------------------------------------------------------------- controls
P("\nControls without interaction (random topography): Monte Carlo against the exact values for the same lattice")
for s in (0.25, 0.5, 1.0, 1.5):
    v = [d for d in D if d["set"] == "ctl" and d["sig"] == s]
    if not v: continue
    zq = np.array([(d["Q"] - d["exact"]["Q"])/d["Q_se"] for d in v]); zm = np.array([(d["m"] - d["exact"]["m"])/d["m_se"] for d in v])
    zt = np.array([(d["theta"] - d["exact"]["theta"])/d["theta_se"] for d in v])
    P(f"  sigma_E = {s:4.2f} RT: {len(v)} points; chi2/point  theta {np.mean(zt**2):.2f}  m {np.mean(zm**2):.2f}  Q {np.mean(zq**2):.2f};"
      f" largest |Q_MC - Q_exact| = {max(abs(d['Q'] - d['exact']['Q']) for d in v):.3f} kJ/mol; median error of m {100*np.median([d['m_se']/d['m'] for d in v]):.2f} %")

# ---------------------------------------------------------------- systems
G = collections.OrderedDict()
for d in D:
    if d["set"] == "ctl": continue
    G.setdefault((d["set"], d["sig"], d["cH"], d["cG"], str(d["topo"])), {}).setdefault(round(d["theta_target"], 6), []).append(d)
rng = np.random.default_rng(20261214)
rows = []
lnz_f = np.linspace(-14.0, 10.0, 481)
P("\nReadings in the window 0.02 <= theta <= 0.5 (units of RT; MC value +- error [mean field])")
P("  set  sigma  omega_H omega_G topography | omega_H read          omega_G read          | difference            leading order | trend of ln K_ap      | pattern")
for (name, s, cH, cG, topo), pts in sorted(G.items(), key=lambda kv: (kv[0][0], kv[0][4] != "random", kv[0][1], kv[0][2], -kv[0][3])):
    T = sorted(pts.items())
    if len(T) < 16 or any(len(v) < (1 if topo == "random" else 2) for _, v in T):
        P(f"  {name}  s={s} cH={cH} cG={cG} {topo}: incomplete ({sum(len(v) for _, v in T)} points)"); continue
    th, eth, Q, eQ, m, em, x = [], [], [], [], [], [], []
    for _, v in T:
        a, b = combine([d["theta"] for d in v], [d["theta_se"] for d in v]); th.append(a); eth.append(b)
        a, b = combine([d["Q"] for d in v], [d["Q_se"] for d in v]); Q.append(a/RT); eQ.append(b/RT)
        a, b = combine([d["m"] for d in v], [d["m_se"] for d in v]); m.append(a); em.append(b)
        x.append(v[0]["lnz"] + E0/RT)
    th, eth, Q, eQ, m, em, x = map(np.array, (th, eth, Q, eQ, m, em, x))
    oH, oG, tk = readings(th, x, Q, m)
    jw = np.where((th >= 0.02 - 1e-9) & (th <= 0.5 + 1e-9))[0]; bad = [i for i in jw if m[i] >= 1 - 1e-12]
    jk = jw[jw > max(bad)] if bad else jw
    def boot():
        tb = th + eth*rng.standard_normal(16); Qb = Q + eQ*rng.standard_normal(16); mb = np.clip(m + em*rng.standard_normal(16), 1e-6, None)
        a, b_, _ = readings(tb, x, Qb, np.minimum(mb, 0.999999))
        ok = len(jk) >= 5 and (mb[jk] < 1).all()
        return a, b_, (np.polyfit(tb[jk], np.log((1 - mb[jk])/mb[jk]) - x[jk], 1)[0] if ok else np.nan)
    bs = np.array([boot() for _ in range(400)])
    eH, eG, ek = bs[:, 0].std(), bs[:, 1].std(), np.nanstd(bs[:, 2])
    ed = (bs[:, 0] - bs[:, 1]).std()
    tm, mm, Qm = (mf_random if topo == "random" else mf_patch)(s, cG, cH, lnz_f)
    fH, fG, fk = readings(tm, lnz_f, Qm, mm)
    mmax = m[(th >= 0.02 - 1e-9) & (th <= 0.5 + 1e-9)].max()
    rising = oH/eH > 2; falling = (not np.isnan(tk)) and tk/ek < -2
    sub = mmax >= 1
    pat = "RISING HEAT, FALLING AFFINITY" if rising and falling else ("heat rises, affinity rises" if rising and not np.isnan(tk) and tk/ek > 2 else
          ("heat rises, m > 1, affinity undecided" if rising and sub else ("heat falls" if oH/eH < -2 else "undecided")))
    lead = (cH - cG) - s*s
    P(f"  {name}    {s:4.2f}   {cH:4.2f}   {cG:+5.2f}   {'random' if topo == 'random' else 'l = 16':10s} | {oH:+6.3f}+-{eH:.3f} [{fH:+6.3f}] {oG:+6.3f}+-{eG:.3f} [{fG:+6.3f}] |"
      f" {oH - oG:+6.3f}+-{ed:.3f} [{fH - fG:+6.3f}]  {lead:+6.3f}     | " + (f"{tk:+6.2f}+-{ek:.2f} [{fk:+6.2f}]" + (f" (m up to {mmax:.2f})" if mmax >= 1 else "") if not np.isnan(tk) else f"n.a. (m up to {mmax:.2f})   ") + f" | {pat}")
    rows.append(dict(set=name, s=s, cH=cH, cG=cG, topo=topo, oH=oH, eH=eH, oG=oG, eG=eG, d=oH - oG, ed=ed, fd=fH - fG, lead=lead, tk=tk, ek=ek, fk=fk, mmax=mmax, pat=pat, fH=fH, fG=fG))

if rows:
    A = [r for r in rows if r["cH"] == r["cG"]]; Bs = [r for r in rows if r["cH"] != r["cG"]]
    P(f"\nAthermal systems (omega_S = 0): {len(A)}; with a rising heat and a falling apparent affinity: {sum(r['pat'].startswith('RISING') for r in A)}")
    if A:
        P(f"  difference of the readings omega_H - omega_G: largest {max(r['d'] for r in A):+.3f} RT; "
          f"largest of (difference + sigma_E^2/RT): {max(r['d'] + r['s']**2 for r in A):+.3f} RT; smallest {min(r['d'] + r['s']**2 for r in A):+.3f} RT")
        P(f"  MC minus mean field, difference of the readings: {min(r['d'] - r['fd'] for r in A):+.3f} to {max(r['d'] - r['fd'] for r in A):+.3f} RT")
    if Bs:
        P(f"Entropic systems (omega_H = 2.8 RT): {len(Bs)}; pattern 'rising heat, falling affinity' in {sum(r['pat'].startswith('RISING') for r in Bs)}")
        P(f"  difference of the readings minus (T omega_S - sigma_E^2/RT): {min(r['d'] - r['lead'] for r in Bs):+.3f} to {max(r['d'] - r['lead'] for r in Bs):+.3f} RT; "
          f"MC minus mean field: {min(r['d'] - r['fd'] for r in Bs):+.3f} to {max(r['d'] - r['fd'] for r in Bs):+.3f} RT")
    os.makedirs("tables", exist_ok=True)
    def line(r):
        tk = (f"${r['tk']:+.2f}\\pm{r['ek']:.2f}$" + (f" ($m\\le{r['mmax']:.2f}$)" if r["mmax"] >= 1 else "")) if not np.isnan(r["tk"]) else f"n.a. ($m\\le{r['mmax']:.2f}$)"
        return (f"{'random' if r['topo'] == 'random' else '$\\ell=16$'} & {r['s']:.2f} & {r['cH']:.1f} & ${r['cG']:+.2f}$ & ${r['oH']:+.3f}\\pm{r['eH']:.3f}$ & "
                f"${r['oG']:+.3f}$ & ${r['d']:+.3f}\\pm{r['ed']:.3f}$ & ${r['fd']:+.3f}$ & ${r['lead']:+.3f}$ & {tk} \\\\\n")
    head = ("\\begin{tabular}{@{}llllllllll@{}}\n\\toprule\n surface & $\\sE/RT$ & $\\omega_H/RT$ & $\\omega_G/RT$ & $\\omega_H$ read & $\\omega_G$ read & difference & mean field & "
            "$T\\omega_S-\\sE^2/RT$ & trend of $\\ln\\Kap$ \\\\\n\\midrule\n")
    with open("tables/tabS_E.tex", "w") as f:                      # all systems (Online Resource 1)
        f.write(head); last = None
        for r in rows:
            key = (r["cH"] == r["cG"], r["topo"])
            if last is not None and key != last: f.write("\\addlinespace\n")
            last = key; f.write(line(r))
        f.write("\\bottomrule\n\\end{tabular}\n")
    with open("tables/tab_E.tex", "w") as f:                       # entropic systems (article)
        f.write(head); last = None
        for r in rows:
            if r["cH"] == r["cG"]: continue
            if last is not None and r["topo"] != last: f.write("\\addlinespace\n")
            last = r["topo"]; f.write(line(r))
        f.write("\\bottomrule\n\\end{tabular}\n")
    json.dump(rows, open("results/stageE_readings.json", "w"), indent=0)
open("results/stageE_summary.txt", "w").write("\n".join(out) + "\n")
