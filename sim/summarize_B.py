#!/usr/bin/env python3
"""Summary of stage B (lateral interactions; hypotheses H1-H4). Reads results/B.jsonl; writes results/stageB_summary.txt
and results/stageB_points.csv (one row per system and coverage: MC residual and the two mean-field predictions)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stageA as A, mf
from lattice_mc import R
EMAX, T0 = 50.0, 300.0; RT = R*T0
out = []
def P(*a): s = " ".join(str(x) for x in a); print(s); out.append(s)

def rows():
    B = [json.loads(l) for l in open("results/B.jsonl")]
    cache = {}; scache = {}; res = []
    for x in B:
        key = (x["k"], str(x["topo"]), x["real"])
        if key not in cache:
            cache[key] = A.surface("edge", x["L"], x["k"], x["topo"], x["real"])
        E = cache[key]; k = x["k"]; w = x["omega_RT"]*RT; th = x["theta"]
        r = x["Q"] + k*RT/x["m"] - EMAX; se = np.hypot(x["Q_se"], k*RT*x["m_se"]/x["m"]**2)
        d0 = mf.random_mf_at_theta(E, th, T0, 0.0); r0 = d0["Q"] + k*RT/d0["m"] - EMAX
        dr = mf.random_mf_at_theta(E, th, T0, w); rr = dr["Q"] + k*RT/dr["m"] - EMAX
        # local mean field at the same coverage: find x with theta_patch(x) = th
        f = lambda xx: mf.patch_mf_at_x(E, xx, T0, w)["theta"] - th
        from scipy.optimize import brentq
        xx = brentq(f, -80, 20, xtol=1e-9); dp = mf.patch_mf_at_x(E, xx, T0, w); rp = dp["Q"] + k*RT/dp["m"] - EMAX
        sk = key + (x["omega_RT"],)
        if sk not in scache:
            xs = np.linspace(-EMAX/RT - 9, -EMAX/RT + 12, 160); tsm, rsm, msm = [], [], []; t0 = None
            for xv in xs:
                d = mf.site_mf_at_x(E, xv, T0, w, t0); t0 = d["field"]
                tsm.append(d["theta"]); rsm.append(d["Q"] + k*RT/d["m"] - EMAX); msm.append(d["m"])
            scache[sk] = (np.log(tsm), np.array(rsm), np.array(msm))
        lt, rsm, msm = scache[sk]
        rs = float(np.interp(np.log(th), lt, rsm)); ms = float(np.interp(np.log(th), lt, msm))
        res.append(dict(k=k, w=x["omega_RT"], topo=str(x["topo"]), real=x["real"], tt=x["theta_target"], th=th, r=r, se=se,
                        r0=r0, rr=rr, rp=rp, rs=rs, m=x["m"], m_se=x["m_se"], mr=dr["m"], mp=dp["m"], ms=ms, tau=x["tau_int_N"]))
    return res

def pooled(res):
    """Average the two realizations at each (system, target coverage)."""
    g = {}
    for x in res: g.setdefault((x["k"], x["w"], x["topo"], x["tt"]), []).append(x)
    P_ = []
    for key, v in sorted(g.items()):
        a = {q: np.mean([y[q] for y in v]) for q in ("th", "r", "r0", "rr", "rp", "rs", "m", "mr", "mp", "ms", "tau")}
        se_mc = np.sqrt(np.sum([y["se"]**2 for y in v]))/len(v)
        spread = np.std([y["r"] - y["rr"] for y in v], ddof=1)/np.sqrt(len(v)) if len(v) > 1 else 0
        a["se"] = max(se_mc, spread); a["m_se"] = np.sqrt(np.sum([y["m_se"]**2 for y in v]))/len(v)
        a.update(k=key[0], w=key[1], topo=key[2], n=len(v)); P_.append(a)
    return P_

if __name__ == "__main__":
    res = rows(); Pd = pooled(res)
    import csv
    with open("results/stageB_points.csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["k", "omega_RT", "topography", "theta", "r_MC", "se", "r_omega0", "r_MF_random", "r_MF_local", "r_MF_site", "m_MC", "m_se", "m_MF_random", "m_MF_local", "m_MF_site", "tau_int"])
        for a in Pd: wr.writerow([a["k"], a["w"], a["topo"], f"{a['th']:.5g}", f"{a['r']:.4f}", f"{a['se']:.4f}", f"{a['r0']:.4f}", f"{a['rr']:.4f}", f"{a['rp']:.4f}", f"{a['rs']:.4f}", f"{a['m']:.4f}", f"{a['m_se']:.4f}", f"{a['mr']:.4f}", f"{a['mp']:.4f}", f"{a['ms']:.4f}", f"{a['tau']:.2f}"])
    P("Stage B: residual of the linear law r = Q_z + k RT/m - Emax (kJ/mol), MC vs mean field on the same lattices")
    P("  L = 128, 2 realizations, 60000 sweeps per point; Emax = 50, W = 22 kJ/mol, T = 300 K, eps_S = 0")
    P("  r0: no interaction (exact, same lattice); MF-rand: Bragg-Williams (eq global); MF-loc: Fowler-Guggenheim per site (eq local)")
    systems = sorted(set((a["k"], a["w"], a["topo"]) for a in Pd), key=lambda s: (s[0], s[1], s[2]))
    P("\nH1  dilute anchor (theta <= 0.012): max |r - r0| and max |r - r0|/se")
    for s in systems:
        v = [a for a in Pd if (a["k"], a["w"], a["topo"]) == s and a["th"] <= 0.012]
        if v: P(f"    k={s[0]} w/RT={s[1]:+.1f} {s[2]:>6s}: max|r-r0| = {max(abs(a['r']-a['r0']) for a in v):.3f}, max z = {max(abs(a['r']-a['r0'])/a['se'] for a in v):.1f}")
    P("\nH2/H3  deviation from the two mean fields for theta <= 0.3 (max |r - r_MF|, kJ/mol) and at theta ~ 0.1, 0.3")
    P("    system                 |  vs MF-random           |  vs MF-local            |  r_MC (0.1, 0.3)   r0 (0.1, 0.3)")
    for s in systems:
        v = sorted([a for a in Pd if (a["k"], a["w"], a["topo"]) == s and a["th"] <= 0.32], key=lambda a: a["th"])
        if not v: continue
        near = lambda t: min(v, key=lambda a: abs(np.log(a["th"]/t)))
        a1, a3 = near(0.1), near(0.3)
        P(f"    k={s[0]} w/RT={s[1]:+.1f} {s[2]:>6s} |  max {max(abs(a['r']-a['rr']) for a in v):5.2f}  ({a1['r']-a1['rr']:+.2f}, {a3['r']-a3['rr']:+.2f}) "
          f"|  max {max(abs(a['r']-a['rp']) for a in v):5.2f}  ({a1['r']-a1['rp']:+.2f}, {a3['r']-a3['rp']:+.2f}) "
          f"|  ({a1['r']:+.2f}, {a3['r']:+.2f})  ({a1['r0']:+.2f}, {a3['r0']:+.2f})  [theta {a1['th']:.3f}, {a3['th']:.3f}]")
    P("\nSite-by-site mean field (each site sees its four actual neighbours; any topography): max |r - r_MF,site| for theta <= 0.3,")
    P("    deviation at theta ~ 0.1 and 0.3, and the deviation of the better of the two limiting forms for comparison")
    for s_ in systems:
        v = sorted([a for a in Pd if (a["k"], a["w"], a["topo"]) == s_ and a["th"] <= 0.32], key=lambda a: a["th"])
        if not v: continue
        near = lambda t: min(v, key=lambda a: abs(np.log(a["th"]/t)))
        a1, a3 = near(0.1), near(0.3)
        best = min(max(abs(a["r"]-a["rr"]) for a in v), max(abs(a["r"]-a["rp"]) for a in v))
        P(f"    k={s_[0]} w/RT={s_[1]:+.1f} {s_[2]:>6s}: site max {max(abs(a['r']-a['rs']) for a in v):5.2f}  ({a1['r']-a1['rs']:+.2f}, {a3['r']-a3['rs']:+.2f})"
          f"   | best limiting form {best:5.2f}   | m_max MC {max(a['m'] for a in Pd if (a['k'], a['w'], a['topo']) == s_):.3f}, site MF {max(a['ms'] for a in Pd if (a['k'], a['w'], a['topo']) == s_):.3f}")
    P("\nH4  largest slope of the isotherm (m_max +- s.e.; MF predictions); m > 1 is the sign of attraction")
    for s in systems:
        v = [a for a in Pd if (a["k"], a["w"], a["topo"]) == s]
        if not v: continue
        a = max(v, key=lambda a: a["m"])
        P(f"    k={s[0]} w/RT={s[1]:+.1f} {s[2]:>6s}: m_max = {a['m']:.3f} +- {a['m_se']:.3f} at theta = {a['th']:.4f}; "
          f"MF-rand {max(b['mr'] for b in v):.3f}, MF-loc {max(b['mp'] for b in v):.3f}")
    P("\nSampling: max tau_int(N) = %.1f sweeps; points = %d" % (max(x["tau"] for x in res), len(res)))
    open("results/stageB_summary.txt", "w").write("\n".join(out) + "\n")
