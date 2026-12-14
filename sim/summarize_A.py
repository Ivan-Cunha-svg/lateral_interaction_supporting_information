#!/usr/bin/env python3
"""Summary of stage A (validation). Reads results/*.jsonl and writes results/stageA_summary.txt and stageA_tables.csv."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edge_model import Edge, slope_m, isosteric_heat
from lattice_mc import R
EMAX, WID, T0, E0 = 50.0, 22.0, 300.0, 40.0
out = []
def P(*a): s = " ".join(str(x) for x in a); print(s); out.append(s)
def load(p):
    f = f"results/{p}.jsonl"
    return [json.loads(l) for l in open(f)] if os.path.exists(f) else []

# ------------------------------------------------------------------ A1
A1 = load("A1")
if A1:
    P("A1  Independent sites (omega = 0), edges Emax = 50, W = 22 kJ/mol, T = 300 K, random lattice, 2000 + nprod sweeps")
    P("    MC vs exact for the same quenched lattice: z = (MC - exact)/s.e.; chi2/dof over the 25 points of each edge")
    for k in (1, 2, 3):
        r = sorted([x for x in A1 if x["k"] == k], key=lambda x: x["theta"])
        if len(r) < 3: continue
        line = f"    k={k}:"
        for q in ("theta", "m", "Q", "tau_n", "c"):
            z = np.array([(x[q] - x["exact"][q])/x[q + "_se"] for x in r])
            line += f"  {q}: max|z|={np.abs(z).max():.2f} chi2/dof={np.mean(z**2):.2f}"
        P(line)
    P("    Worst absolute deviations MC - exact (kJ/mol):",
      f"Q {max(abs(x['Q']-x['exact']['Q']) for x in A1):.3f};",
      f"RT/m {max(abs(R*T0/x['m']-R*T0/x['exact']['m']) for x in A1):.3f}")
    P("    Lattice (exact, same sample) vs continuous distribution, and the linear law Q + k RT/m - Emax:")
    P("      k  theta     L   Q_lat-Q_cont  (RT/m)_lat-(RT/m)_cont   law(MC)            law(exact lattice)  law(continuous)")
    for k in (1, 2, 3):
        s = Edge(k, EMAX, WID)
        for x in sorted([x for x in A1 if x["k"] == k], key=lambda x: x["theta"])[::4]:
            lz = np.array([x["lnz"]]); mc = slope_m(s, lz, T0)[0]; Qc = isosteric_heat(s, lz, T0)[0]
            lawMC = x["Q"] + k*R*T0/x["m"] - EMAX
            lawMCse = np.hypot(x["Q_se"], k*R*T0*x["m_se"]/x["m"]**2)
            lawEx = x["exact"]["Q"] + k*R*T0/x["exact"]["m"] - EMAX
            P(f"      {k}  {x['theta']:.2e} {x['L']:4d}  {x['exact']['Q']-Qc:+.3f}        {R*T0/x['exact']['m']-R*T0/mc:+.3f}"
              f"                  {lawMC:+.3f} +- {lawMCse:.3f}   {lawEx:+.3f}             {Qc + k*R*T0/mc - EMAX:+.3f}")
    # a_cal by finite differences along the isotherm (what an experimentalist does) vs the exact tau_n RT/m
    P("    Calorimetric scale a_cal = -dQ/dln n: central differences of the MC heats vs exact tau_n RT/m (kJ/mol):")
    for k in (1, 2, 3):
        r = sorted([x for x in A1 if x["k"] == k], key=lambda x: x["theta"])
        if len(r) < 3: continue
        lt = np.log([x["theta"] for x in r]); Q = np.array([x["Q"] for x in r]); Qse = np.array([x["Q_se"] for x in r])
        afd = -(Q[2:] - Q[:-2])/(lt[2:] - lt[:-2]); afd_se = np.hypot(Qse[2:], Qse[:-2])/(lt[2:] - lt[:-2])
        aex = np.array([x["exact"]["tau_n"]*R*T0/x["exact"]["m"] for x in r])[1:-1]
        Qx = np.array([x["exact"]["Q"] for x in r]); afd_x = -(Qx[2:] - Qx[:-2])/(lt[2:] - lt[:-2])   # same stencil, exact heats
        adir = np.array([x["tau_n"]*R*T0/x["m"] for x in r])[1:-1]
        adir_se = np.array([x["tau_n_se"]*R*T0/x["m"] for x in r])[1:-1]
        P(f"      k={k}: FD of MC heats vs FD of exact heats: median |dev| {np.median(np.abs(afd-afd_x)):.3f}, median s.e. {np.median(afd_se):.3f},"
          f" chi2/dof {np.mean(((afd-afd_x)/afd_se)**2):.2f}; stencil error |FD(exact) - tau_n RT/m| max {np.max(np.abs(afd_x-aex)):.3f}"
          f" | direct 3rd-cumulant estimator: median s.e. {np.median(adir_se):.3f}, chi2/dof {np.mean(((adir-aex)/adir_se)**2):.2f}")
    P("    Autocorrelation: max tau_int(N) =", f"{max(x['tau_int_N'] for x in A1):.2f} sweeps;",
      "max |drift| (2nd half - 1st half of theta)/s.e. =", f"{max(abs(x['theta_half_diff'])/(2*x['theta_se']) for x in A1):.2f}")
    P("")

# ------------------------------------------------------------------ A3
A3 = load("A3")
if A3:
    P("A3  Homogeneous lattice gas, square lattice z = 4, L = 128, T = 300 K; x = ln z + E0/RT, symmetry point x0 = -2 eps/RT")
    def qc_x(th, b):           # quasi-chemical (Bethe) isotherm, z = 4, attraction eps (b = eps/RT)
        bq = np.sqrt(1 - 4*th*(1 - th)*(1 - np.exp(b)))
        return -2*b + np.log(th/(1 - th)) + 2*np.log((bq - 1 + 2*th)*(1 - th)/((bq + 1 - 2*th)*th))
    def mf_x(th, b): return np.log(th/(1 - th)) - 4*b*th
    for b in (0.5, 1.0, 1.5, 2.0):
        r = [x for x in A3 if x["beta_eps"] == b]
        if not r: continue
        d = {(x["delta"], x["start"]): x for x in r}
        sym = [(d[(dl, s)]["theta"] + d[(-dl, s)]["theta"] - 1, np.hypot(d[(dl, s)]["theta_se"], d[(-dl, s)]["theta_se"]))
               for (dl, s) in d if dl > 0 and (-dl, s) in d and abs(d[(dl, s)]["theta"] - d[(dl, 'empty' if s=='full' else 'full')]["theta"]) < 0.05]
        hs = [(d[(dl, s)]["Q"] + d[(-dl, s)]["Q"] - 2*E0 - 4*b*R*T0, np.hypot(d[(dl, s)]["Q_se"], d[(-dl, s)]["Q_se"]))
              for (dl, s) in d if dl > 0 and (-dl, s) in d and abs(d[(dl, s)]["theta"] - d[(dl, 'empty' if s=='full' else 'full')]["theta"]) < 0.05]
        es = [abs(d[(dl, 'empty')]["theta"] - d[(dl, 'full')]["theta"]) for (dl, s) in d if s == "empty"]
        line = f"    eps/RT={b}: theta(x0+d)+theta(x0-d)-1: max|z|={max(abs(a)/e for a, e in sym):.2f};" if sym else f"    eps/RT={b}:"
        if hs: line += f" Q(theta)+Q(1-theta)-(2E0+omega): max|z|={max(abs(a)/e for a, e in hs):.2f};"
        line += f" max|theta_empty - theta_full| = {max(es):.4f}; max tau_int(N) = {max(x['tau_int_N'] for x in r):.1f}"
        P(line)
        # MC vs mean field and quasi-chemical at the same x
        rows = sorted([x for x in r if x["start"] == "empty"], key=lambda x: x["delta"])
        from scipy.optimize import brentq
        def inv(f, x):
            g = np.linspace(1e-6, 1 - 1e-6, 20001); v = f(g, b) - x; idx = np.where(np.diff(np.sign(v)))[0]
            rts = sorted(brentq(lambda t: f(t, b) - x, g[i], g[i + 1]) if v[i + 1] != 0 else g[i + 1] for i in idx)
            return [t for j, t in enumerate(rts) if j == 0 or t - rts[j - 1] > 1e-5]
        dev_mf = []; dev_qc = []; multi = []
        for x in rows:
            s_mf, s_qc = inv(mf_x, x["x"]), inv(qc_x, x["x"])
            if len(s_mf) > 1 or len(s_qc) > 1: multi.append(x["delta"])
            dev_mf.append(min(abs(t - x["theta"]) for t in s_mf)); dev_qc.append(min(abs(t - x["theta"]) for t in s_qc))
        P(f"      max |theta_MC - theta_MF| = {max(dev_mf):.3f}, max |theta_MC - theta_QC| = {max(dev_qc):.3f}; "
          f"MF/QC multivalued (van der Waals loop) at delta = {sorted(set(multi)) if multi else 'none'}")
    K = 0.5; M = (1 - np.sinh(2*K)**-4)**0.125
    r = [x for x in A3 if x["beta_eps"] == 2.0 and x["delta"] == 0.0]
    if r:
        P(f"    eps/RT = 2 at x0: exact coexistence (Onsager-Yang, K = eps/4RT = 0.5): theta = {(1-M)/2:.4f} and {(1+M)/2:.4f}")
        for x in r:
            P(f"      start {x['start']:5s}: theta = {x['theta']:.4f} +- {x['theta_se']:.4f}, m = {x['m']:.3f}, tau_int = {x['tau_int_N']:.1f}")
    P("")

# ------------------------------------------------------------------ A2
A2 = load("A2")
if A2 and any(x["pass_"] == 2 for x in A2):
    P("A2  Fluctuation heat vs Clausius-Clapeyron (isosteres from 282, 300, 318 K; L = 128; same quenched lattice at every T)")
    P("    ln z*(T) = ln z + ln(theta*/theta)/m, quadratic fit of ln(1/z*) vs 1/T; Q_CC = R d ln(1/z*)/d(1/T) at 300 K,")
    P("    c_CC = dQ/dT|n from the curvature. Errors propagated from s.e.(theta).")
    P("      system  theta*  Q_fluct (300 K)      Q_CC               diff/se   c_fluct (J/mol/K)   c_CC (J/mol/K)")
    for sname in ("hom05", "k2w1"):
        for th in sorted(set(x["theta_target"] for x in A2 if x["sys"] == sname)):
            rr = sorted([x for x in A2 if x["sys"] == sname and x["theta_target"] == th and x["pass_"] == 2], key=lambda x: x["T"])
            if len(rr) < 3: continue
            u = np.array([1/x["T"] for x in rr]); y = np.array([-(x["lnz"] + np.log(th/x["theta"])/x["m"]) for x in rr])
            ys = np.array([x["theta_se"]/(x["theta"]*x["m"]) for x in rr])
            V = np.vander(u - 1/T0, 3)            # y = a2 (u-u0)^2 + a1 (u-u0) + a0, exact through three points
            A = np.linalg.solve(V, np.eye(3)); coef = A @ y; cov = A @ np.diag(ys**2) @ A.T
            Qcc, Qcc_se = R*coef[1], R*np.sqrt(cov[1, 1])
            ccc, ccc_se = -2*R*coef[0]/T0**2, 2*R*np.sqrt(cov[0, 0])/T0**2      # dQ/dT = -(1/T^2) dQ/du
            x3 = rr[1]; a_cal = x3["tau_n"]*R*T0/x3["m"]
            Qf = x3["Q"] - a_cal*np.log(th/x3["theta"]); Qf_se = x3["Q_se"]
            P(f"      {sname:6s}  {th:.2f}    {Qf:8.3f} +- {Qf_se:.3f}   {Qcc:8.3f} +- {Qcc_se:.3f}   {(Qf-Qcc)/np.hypot(Qf_se,Qcc_se):+.2f}"
              f"     {1e3*x3['c']:+7.2f} +- {1e3*x3['c_se']:.2f}     {1e3*ccc:+7.2f} +- {1e3*ccc_se:.2f}")
    P("")

# ------------------------------------------------------------------ FS
FS = load("FS")
if FS:
    P("FS  Finite size and disorder: k = 2, Emax = 50, W = 22, T = 300 K; realizations 4 (L=64), 2 (L=128), 1 (L=256)")
    P("    law = Q + 2 RT/m - Emax (kJ/mol): mean over realizations +- s.e. of that mean (from the spread when n > 1, else jackknife);")
    P("    [mc] = mean jackknife s.e. of one run; z = (law_L - law_256)/combined s.e.; for omega = 0 also MC - exact (same lattice)")
    def law(x): return x["Q"] + 2*R*T0/x["m"] - EMAX
    def law_se(x): return np.hypot(x["Q_se"], 2*R*T0*x["m_se"]/x["m"]**2)
    keys = sorted(set((x["omega_RT"], str(x["topo"])) for x in FS))
    worst = {}
    for w, topo in keys:
        P(f"    omega/RT = {w}, topography {topo}:")
        for th in sorted(set(x["theta_target"] for x in FS)):
            line = f"      {th:.2f} "; stats = {}
            for L in (64, 128, 256):
                rr = [x for x in FS if x["omega_RT"] == w and str(x["topo"]) == topo and x["L"] == L and x["theta_target"] == th]
                if not rr: line += "  --" + " "*36; continue
                v = np.array([law(x) for x in rr]); mc = np.mean([law_se(x) for x in rr])
                se = v.std(ddof=1)/np.sqrt(len(v)) if len(v) > 1 else mc
                stats[L] = (v.mean(), se)
                extra = ""
                if w == 0.0:
                    dz = np.array([(law(x) - (x["exact"]["Q"] + 2*R*T0/x["exact"]["m"] - EMAX))/law_se(x) for x in rr]); extra = f" mcz={np.abs(dz).max():.1f}"
                line += f"  L{L}: {v.mean():+.3f}+-{se:.3f} [mc {mc:.3f}]{extra}"
            if 256 in stats:
                for L in (64, 128):
                    if L in stats:
                        z = (stats[L][0] - stats[256][0])/np.hypot(stats[L][1], stats[256][1]); line += f"  z{L}={z:+.1f}"
                        worst[(w, topo, L)] = max(worst.get((w, topo, L), 0), abs(z))
            P(line)
    P("    largest |z| against L = 256: " + "; ".join(f"omega {k[0]} {k[1]} L={k[2]}: {v:.1f}" for k, v in sorted(worst.items())))
open("results/stageA_summary.txt", "w").write("\n".join(out) + "\n")
