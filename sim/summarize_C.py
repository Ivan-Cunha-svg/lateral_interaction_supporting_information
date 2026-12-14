#!/usr/bin/env python3
"""Stage C (H5): the heat reads omega_H, the isotherm reads omega_G = omega_H - T omega_S.
C-hom: homogeneous lattice gas, two readings with mean field (as applied to the data of Dunne et al. in the article: heat
  linear in theta, Fowler-Guggenheim isotherm) and with the quasi-chemical approximation (QC, Bethe), in the window theta <= 0.5.
C-edge: edge k = 2 with omega_S = 10 J/(mol K): residual of the linear law against eq global with entropic part
  ((omega_H - k omega) theta), eq local, and the site-by-site mean field, all with omega_H in the heat and omega in the isotherm.
Writes results/stageC_summary.txt."""
import sys, os, json
import numpy as np
from scipy.optimize import least_squares, brentq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stageA as A, mf
from lattice_mc import R
T0, E0, EMAX = 300.0, 40.0, 50.0; RT = R*T0
out = []
def P(*a): s = " ".join(str(x) for x in a); print(s); out.append(s)
C = [json.loads(l) for l in open("results/C.jsonl")]

def xqc(th, b):                       # QC isotherm of the square lattice (z = 4), x = ln z + E0/RT, b = eps/RT
    bq = np.sqrt(1 - 4*th*(1 - th)*(1 - np.exp(b)))
    return -2*b + np.log(th/(1 - th)) + 2*np.log((bq - 1 + 2*th)*(1 - th)/((bq + 1 - 2*th)*th))
def hqc(th, b, h=1e-5):               # -d x_QC / d(beta eps) at fixed theta: the heat is Q0 + eps_H * hqc
    return -(xqc(th, b + h) - xqc(th, b - h))/(2*h)

P("Stage C: entropic part of the interaction (omega_H = 5 kJ/mol; omega = omega_H - T omega_S; T = 300 K)")
P("\nC-hom  homogeneous lattice gas, L = 128, window theta <= 0.5: two readings")
P("   omega_S true | MF: omega_H (heat)  omega_G (isotherm)  omega_S | QC: omega_H  omega_G  omega_S   (kJ/mol; J/mol/K)")
for wS in (0.0, 0.010):
    v = sorted([x for x in C if x["kind"] == "hom" and x["omega_S"] == wS and x["theta"] <= 0.5], key=lambda x: x["theta"])
    th = np.array([x["theta"] for x in v]); Q = np.array([x["Q"] for x in v]); sQ = np.array([x["Q_se"] for x in v])
    xo = np.array([x["lnz"] for x in v]); sth = np.array([x["theta_se"] for x in v])
    # mean field: Q = Q0 + omega_H theta ; ln z = ln(th/(1-th)) - omega_G theta/RT - E0'/RT
    wH_mf = np.polyfit(th, Q, 1, w=1/sQ)[0]
    c = np.polyfit(th, np.log(th/(1 - th)) - xo, 1); wG_mf = c[0]*RT
    # QC: fit (b, E0') to the isotherm, then Q = Q0 + eps_H * hqc(theta, b)
    res = least_squares(lambda p: xqc(th, p[0]) - p[1]/RT - xo, [0.3, 40.0]); b = res.x[0]; wG_qc = 4*b*RT
    hh = hqc(th, b); Aq = np.c_[np.ones_like(th), hh]/sQ[:, None]; sol = np.linalg.lstsq(Aq, Q/sQ, rcond=None)[0]; wH_qc = 4*sol[1]
    # errors by parametric bootstrap on theta and Q
    rng = np.random.default_rng(1); bs = []
    for _ in range(200):
        thb = th + sth*rng.standard_normal(len(th)); Qb = Q + sQ*rng.standard_normal(len(th))
        a1 = np.polyfit(thb, Qb, 1, w=1/sQ)[0]; a2 = np.polyfit(thb, np.log(thb/(1 - thb)) - xo, 1)[0]*RT
        rb = least_squares(lambda p: xqc(thb, p[0]) - p[1]/RT - xo, res.x).x[0]
        hb = hqc(thb, rb); sb = np.linalg.lstsq(np.c_[np.ones_like(thb), hb]/sQ[:, None], Qb/sQ, rcond=None)[0]
        bs.append([a1, a2, 4*sb[1], 4*rb*RT])
    bs = np.array(bs); se = bs.std(0)
    P(f"   {1e3*wS:5.1f}        | {wH_mf:.2f}+-{se[0]:.3f}      {wG_mf:.3f}+-{se[1]:.3f}          {1e3*(wH_mf-wG_mf)/T0:+.1f}"
      f"   | {wH_qc:.3f}+-{se[2]:.3f}  {wG_qc:.3f}+-{se[3]:.3f}  {1e3*(wH_qc-wG_qc)/T0:+.1f}      (true omega_G = {5-T0*wS:.2f})")

P("\nC-edge  edge k = 2, omega_H = 5 kJ/mol, omega_S = 10 J/(mol K) (omega = 2 kJ/mol at 300 K), 2 realizations, L = 128")
P("   residual r = Q + 2RT/m - Emax: max |r_MC - r_pred| for theta <= 0.3; predictions with omega_H in the heat and omega in the isotherm,")
P("   and the same forms with omega_H = omega (entropic part ignored)")
for topo in ("random", "16"):
    v = [x for x in C if x["kind"] == "edge" and str(x["topo"]) == topo]
    d = {}
    for x in v:
        E = A.surface("edge", 128, 2, x["topo"], x["real"]); th = x["theta"]; w = x["omega_RT"]*RT; wH = x["omega_H"]
        r = x["Q"] + 2*RT/x["m"] - EMAX
        g = mf.random_mf_at_theta(E, th, T0, w, wH); g0 = mf.random_mf_at_theta(E, th, T0, w)
        xx = brentq(lambda z: mf.patch_mf_at_x(E, z, T0, w)["theta"] - th, -80, 20, xtol=1e-9)
        l = mf.patch_mf_at_x(E, xx, T0, w, wH); l0 = mf.patch_mf_at_x(E, xx, T0, w)
        zs = brentq(lambda z: mf.site_mf_at_x(E, z, T0, w)["theta"] - th, -60, 0, xtol=1e-9)
        s_ = mf.site_mf_at_x(E, zs, T0, w, omega_H=wH)
        rr = lambda q: q["Q"] + 2*RT/q["m"] - EMAX
        d.setdefault(round(x["theta_target"], 6), []).append([th, r, rr(g), rr(g0), rr(l), rr(l0), rr(s_)])
    rows = np.array([np.mean(v_, 0) for k_, v_ in sorted(d.items())]); sel = rows[:, 0] <= 0.32
    dev = lambda j: np.max(np.abs(rows[sel, 1] - rows[sel, j]))
    P(f"   {topo:>6s}: eq global {dev(2):.2f} (without entropic part {dev(3):.2f}) | eq local {dev(4):.2f} (without {dev(5):.2f}) | site-by-site {dev(6):.2f}"
      f" | r_MC at theta~0.1, 0.3: {np.interp(np.log(0.1), np.log(rows[:,0]), rows[:,1]):+.2f}, {np.interp(np.log(0.3), np.log(rows[:,0]), rows[:,1]):+.2f}")
open("results/stageC_summary.txt", "w").write("\n".join(out) + "\n")
