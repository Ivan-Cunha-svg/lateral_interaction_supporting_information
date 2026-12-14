#!/usr/bin/env python3
"""Dunne Part 1 (silicalite): readings of the interaction between adsorbed molecules in the homogeneous mean-field
(Fowler-Guggenheim) model, theta/(1-theta) = K P exp(omega_G theta/RT), Q = E + omega_H theta.
(B) isotherms: ln K and omega_G free at each temperature; one capacity per apparatus (Table 5: calorimeter; Table 6:
    separate volumetric apparatus, another sample). Least squares in ln P, adsorption points. Only for SF6 and C2H6, whose
    isotherms approach saturation; for the other gases the capacity and omega_G are not separable.
(C) calorimetry: Q = E + s n (heat at mid-dose loading), omega_H(cal) = s Ns(calorimeter); entropy from the two readings
    on the same sample, omega_S = (omega_H - omega_G)/T; and from the volumetric pair, omega_S = -d omega_G/dT.
(D) heat-slope plane, no capacity: (a_rec, Q) fitted by the curve of lib1.curve (orthogonal distance; sigma_Q from the
    scatter of the heats about the line in n, sigma_a from the noise of paper I), and the capacity implied, n/theta(a_rec).
(E) all gases: straight line in the plane, Q = E + c (a_rec - RT), errors in both coordinates; c = omega_H/(RT - omega_G)
    at the anchor, the only combination that needs neither a capacity nor saturation.
Errors: (B) Jacobian with the residual variance; (C) least squares; (D), (E) bootstrap over the points (200), 16-84%."""
import numpy as np, sys
from scipy.optimize import least_squares
from lib1 import *
rng = np.random.default_rng(1996)
def iso(gas, table=None):
    """adsorption points of all isotherms of a gas (table = 6: only those of the separate volumetric apparatus)"""
    T = []; P = []; n = []; tb = []
    for g in blocks(gas, table):
        a = g[g.desorption == 0]; T += [a.T_C.iloc[0] + 273.15]*len(a); P += list(a.P_Torr); n += list(a.n_mmol_g); tb += [g.table.iloc[0]]*len(a)
    return np.array(T), np.array(P), np.array(n), np.array(tb)
def fitB(T, P, n, tb, common=False):
    key = np.round(T, 0)*10 + tb; ks = np.unique(key); idx = np.searchsorted(ks, key); ia = (tb == 6).astype(int)*(0 if common else 1)
    def f(p):
        th = np.clip(n/p[ia], 1e-9, 1 - 1e-9); return np.log(th/(1-th)) - p[2 + 2*idx] - p[3 + 2*idx]*th - np.log(P)
    lo = [n.max()*1.02]*2 if common else [n[tb == 5].max()*1.02, n[tb == 6].max()*1.02]
    r = least_squares(f, [lo[0]*1.2, lo[1]*1.2] + [np.log(n[0]/P[0]), 0.3]*len(ks), bounds=(lo + [-30, -20]*len(ks), [20, 20] + [10, 20]*len(ks)))
    J = r.jac; npar = len(r.x) - common; s2 = 2*r.cost/(len(r.fun) - npar)
    if common: J = np.delete(J, 1, axis=1)
    e = np.sqrt(np.diag(np.linalg.inv(J.T @ J)*s2))
    if common: e = np.insert(e, 1, e[0]); r.x[1] = r.x[0]
    return [(k//10, int(k % 10)) for k in ks], r.x, e, np.sqrt(s2)
def plane_res(p, a, Q, sa, sQ, RT):
    th, ac, Qc = curve(p[0], p[1], p[2], RT); d2 = ((a[:, None] - ac[None])/sa[:, None])**2 + ((Q[:, None] - Qc[None])/sQ)**2
    return np.sqrt(d2.min(1)), th[d2.argmin(1)]
def fitD(a, Q, sa, sQ, RT, p0):
    best = None
    for oG0 in (-2.0, 0.0, 1.0, 2.0):
        r = least_squares(lambda p: plane_res(p, a, Q, sa, sQ, RT)[0], [p0[0], p0[1], oG0], bounds=([0, -30, -30], [80, 40, 0.999*RT]), x_scale=[10, 1, 1], diff_step=1e-3)
        if best is None or r.cost < best.cost: best = r
    return best
def line_eiv(a, Q, sa, sQ, RT):
    """Q = E + c (a - RT) with errors in both coordinates (effective variance, iterated)"""
    c = 0.0
    for _ in range(30):
        w = 1/(sQ**2 + (c*sa)**2); X = np.c_[np.ones_like(a), a - RT]; b = np.linalg.solve(X.T @ (X*w[:, None]), X.T @ (w*Q)); c = b[1]
    return b
def calo(gas):
    C = [calor(g, rng) for g in blocks(gas, 5)]; nm = np.concatenate([c["nmid"] for c in C]); Q = np.concatenate([c["Q"] for c in C])
    a = np.concatenate([c["amid"] for c in C]); sa = np.concatenate([c["sa"] for c in C]); Tc = np.mean([c["T"] for c in C])
    c1, cov = np.polyfit(nm, Q, 1, cov=True); sQ = np.sqrt(np.sum((Q - np.polyval(c1, nm))**2)/(len(Q)-2))
    return dict(nm=nm, Q=Q, a=a, sa=sa, Tc=Tc, c1=c1, cov=cov, sQ=sQ)
COMMON = {"SF6": True, "C2H6": False}       # SF6: the calorimeter isotherm stops at n = 1.29 and does not fix a capacity of its own
def run_full(gas, out, nboot=200):
    T, P, n, tb = iso(gas); ks, x, e, sB = fitB(T, P, n, tb, COMMON[gas]); c = calo(gas); Tc = c["Tc"]; RT = R*Tc; c1, cov = c["c1"], c["cov"]
    out.append("%s  (calorimetry at %.1f K)" % (gas, Tc))
    og = {k: (x[3+2*i]*R*k[0], e[3+2*i]*R*k[0]) for i, k in enumerate(ks)}
    out.append("  (B) Ns = %.2f +- %.2f (calorimeter), %.2f +- %.2f (volumetric) mmol/g%s; omega_G: " % (x[0], e[0], x[1], e[1], " [one common capacity]" if COMMON[gas] else "")
               + "; ".join("%.0f K (T%d): %+.2f +- %.2f" % (k[0], k[1], *og[k]) for k in ks) + " kJ/mol; rms ln P %.3f" % sB)
    kc = [k for k in ks if k[1] == 5][0]; kv = sorted(k for k in ks if k[1] == 6); oH = c1[0]*x[0]; eH = np.hypot(np.sqrt(cov[0, 0])*x[0], c1[0]*e[0])
    out.append("  (C) calorimetry: E = %.2f +- %.2f; slope %+.2f +- %.2f kJ/mol per mmol/g; omega_H(cal) = %+.1f +- %.1f kJ/mol; sigma_Q = %.2f"
               % (c1[1], np.sqrt(cov[1, 1]), c1[0], np.sqrt(cov[0, 0]), oH, eH, c["sQ"]))
    out.append("      entropy, two readings on the calorimeter sample: omega_H - omega_G = %+.1f +- %.1f kJ/mol, omega_S = %+.0f +- %.0f J/mol/K; volumetric pair (%.0f, %.0f K): omega_S = %+.0f +- %.0f J/mol/K"
               % (oH - og[kc][0], np.hypot(eH, og[kc][1]), 1e3*(oH - og[kc][0])/Tc, 1e3*np.hypot(eH, og[kc][1])/Tc, kv[0][0], kv[-1][0],
                  -1e3*(og[kv[-1]][0] - og[kv[0]][0])/(kv[-1][0] - kv[0][0]), 1e3*np.hypot(og[kv[-1]][1], og[kv[0]][1])/(kv[-1][0] - kv[0][0])))
    g5 = [calor(g, rng) for g in blocks(gas, 5)]; nn = np.concatenate([g["n"] for g in g5]); mm = np.concatenate([g["m"] for g in g5]); j = np.argsort(abs(nn/x[0] - 0.5))[:4]; wH = oH/(R*Tc)
    out.append("      slope of the isotherm near half coverage (4 points, theta %.2f-%.2f): m = %.2f; Langmuir 0.50; mean field with omega_G = omega_H(cal): %s"
               % (nn[j].min()/x[0], nn[j].max()/x[0], mm[j].mean(), "%.2f" % (0.5/(1 - wH/4)) if wH < 4 else "condensation (omega_H > 4RT)"))
    a, Q, sa, sQ, nm = c["a"], c["Q"], c["sa"], c["sQ"], c["nm"]
    rD = fitD(a, Q, sa, sQ, RT, [c1[1], oH]); th = plane_res(rD.x, a, Q, sa, sQ, RT)[1]
    bs = np.array([fitD(a[j], Q[j], sa[j], sQ, RT, rD.x[:2]).x for j in (rng.integers(0, len(a), len(a)) for _ in range(nboot))])
    lo, hi = np.percentile(bs, [16, 84], axis=0); ok = th > 0.05; NsD = nm[ok]/th[ok]
    out.append("  (D) plane, no capacity (N=%d, a/RT %.2f-%.2f): E = %.2f [%.2f, %.2f]; omega_H = %+.1f [%+.1f, %+.1f]; omega_G = %+.2f [%+.2f, %+.2f] kJ/mol; chi2/N = %.2f; implied capacity: median %.2f [quartiles %.2f, %.2f] mmol/g"
               % (len(a), a.min()/RT, a.max()/RT, rD.x[0], lo[0], hi[0], rD.x[1], lo[1], hi[1], rD.x[2], lo[2], hi[2], 2*rD.cost/len(a), np.median(NsD), *np.percentile(NsD, [25, 75])))
    return dict(B=(ks, x, e), D=rD.x, calo=c)
def run_line(gas, out, nboot=200):
    c = calo(gas); RT = R*c["Tc"]; k = c["a"] <= 2*RT; a, Q, sa, sQ = c["a"][k], c["Q"][k], c["sa"][k], c["sQ"]; b = line_eiv(a, Q, sa, sQ, RT)
    bs = np.array([line_eiv(a[j], Q[j], sa[j], sQ, RT) for j in (rng.integers(0, len(a), len(a)) for _ in range(nboot))]); lo, hi = np.percentile(bs, [16, 84], axis=0)
    out.append("  %-5s %.1f K N=%2d a/RT %.2f-%.2f: E = %.2f [%.2f, %.2f] kJ/mol; c = %+.2f [%+.2f, %+.2f]; if omega_S = 0: omega = %+.2f [%+.2f, %+.2f] RT"
               % (gas, c["Tc"], len(a), a.min()/RT, a.max()/RT, b[0], lo[0], hi[0], b[1], lo[1], hi[1], b[1]/(1+b[1]), lo[1]/(1+lo[1]), hi[1]/(1+hi[1])))
    return b
if __name__ == "__main__":
    out = []
    for gas in ["SF6", "C2H6"]: run_full(gas, out); print("\n".join(out[-5:]), flush=True)
    out.append("(E) straight line in the plane, Q = E + c (a_rec - RT); doses with a_rec/RT <= 2")
    k0 = len(out) - 1
    for gas in ["Ar", "O2", "N2", "CH4", "CO2", "C2H6", "SF6"]: run_line(gas, out)
    print("\n".join(out[k0:]))
    open("fits1_output.txt", "w").write("\n".join(out) + "\n")
