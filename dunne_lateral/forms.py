#!/usr/bin/env python3
"""Dunne 1996 Part 2: which form of departure from the heat-slope line do the data prefer?
(1) m > 1 test: sigma_m from 400 noisy copies of each isotherm (1% in P, 1.5% in n, independent; noise of paper I).
(2) In the (a_rec, Q) plane, sigma_Q = 0.5 kJ/mol per dose and sigma_a = a*sigma_m/m:
    M0 line Q = E - k a;  MP line + patch step (QC complete-edge curve, article II eq stepfit; fp_lib.fit_branch);
    MR line + random term c*theta (article II eq global: c = omega_H - k*omega).
    Windows: theta <= 0.5 and all points. Output: chi2, parameters, and Akaike weights are not used (nested models:
    dchi2 of MP and MR against M0, one extra parameter each)."""
import sys, numpy as np
sys.path.insert(0, "../sim")
from fp_lib import R, fit_branch
from dunne_data import DATA, nsat
from survey import slope
rng = np.random.default_rng(1996)
KG = np.round(np.arange(0.2, 6.01, 0.1), 2); OG = np.round(np.arange(-10, 15.01, 0.25), 2); SQ = 0.5
def sig_m(P, n, N=400):
    M = [slope(np.log(P*(1+0.01*rng.standard_normal(len(P)))), np.log(n*(1+0.015*rng.standard_normal(len(n))))) for _ in range(N)]
    return np.std(M, axis=0)
def groups(keys, thmax):
    G = []; TH = []
    for key in keys:
        d = DATA[key]; T = key[2] + 273.15; P, n, Q = d.T; m = slope(np.log(P), np.log(n)); sm = sig_m(P, n)
        th = n/nsat(key[0], key[1]); s = ~np.isnan(Q) & (th <= thmax); a = R*T/m
        G.append((T, a[s], Q[s], a[s]*sm[s]/m[s], np.full(s.sum(), SQ))); TH.append(th[s])
    return G, TH
def fit_random(G, TH):
    best = None
    for k in KG:
        y = np.concatenate([g[2] for g in G]); a = np.concatenate([g[1] for g in G]); th = np.concatenate(TH)
        w = 1/np.concatenate([g[4]**2 + (k*g[3])**2 for g in G]); X = np.c_[np.ones_like(a), th]
        b = np.linalg.solve(X.T @ (X*w[:, None]), X.T @ (w*(y + k*a))); chi = np.sum(w*(y + k*a - X @ b)**2)
        if best is None or chi < best[0]: best = (chi, b[0], k, b[1])
    return best
SYS = {"CO2/NaX": [("CO2","NaX",31.4), ("CO2","NaX",32.8)], "SF6/NaX": [("SF6","NaX",31.6)], "C2H6/NaX": [("C2H6","NaX",32.4)],
       "CO2/Na-ZSM-5": [("CO2","Na-ZSM-5",24.1)], "SF6/Na-ZSM-5": [("SF6","Na-ZSM-5",22.2)], "C2H6/Na-ZSM-5": [("C2H6","Na-ZSM-5",22.6), ("C2H6","Na-ZSM-5",24.1)],
       "CH4/Na-ZSM-5": [("CH4","Na-ZSM-5",23.3)], "N2/Na-ZSM-5": [("N2","Na-ZSM-5",21.9)],
       "CO2/H-ZSM-5": [("CO2","H-ZSM-5",23.9), ("CO2","H-ZSM-5",22.5)], "SF6/H-ZSM-5": [("SF6","H-ZSM-5",21.7)], "C2H6/H-ZSM-5": [("C2H6","H-ZSM-5",21.3)]}
if __name__ == "__main__":
    out = ["(1) largest (m - 1)/sigma_m per isotherm (sigma_m from the noise of paper I)"]
    for key, d in DATA.items():
        P, n, Q = d.T; m = slope(np.log(P), np.log(n)); sm = sig_m(P, n); z = (m - 1)/sm; i = np.argmax(z)
        out.append("  %-22s m = %.3f +- %.3f at theta %.3f  (z = %+.1f)" % ("%s/%s %.1f" % key, m[i], sm[i], n[i]/nsat(key[0], key[1]), z[i]))
    out.append("\n(2) fits in the (a_rec, Q) plane; dchi2 = chi2(M0) - chi2(model), one extra parameter (3.84 = 95%)")
    for thmax in (0.5, 1.01):
        out.append("  window theta <= %s" % ("0.5" if thmax < 1 else "all"))
        for name, keys in SYS.items():
            G, TH = groups(keys, thmax); N = sum(len(g[1]) for g in G)
            if N < 5: continue
            prof, bp = fit_branch(G, KG, OG); c0 = prof[0.0]; br = fit_random(G, TH)
            out.append("    %-14s N=%2d | M0 chi2 %6.1f E %5.1f k %.1f | MP dchi2 %6.1f E %5.1f k %.1f omega_H %+5.2f | MR dchi2 %6.1f E %5.1f k %.1f c %+6.1f"
                       % (name, N, c0[0], c0[1], c0[2], c0[0]-bp[0], bp[1], bp[2], bp[3], c0[0]-br[0], br[1], br[2], br[3]))
            print(out[-1], flush=True)
    open("forms_output.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out[:22]))
