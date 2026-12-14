#!/usr/bin/env python3
"""Null test of the Scatchard-curvature statistic and model-free significance from replication.
(a) Synthetic isotherms of independent sites on the pressure grid of C2H6/silicalite at 23.0 C (window 0.30-1.76 mmol/g):
    one Langmuir site and two Langmuir sites; noise 1 % in P and 1.5 % in n; distribution of c2/sigma.
(b) t-test on the five trends and on the five curvatures of C2H6 on silicalite (no noise model).
(c) exact isotherms of random spectra of independent sites: the curvature is never negative.
Online Resource 1, Section S7. Usage: python3 robustness_null.py > robustness_null_output.txt"""
import numpy as np, math
rng = np.random.default_rng(7)
P = np.array([1.09,1.8,2.54,3.53,5.59,7.83,11.31,15.02,19.08,24.57,31.18,38.93,45.89,55.95,67.41,81.5,97.8,117.29,140.12,168.05,199.64,229.95,235.04,269.01,311.43,355.45,402.98])
def c2(p, q):
    y = q/p; return np.polyfit(q, y/y.mean(), 2)[0]
def test(nfun, label, nrep=2000, ncopy=400):
    n0 = nfun(P); w = (n0 >= 0.30) & (n0 <= 1.76); z = []
    for _ in range(nrep):
        p = P*np.exp(0.01*rng.standard_normal(len(P))); q = n0*np.exp(0.015*rng.standard_normal(len(P)))
        c = c2(p[w], q[w])
        cr = [c2((p*np.exp(0.01*rng.standard_normal(len(P))))[w], (q*np.exp(0.015*rng.standard_normal(len(P))))[w]) for _ in range(ncopy)]
        z.append(c/np.std(cr))
    z = np.array(z)
    print(f"{label}: exact c2 = {c2(P[w], n0[w]):+.4f}; z mean {z.mean():+.2f}, sd {z.std():.2f}; fraction with z < -2: {np.mean(z < -2):.4f}; z < -3: {np.mean(z < -3):.4f}")
test(lambda p: 2.0*0.0195*p/(1 + 0.0195*p), "one Langmuir site (Ns = 2.0 mmol/g, K = 0.0195/Torr)")
test(lambda p: 1.0*0.05*p/(1 + 0.05*p) + 1.0*0.008*p/(1 + 0.008*p), "two Langmuir sites (K = 0.05 and 0.008/Torr)")
def tt(v, label):
    v = np.array(v); m, s = v.mean(), v.std(ddof=1); t = m/(s/math.sqrt(len(v)))
    from scipy import stats
    print(f"{label}: mean {m:+.3f}, sd {s:.3f}, t = {t:+.1f} ({len(v)-1} d.o.f.), two-sided p = {2*stats.t.sf(abs(t), len(v)-1):.1e}")
tt([0.277, 0.268, 0.338, 0.161, 0.235], "trend of ln K_ap, C2H6 on silicalite (five isotherms)")
tt([-0.122, -0.177, -0.128, -0.204, -0.145], "Scatchard curvature c2, C2H6 on silicalite (five isotherms)")
tt([-0.886, -0.289, -0.851], "trend of ln K_ap, SF6 on silicalite (three isotherms)")
tt([0.504, 0.176, 0.471], "Scatchard curvature c2, SF6 on silicalite (three isotherms)")
# (c) exact isotherms of 300 random discrete spectra of up to five kinds of independent Langmuir sites:
#     the quadratic coefficient of n/P against n is never negative, on random windows and random grids
r2 = np.random.default_rng(11); worst = np.inf
for _ in range(300):
    ns = r2.integers(1, 6); K = 10**r2.uniform(-3, 0, ns); w = r2.dirichlet(np.ones(ns))
    for _ in range(20):
        lo = 10**r2.uniform(-1, 2); p = np.sort(lo*10**r2.uniform(0, 2, r2.integers(6, 20)))
        n = (w*K*p[:, None]/(1 + K*p[:, None])).sum(1)
        worst = min(worst, c2(p, n)*(n.max() - n.min())**2)
print(f"300 random spectra x 20 random windows: smallest c2 x (range of n)^2 = {worst:+.2e} (never negative beyond rounding)")
