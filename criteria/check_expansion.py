#!/usr/bin/env python3
"""Apparent affinity and heat at low coverage: site-energy spread against lateral attraction (mean field).

Checks of Section 2.5 and of Online Resource 1, Section S2.
Part 0. For independent Langmuir sites the apparent affinity does not rise with the pressure (random discrete
        spectra and the edges of the test bench of paper I).
Part 1. Leading-order expansion for a narrow distribution of site energies (standard deviation sigma, s = sigma/RT)
        and a weak mean-field interaction (c = omega/RT, c_H = omega_H/RT):
            ln K_ap(0) - ln<K>      =  s^2 - c
            d ln K_ap / d theta     =  2 (c - s^2)
            d (Q/RT) / d theta      =  c_H - 2 s^2
Part 2. The two readings of an interaction used for measured data, on surfaces that are not homogeneous: omega_H from
        the slope of the heat against the coverage and omega_G from the slope of ln[theta/(1 - theta)] - ln z against
        the coverage, both for 0.02 <= theta <= 0.5. With omega_S = 0 the true difference omega_H - omega_G is zero;
        the table gives the difference that a spread of site energies produces.
Gaussian distribution of site energies (stratified sample), Langmuir kernel, two limiting topographies:
random (each site sees the mean coverage) and patchwise (Fowler-Guggenheim local isotherm).
Needs numpy only. Run: python3 check_expansion.py > check_expansion_output.txt
"""
from statistics import NormalDist
import numpy as np

NS = 4001
U = np.array([NormalDist().inv_cdf((j + 0.5) / NS) for j in range(NS)])       # site energies in units of sigma


def patchwise(s, c, cH, lnz):
    """coverage, slope m and heat Q/RT (above the mean site energy) for independent patches with the FG isotherm"""
    X = lnz[:, None] + s * U[None, :]
    th = 1 / (1 + np.exp(-X))
    for _ in range(80):                                    # contraction for c < 4
        th = 1 / (1 + np.exp(-(X + c * th)))
    F = th * (1 - th) / (1 - c * th * (1 - th))
    theta = th.mean(1)
    m = F.mean(1) / theta
    Q = ((s * U[None, :] + cH * th) * F).sum(1) / F.sum(1)
    return theta, m, Q


def random(s, c, cH, lnz):
    """the same when every site sees the mean coverage"""
    theta = np.empty(len(lnz)); m = np.empty(len(lnz)); Q = np.empty(len(lnz))
    for i, x in enumerate(lnz):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if (1 / (1 + np.exp(-(x + s * U + c * mid)))).mean() > mid:
                lo = mid
            else:
                hi = mid
        t = 0.5 * (lo + hi)
        ti = 1 / (1 + np.exp(-(x + s * U + c * t)))
        F = ti * (1 - ti)
        m0 = F.mean() / t
        theta[i], m[i], Q[i] = t, m0 / (1 - c * t * m0), (s * U * F).sum() / F.sum() + cH * t
    return theta, m, Q


def slope(x, y):
    return np.polyfit(x, y, 1)


print("Part 0. Bound on the apparent affinity for independent Langmuir sites (Appendix A)")
rng = np.random.default_rng(20261203)
lnP = np.linspace(-25.0, 25.0, 2001)
worst_rise, cases = -np.inf, 0
def kap_exact(lnK, w):
    """ln K_ap = ln[(1 - m)/(m P)] from the exact sums of Eq. (A1), with u(1 - u) and u^2 written without cancellation"""
    x = lnP[:, None] + lnK[None, :]
    l1p = np.logaddexp(0.0, x)                             # ln(1 + K P)
    num = (w * np.exp(2 * x - 2 * l1p)).sum(1)             # sum of w u^2
    den = (w * np.exp(x - 2 * l1p)).sum(1)                 # sum of w u (1 - u)
    return np.log(num) - np.log(den) - lnP
for _ in range(300):                                       # random discrete spectra of up to five kinds of site
    nk = rng.integers(1, 6)
    lk = kap_exact(rng.uniform(-8.0, 8.0, nk), rng.dirichlet(np.ones(nk)))
    worst_rise = max(worst_rise, np.diff(lk).max()); cases += 1
RT300 = 8.314462618e-3 * 300.0
for k, Emax, W in ((1, 45.0, 20.0), (2, 50.0, 22.0), (3, 55.0, 25.0)):     # edges of the test bench of paper I
    E = Emax - W * ((np.arange(20000) + 0.5) / 20000) ** (1.0 / k)
    lk = kap_exact((E - Emax) / RT300, np.full(20000, 1 / 20000))
    worst_rise = max(worst_rise, np.diff(lk).max()); cases += 1
print(f"  {cases} spectra, 2001 pressures each: largest rise of ln K_ap between neighboring pressures = {worst_rise:.1e}")

print("\nPart 1. Leading order (fit for 0.002 <= theta <= 0.02; ln<K> = s^2/2 in these units)")
print("  topography   s     c    | ln K_ap(0) - ln<K>: num.  s^2 - c | d ln K_ap/d theta: num.  2(c - s^2) | d(Q/RT)/d theta: num.  c - 2 s^2")
lnz = np.linspace(-9.0, -3.0, 241)
for name, f in (("patchwise", patchwise), ("random", random)):
    for s, c in ((0.10, 0.00), (0.10, 0.05), (0.20, 0.10), (0.30, 0.05), (0.30, 0.20)):
        th, m, Q = f(s, c, c, lnz)
        j = (th >= 0.002) & (th <= 0.02)
        lk = np.log((1 - m[j]) / m[j]) - lnz[j]
        a = slope(th[j], lk); b = slope(th[j], Q[j])
        print(f"  {name:10s} {s:.2f}  {c:.2f}  |   {a[1] - s * s / 2:+.4f}   {s * s - c:+.4f}          |   {a[0]:+.3f}   {2 * (c - s * s):+.3f}             |   {b[0]:+.3f}   {c - 2 * s * s:+.3f}")

print("\nPart 2. The two readings for 0.02 <= theta <= 0.5, omega_S = 0 (true omega_H = omega_G = c RT); values in units of RT")
print("  topography   s     c    | omega_H read  omega_G read | difference  (leading order: -s^2) | trend of ln K_ap (n.a.: m > 1 in the window)")
lnz = np.linspace(-12.0, 8.0, 801)
worst, pattern, ncase = -9.0, 0, 0
for name, f in (("patchwise", patchwise), ("random", random)):
    for s in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
        for c in (0.0, 0.5, 1.0, 2.0, 3.0):
            th, m, Q = f(s, c, c, lnz)
            j = (th >= 0.02) & (th <= 0.5)
            oH = slope(th[j], Q[j])[0]
            oG = slope(th[j], np.log(th[j] / (1 - th[j])) - lnz[j])[0]
            tk = slope(th[j], np.log((1 - m[j]) / m[j]) - lnz[j])[0] if (m[j] < 1).all() else np.nan
            worst = max(worst, oH - oG); ncase += 1
            pattern += int(oH > 1e-9 and tk < -1e-9)
            print(f"  {name:10s} {s:.2f}  {c:.2f}  |   {oH:+7.3f}      {oG:+7.3f}    |  {oH - oG:+7.3f}     {-s * s:+.3f}           | " + ("   n.a." if np.isnan(tk) else f"{tk:+7.3f}"))
print(f"\n  largest difference omega_H - omega_G over the {ncase} cases: {worst:+.3f} RT")
print(f"  cases with a rising heat and a falling apparent affinity: {pattern} of {ncase}")
