#!/usr/bin/env python3
"""Apparent affinity K_ap = (1 - m)/(m P): how much site-energy spread hides an attraction? (Online Resource 1, Section S2)

Scan of the width W of the edge (k = 2, Emax = 50 kJ/mol, 300 K, Langmuir kernel), in mean field, in the two limiting
topographies: large patches (Fowler-Guggenheim local isotherm) and random (Bragg-Williams). W = 0 is the homogeneous
lattice. Trend = least-squares slope of ln K_ap against theta in the window 0.05 <= theta <= 0.5.
c = omega/RT, with omega the interaction free energy per molecule at full coverage.
Usage: python3 width_scan.py > width_scan_output.txt   (numpy only; a few minutes)
"""
import numpy as np

R = 8.314462618e-3
T = 300.0
RT = R * T
EMAX = 50.0


def borda(k, W, nE=2001):
    if W == 0:
        return np.array([EMAX]), np.array([1.0])
    E = np.linspace(EMAX - W, EMAX, nE)
    g = (EMAX - E) ** (k - 1) if k != 1 else np.ones_like(E)
    w = g.copy()
    w[0] *= 0.5
    w[-1] *= 0.5
    return E, w / w.sum()


tl = np.concatenate([np.logspace(-14, -3, 400), np.linspace(1.001e-3, 1 - 1.001e-3, 6000), 1 - np.logspace(-3, -14, 400)])


def placas(k, W, c, lnz):
    E, w = borda(k, W)
    lny = np.log(tl / (1 - tl)) - c * tl
    Ft = tl * (1 - tl) / (1 - c * tl * (1 - tl))
    X = lnz[:, None] + E[None, :] / RT
    th = np.interp(X, lny, tl, left=0.0, right=1.0)
    F = np.interp(X, lny, Ft, left=0.0, right=0.0)
    theta = (th * w).sum(1)
    return theta, (F * w).sum(1) / theta


def aleatoria(k, W, c, lnz_out):
    E, w = borda(k, W)
    xs = np.linspace(lnz_out[0] - 4, lnz_out[-1] + 4, 8001)
    L = 1 / (1 + np.exp(-(xs[:, None] + E[None, :] / RT)))
    th0 = (L * w).sum(1)
    s = (L * (1 - L) * w).sum(1)
    lnz = xs - c * th0
    m = (s / th0) / (1 - c * s)
    return np.interp(lnz_out, lnz, th0), np.interp(lnz_out, lnz, m)


def tendencia(theta, m, lnz, lo=0.05, hi=0.5):
    """Slope of ln K_ap against theta in the window; nan if m >= 1 somewhere in the window."""
    tg = np.linspace(lo, hi, 91)
    mg = np.interp(tg, theta, m)
    zg = np.exp(np.interp(tg, theta, lnz))
    if (mg >= 1).any():
        return np.nan, mg.max()
    return np.polyfit(tg, np.log((1 - mg) / (mg * zg)), 1)[0], mg.max()


k = 2
Ws = np.arange(0, 9.01, 0.25)        # W in units of RT
print("Edge k = 2, 300 K. Trend = slope of ln K_ap against theta in 0.05 <= theta <= 0.5 (mean field).")
print("sigma_E = W/sqrt(18) (standard deviation of the site energies of the edge k = 2). c = omega/RT.\n")
for nome, fn in (("patchwise (local FG)", placas), ("random (BW)", aleatoria)):
    print(nome)
    print("  W/RT   sigma/RT | " + " | ".join(f"c = {c:.1f}: trend  m_max" for c in (0.0, 0.3, 0.5, 0.8)))
    res = {}
    for W in Ws:
        lnz = np.linspace(-EMAX / RT - 9, -(EMAX - W * RT) / RT + 7, 3201)
        linha = []
        for c in (0.0, 0.3, 0.5, 0.8):
            t, m = fn(k, W * RT, c, lnz)
            s, mm = tendencia(t, m, lnz)
            res[(W, c)] = s
            linha.append(f"        {s:+6.2f}  {mm:5.3f}")
        if W in (0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9):
            print(f"  {W:4.2f}   {W / np.sqrt(18):5.2f}    |" + " |".join(linha))
    for c in (0.3, 0.5, 0.8):
        s = np.array([res[(W, c)] for W in Ws])
        i = np.where((s[:-1] > 0) & (s[1:] <= 0))[0]
        if len(i):
            j = i[0]
            Wc = Ws[j] + (Ws[j + 1] - Ws[j]) * s[j] / (s[j] - s[j + 1])
            print(f"  c = {c:.1f}: the trend changes sign at W = {Wc:.2f} RT = {Wc * RT:.1f} kJ/mol "
                  f"(sigma_E = {Wc / np.sqrt(18):.2f} RT = {Wc * RT / np.sqrt(18):.2f} kJ/mol); RT*sqrt(c) = {np.sqrt(c):.2f} RT")
    print()
print("Homogeneous lattice, analytic FG: mean slope of ln K_ap between theta 0.05 and 0.5")
for c in (0.3, 0.5, 0.8):
    f = lambda t: c * t + np.log(1 - c * (1 - t))
    print(f"  c = {c:.1f}: {(f(0.5) - f(0.05)) / 0.45:+.3f}   (2c = {2 * c:.1f})")
print("\nExact threshold of m > 1 at the anchor, square lattice: zeta f > 1, f = exp(omega/(4RT)) - 1")
for c in (0.3, 0.5, 0.8, 0.89, 1.0):
    print(f"  omega/RT = {c:.2f}: zeta f = {4 * (np.exp(c / 4) - 1):.3f}  (mean field: {c:.2f})")
