#!/usr/bin/env python3
"""Design of the synthetic experiments and generation of noisy data, for the two routes to the heat.

Design (the same rule for every system): at each temperature the isotherm has N points, logarithmically spaced in pressure,
from P_lo to P_hi. P_hi is the pressure at which the exact loading is theta_hi = 0.5 N_s at that temperature. P_lo is the
pressure at which the exact loading is theta_lo = 1e-4 N_s, but not lower than P_hi/10^6 (six decades of pressure).
The three isotherms therefore cover the same range of loadings, each in its own range of pressures.
A truncated design starts instead at the loading where the exact local slope at the central temperature is m_cut.
Noise is multiplicative and log-normal, independent in n and P.

Calorimetric route: one isotherm, at the central temperature, with the same design. Each point is a dose, from the loading
of the preceding point (zero for the first) to its own; the heat of the dose is the exact isosteric heat averaged over the dose,
with an additive Gaussian error sigma_Q that does not depend on the size of the dose.
"""
import numpy as np

LEVELS = {            # name: (sigma_n, sigma_P, points per isotherm)
    "realistic": (0.015, 0.010, 20),
    "good":      (0.008, 0.005, 40),
    "ideal":     (0.002, 0.001, 60),
}
SIGMA_Q = {"realistic": 0.5, "good": 0.25, "ideal": 0.05}     # kJ/mol, calorimetric route
TEMPS = (282.0, 300.0, 318.0)
THETA_LO, THETA_HI, DECADES = 1e-4, 0.5, 6.0

def exact_design(system, npts, temps=TEMPS, m_cut=None, theta_lo=THETA_LO, theta_hi=THETA_HI, decades=DECADES):
    """{T: (lnP, theta)} without noise."""
    T0 = sorted(temps)[len(temps)//2]; th_lo = theta_lo
    if m_cut is not None:
        th_lo = max(theta_lo, float(system.theta(system.lnP_at_slope(m_cut, T0, theta_hi), T0)[0]))
    out = {}
    for T in temps:
        hi = system.lnP_at(theta_hi, T); lo = max(system.lnP_at(th_lo, T), hi - decades*np.log(10.0))
        lnP = np.linspace(lo, hi, npts); out[T] = (lnP, system.theta(lnP, T))
    return out

def noisy(exact, sigma_n, sigma_P, rng):
    """{T: (P, n)} with multiplicative noise; P is returned in increasing order."""
    data = {}
    for T, (lnP, th) in exact.items():
        P = np.exp(lnP + sigma_P*rng.standard_normal(len(lnP))); n = th*np.exp(sigma_n*rng.standard_normal(len(th)))
        data[T] = (P, n)                      # in the order of the doses; the spacing of the grid is much larger than the noise
    return data

def exact_doses(system, exact, T0):
    """exact heat of each dose of the central isotherm; the first dose starts at zero loading"""
    th = exact[T0][1]
    return np.array([system.dose_heat(th[i-1] if i else 0.0, th[i], T0) for i in range(len(th))])

def noisy_cal(exact, doses, T0, sigma_n, sigma_P, sigma_Q, rng, all_temps=False):
    """data {T: (P, n)} (only the central isotherm unless all_temps) and heat = (n_start, n_end, Q, sigma_Q) of the doses"""
    data = noisy(exact if all_temps else {T0: exact[T0]}, sigma_n, sigma_P, rng); P, n = data[T0]
    Q = doses + sigma_Q*rng.standard_normal(len(doses))
    return data, (np.r_[0.0, n[:-1]], n, Q, np.full(len(Q), sigma_Q))
