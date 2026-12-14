#!/usr/bin/env python3
"""Synthetic systems of the test bench and their exact isotherms.

The coverage is the adsorption integral with a Langmuir kernel,
    theta(P, T) = int F(P e^{E/RT} / P0) (-dG(E)),   F(y) = y/(1+y),
with a constant reference pressure P0 = 1 (so that Delta H_0 = 0 and E_max^iso = E_max) and N_s = 1.
The integral is computed by Gauss-Legendre quadrature in the variable s = -ln G, with E(s) the quantile function of the
distribution, so that -dG = e^{-s} ds; discrete spectra are sums. Energies in kJ/mol, positive for deeper sites.
"""
import numpy as np
from scipy import stats
from scipy.optimize import brentq
from scipy.special import expit            # Langmuir kernel in x = ln y: F = 1/(1+e^{-x})

R = 8.314462618e-3            # kJ/mol/K
_S_EDGES = np.array([0, 1e-6, 1e-4, 1e-2, 0.1, 0.3, 1, 2, 3, 5, 8, 12, 17, 23, 30, 40, 60.0])

def _nodes(quantile, npanel=48):
    xg, wg = np.polynomial.legendre.leggauss(npanel); E = []; w = []
    for a, b in zip(_S_EDGES[:-1], _S_EDGES[1:]):
        s = 0.5*(b - a)*xg + 0.5*(a + b); E.append(quantile(s)); w.append(0.5*(b - a)*wg*np.exp(-s))
    E = np.concatenate(E); w = np.concatenate(w)
    return np.clip(E, -1e3, 1e4), w/w.sum()

class System:
    """A distribution of site energies given by nodes E_i and weights w_i (sum 1)."""
    def __init__(self, key, label, cls, E, w, truth, params):
        self.key, self.label, self.cls = key, label, cls
        self.E, self.w = np.asarray(E, float), np.asarray(w, float)
        self.truth, self.params = truth, params      # truth: dict with Emax, k, xi (None where not defined)
    def theta(self, lnP, T):
        x = np.atleast_1d(lnP)[:, None] + self.E[None, :]/(R*T)
        return (expit(x)*self.w[None, :]).sum(axis=1)
    def heat(self, lnP, T):
        """exact isosteric heat on the activity scale: the mean of E weighted by F(1-F), from Q = -RT Y/m"""
        x = np.atleast_1d(lnP)[:, None] + self.E[None, :]/(R*T); g = expit(x)*expit(-x)*self.w[None, :]
        return (g*self.E[None, :]).sum(axis=1)/g.sum(axis=1)
    def dose_heat(self, th1, th2, T, nq=8):
        """exact isosteric heat averaged over a dose that takes the loading from th1 to th2"""
        xg, wg = np.polynomial.legendre.leggauss(nq)
        if th1 <= 0.0:                         # first dose: theta = th2 v^2 removes the singularity of the heat at zero loading
            v = 0.5*(xg + 1.0); return float((wg*v*self.heat(np.array([self.lnP_at(th2*t*t, T) for t in v]), T)).sum())
        th = 0.5*(th2 - th1)*xg + 0.5*(th1 + th2)
        return float((0.5*wg*self.heat(np.array([self.lnP_at(t, T) for t in th]), T)).sum())
    def lnP_at(self, theta, T):
        return brentq(lambda x: self.theta(x, T)[0] - theta, -5000.0, 100.0, xtol=1e-12)
    def slope(self, lnP, T, h=1e-4):
        return (np.log(self.theta(np.atleast_1d(lnP) + h, T)) - np.log(self.theta(np.atleast_1d(lnP) - h, T)))/(2*h)
    def lnP_at_slope(self, m, T, theta_hi=0.5):
        hi = self.lnP_at(theta_hi, T)
        return brentq(lambda x: self.slope(x, T)[0] - m, hi - 60.0, hi, xtol=1e-10)

def edge(key, label, k, Emax, W):
    return System(key, label, "Weibull", *_nodes(lambda s: Emax - W*np.exp(-s/k)), dict(Emax=Emax, k=k, xi=-1.0/k),
                  f"-G' = k (Emax-E)^(k-1)/W^k on [Emax-W, Emax]; k = {k}, Emax = {Emax}, W = {W}")
def beta_body(key, label, a, b, Emin, Emax):
    d = stats.beta(a, b)
    return System(key, label, "Weibull", *_nodes(lambda s: Emin + (Emax - Emin)*d.isf(np.exp(-s))), dict(Emax=Emax, k=b, xi=-1.0/b),
                  f"Beta({a}, {b}) density on [{Emin}, {Emax}]; edge exponent k = {b}, not a pure power")
def exponential(key, label, a, E1):
    return System(key, label, "Gumbel", *_nodes(lambda s: E1 + a*s), dict(Emax=None, k=None, xi=0.0),
                  f"G = exp[-(E-{E1})/{a}] for E >= {E1}")
def stretched(key, label, rho, E0):
    return System(key, label, "Gumbel", *_nodes(lambda s: E0*s**(1.0/rho)), dict(Emax=None, k=None, xi=0.0, rho=rho),
                  f"G = exp[-(E/{E0})^{rho}]")
def lognormal(key, label, median, sigma):
    d = stats.lognorm(sigma, scale=median)
    return System(key, label, "Gumbel", *_nodes(lambda s: d.isf(np.exp(-s))), dict(Emax=None, k=None, xi=0.0),
                  f"log-normal, median {median}, sigma(ln E) = {sigma}")
def gamma(key, label, shape, scale):
    d = stats.gamma(shape, scale=scale)
    return System(key, label, "Gumbel", *_nodes(lambda s: d.isf(np.exp(-s))), dict(Emax=None, k=None, xi=0.0),
                  f"gamma density, shape {shape}, scale {scale}")
def power_law(key, label, xi, E1):
    return System(key, label, "Frechet", *_nodes(lambda s: E1*np.exp(np.minimum(xi*s, 9.0))), dict(Emax=None, k=None, xi=xi),
                  f"G = (E/{E1})^(-1/{xi}) for E >= {E1}")
def gaussian(key, label, Ebar, sd):
    d = stats.norm(Ebar, sd)
    return System(key, label, "Gumbel", *_nodes(lambda s: d.isf(np.exp(-s))), dict(Emax=None, k=None, xi=0.0),
                  f"Gaussian, mean {Ebar}, standard deviation {sd}")
def discrete(key, label, energies, fractions):
    return System(key, label, "discrete", energies, fractions, dict(Emax=max(energies), k=None, xi=None),
                  "sites " + ", ".join(f"{e} ({100*f:.0f}%)" for e, f in zip(energies, fractions)))

def bench_systems():
    """The thirteen systems of the bench (Table 2 of the paper)."""
    return [
        edge("W1", "uniform, k = 1", 1, 45.0, 20.0),
        edge("W2", "edge, k = 2", 2, 50.0, 22.0),
        edge("W3", "edge, k = 3", 3, 55.0, 25.0),
        beta_body("W4", "Beta body, edge k = 2.5", 3.0, 2.5, 18.0, 48.0),
        exponential("G1", "exponential, a = 6", 6.0, 10.0),
        stretched("G2", "stretched, rho = 1.5", 1.5, 12.0),
        stretched("G3", "stretched, rho = 2", 2.0, 22.0),
        lognormal("G4", "log-normal", 20.0, 0.35),
        gamma("G5", "gamma", 4.0, 5.0),
        power_law("F1", "power law, xi = 0.5", 0.5, 12.0),
        discrete("H1", "single site, 35", [35.0], [1.0]),
        discrete("H2", "two sites, 45 and 30", [45.0, 30.0], [0.2, 0.8]),
        gaussian("H3", "narrow Gaussian, s = 1.5", 35.0, 1.5),
    ]

def extra_systems():
    """Stress controls outside the thirteen: tails for which the thermal test is not expected to be decisive."""
    return [
        gaussian("X1", "Gaussian, s = 3", 35.0, 3.0),
        gaussian("X2", "Gaussian, s = 4", 35.0, 4.0),
        gaussian("X3", "Gaussian, s = 6", 35.0, 6.0),
        stretched("X4", "stretched, rho = 3", 3.0, 32.0),
        stretched("X5", "stretched, rho = 4", 4.0, 38.0),
    ]

if __name__ == "__main__":
    # list of systems, and accuracy of the quadrature (48 against 96 nodes per panel) on the points of the full design
    import sys
    from design import exact_design
    base = bench_systems() + extra_systems()
    for s in base: print(f"{s.key} {s.label:28s} {s.cls:8s} {s.params}")
    me = sys.modules[__name__]; old = me._nodes; me._nodes = lambda q, npanel=96: old(q, npanel)
    fine = bench_systems() + extra_systems(); me._nodes = old
    print("quadrature check: largest relative change of theta on the design points (60 per isotherm, three temperatures) when the nodes are doubled")
    for s, s2 in zip(base, fine):
        if s.cls == "discrete": continue
        ex = exact_design(s, 60)
        print(f"  {s.key}: {max(np.abs(s2.theta(lnP, T)/th - 1).max() for T, (lnP, th) in ex.items()):.1e}")
