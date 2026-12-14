#!/usr/bin/env python3
"""Mean-field predictions for the lattice gas on a given quenched lattice (article II, eqs global and local).
Both are computed on the same site energies as the simulation, so the finite-width and finite-sample corrections cancel.
  random (Bragg-Williams, global): each molecule sees the mean coverage: theta = theta0(x + beta*omega*theta)
  patchwise (Fowler-Guggenheim, local): each site sees its own coverage: theta_i = L(x + beta*E_i + beta*omega*theta_i)
eps_S = 0 here (omega_H = omega). Energies in kJ/mol; x = ln z."""
import numpy as np
from scipy.optimize import brentq
from lattice_mc import R

def _indep(E, xp, beta):
    p = 0.5*(1 + np.tanh(0.5*(xp + beta*E)))
    v = p*(1 - p)
    return p.mean(), v.sum(), (v*E).sum(), p.sum()

def random_mf_at_theta(E, theta, T, omega, omega_H=None):
    """Random-topography mean field, parametrized by the coverage: returns Q, m, residual pieces.
    omega: interaction free energy at T (enters the isotherm); omega_H: its enthalpic part (enters the heat), default omega."""
    beta = 1.0/(R*T); E = E.ravel(); omega_H = omega if omega_H is None else omega_H
    f = lambda xp: _indep(E, xp, beta)[0] - theta
    xp = brentq(f, -60 - beta*E.max(), 20, xtol=1e-12)
    th, vs, ves, Ns = _indep(E, xp, beta)
    m0 = vs/Ns; Q0 = ves/vs
    m = m0/(1 - beta*omega*theta*m0)
    return dict(Q=Q0 + omega_H*theta, m=m, x=xp - beta*omega*theta, m0=m0, Q0=Q0)

def patch_mf_at_x(E, x, T, omega, omega_H=None):
    """Local (Fowler-Guggenheim) mean field at activity x: per-site self-consistency, unique for beta*omega < 4."""
    beta = 1.0/(R*T); E = E.ravel(); bw = beta*omega; omega_H = omega if omega_H is None else omega_H
    lo = np.zeros_like(E); hi = np.ones_like(E)
    for _ in range(60):                       # bisection on g(t) = t - L(x + beta E + bw t), increasing in t for bw < 4
        t = 0.5*(lo + hi)
        g = t - 0.5*(1 + np.tanh(0.5*(x + beta*E + bw*t)))
        lo = np.where(g < 0, t, lo); hi = np.where(g >= 0, t, hi)
    t = 0.5*(lo + hi); s = t*(1 - t); st = s/(1 - bw*s)
    return dict(theta=t.mean(), m=st.sum()/t.sum(), Q=(st*(E + omega_H*t)).sum()/st.sum())

def patch_mf_curve(E, T, omega, k, Emax, xs):
    out = np.array([[d["theta"], d["Q"] + k*R*T/d["m"] - Emax] for d in (patch_mf_at_x(E, x, T, omega) for x in xs)])
    return out[:, 0], out[:, 1]

# ---------------------------------------------------------------- site-by-site mean field (any topography)
def _nb(t):
    return np.roll(t, 1, 0) + np.roll(t, -1, 0) + np.roll(t, 1, 1) + np.roll(t, -1, 1)

def site_mf_at_x(E, x, T, omega, theta0=None, tol=1e-12, itmax=5000, omega_H=None):
    """Site-by-site (inhomogeneous) mean field on the actual lattice: each site sees the mean occupation of its four
    actual neighbours, theta_i = L(x + beta E_i + beta eps sum_{j in nb(i)} theta_j), eps = omega/4, solved
    self-consistently (a contraction for omega < 4RT). It reduces to the random form (eq global) when neighbour energies
    are uncorrelated and to the local form (eq local) when they are equal. E: (L, L) array. Returns theta, m, Q and
    the converged field (for warm starts)."""
    beta = 1.0/(R*T); eps = omega/4.0; be = beta*eps; epsH = (omega if omega_H is None else omega_H)/4.0
    t = np.full(E.shape, 1e-6) if theta0 is None else theta0.copy()
    for it in range(itmax):
        tn = 0.5*(1 + np.tanh(0.5*(x + beta*E + be*_nb(t))))
        if np.max(np.abs(tn - t)) < tol: t = tn; break
        t = tn
    s = t*(1 - t)
    def solve(b):                                   # v = s*b + be*s*A v (same contraction)
        v = s*b
        for it in range(itmax):
            vn = s*b + be*s*_nb(v)
            if np.max(np.abs(vn - v)) < tol*max(1.0, np.max(np.abs(vn))): return vn
            v = vn
        return v
    vx = solve(np.ones_like(E)); vb = solve(E + epsH*_nb(t))
    return dict(theta=t.mean(), m=vx.sum()/t.sum(), Q=vb.sum()/vx.sum(), field=t)

def site_mf_curve(E, T, omega, k, Emax, xs):
    """theta(x) and the residual r(x) of the linear law along an increasing grid of x, with warm starts."""
    th, rr = [], []; t0 = None
    for x in xs:
        d = site_mf_at_x(E, x, T, omega, t0); t0 = d["field"]
        th.append(d["theta"]); rr.append(d["Q"] + k*R*T/d["m"] - Emax)
    return np.array(th), np.array(rr)
