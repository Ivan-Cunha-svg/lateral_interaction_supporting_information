#!/usr/bin/env python3
"""Stages C and D of the article II simulations.
C (H5, entropic part of the interaction): omega(T) = omega_H - T omega_S with omega_H = 5 kJ/mol and omega_S = 0 or
  10 J/(mol K) (eps = omega/4 per pair). C-hom: homogeneous lattice, E0 = 40 kJ/mol, 16 coverages 0.02-0.6, L = 128.
  C-edge: edge k = 2 (Emax = 50, W = 22), random and l = 16, omega_S = 10 J/(mol K), two realizations, 16 coverages
  1e-3 - 0.5 (omega_S = 0 is stage B with omega/RT = 2). T = 300 K.
D (H6, the protocol of paper I on interacting systems): edge k = 2, topographies random, l = 1, l = 16, omega/RT = 1 and 2
  (at 300 K; eps_H fixed, eps_S = 0), isotherms at 282, 300, 318 K on the design of paper I (20 points log-spaced in
  pressure from theta ~ 1e-3 to 0.5; the dilute end is 1e-3 instead of 1e-4 to keep <N> >= 16 at L = 128), one realization.
  The noise of paper I is added afterwards (protocolD.py).
Usage: python3 stageCD.py C|D [ncores]"""
import sys, os
import numpy as np
from scipy.optimize import brentq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stageA as A, mf
from lattice_mc import R

T0 = 300.0; L = 128; NPROD = 60000
OMH = 5.0                                   # kJ/mol

def jobs_C():
    js = []
    for wS in (0.0, 0.010):
        for th in np.geomspace(0.02, 0.6, 16):
            b = (OMH - T0*wS)/(R*T0)          # omega/RT at 300 K
            x = np.log(th/(1 - th)) - b*th    # mean-field guess for the activity
            js.append(dict(id=f"C_hom_wS{wS}_th{th:.3e}", part="C", kind="hom", L=L, T=T0, epsH=OMH/4, epsS=wS/4,
                           omega_H=OMH, omega_S=wS, lnz=float(x - A.E0_HOM/(R*T0)), theta_target=float(th), nprod=NPROD))
    for topo in ("random", 16):
        for real in (0, 1):
            for th in np.geomspace(1e-3, 0.5, 16):
                wS = 0.010; w = OMH - T0*wS
                js.append(dict(id=f"C_k2_{topo}_r{real}_wS{wS}_th{th:.3e}", part="C", kind="edge", k=2, L=L, real=real, topo=topo,
                               T=T0, epsH=OMH/4, epsS=wS/4, omega_H=OMH, omega_S=wS, omega_RT=w/(R*T0),
                               lnz=A.lnz_edge(2, th, T0, omega=w), theta_target=float(th), nprod=NPROD))
    return js

D_SYS = [(w, topo) for w in (1.0, 2.0) for topo in ("random", 1, 16)]
D_TEMPS = (282.0, 300.0, 318.0)

def design_x(E, T, omega):
    """20 activities, linear in ln P, from the site-mean-field activity of theta = 1e-3 to that of theta = 0.5"""
    f = lambda x, t: mf.site_mf_at_x(E, x, T, omega)["theta"] - t
    lo = brentq(f, -60, 0, args=(1e-3,), xtol=1e-6); hi = brentq(f, -60, 0, args=(0.5,), xtol=1e-6)
    return np.linspace(lo, hi, 20)

def jobs_D():
    js = []
    for w, topo in D_SYS:
        E = A.surface("edge", L, 2, topo, 0); epsH = w*R*T0/4
        for T in D_TEMPS:
            for i, x in enumerate(design_x(E, T, 4*epsH)):
                js.append(dict(id=f"D_w{w}_{topo}_T{T:.0f}_i{i:02d}", part="D", kind="edge", k=2, L=L, real=0, topo=topo,
                               omega_RT=w, epsH=epsH, T=T, lnz=float(x), idx=i, nprod=NPROD))
    return js

if __name__ == "__main__":
    import time
    part = sys.argv[1]; nc = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    t = time.time()
    A.run_jobs(jobs_C() if part == "C" else jobs_D(), f"results/{part}.jsonl", nc)
    print(f"{part} done in {(time.time()-t)/3600:.2f} h", flush=True)
