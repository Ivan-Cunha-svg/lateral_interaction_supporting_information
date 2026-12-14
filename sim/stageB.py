#!/usr/bin/env python3
"""Stage B of the article II simulations: lateral interactions beyond mean field (hypotheses H1-H4 of the plan).
Systems: edge k = 2 with omega/RT = -1, 0.5, 1, 2, 3; edges k = 1, 3 with omega/RT = 1, 2; three topographies each
(random, correlated l = 4, patchwise l = 16). L = 128, two realizations of the disorder, 16 activities chosen for
theta = 1e-3 ... 0.5 on the random surface, 2000 + 60000 sweeps per state point (stage A: s.e. of the residual of the
linear law ~0.02-0.1 kJ/mol). eps_S = 0. Output: results/B.jsonl, one state point per line (same format as stage A).
Usage: python3 stageB.py [ncores]"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stageA as A
from lattice_mc import R

T0 = 300.0; L = 128; NPROD = 60000; REALS = (0, 1)
THETAS = np.geomspace(1e-3, 0.5, 16)

def systems():
    out = [(2, w) for w in (-1.0, 0.5, 1.0, 2.0, 3.0)] + [(k, w) for k in (1, 3) for w in (1.0, 2.0)]
    return out

def jobs():
    js = []
    for k, w in systems():
        for topo in ("random", 4, 16):
            for real in REALS:
                for th in THETAS:
                    js.append(dict(id=f"B_k{k}_w{w}_{topo}_r{real}_th{th:.3e}", part="B", kind="edge", k=k, L=L, real=real,
                                   topo=topo, omega_RT=w, epsH=w*R*T0/4, T=T0, lnz=A.lnz_edge(k, th, T0, omega=w*R*T0),
                                   theta_target=float(th), nprod=NPROD))
    return js

if __name__ == "__main__":
    import time
    nc = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    t = time.time(); A.run_jobs(jobs(), "results/B.jsonl", nc)
    print(f"B done in {(time.time()-t)/3600:.2f} h", flush=True)

def jobs_l1():
    """Supplement: an intermediate topography, l = 1 (neighbour energies correlated ~0.8), for k = 2 and omega/RT = 1, 2, 3.
    Stage B showed that l = 4 already behaves as patchwise (neighbour correlation 0.98)."""
    js = []
    for w in (1.0, 2.0, 3.0):
        for real in REALS:
            for th in THETAS:
                js.append(dict(id=f"B_k2_w{w}_1_r{real}_th{th:.3e}", part="B", kind="edge", k=2, L=L, real=real, topo=1,
                               omega_RT=w, epsH=w*R*T0/4, T=T0, lnz=A.lnz_edge(2, th, T0, omega=w*R*T0),
                               theta_target=float(th), nprod=NPROD))
    return js
