#!/usr/bin/env python3
"""Stage E of the simulations: the two readings of an interaction and the affinity and heat criteria on surfaces with a
narrow spread of site energies, beyond mean field (test of Eqs. 17 and 18 of the article).

Surfaces: Gaussian distribution of site depths (stratified sample), mean 40 kJ/mol, standard deviation
  sigma_E = 0.25, 0.5, 1.0 or 1.5 RT (T = 300 K); random topography (one realization) and depths correlated over
  l = 16 lattice spacings (two realizations); L = 128.
Interactions (omega = 4 eps per molecule at full coverage; omega_G = omega_H - T omega_S):
  set A, athermal (omega_S = 0): omega/RT = 1, 2, 3 for sigma_E/RT = 0.5, 1.0, 1.5      -> is a rising heat ever
                                                                                           found with a falling K_ap?
  set B, entropic: omega_H = 2.8 RT with omega_G = 0 and -0.36 RT, sigma_E/RT = 0.25, 0.5, 1.0
                   (the readings of SF6 on silicalite)                                   -> do the readings return
                                                                                           T omega_S - sigma_E^2/RT?
  set C, narrow, athermal: sigma_E = 0.25 RT, omega/RT = 0.5, 1, 2, 3                    -> leading-order expansion; the corner
                                                                                           where mean field gives a positive difference
  controls: omega = 0 for the four widths (random topography; exact values are stored)
16 coverages, log-spaced from 0.02 to 0.6 (as in stage C); 2000 + 30000 sweeps per point.
Usage: python3 stageE.py [ncores]      (writes results/E.jsonl; resumes if interrupted)"""
import sys, os, json, time, zlib
import numpy as np
from statistics import NormalDist
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lattice_mc import R, run_point, block_sums, est_blocks, tau_int, arrange, exact_independent

T0 = 300.0; RT = R*T0; L = 128; E0 = 40.0; NEQ = 2000; NPROD = 30000; B = 20
THETAS = np.geomspace(0.02, 0.6, 16)

def seed_of(*key):
    return zlib.crc32(repr(key).encode()) & 0x7fffffff

def gauss_energies(Ns, s):
    """stratified sample of a Gaussian distribution of depths, mean E0, standard deviation s RT, sorted ascending"""
    nd = NormalDist()
    return E0 + s*RT*np.array([nd.inv_cdf((j + 0.5)/Ns) for j in range(Ns)])

_cache = {}
def surface(s, topo, real):
    key = (s, str(topo), real)
    if key not in _cache:
        rng = np.random.default_rng(seed_of("surfaceE", s, L, str(topo), real))
        _cache[key] = arrange(gauss_energies(L*L, s), L, topo, rng)
    return _cache[key]

# ---- mean-field guess of the activity for a target coverage (reduced units: x = ln z + E0/RT, u = (E - E0)/RT)
_U = np.array([NormalDist().inv_cdf((j + 0.5)/2001) for j in range(2001)])
def mf_x(theta, s, c, topo):
    def cov(x):
        if topo == "random":
            lo, hi = 0.0, 1.0
            for _ in range(50):
                mid = 0.5*(lo + hi)
                if (1/(1 + np.exp(-(x + s*_U + c*mid)))).mean() > mid: lo = mid
                else: hi = mid
            return 0.5*(lo + hi)
        th = 1/(1 + np.exp(-(x + s*_U)))
        for _ in range(200): th = 1/(1 + np.exp(-(x + s*_U + c*th)))
        return th.mean()
    lo, hi = -30.0, 30.0
    for _ in range(60):
        mid = 0.5*(lo + hi)
        if cov(mid) < theta: lo = mid
        else: hi = mid
    return 0.5*(lo + hi)

def systems():
    """(set, sigma/RT, omega_H/RT, omega_G/RT)"""
    S = [("A", s, w, w) for s in (0.5, 1.0, 1.5) for w in (1.0, 2.0, 3.0)]
    S += [("B", s, 2.8, wG) for s in (0.25, 0.5, 1.0) for wG in (0.0, -0.36)]
    S += [("C", 0.25, w, w) for w in (0.5, 1.0, 2.0, 3.0)]
    return S

def jobs():
    js = []
    for s in (0.25, 0.5, 1.0, 1.5):
        for th in THETAS:
            js.append(dict(id=f"E_ctl_s{s}_th{th:.3e}", part="E", set="ctl", sig=s, topo="random", real=0, cH=0.0, cG=0.0,
                           epsH=0.0, epsS=0.0, T=T0, lnz=float(mf_x(th, s, 0.0, "random") - E0/RT), theta_target=float(th)))
    for name, s, cH, cG in systems():
        for topo in ("random", 16):
            for real in ((0,) if topo == "random" else (0, 1)):
                for th in THETAS:
                    js.append(dict(id=f"E_{name}_s{s}_cH{cH}_cG{cG}_{topo}_r{real}_th{th:.3e}", part="E", set=name, sig=s, topo=topo,
                                   real=real, cH=cH, cG=cG, epsH=cH*RT/4, epsS=(cH - cG)*R/4, T=T0,
                                   lnz=float(mf_x(th, s, cG, topo) - E0/RT), theta_target=float(th)))
    return js

def job(p):
    t0 = time.time()
    E = surface(p["sig"], p["topo"], p["real"])
    N, e = run_point(E, p["lnz"], p["T"], p["epsH"], p["epsS"], NEQ, NPROD, "empty",
                     seed_of("runE", tuple(sorted((a, str(b)) for a, b in p.items()))))
    blocks, mN, me = block_sums(N, e, B)
    out = dict(p); out.update(est_blocks(blocks, p["T"], mN, L*L))
    out["tau_int_N"] = float(tau_int(N)); out["blocks"] = blocks.tolist(); out["shiftN"] = float(mN); out["shiftE"] = float(me)
    if p["cH"] == 0.0 and p["cG"] == 0.0:
        out["exact"] = exact_independent(E, p["lnz"], p["T"])
    out["cpu_s"] = time.time() - t0
    return {a: (float(b) if isinstance(b, np.floating) else b) for a, b in out.items()}

if __name__ == "__main__":
    nc = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    fname = "results/E.jsonl"; done = set()
    if os.path.exists(fname):
        done = {json.loads(l)["id"] for l in open(fname)}
    J = jobs(); todo = [j for j in J if j["id"] not in done]
    print(f"{fname}: {len(J)} jobs, {len(todo)} to do", flush=True); t = time.time()
    with Pool(nc) as pool, open(fname, "a") as f:
        for i, r in enumerate(pool.imap_unordered(job, todo)):
            f.write(json.dumps(r) + "\n"); f.flush()
            if i % 20 == 0: print(f"  [{i+1}/{len(todo)}] {r['id']}  theta={r['theta']:.4g}  {r['cpu_s']:.0f}s  elapsed {(time.time()-t)/60:.0f} min", flush=True)
    print(f"E done in {(time.time()-t)/3600:.2f} h", flush=True)
