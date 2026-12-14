#!/usr/bin/env python3
"""Stage A of the article II simulations: validation of the lattice GCMC engine and its estimators.
  A1  independent sites (omega = 0), edges k = 1, 2, 3: MC vs the exact result for the same quenched lattice, and the lattice
      vs the continuous distribution.
  A2  fluctuation heat vs Clausius-Clapeyron isosteres at 282, 300, 318 K (homogeneous lattice gas, eps/RT = 0.5; k = 2 random
      surface, omega/RT = 1).
  A3  homogeneous lattice gas (z = 4) at eps/RT = 0.5, 1.0, 1.5, 2.0: particle-hole symmetry, empty vs full starts, and the
      exact (Onsager-Yang) coexistence densities at eps/RT = 2.
  FS  finite size and disorder: k = 2, omega/RT = 0 and 2, three topographies, L = 64, 128, 256.
Every state point is appended to results/<part>.jsonl as soon as it is done (parameters, estimates, jackknife errors, the 20
block sums that rebuild them, autocorrelation times, and the exact independent-site values when omega = 0).
Usage: python3 stageA.py A1|A2|A3|FS [ncores]"""
import sys, os, json, time, zlib
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lattice_mc import R, run_point, block_sums, est_blocks, tau_int, edge_energies, arrange, exact_independent

T0 = 300.0; EMAX, WID = 50.0, 22.0; E0_HOM = 40.0
NEQ = 2000; B = 20

def seed_of(*key):
    return zlib.crc32(repr(key).encode()) & 0x7fffffff

def nprod_for(L):
    """~25 s of CPU per state point (0.33 ms per sweep at L = 128), at least 2e4 sweeps."""
    return max(20000, int(75000*(128.0/L)**2))

def surface(kind, L, k=None, topo="random", real=0):
    if kind == "hom":
        return np.full((L, L), E0_HOM)
    rng = np.random.default_rng(seed_of("surface", k, L, str(topo), real))
    return arrange(edge_energies(L*L, k, EMAX, WID), L, topo, rng)

def lnz_edge(k, theta, T, omega=0.0):
    """ln z giving coverage theta on the continuous edge at T, shifted by the mean-field term -omega theta/RT."""
    from edge_model import Edge
    from scipy.optimize import brentq
    s = Edge(k, EMAX, WID)
    x = brentq(lambda l: np.log(s.theta(np.array([l]), T)[0]) - np.log(theta), -80, 20, xtol=1e-10)
    return x - omega*theta/(R*T)

def job(p):
    t0 = time.time()
    E = surface(p["kind"], p["L"], p.get("k"), p.get("topo", "random"), p.get("real", 0))
    N, e = run_point(E, p["lnz"], p["T"], p.get("epsH", 0.0), p.get("epsS", 0.0), NEQ, p["nprod"], p.get("start", "empty"),
                     seed_of("run", tuple(sorted((a, str(b)) for a, b in p.items()))))
    blocks, mN, me = block_sums(N, e, B)
    out = dict(p); out.update(est_blocks(blocks, p["T"], mN, p["L"]**2))
    out["tau_int_N"] = float(tau_int(N)); out["tau_int_e"] = float(tau_int(e))
    out["blocks"] = blocks.tolist(); out["shiftN"] = float(mN); out["shiftE"] = float(me)
    if p.get("epsH", 0.0) == 0.0:
        out["exact"] = exact_independent(E, p["lnz"], p["T"])
    out["cpu_s"] = time.time() - t0
    return {a: (float(b) if isinstance(b, np.floating) else b) for a, b in out.items()}

def run_jobs(jobs, fname, ncores):
    done = set()
    if os.path.exists(fname):
        for line in open(fname):
            done.add(json.loads(line)["id"])
    todo = [j for j in jobs if j["id"] not in done]
    print(f"{fname}: {len(jobs)} jobs, {len(todo)} to do", flush=True)
    res = []
    with Pool(ncores) as pool, open(fname, "a") as f:
        for i, r in enumerate(pool.imap_unordered(job, todo)):
            f.write(json.dumps(r) + "\n"); f.flush(); res.append(r)
            print(f"  [{i+1}/{len(todo)}] {r['id']}  theta={r['theta']:.4g}  {r['cpu_s']:.0f}s", flush=True)
    return [json.loads(l) for l in open(fname)]

def size_for(theta, Lmin=64):
    L = Lmin
    while theta*L*L < 200: L *= 2
    return L

# ---------------------------------------------------------------- parts
def part_A1():
    jobs = []
    for k in (1, 2, 3):
        for th in np.geomspace(1e-3, 0.5, 25):
            L = size_for(th)
            jobs.append(dict(id=f"A1_k{k}_th{th:.3e}", part="A1", kind="edge", k=k, L=L, T=T0, lnz=lnz_edge(k, th, T0),
                             theta_target=th, nprod=nprod_for(L)))
    return jobs

def part_A3():
    jobs = []
    for b in (0.5, 1.0, 1.5, 2.0):
        x0 = -2.0*b
        deltas = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0) if b < 2 else (0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
        for dl in sorted(set(deltas) | {-d for d in deltas}):
            for start in ("empty", "full"):
                x = x0 + dl
                jobs.append(dict(id=f"A3_b{b}_d{dl:+.2f}_{start}", part="A3", kind="hom", L=128, T=T0, epsH=b*R*T0,
                                 beta_eps=b, x=x, delta=dl, lnz=x - E0_HOM/(R*T0), start=start, nprod=nprod_for(128)))
    return jobs

def A2_systems():
    return [dict(sys="hom05", kind="hom", epsH=0.5*R*T0, targets=(0.05, 0.1, 0.2, 0.3, 0.4)),
            dict(sys="k2w1", kind="edge", k=2, epsH=0.25*R*T0, targets=(0.02, 0.05, 0.1, 0.2, 0.3, 0.4))]

def part_A2(ncores):
    from scipy.optimize import brentq
    fname = "results/A2.jsonl"; Ts = (282.0, 300.0, 318.0)
    # pass 1: 300 K at a mean-field guess
    jobs = []
    for s in A2_systems():
        for th in s["targets"]:
            if s["kind"] == "hom":
                b = s["epsH"]/(R*T0); x = np.log(th/(1 - th)) - 4*b*th; lnz = x - E0_HOM/(R*T0)
            else:
                lnz = lnz_edge(2, th, T0, omega=4*s["epsH"])
            jobs.append(dict(id=f"A2_{s['sys']}_th{th}_p1_T300", part="A2", pass_=1, sys=s["sys"], kind=s["kind"], k=s.get("k"),
                             epsH=s["epsH"], L=128, T=T0, lnz=float(lnz), theta_target=th, nprod=nprod_for(128)))
    res = {r["id"]: r for r in run_jobs(jobs, fname, ncores)}
    # pass 2: all three temperatures at ln z corrected to the target coverage, extrapolated along the isostere
    jobs2 = []
    for j in jobs:
        r = res[j["id"]]; th = j["theta_target"]
        lnz300 = r["lnz"] + np.log(th/r["theta"])/r["m"]
        for T in Ts:
            lnz = lnz300 - (r["Q"]/R)*(1.0/T - 1.0/T0)
            jobs2.append(dict(id=f"A2_{j['sys']}_th{th}_p2_T{T:.0f}", part="A2", pass_=2, sys=j["sys"], kind=j["kind"], k=j["k"],
                              epsH=j["epsH"], L=128, T=T, lnz=float(lnz), theta_target=th, nprod=nprod_for(128)))
    return run_jobs(jobs + jobs2, fname, ncores)

def part_FS():
    jobs = []; reals = {64: 4, 128: 2, 256: 1}
    for w in (0.0, 2.0):
        for topo in (("random",) if w == 0 else ("random", 4, 16)):
            for L in (64, 128, 256):
                for real in range(reals[L]):
                    for th in (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
                        eps = w*R*T0/4
                        jobs.append(dict(id=f"FS_w{w}_{topo}_L{L}_r{real}_th{th}", part="FS", kind="edge", k=2, L=L, real=real,
                                         topo=topo, omega_RT=w, epsH=eps, T=T0, lnz=lnz_edge(2, th, T0, omega=w*R*T0),
                                         theta_target=th, nprod=nprod_for(L)))
    return jobs

if __name__ == "__main__":
    part = sys.argv[1]; nc = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    t = time.time()
    if part == "A2":
        part_A2(nc)
    else:
        run_jobs({"A1": part_A1, "A3": part_A3, "FS": part_FS}[part](), f"results/{part}.jsonl", nc)
    print(f"{part} done in {(time.time()-t)/60:.1f} min", flush=True)
