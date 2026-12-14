#!/usr/bin/env python3
"""Stage D (H6): the protocol of paper I (protocol_paper1.py, unchanged copy of tail_scales/bench/protocol.py) applied
to the simulated isotherms of interacting systems, with the noise of paper I added to them.
Truth: E_iso = Emax = 50 kJ/mol (P0 constant), k = 2. Control: the same lattice without interaction (exact).
Data: results/D.jsonl (20 activities per isotherm, 282/300/318 K). Heat of the calorimetric route: the fluctuation heat at
300 K averaged over each dose. Configurations: isosteric and calorimetric routes, noise 'realistic' (1.5 % in n, 1 % in P,
sigma_Q = 0.5 kJ/mol) and 'low' (0.2 %, 0.1 %, 0.05 kJ/mol); 500 replicas each.
Writes results/stageD_summary.txt and results/stageD_runs.csv.gz."""
import sys, os, json, gzip, csv
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stageA as A
from lattice_mc import R, exact_independent
from protocol_paper1 import analyse
from scipy.optimize import brentq

EMAX, T0 = 50.0, 300.0; TEMPS = (282.0, 300.0, 318.0)
NOISE = {"realistic": (0.015, 0.010, 0.5), "low": (0.002, 0.001, 0.05)}
NREP = int(os.environ.get('NREP', 500)); SEED = 20261129

def systems():
    D = [json.loads(l) for l in open("results/D.jsonl")]
    out = {}
    for x in D:
        key = (x["omega_RT"], str(x["topo"]))
        out.setdefault(key, {}).setdefault(x["T"], []).append((x["idx"], x["lnz"], x["theta"], x["Q"]))
    S = {}
    for key, d in out.items():
        if len(d) == 3 and all(len(v) == 20 for v in d.values()):
            S[key] = {T: np.array(sorted(v))[:, 1:] for T, v in d.items()}      # columns lnz, theta, Q
    # control: no interaction, exact on the same lattice (random, realization 0; topography is irrelevant without interaction)
    E = A.surface("edge", 128, 2, "random", 0); ctrl = {}
    for T in TEMPS:
        f = lambda x, t: exact_independent(E, x, T)["theta"] - t
        xs = np.linspace(brentq(f, -60, 0, args=(1e-3,)), brentq(f, -60, 0, args=(0.5,)), 20)
        ctrl[T] = np.array([[x, exact_independent(E, x, T)["theta"], exact_independent(E, x, T)["Q"]] for x in xs])
    S[(0.0, "none")] = ctrl
    return S

def doses(arr):
    """exact heats of the doses at 300 K: Q (linear in ln theta) averaged over each dose; the first dose starts at zero"""
    th, Q = arr[:, 1], arr[:, 2]; out = []
    for i in range(len(th)):
        a = th[i-1] if i else 0.0; b = th[i]
        if i == 0: out.append(Q[0]); continue
        g = np.linspace(a, b, 60); out.append(np.mean(np.interp(np.log(g), np.log(th), Q)))
    return np.array(out)

def run():
    S = systems(); rows = []
    for key, d in sorted(S.items()):
        dz = doses(d[T0])
        for noise, (sn, sP, sQ) in NOISE.items():
            for route in ("iso", "cal"):
                for r in range(NREP):
                    rng = np.random.default_rng([SEED, int(10*key[0]), {'random': 0, '1': 1, '16': 16, 'none': 99}[key[1]], list(NOISE).index(noise), route == "cal", r])
                    data = {}
                    for T in TEMPS:
                        lnz, th = d[T][:, 0], d[T][:, 1]
                        data[T] = (np.exp(lnz + sP*rng.standard_normal(20)), th*np.exp(sn*rng.standard_normal(20)))
                    if route == "iso":
                        o = analyse(data, rng=rng)
                    else:
                        P, n = data[T0]; heat = (np.r_[0.0, n[:-1]], n, dz + sQ*rng.standard_normal(20), np.full(20, sQ))
                        o = analyse({T0: data[T0]}, rng=rng, heat=heat)
                    rows.append([key[0], key[1], noise, route, r, o["verdict"], o["Eiso"], o["k"], o["Lam"], o["tau_n"], o["npts"], o["dQdn"]])
    with gzip.open("results/stageD_runs.csv.gz", "wt", newline="") as f:
        w = csv.writer(f); w.writerow(["omega_RT", "topography", "noise", "route", "replica", "verdict", "Eiso", "k", "Lambda", "tau_n", "npts", "dQdn"]); w.writerows(rows)
    return rows

def summarize(rows):
    out = ["Stage D: protocol of paper I on simulated isotherms with lateral interactions (truth: E_iso = 50 kJ/mol, k = 2)",
           "  edge k = 2, Emax = 50, W = 22 kJ/mol; isotherms at 282/300/318 K, 20 points, theta 1e-3 - 0.5; 500 replicas per line",
           "  E_iso, k, Lambda: median [quartiles] over replicas with verdict 'end point' (all replicas if none)"]
    keys = sorted(set((r[0], r[1]) for r in rows), key=lambda k: (k[0], k[1]))
    for noise in NOISE:
        for route in ("iso", "cal"):
            out.append(f"\n  noise {noise}, route {'isosteric' if route == 'iso' else 'calorimetric'}")
            for key in keys:
                v = [r for r in rows if (r[0], r[1]) == key and r[2] == noise and r[3] == route]
                if not v: continue
                verd = {}
                for r in v: verd[r[5]] = verd.get(r[5], 0) + 1
                vs = ", ".join(f"{k_} {100*c/len(v):.0f}%" for k_, c in sorted(verd.items(), key=lambda kv: -kv[1]))
                sel = [r for r in v if r[5] == "end point"] or v
                q = lambda i: np.nanpercentile([r[i] for r in sel], [50, 25, 75])
                E, k, L = q(6), q(7), q(8)
                out.append(f"    omega/RT={key[0]:.0f} {key[1]:>6s}: E_iso {E[0]:.2f} [{E[1]:.2f}, {E[2]:.2f}]  k {k[0]:.2f} [{k[1]:.2f}, {k[2]:.2f}]  "
                           f"Lambda {L[0]:.1f}  | {vs}")
    open("results/stageD_summary.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))

if __name__ == "__main__":
    summarize(run())
