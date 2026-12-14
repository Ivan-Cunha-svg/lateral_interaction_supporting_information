#!/usr/bin/env python3
"""Stage D Monte Carlo (k = 2, Emax = 50, W = 22; 282/300/318 K; theta <= TH): fit of the heat-slope data with the line
plus the patch step: the QC patch curve, both branches, points matched in order of pressure (fp_lib.fit_order).
omega_H = 0 is the straight line, so dchi2 tests the step. First the MC values, then NREP noisy replicas (sigma_Q on Q,
relative sigma_m on m). Appends to results/fingerprints_summary.txt."""
import json, sys, numpy as np, pandas as pd
from fp_lib import R, fit_order as fit_branch
NREP = int(sys.argv[1]) if len(sys.argv) > 1 else 100
rows = [json.loads(l) for l in open("results/D.jsonl")]
D = pd.DataFrame([{k: r[k] for k in ("topo", "omega_RT", "T", "theta", "m", "m_se", "Q", "Q_se")} for r in rows]); D["topo"] = D.topo.astype(str)
KG = np.round(np.arange(1.2, 2.71, 0.05), 3); OG = np.round(np.arange(-3.0, 7.01, 0.25), 3); TH = 0.15
def groups_of(g, noise=None, rng=None):
    G = []
    for T, gg in g.groupby("T"):
        gg = gg.sort_values("theta"); m = gg.m.values.copy(); Q = gg.Q.values.copy()
        if noise is None: sm = gg.m_se.values/m; sQ = np.sqrt(gg.Q_se.values**2 + 0.05**2)      # 0.05 kJ/mol model floor
        else:
            m = m*(1 + noise[1]*rng.standard_normal(len(m))); Q = Q + noise[0]*rng.standard_normal(len(Q))
            sm = np.full(len(m), noise[1]); sQ = np.full(len(m), noise[0])
        a = R*T/m; G.append((T, a, Q, a*sm, sQ))
    return G
out = ["\nPART 4b  stage D: line + patch step (QC, both branches, points matched in order of pressure) in the (a_rec, Q) plane, theta <= %.2f; omega_H = 0 is the line" % TH,
       "  MC values (errors: MC standard errors + 0.05 kJ/mol floor) [line: chi2/n, E, k | step: chi2/n, E, k, omega_H; truth 50, 2, omega]"]
for (w, topo), g in D.groupby(["omega_RT", "topo"]):
    g = g[g.theta <= TH]; prof, b = fit_branch(groups_of(g), KG, OG); n = len(g); c0 = prof[0.0]
    out.append("  w=%g (%.2f kJ/mol) %-6s n=%d | line %6.1f E %.2f k %.2f | step %5.1f E %.2f k %.2f omega_H %+.1f" %
               (w, w*R*300, topo, n, c0[0]/n, c0[1], c0[2], b[0]/n, b[1], b[2], b[3])); print(out[-1], flush=True)
out.append("  noise test: median [quartiles] over %d replicas; dchi2 = chi2(line) - chi2(step); 95%% interval of omega_H from dchi2 = 3.84" % NREP)
for sQ, sm in ((0.5, 0.03), (0.2, 0.01)):
    out.append("  sigma_Q = %.1f kJ/mol, sigma_m/m = %.2f" % (sQ, sm))
    for (w, topo), g in D.groupby(["omega_RT", "topo"]):
        g = g[g.theta <= TH]; rng = np.random.default_rng([7, int(10*w), {"random": 0, "1": 1, "16": 16}[topo], int(10*sQ)]); res = []
        for r in range(NREP):
            prof, b = fit_branch(groups_of(g, (sQ, sm), rng), KG, OG); c0 = prof[0.0]
            ok = [o for o in prof if prof[o][0] - b[0] <= 3.84]
            res.append((b[1], b[2], b[3], c0[0] - b[0], c0[1], c0[2], min(ok), max(ok)))
        res = np.array(res); q = lambda j: "%.2f [%.2f, %.2f]" % tuple(np.percentile(res[:, j], [50, 25, 75]))
        out.append("    w=%g %-6s step: E %s k %s omega_H %s | dchi2 > 3.84 in %d%% (median %.0f) | omega_H interval median [%.1f, %.1f] | line: E %s k %s" %
                   (w, topo, q(0), q(1), q(2), 100*np.mean(res[:, 3] > 3.84), np.median(res[:, 3]), np.median(res[:, 6]), np.median(res[:, 7]), q(4), q(5)))
        print(out[-1], flush=True)
open("results/fingerprints_summary.txt", "a").write("\n".join(out) + "\n")
