#!/usr/bin/env python3
"""Which is the more robust number: the end point E_max of the protocol of paper I, the Henry heat read on its line at
the anchor (E_max - k RT), or the zero-coverage heat as usually reported (first-dose heat; linear extrapolation of the
first five doses in the loading)? Simulated calorimetry at 300 K on the lattice gas of article II (edge k = 2,
Emax = 50, W = 22 kJ/mol; stage D data), with and without lateral interactions, noise of paper I (1.5% in n, 1% in P,
0.5 kJ/mol per dose), for experiments whose lowest loading is theta_min of about 0.001, 0.006, 0.035 or 0.1 (the lowest
points of the design are dropped; the first dose then runs from zero to theta_min and its heat is the mean over it).
Truth: E_max = 50; Henry heat = Boltzmann average of the site energies of the lattice (interactions do not change it).
NREP replicas per case; median [quartiles]; the protocol numbers only over the replicas with the verdict 'end point'."""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim"))
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim"))
import stageA as A
from lattice_mc import R, exact_independent
from protocol_paper1 import analyse
from protocolD import systems, doses, T0, NOISE
NREP = int(sys.argv[1]) if len(sys.argv) > 1 else 200
sn, sP, sQ = NOISE["realistic"]; RT = R*T0
E = A.surface("edge", 128, 2, "random", 0); QH = exact_independent(E, -40.0, T0)["Q"]
out = ["true E_max = 50.00, true Henry heat = %.2f kJ/mol (E_max - 2RT = %.2f)" % (QH, 50 - 2*RT)]
S = systems(); res = {}
for key in sorted(S):
    arr = S[key][T0]; lnz, th, Q = arr.T; dz = doses(arr)
    for j in (0, 4, 8, 11):
        q1 = np.sum(dz[:j+1]*np.diff(np.r_[0, th[:j+1]]))/th[j]; dq = np.r_[q1, dz[j+1:]]; n0 = np.r_[0.0, th[j:-1]]; n1 = th[j:]
        est = []
        for r in range(NREP):
            rng = np.random.default_rng([2026, int(10*key[0]), {'random': 0, '1': 1, '16': 16, 'none': 99}[key[1]], j, r])
            P = np.exp(lnz[j:] + sP*rng.standard_normal(len(n1))); n = n1*np.exp(sn*rng.standard_normal(len(n1))); q = dq + sQ*rng.standard_normal(len(dq))
            ns = np.r_[0.0, n[:-1]]; o = analyse({T0: (P, n)}, rng=rng, heat=(ns, n, q, np.full(len(q), sQ)))
            c = np.polyfit(0.5*(ns + n)[:5], q[:5], 1)
            est.append([o["Eiso"] if o["verdict"] == "end point" else np.nan, o["k"] if o["verdict"] == "end point" else np.nan, q[0], c[1]])
        est = np.array(est); ok = ~np.isnan(est[:, 0]); anchor = est[:, 0] - est[:, 1]*RT
        f = lambda v, t: "%+.2f [%+.2f, %+.2f]" % tuple(np.nanpercentile(v, [50, 25, 75]) - t)
        res[(key, j)] = [np.nanmedian(est[:, 0]) - 50, np.nanmedian(anchor) - QH, np.median(est[:, 2]) - QH, np.median(est[:, 3]) - QH,
                         np.subtract(*np.nanpercentile(est[:, 0], [75, 25])), np.subtract(*np.nanpercentile(anchor, [75, 25]))]
        out.append("omega/RT=%g %-6s theta_min %.3f (%2d points): end point %3d%% | E_max %s | k %.2f | anchor E-kRT %s | first dose %s | 5-dose extrapolation %s"
                   % (key[0], key[1], th[j], len(n1), 100*ok.mean(), f(est[:, 0], 50), np.nanmedian(est[:, 1]), f(anchor, QH), f(est[:, 2], QH), f(est[:, 3], QH)))
        print(out[-1], flush=True)
M = np.array(list(res.values())); names = ["E_max (protocol)", "anchor E - kRT", "first dose", "5-dose extrapolation"]
out.append("\nsummary over the %d cases (errors of the medians, kJ/mol): mean, range (max - min), rms" % len(M))
for i, nm in enumerate(names):
    v = M[:, i][~np.isnan(M[:, i])]; out.append("  %-22s mean %+.2f  range %.2f  rms %.2f" % (nm, v.mean(), v.max() - v.min(), np.sqrt(np.mean(v**2))))
out.append("  statistical spread (median interquartile range over the cases): E_max %.2f, anchor %.2f kJ/mol" % (np.nanmedian(M[:, 4]), np.nanmedian(M[:, 5])))
ctrl = np.array([v for (k, j), v in res.items() if k[1] == "none"])
out.append("  no interaction only (4 designs): range of E_max %.2f, anchor %.2f, first dose %.2f, 5-dose extrapolation %.2f" % tuple(np.nanmax(ctrl[:, i]) - np.nanmin(ctrl[:, i]) for i in range(4)))
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "henry_vs_emax_output.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out[-8:]))
