#!/usr/bin/env python3
"""How the straight line of the heat-slope plot fails (article II): residual r = Q_z + k a_rec - Emax against a_rec.
Part 1 exact complete-edge curves and asymptotics; Part 2 dilute limit beyond mean field (quasi-chemical check);
Part 3 stage B Monte Carlo (Part 3b: fingerprints_activity.py; Part 4: fingerprints_fit.py). Writes results/fingerprints_summary.txt
and results/fingerprints_curves.npz."""
import json, numpy as np, pandas as pd
from math import gamma
from fp_lib import R, local_curve, random_curve
OUT = []
def say(s=""): print(s, flush=True); OUT.append(s)
T0 = 300.0; WRT = 22/(R*T0)

say("PART 1  complete edge (exact quadrature)")
say("  patch form, FG local isotherm: (i) dilute ratio [r/omega_H]/[(a/RT - 1)/(1 - w)] at x = -10, -8")
for k in (1, 2, 3):
    say("    k=%d  " % k + "   ".join("w=%.1f: %.4f %.4f" % (w, *(lambda A, L: L/((A - 1)/(1 - w)))(*local_curve(k, w, [-10.0, -8.0])))
                                 for w in (0.5, 1.5, 2.0, 3.0)))
say("  (ii) condensation: r/omega_H against 1/2 - (k-1)(1-w/6)/(2k a/RT)  [a/RT = 5, 10, 15; k = 2]")
for k in (2,):
    for w in (0.5, 2.0, 3.0):
        A, L = local_curve(k, w, np.linspace(-5, 65, 300)); aa = np.array([5, 10, 15])
        say("    k=%d w=%.1f  %s   pred %s" % (k, w, " ".join("%.4f" % g for g in np.interp(aa, A, L)),
                                           " ".join("%.4f" % (0.5 - (k - 1)*(1 - w/6)/(2*k*a)) for a in aa)))
say("  (iii) step height for any local isotherm: r(a -> inf) = int_0^1 q dtheta = omega_H/2 (QC check, k=2, a/RT=15):")
for w in (1.0, 2.0, 3.0):
    A, L = local_curve(2, w, np.linspace(10, 65, 100), "qc"); say("    w=%.0f: r/omega_H = %.4f (FG 1/a law %.4f)" % (w, np.interp(15, A, L), 0.5 - (1 - w/6)/(4*15)))
say("  (iv) half-height a/RT (r = omega_H/4): FG | QC")
for k in (1, 2, 3):
    s = []
    for w in (-1.0, 0.5, 1.0, 2.0, 3.0):
        hh = []
        for kind in ("mf", "qc"):
            A, L = local_curve(k, w, np.linspace(-14, 40, 600), kind); hh.append(A[np.argmax(L > 0.25)])
        s.append("w=%+.1f: %.2f|%.2f" % (w, *hh))
    say("    k=%d  " % k + "  ".join(s))
say("  random form (W/RT = %.2f): theta/(a/RT - 1) at x = -14 against lam/(1 - lam w), lam = Gamma(k+1)(2RT/W)^k" % WRT)
for k in (1, 2, 3):
    lam = gamma(k + 1)*(2/WRT)**k
    say("    k=%d lam=%.4f  " % (k, lam) + "   ".join("w=%.0f: %.4f vs %.4f" % (w, *(lambda A, TH: (TH[0]/(A[0] - 1), lam/(1 - lam*w)))(*random_curve(k, w, WRT, [-14.0])))
                                                   for w in (1.0, 2.0)))

say("\nPART 2  dilute limit beyond mean field (f = e^{beta eps} - 1, z = 4)")
say("  patch : r = omega_H e^{beta eps} (1 - a/RT)/(z f - 1);  random: r = (omega_H e^{beta eps} - k RT z f) theta, a/RT - 1 = theta(1/lam - z f)")
say("  QC check of the patch form (ratio to the exact dilute law at x = -9):")
for k in (1, 2):
    s = []
    for w in (0.5, 2.0, 3.0):
        b = w/4; zf = 4*(np.exp(b) - 1); A, L = local_curve(k, w, [-9.0], "qc")
        s.append("w=%.1f: %.4f" % (w, L[0]/(np.exp(b)*(1 - A[0])/(zf - 1))))
    say("    k=%d  " % k + "  ".join(s))
say("  m > 1 at the anchor: patch iff omega/RT > 4 ln(5/4) = %.3f (MF: > 1); random iff z f > 1/lam:" % (4*np.log(1.25)))
for k in (1, 2, 3):
    lam = gamma(k + 1)*(2/WRT)**k; say("    k=%d: omega/RT > %.2f" % (k, 4*np.log(1 + 1/(4*lam))))

say("\nPART 3  stage B Monte Carlo: interaction part (r_MC - r_omega0)/(omega/2) at a/RT  [selected points, theta <= 0.25]")
d = pd.read_csv("results/stageB_points.csv"); d["a"] = 1/d.m_MC; curves = {}
for (k, w, topo), g in d.groupby(["k", "omega_RT", "topography"]):
    g = g.sort_values("theta"); om = w*R*T0; sel = g.theta <= 0.25
    say("  k=%d w=%+.1f %-6s " % (k, w, topo) + " ".join("%.2f:%+.2f" % (a, r) for a, r in zip(g.a[sel].values[4::2], ((g.r_MC - g.r_omega0)/(om/2))[sel].values[4::2])))
    curves["B_%d_%g_%s" % (k, w, topo)] = np.c_[g.theta, g.a, g.r_MC/om, g.r_omega0/om, g.se/om, g.m_se/g.m_MC**2]

open("results/fingerprints_summary.txt", "w").write("\n".join(OUT) + "\n")
for k in (1, 2, 3):
    for w in (-1.0, 0.5, 1.0, 2.0, 3.0):
        for kind in ("mf", "qc"):
            A, L = local_curve(k, w, np.linspace(-16, 30, 500), kind); curves["P%s_%d_%g" % (kind, k, w)] = np.c_[A, L]
    for w in (-1.0, 1.0, 2.0):
        A, TH = random_curve(k, w, WRT, np.linspace(-16, 8, 300)); curves["Rnd_%d_%g" % (k, w)] = np.c_[A, TH]
np.savez("results/fingerprints_curves.npz", **curves)
