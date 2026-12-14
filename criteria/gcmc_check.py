#!/usr/bin/env python3
"""Independent Monte Carlo check of the apparent affinity K_ap = (1 - m)/(m z) (Online Resource 1, Section S2).

It does NOT use the engine of the article (sim/lattice_mc.py): it is a short grand-canonical Monte Carlo of its own,
with numpy only, written to check the homogeneous lattice and the width scan of width_scan.py beyond mean field.
Model: square lattice gas (4 neighbors), nearest-neighbor pair energy eps (attraction > 0), omega = 4 eps = c RT;
heat-bath updates on the checkerboard; independent periodic replicas of L x L sites.
m = <thermal Var N>/<N> (variance of each replica about its own mean, averaged over replicas); jackknife error over
the replicas. Systems: (a) homogeneous lattice, c = 0.3, 0.5, 0.8, 2.0; (b) random edge k = 2 of width W = 2 RT and
3 RT with c = 0.5 (mean field predicts trends of opposite signs).
Trend = slope of ln K_ap against theta in 0.05 <= theta <= 0.5 (weighted least squares on the 10 points); the theory
is fitted at the same points with the same weights.
The points are written one by one to gcmc_check_points.csv (the run resumes if interrupted; with the file of the
archive present, only the summary is recomputed).
Usage: python3 gcmc_check.py > gcmc_check_output.txt   (numpy only; about 8 minutes for the 60 points)
"""
import os, sys, time
import numpy as np

Z = 4
L, NREP, NTHERM, NPROD = 32, 64, 500, 8000
ALVOS = [0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]
SIST = [("hom", 0.0, 0.3), ("hom", 0.0, 0.5), ("hom", 0.0, 0.8), ("hom", 0.0, 2.0), ("random", 2.0, 0.5), ("random", 3.0, 0.5)]
AQUI = os.path.dirname(os.path.abspath(sys.argv[0])) if sys.argv and sys.argv[0].endswith(".py") else os.getcwd()
CSV = os.path.join(globals().get("PASTA", AQUI), "gcmc_check_points.csv")


def lny_qc(theta, c):
    """Quasi-chemical (Bethe) isotherm of the homogeneous lattice: ln(z K) as a function of theta."""
    eta = np.exp(c / Z)
    b = np.sqrt(1 + 4 * theta * (1 - theta) * (eta - 1))
    return np.log(theta / (1 - theta)) + (Z / 2) * np.log((b - 1 + 2 * theta) * (1 - theta) / ((b + 1 - 2 * theta) * theta)) - (Z / 2) * np.log(eta)


def lny_fg(theta, c):
    return np.log(theta / (1 - theta)) - c * theta


def bw_borda(Wr, c, k=2):
    """Bragg-Williams on the edge k = 2 of width Wr (in RT): theta(x), m(x), x = ln z + Emax/RT."""
    d = np.linspace(0, Wr, 2001)
    w = d ** (k - 1)
    w[0] *= 0.5
    w[-1] *= 0.5
    w /= w.sum()
    xs = np.linspace(-12, 14, 5201)
    Lg = 1 / (1 + np.exp(-(xs[:, None] - d[None, :])))
    th0 = (Lg * w).sum(1)
    s = (Lg * (1 - Lg) * w).sum(1)
    return xs - c * th0, th0, (s / th0) / (1 - c * s)


def curva(tipo, Wr, c, forma="qc"):
    """theta, m, x on a fine grid."""
    if tipo == "hom":
        t = np.linspace(0.002, 0.7, 6981)
        x = (lny_qc if forma == "qc" else lny_fg)(t, c)
        return t, 1 / np.gradient(x, np.log(t)), x
    x, t, m = bw_borda(Wr, c)
    return t, m, x


def mc(xsite, eps, rng, theta0):
    s = (rng.random(xsite.shape) < theta0).astype(np.float32)
    ii, jj = np.indices((L, L))
    masks = [((ii + jj) % 2 == p)[None] for p in (0, 1)]
    Ns = np.empty((NPROD, NREP))
    for t in range(NTHERM + NPROD):
        for mk in masks:
            nn = np.roll(s, 1, 1) + np.roll(s, -1, 1) + np.roll(s, 1, 2) + np.roll(s, -1, 2)
            p = 1 / (1 + np.exp(-(xsite + eps * nn)))
            u = rng.random(s.shape, dtype=np.float32)
            s = np.where(mk, (u < p).astype(np.float32), s)
        if t >= NTHERM:
            Ns[t - NTHERM] = s.sum((1, 2))
    return Ns


def estima(Ns):
    nb, v = Ns.mean(0), Ns.var(0, ddof=1)
    m = v.mean() / nb.mean()
    jk = (v.sum() - v) / (nb.sum() - nb)
    return nb.mean() / L ** 2, nb.std(ddof=1) / np.sqrt(NREP) / L ** 2, m, np.sqrt((NREP - 1) / NREP * ((jk - jk.mean()) ** 2).sum())


feitos = {}
if os.path.exists(CSV):
    for ln in open(CSV):
        a = ln.strip().split(",")
        if len(a) == 9 and a[0] != "kind":
            feitos[(a[0], float(a[1]), float(a[2]), float(a[3]))] = [float(v) for v in a[4:]]
else:
    open(CSV, "w").write("kind,W_RT,c,theta_target,x,theta,theta_se,m,m_se\n")

t0 = time.time()
for isis, (tipo, Wr, c) in enumerate(SIST):
    tg, mg, xg = curva(tipo, Wr, c)
    for ip, alvo in enumerate(ALVOS):
        chave = (tipo, Wr, c, alvo)
        if chave in feitos:
            continue
        rng = np.random.default_rng([20261203, isis, ip])
        x = float(np.interp(alvo, tg, xg))
        if tipo == "hom":
            xsite = np.full((NREP, L, L), x, dtype=np.float32)
        else:                                  # edge k = 2: depth d = W sqrt(u), stratified sample for each replica
            u = (np.argsort(rng.random((NREP, L * L)), axis=1) + rng.random((NREP, L * L))) / (L * L)
            xsite = (x - Wr * np.sqrt(u)).reshape(NREP, L, L).astype(np.float32)
        th, ths, m, ms = estima(mc(xsite, c / Z, rng, alvo))
        feitos[chave] = [x, th, ths, m, ms]
        with open(CSV, "a") as f:
            f.write(f"{tipo},{Wr},{c},{alvo},{x:.6f},{th:.6f},{ths:.6f},{m:.5f},{ms:.5f}\n")
        print(f"  [{time.time() - t0:5.0f} s] {tipo} W = {Wr} c = {c} target {alvo}: theta = {th:.4f}, m = {m:.4f} +- {ms:.4f}", flush=True)


def wfit(x, y, s):
    w = 1 / s ** 2
    xb = (w * x).sum() / w.sum()
    return (w * (x - xb) * (y - (w * y).sum() / w.sum())).sum() / (w * (x - xb) ** 2).sum()


print(f"\nIndependent GCMC: L = {L}, {NREP} replicas, {NTHERM} + {NPROD} sweeps per point; 10 loadings from 0.05 to 0.5")
print("Trend = slope of ln K_ap against theta. Independent sites: <= 0.")
print("system                             | trend, MC                    | theory at the same points             | largest |m_MC - m_th|/se   | chi2 per point of ln K_ap against the theory")
print("(qc = quasi-chemical; fg = Fowler-Guggenheim; bw = Bragg-Williams on the edge)")
rng = np.random.default_rng(7)
for tipo, Wr, c in SIST:
    P = np.array([feitos[(tipo, Wr, c, a)] for a in ALVOS])
    x, th, m, ms = P[:, 0], P[:, 1], P[:, 3], P[:, 4]
    nome = f"homogeneous, omega = {c:.1f} RT" if tipo == "hom" else f"random W = {Wr:.0f} RT, omega = {c:.1f} RT"
    if (m >= 1).any():                          # K_ap negative: the slope criterion applies
        tg, mg, xg = curva(tipo, Wr, c, "qc")
        dq = np.abs((m - np.interp(x, xg, mg)) / ms).max()
        tg, mg, xg = curva(tipo, Wr, c, "fg")
        df = np.abs((m - np.interp(x, xg, mg)) / ms).max()
        i = np.argmax(m)
        print(f"{nome:34s} | m > 1 from theta = {th[m >= 1].min():.2f} to {th[m >= 1].max():.2f}; largest m = {m[i]:.3f} +- {ms[i]:.3f} at theta = {th[i]:.2f} "
              f"(K_ap negative) | largest |m_MC - m_th|/se: qc {dq:.1f}; fg {df:.1f}")
        continue
    lnK = np.log(1 - m) - np.log(m) - x
    sK = ms / (m * (1 - m))
    tend = wfit(th, lnK, sK)
    mr = m + ms * rng.standard_normal((4000, len(m)))
    et = np.std([wfit(th, np.log(1 - a) - np.log(a) - x, sK) for a in mr if (a < 1).all()])
    teo = []
    for forma in (("qc", "fg") if tipo == "hom" else ("bw",)):
        tg, mg, xg = curva(tipo, Wr, c, forma)
        mt = np.interp(x, xg, mg)                      # theory at the same activity
        tt = np.interp(x, xg, tg)
        lt = np.log(1 - mt) - np.log(mt) - x
        teo.append((forma, wfit(tt, lt, sK), np.abs((m - mt) / ms).max(), np.mean(((lnK - lt) / sK) ** 2)))
    print(f"{nome:34s} | {tend:+.3f} +- {et:.3f} ({tend / et:+.0f} s) | " + "; ".join(f"{f}: {t:+.3f}" for f, t, _, _ in teo).ljust(37) + " | "
          + "; ".join(f"{f}: {d:.1f}" for f, _, d, _ in teo).ljust(26) + " | " + "; ".join(f"{f}: {q:.2f}" for f, _, _, q in teo))
