#!/usr/bin/env python3
"""Slope criterion (m > 1) and affinity criterion (rising K_ap = (1 - m)/(m z)) on the Monte Carlo points of the article.

Reads sim/results/B.jsonl, C.jsonl and D.jsonl of this archive, which hold the activity (lnz) of every state point.
  B: edges k = 1, 2, 3; topographies random, l = 1, l = 4, l = 16; omega/RT from -1 to 3; 2 realizations; 16 loadings.
  C: omega_H = 5 kJ/mol, omega_S = 0 and 10 J/(mol K) (omega_G = 2.0 RT and 0.8 RT): homogeneous lattice and edge k = 2.
  D: design of paper I (20 loadings), k = 2, omega = RT and 2 RT, three topographies, 282/300/318 K, 1 realization.
Conventions: the realizations of one target loading are combined by a weighted mean (error enlarged if they disagree);
the realized coverage is used; "resolved" = after the last loading with (1 - m)/error < 5; rise = ln K_ap at its
maximum minus ln K_ap at the first resolved loading. s = standard errors.
Usage: python3 criteria_mc.py [folder with the .jsonl files] > criteria_mc_output.txt   (numpy only)
"""
import json, os, sys
import numpy as np

PASTA = globals().get("PASTA_R") or (sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim", "results"))
R, Z = 8.314462618e-3, 4


def le(nome):
    return [json.loads(l) for l in open(os.path.join(PASTA, nome + ".jsonl")) if l.strip()]


def combina(recs, chave="theta_target"):
    """One row per target loading: mean realized coverage, m, its error, lnz."""
    out = []
    for a in sorted({x[chave] for x in recs}):
        r = [x for x in recs if x[chave] == a]
        m, se = np.array([x["m"] for x in r]), np.array([x["m_se"] for x in r])
        w = 1 / se ** 2
        mb, sb = (w * m).sum() / w.sum(), 1 / np.sqrt(w.sum())
        if len(r) > 1:
            sb *= max(1.0, np.sqrt(((m - mb) ** 2 * w).sum() / (len(r) - 1)))
        out.append((np.mean([x["theta"] for x in r]), mb, sb, np.mean([x["lnz"] for x in r]), np.ptp([x["lnz"] for x in r])))
    return [np.array(c) for c in zip(*sorted(out, key=lambda t: t[3]))]


def analisa(th, m, se, lz):
    zs = (m - 1) / se
    ac = zs >= 2
    nr = np.where((1 - m) / se < 5)[0]
    res = np.arange(len(m)) >= (nr.max() + 1 if len(nr) else 0)
    k = np.log((1 - m[res]) / m[res]) - lz[res]
    s = se[res] / (m[res] * (1 - m[res]))
    d, sd = np.diff(k), np.hypot(s[1:], s[:-1])
    jm = int(np.argmax(k))
    return dict(n1=int(ac.sum()), z1=zs.max(), t1=(th[ac].max() if ac.any() else np.nan), mmax=m.max(), t0=th[res][0], tmax=th[res][jm],
                sub=k[jm] - k[0], ssub=np.hypot(s[jm], s[0]) if jm else np.nan, passo=(d / sd).max() if len(d) else np.nan,
                th=th[res], lnK=k, sK=s)


def linha(nome, a):
    m1 = f"{a['n1']:2d} loadings, up to theta = {a['t1']:.3f}; m max {a['mmax']:.3f} ({a['z1']:+.0f} s)" if a["n1"] else f"no (largest {a['z1']:+.1f} s)".ljust(45)
    kk = (f"rises from {a['t0']:.4f} to {a['tmax']:.4f}: {a['sub']:+.3f} +- {a['ssub']:.3f} ({a['sub'] / a['ssub']:+.1f} s)" if a["tmax"] > a["t0"]
          else f"does not rise (largest step {a['passo']:+.1f} s)")
    print(f"  {nome:28s} | m > 1: {m1:45s} | K_ap: {kk}")


# ------------------------------------------------------------------------------------------------ stage B
B = le("B")
print("=== Stage B: edges k = 1, 2, 3 (L = 128, 2 realizations, 16 loadings from 1e-3 to 0.5) ===")
print("  largest spread of lnz between the two realizations of one loading: "
      f"{max(np.ptp([x['lnz'] for x in B if (x['k'], x['topo'], x['omega_RT'], x['theta_target']) == q]) for q in {(x['k'], x['topo'], x['omega_RT'], x['theta_target']) for x in B}):.4f}")
ordem = {"random": 0, "1": 1, "4": 2, "16": 3}
guard = {}
for k, tp, om in sorted({(x["k"], x["topo"], x["omega_RT"]) for x in B}, key=lambda t: (t[0], ordem[str(t[1])], t[2])):
    th, m, se, lz, _ = combina([x for x in B if (x["k"], x["topo"], x["omega_RT"]) == (k, tp, om)])
    a = analisa(th, m, se, lz)
    guard[(k, str(tp), om)] = a
    linha(f"k = {k}, {'random' if tp == 'random' else 'l = ' + str(tp):9s}, {om:+.1f} RT", a)

# ------------------------------------------------------------------------------------------------ stage C
C = le("C")
print("\n=== Stage C: omega_H = 5 kJ/mol; omega_S = 0 (omega_G = 2.0 RT) and 10 J/(mol K) (omega_G = 0.8 RT), 300 K ===")


def lny(theta, c, forma):
    if forma == "fg":
        return np.log(theta / (1 - theta)) - c * theta
    eta = np.exp(c / Z)
    b = np.sqrt(1 + 4 * theta * (1 - theta) * (eta - 1))
    return np.log(theta / (1 - theta)) + (Z / 2) * np.log((b - 1 + 2 * theta) * (1 - theta) / ((b + 1 - 2 * theta) * theta)) - (Z / 2) * np.log(eta)


def wfit(x, y, s):
    w = 1 / s ** 2
    xb = (w * x).sum() / w.sum()
    return (w * (x - xb) * (y - (w * y).sum() / w.sum())).sum() / (w * (x - xb) ** 2).sum()


rng = np.random.default_rng(11)
for oS in sorted({x["omega_S"] for x in C}):
    r = [x for x in C if x["kind"] == "hom" and x["omega_S"] == oS]
    if not r:
        continue
    oH = r[0].get("omega_H", Z * r[0]["epsH"])
    c = (oH - 300.0 * oS) / (R * 300.0)
    th, m, se, lz, _ = combina(r)
    a = analisa(th, m, se, lz)
    linha(f"homogeneous, omega_G = {c:.2f} RT", a)
    if a["n1"] == 0:
        j = (th >= 0.05) & (th <= 0.5) & ((1 - m) / se >= 5)
        lk, sk = np.log((1 - m[j]) / m[j]) - lz[j], se[j] / (m[j] * (1 - m[j]))
        t = wfit(th[j], lk, sk)
        et = np.std([wfit(th[j], np.log((1 - q) / q) - lz[j], sk) for q in m[j] + se[j] * rng.standard_normal((4000, j.sum())) if (q < 1).all()])
        tg = np.linspace(0.002, 0.7, 6981)
        teo = []
        for f in ("qc", "fg"):
            xg = lny(tg, c, f)
            mg = 1 / np.gradient(xg, np.log(tg))
            mt = np.interp(th[j], tg, mg)
            teo.append(f"{f}: {wfit(th[j], np.log((1 - mt) / mt) - np.interp(th[j], tg, xg), sk):+.3f} (largest |dm|/error {np.abs((m[j] - mt) / se[j]).max():.1f})")
        print(f"      trend of ln K_ap with theta in 0.05-0.5 ({int(j.sum())} loadings): {t:+.3f} +- {et:.3f} ({t / et:+.0f} s) | theory at the same loadings: " + "; ".join(teo))
        print("      theta: " + " ".join(f"{x:.3f}" for x in th) + "\n      m    : " + " ".join(f"{x:.3f}" for x in m))
for tp, oS in sorted({(str(x.get("topo")), x["omega_S"]) for x in C if x["kind"] == "edge"}):
    r = [x for x in C if x["kind"] == "edge" and str(x.get("topo")) == tp and x["omega_S"] == oS]
    th, m, se, lz, _ = combina(r)
    linha(f"edge k = {r[0].get('k')}, {'random' if tp == 'random' else 'l = ' + tp}, omega_S = {1e3 * oS:.0f}", analisa(th, m, se, lz))

# ------------------------------------------------------------------------------------------------ stage D
D = le("D")
print("\n=== Stage D: design of paper I (20 loadings, 1 realization), k = 2, three temperatures ===")
for om, tp in sorted({(x["omega_RT"], str(x["topo"])) for x in D}, key=lambda t: (t[0], ordem[t[1]])):
    for T in (282.0, 300.0, 318.0):
        r = [x for x in D if x["omega_RT"] == om and str(x["topo"]) == tp and x["T"] == T]
        th, m, se, lz, _ = combina(r, "idx" if "idx" in r[0] else "lnz")
        linha(f"{om:.0f} RT, {'random' if tp == 'random' else 'l = ' + tp:9s}, {T:.0f} K", analisa(th, m, se, lz))
