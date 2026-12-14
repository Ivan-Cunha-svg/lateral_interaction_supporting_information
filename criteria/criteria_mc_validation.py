#!/usr/bin/env python3
"""Slope and affinity criteria on the validation runs of the lattice Monte Carlo (stage A; Online Resource 1, Section S3).

Reads sim/results/A1.jsonl, A2.jsonl, A3.jsonl and FS.jsonl of this archive (activity lnz of every state point).
  A1: independent sites (omega = 0), edges k = 1, 2, 3 -> control: K_ap = (1 - m)/(m z) cannot rise.
  FS: edge k = 2, omega = 0 and 2 RT, topographies random, l = 4 and l = 16, L = 64/128/256, 8 loadings from 0.01 to 0.5.
  A2: homogeneous lattice with omega = 2 RT and edge k = 2 with omega = RT, at 282, 300 and 318 K.
  A3: homogeneous lattice with eps/RT = 0.5, 1, 1.5, 2 per pair (omega = 2, 4, 6, 8 RT).
Usage: python3 criteria_mc_validation.py [folder with the .jsonl files] > criteria_mc_validation_output.txt   (numpy only)
"""
import json, os, sys
import numpy as np

PASTA = globals().get("PASTA_A") or (sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim", "results"))
Z = 4


def le(nome):
    return [json.loads(l) for l in open(os.path.join(PASTA, nome + ".jsonl")) if l.strip()]


def lnK(m, lnz):
    return np.log((1 - m) / m) - lnz


def passos(th, m, se, lz, nsig=5):
    """ln K_ap at the resolved points ((1 - m)/se >= nsig), steps between neighbors and their significance."""
    o = np.argsort(lz)
    th, m, se, lz = th[o], m[o], se[o], lz[o]
    ok = (1 - m) / se >= nsig
    k, s = lnK(m[ok], lz[ok]), se[ok] / (m[ok] * (1 - m[ok]))
    d, sd = np.diff(k), np.hypot(s[1:], s[:-1])
    return th[ok], k, s, d, sd


print("=== A1: independent sites (control; K_ap cannot rise) ===")
for k in (1, 2, 3):
    r = [x for x in le("A1") if x["k"] == k]
    th, m, se, lz = (np.array([x[c] for x in r]) for c in ("theta", "m", "m_se", "lnz"))
    t, kk, s, d, sd = passos(th, m, se, lz)
    zmax = ((m - 1) / se).max()
    print(f"  k = {k}: {len(r)} points, {len(t)} resolved (theta from {t[0]:.4f} to {t[-1]:.2f}); positive steps: {int((d > 0).sum())} of {len(d)}; "
          f"largest positive step: {max(d.max(), 0):+.3f} ({(d / sd).max():+.1f} s); largest (m - 1)/se: {zmax:+.1f}")

print("\n=== FS: edge k = 2, loadings 0.01 to 0.5; weighted mean over sizes and realizations at each loading ===")
FS = le("FS")
alvos = sorted({x["theta_target"] for x in FS})
print("  spread of lnz between realizations and sizes at the same target loading (largest): "
      + f"{max(np.ptp([x['lnz'] for x in FS if x['theta_target'] == a and x['topo'] == tp and x['omega_RT'] == om]) for a in alvos for tp, om in {(x['topo'], x['omega_RT']) for x in FS}):.4f}")
for om, tp in sorted({(x["omega_RT"], x["topo"]) for x in FS}, key=str):
    lin_m, lin_k, lin_s, lin_t = [], [], [], []
    for a in alvos:
        r = [x for x in FS if x["theta_target"] == a and x["topo"] == tp and x["omega_RT"] == om]
        m, se, lz = (np.array([x[c] for x in r]) for c in ("m", "m_se", "lnz"))
        tr = np.array([x["theta"] for x in r])
        lin_t.append((tr.mean(), tr.min(), tr.max()))      # realized coverage: on the patchwise surfaces it differs from the target
        w = 1 / se ** 2
        mb, sb = (w * m).sum() / w.sum(), 1 / np.sqrt(w.sum())
        chi = ((m - mb) ** 2 * w).sum() / max(len(m) - 1, 1)
        sb *= max(1.0, np.sqrt(chi))                       # enlarged if the realizations disagree beyond their errors
        lin_m.append((mb, sb, len(r)))
        if (1 - mb) / sb >= 5:
            lin_k.append(lnK(mb, lz.mean()))
            lin_s.append(sb / (mb * (1 - mb)))
        else:
            lin_k.append(np.nan)
            lin_s.append(np.nan)
    lin_k, lin_s = np.array(lin_k), np.array(lin_s)
    print(f"  omega = {om:.0f} RT, topography {tp} ({lin_m[0][2]} runs per loading)")
    print("     theta target : " + " ".join(f"{a:8.2f}" for a in alvos))
    print("     theta mean   : " + " ".join(f"{a:8.4f}" for a, _, _ in lin_t))
    print("     theta min-max: " + " ".join(f"{a:.3f}-{b:.3f}"[:11].rjust(8) for _, a, b in lin_t))
    print("     m            : " + " ".join(f"{a:8.4f}" for a, _, _ in lin_m))
    print("     (m - 1)/error: " + " ".join(f"{(a - 1) / b:+8.1f}" for a, b, _ in lin_m))
    print("     ln K_ap      : " + " ".join("       -" if np.isnan(a) else f"{a - lin_k[-1]:+8.3f}" for a in lin_k) + "   (zero at the last loading)")
    d, sd = np.diff(lin_k), np.hypot(lin_s[1:], lin_s[:-1])
    print("     step (s)     : " + " ".join("       -" if np.isnan(a) else f"{a:+.2f}({a / b:+.0f})" for a, b in zip(d, sd)))

print("\n=== A2: edge k = 2, omega = RT, three temperatures (second pass) ===")
A2 = le("A2")
for T in (282.0, 300.0, 318.0):
    r = [x for x in A2 if x["sys"] == "k2w1" and x["T"] == T and x["pass_"] == 2]
    th, m, se, lz = (np.array([x[c] for x in r]) for c in ("theta", "m", "m_se", "lnz"))
    t, kk, s, d, sd = passos(th, m, se, lz)
    print(f"  T = {T:.0f} K: theta {t[0]:.2f} to {t[-1]:.2f}; all the {len(d)} steps of ln K_ap negative: {bool((d < 0).all())}; the least negative: {d.max():+.3f} ({(d / sd).max():+.0f} s)")
print("  homogeneous lattice, omega = 2 RT (hom05), second pass: m by temperature")
for T in (282.0, 300.0, 318.0):
    r = sorted([x for x in A2 if x["sys"] == "hom05" and x["T"] == T and x["pass_"] == 2], key=lambda x: x["theta"])
    print(f"    T = {T:.0f} K: " + "; ".join(f"theta {x['theta']:.2f}: {x['m']:.3f} +- {x['m_se']:.3f}" for x in r))

print("\n=== A3: homogeneous lattice, eps/RT per pair = 0.5, 1, 1.5, 2 (omega = 2, 4, 6, 8 RT) ===")


def qc(c):
    t = np.linspace(1e-4, 0.9999, 200001)
    eta = np.exp(c / Z)
    b = np.sqrt(1 + 4 * t * (1 - t) * (eta - 1))
    x = np.log(t / (1 - t)) + (Z / 2) * np.log((b - 1 + 2 * t) * (1 - t) / ((b + 1 - 2 * t) * t)) - (Z / 2) * np.log(eta)
    return t, 1 / np.gradient(x, np.log(t)), x


A3 = le("A3")
for be in sorted({x["beta_eps"] for x in A3}):
    r = sorted([x for x in A3 if x["beta_eps"] == be and x["start"] == "empty"], key=lambda x: x["lnz"])
    th, m, se, xx = (np.array([x[c] for x in r]) for c in ("theta", "m", "m_se", "x"))
    zs = (m - 1) / se
    ac = zs >= 2
    txt = f"  eps/RT = {be:.1f} (omega = {Z * be:.0f} RT), empty start: {len(r)} points; m > 1 by >= 2 s at {int(ac.sum())} points"
    if ac.any():
        i = np.argmax(m)
        txt += f", from theta = {th[ac].min():.4f} to {th[ac].max():.3f}; largest m = {m[i]:.3f} +- {se[i]:.3f} at theta = {th[i]:.3f}"
    if be <= 1.0:                                           # quasi-chemical isotherm without a loop
        tg, mg, xg = qc(Z * be)
        mq = np.interp(th, tg, mg)
        txt += f"; quasi-chemical at the same loading: largest |m - m_QC|/se = {np.abs((m - mq) / se).max():.1f}"
    print(txt)
