#!/usr/bin/env python3
"""Power-law edge with a Fowler-Guggenheim local isotherm (patchwise topography: the interaction is with the LOCAL coverage).
Checks  Q_z + k RT/m = E_max + omega <theta_loc>_F~   against the exact integral, and compares with the random topography
(mean field on the global coverage), Q_z + k RT/m = E_max + (1-k) omega theta."""
import numpy as np
R = 8.314462618e-3
th = np.concatenate([np.logspace(-14, -3, 400), np.linspace(1e-3, 1-1e-3, 20001)[1:], 1-np.logspace(-3, -14, 400)[1:]])
def local(lny, w):                      # FG local isotherm theta_loc(ln y; w = omega/RT) and F~ = d theta/d ln y
    g = np.log(th/(1-th)) - w*th        # ln y as a function of theta, increasing for w < 4
    t = np.interp(lny, g, th, left=0.0, right=1.0)
    return t, t*(1-t)/(1 - w*t*(1-t))
tg = np.linspace(0, 90, 180001)
def psi(x, T, k, om):
    t, f = local(x - tg, om/(R*T)); wt = k*tg**(k-1) if k != 1 else np.ones_like(tg)*k
    return np.trapezoid(t*wt, tg), np.trapezoid(f*wt, tg), np.trapezoid(t*f*wt, tg)
def check(k, om, Emax=50.0, T=300.0):
    out = []
    for x in (-6, -3, -1, 0, 1, 2, 4, 8):
        lnz = x - Emax/(R*T); h = 1e-3; dT = 0.05
        def lnth(lz, TT): return k*np.log(R*TT) + np.log(psi(Emax/(R*TT) + lz, TT, k, om)[0])
        m = (lnth(lnz+h, T) - lnth(lnz-h, T))/(2*h)
        Y = (lnth(lnz, T+dT) - lnth(lnz, T-dT))/(2*dT)*T
        Qz = -R*T*Y/m; P0, P1, P2 = psi(x, T, k, om)
        out.append((x, m, Qz + k*R*T/m - Emax, om*P2/P1))
    return out
lines = []
for k in (1, 2, 3):
    for om in (1.0, 2.5, 5.0):
        lines.append(f"k = {k}, omega = {om} kJ/mol (omega/RT = {om/(R*300):.2f}):  x, m, Q_z + kRT/m - E_max (exact), omega<theta_loc>_F~")
        for x, m, a, b in check(k, om): lines.append(f"   x = {x:+3d}  m = {m:5.3f}  {a:+7.4f}  {b:+7.4f}")
print("\n".join(lines)); open("lateral_patchwise_output.txt", "w").write("\n".join(lines) + "\n")
