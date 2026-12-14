#!/usr/bin/env python3
"""Two readings of a mean-field interaction on nearly homogeneous systems of Dunne et al. (1996), window theta <= 0.5:
omega_H from the heat, Q_st = Q_0 + omega_H theta (heat of each dose at the mean loading of the dose), and omega_G from the
isotherm, ln[P (1 - theta)/theta] = const - omega_G theta/RT (Fowler-Guggenheim, N_s fixed). Standard errors of the least-squares
slopes, with sigma_Q = 0.5 kJ/mol for the heats and the scatter of the residuals for the isotherm."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dunne_data import DATA
R = 8.314462618e-3; out = []
for key, Ns in ((("C2H6", "NaX", 32.4), 3.3), (("SF6", "NaX", 31.6), 2.3), (("SF6", "H-ZSM-5", 21.7), 1.7)):
    P, n, Q = DATA[key].T; T = key[2] + 273.15; th = n/Ns
    nm = np.concatenate([[n[0]/2], (n[1:] + n[:-1])/2])/Ns          # mean loading of each dose
    fq = np.isfinite(Q) & (nm <= 0.5); fp = th <= 0.5
    def slope(x, y, sig=None):
        A = np.vstack([x, np.ones_like(x)]).T; c, res = np.linalg.lstsq(A, y, rcond=None)[:2]
        s2 = sig**2 if sig is not None else float(np.sum((y - A @ c)**2))/(len(x) - 2)
        return c[0], np.sqrt(s2*np.linalg.inv(A.T @ A)[0, 0]), np.sqrt(np.mean((y - A @ c)**2))
    iq = np.where(fq)[0]; ip = np.where(fp)[0]
    oH, sH, rH = slope(nm[iq], Q[iq], 0.5); g, sg, rG = slope(th[ip], np.log(P[ip]*(1-th[ip])/th[ip])); oG, sG = -R*T*g, R*T*sg
    sD = np.hypot(sH, sG)
    out.append(f"{key[0]}/{key[1]} ({key[2]} C), N_s = {Ns}: points heat {len(iq)}, isotherm {len(ip)}; omega_H = {oH:.2f} +- {sH:.2f}; "
               f"omega_G = {oG:.2f} +- {sG:.2f}; difference = {oH-oG:.2f} +- {sD:.2f} kJ/mol; omega_S = {(oH-oG)/T*1e3:.1f} +- {sD/T*1e3:.1f} J/mol/K; rms: heat {rH:.2f} kJ/mol, ln P {rG:.3f}")
out.append("sensitivity to the assumed capacity (same points): N_s factor, omega_H, omega_G, difference (kJ/mol)")
for key, Ns0 in ((("C2H6", "NaX", 32.4), 3.3), (("SF6", "NaX", 31.6), 2.3)):
    P, n, Q = DATA[key].T; T = key[2] + 273.15; row = []
    for f in (0.8, 0.9, 1.0, 1.1, 1.25):
        th = n/(Ns0*f); nm = np.concatenate([[n[0]/2], (n[1:] + n[:-1])/2])/(Ns0*f)
        fq = np.isfinite(Q) & (nm*f <= 0.5); fp = th*f <= 0.5
        oH = np.polyfit(nm[fq], Q[fq], 1)[0]; oG = -R*T*np.polyfit(th[fp], np.log(P[fp]*(1-th[fp])/th[fp]), 1)[0]
        row.append(f"x{f}: {oH:.2f}, {oG:.2f}, {oH-oG:+.2f}")
    out.append(f"   {key[0]}/{key[1]}: " + ";  ".join(row))
print("\n".join(out)); open("interaction_dunne_output.txt", "w").write("\n".join(out) + "\n")
