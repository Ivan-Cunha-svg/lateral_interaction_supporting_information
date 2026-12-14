#!/usr/bin/env python3
"""Numerical checks of the temperature generalizations (exact integrals, Langmuir kernel, P0 constant).
 a) heat at fixed loading:  dQ_z/dT|_n = -sigma R (1 - tau_n)/m   (scaling form; power-law edges)
 b) entropic heterogeneity: sites with depth E and entropy S, K = exp(S/R + E/RT); in the CA the scale ratio is the
    regression slope of E on F = E + T S at the scanning point; for a joint Gaussian, (VarE + T CovES)/VarF
 c) mean-field interactions with a temperature-dependent parameter omega(T) = omega_H - T omega_S:
    Q_z + k RT/m = E_max + (omega_H - k omega(T)) theta
 d) Sips fitted to exact isotherms at 282/300/318 K with c(T) = c0 + alpha (1 - T0/T): alpha/c0 against tau
Writes checks_output.txt."""
import sys, numpy as np
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "bench"))
from scipy.special import expit
from scipy.optimize import brentq
from systems import edge, exponential, stretched, R
out = []
def say(s=""): print(s); out.append(s)
T0 = 300.0

# ------------------------------------------------------------------ a) heat at fixed loading
say("a) dQ_z/dT at fixed loading against -sigma R (1 - tau_n)/m  (J/mol/K)")
for k, Em, W in ((1, 45.0, 20.0), (2, 50.0, 22.0), (3, 55.0, 25.0)):
    s = edge("x", "", k, Em, W); row = []
    for th in (1e-4, 1e-2, 0.1):
        def Q(T, d=0.05): return -R*(s.lnP_at(th, T + d) - s.lnP_at(th, T - d))/(1/(T + d) - 1/(T - d))
        def m(T): return s.slope(s.lnP_at(th, T), T)[0]
        dT = 1.0; dQ = (Q(T0 + dT) - Q(T0 - dT))/(2*dT)
        tn = (np.log(m(T0 + dT)) - np.log(m(T0 - dT)))/(np.log(T0 + dT) - np.log(T0 - dT))
        row.append(f"theta {th:g}: {1e3*dQ:+7.2f} vs {1e3*(-k*R*(1 - tn)/m(T0)):+7.2f} (tau_n {tn:.2f}, m {m(T0):.2f})")
    say(f"   edge k = {k}: " + "; ".join(row))

# ------------------------------------------------------------------ b) entropic heterogeneity
say("\nb) two-dimensional heterogeneity (E, S) joint Gaussian; scale ratio tau_n against the CA prediction")
xg, wg = np.polynomial.hermite_e.hermegauss(60); wg = wg/wg.sum()
for sE, sTS, rho in ((6.0, 0.0, 0.0), (6.0, 3.0, 0.0), (6.0, 3.0, -0.8), (6.0, 6.0, -0.9), (6.0, 4.0, 0.5)):
    # S expressed through T0*S (kJ/mol) at the reference temperature; S itself is T-independent
    z1, z2 = np.meshgrid(xg, xg, indexing="ij"); w = np.outer(wg, wg).ravel()
    E = 35.0 + sE*z1.ravel(); TS0 = sTS*(rho*z1 + np.sqrt(1 - rho**2)*z2).ravel(); S = TS0/T0 - 0.05   # kJ/mol/K
    def state(lnP, T):
        x = lnP + S/R + E/(R*T); F = expit(x); n = (w*F).sum(); v = (w*F*(1 - F)).sum()
        return n, v/n, (w*F*(1 - F)*E).sum()/v
    def lnP_at(th, T): return brentq(lambda l: state(l, T)[0] - th, -200, 100)
    covES = rho*sE*sTS; varF = sE**2 + 2*covES + sTS**2; pred = (sE**2 + covES)/varF
    row = []
    for th in (1e-3, 1e-2, 0.1):
        d = 1.0; mT = lambda T: state(lnP_at(th, T), T)[1]
        tn = (np.log(mT(T0 + d)) - np.log(mT(T0 - d)))/(np.log(T0 + d) - np.log(T0 - d))
        row.append(f"theta {th:g}: tau_n {tn:.3f} (a_rec/RT {1/mT(T0):.1f})")
    say(f"   sd(E) {sE}, sd(TS) {sTS}, corr {rho:+.1f}: CA prediction {pred:.3f}; " + "; ".join(row))

# ------------------------------------------------------------------ c) mean field with omega(T)
say("\nc) power-law edge with mean-field interaction omega(T) = omega_H - T omega_S: residual of the generalized law")
s = edge("x", "", 2, 50.0, 22.0)
for wH, wS in ((4.0, 0.0), (4.0, 0.01), (-3.0, -0.005)):
    om = lambda T: wH - T*wS
    def theta(lnP, T):
        th = 1e-6
        for _ in range(400): th = 0.5*th + 0.5*s.theta(lnP + om(T)*th/(R*T), T)[0]
        return th
    def lnP_at(th, T): return brentq(lambda l: theta(l, T) - th, -80, 20)
    row = []
    for th in (0.01, 0.05, 0.1):
        d = 0.05; h = 1e-3; lp = lnP_at(th, T0)
        Q = -R*(lnP_at(th, T0 + d) - lnP_at(th, T0 - d))/(1/(T0 + d) - 1/(T0 - d))
        m = (np.log(theta(lp + h, T0)) - np.log(theta(lp - h, T0)))/(2*h)
        res = Q + 2*R*T0/m - 50.0 - (wH - 2*om(T0))*th
        res_naive = Q + 2*R*T0/m - 50.0 - (1 - 2)*om(T0)*th
        row.append(f"theta {th}: residual {res:+.3f} (with omega_H = omega: {res_naive:+.3f})")
    say(f"   omega_H {wH}, omega_S {wS}: " + "; ".join(row))

# ------------------------------------------------------------------ d) Sips temperature parameter and the thermal index
say("\nd) Sips with c(T) = c0 + alpha (1 - T0/T) fitted to exact isotherms (282, 300, 318 K; theta 1e-4 to 0.5): alpha/c0")
from scipy.optimize import least_squares
Ts = (282.0, 300.0, 318.0)
for lab, s, tau_ref in (("exponential (tau = 1)", exponential("g", "", 6.0, 10.0), 1.0),
                        ("stretched rho = 2 (tau = 2 in the CA)", stretched("g", "", 2.0, 22.0), 2.0),
                        ("edge k = 2 (tau 3.5 in the bench)", edge("g", "", 2, 50.0, 22.0), 3.5)):
    T_, lp_, ln_ = [], [], []
    for T in Ts:
        hi = s.lnP_at(0.5, T); lo = max(s.lnP_at(1e-4, T), hi - 6*np.log(10)); lp = np.linspace(lo, hi, 40)
        T_ += [T]*40; lp_ += list(lp); ln_ += list(np.log(s.theta(lp, T)))
    T_, lp_, ln_ = map(np.array, (T_, lp_, ln_))
    def model(x):
        lnNs, lnb0, Q0, c0, al = x; c = c0 + al*(1 - T0/T_); z = c*(lp_ + lnb0 + (Q0/R)*(1/T_ - 1/T0))
        return lnNs + z - np.logaddexp(0, z) - ln_
    best = None
    for c0 in (0.3, 0.6, 1.0):
        for Q0 in (20, 35, 50):
            r = least_squares(model, [0.0, -np.median(lp_[T_ == T0]), Q0, c0, 0.0], bounds=([-5, -300, 0, 0.02, -5], [5, 300, 200, 3, 5]))
            if best is None or r.cost < best.cost: best = r
    lnNs, lnb0, Q0, c0, al = best.x
    say(f"   {lab}: c0 {c0:.3f}, alpha {al:+.3f}, alpha/c0 {al/c0:.2f}; rms of ln n {np.sqrt(2*best.cost/len(ln_)):.3f}")
open("checks_output.txt", "w").write("\n".join(out) + "\n")
#!/usr/bin/env python3
"""a') heat-temperature identity on wide edges (closer to the complete edge of the scaling form)
b') exponential tail with linear enthalpy-entropy compensation dS/dE = -1/T_c (c = T0/T_c) and with independent entropy
    scatter: scale ratio tau_n and thermal index tau (fixed z) against 1/(1 - c)."""
import sys, numpy as np
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "bench"))
from scipy.special import expit
from scipy.optimize import brentq
from systems import edge, R
out = []
def say(s=""): print(s); out.append(s)
T0 = 300.0
say("a') dQ_z/dT at fixed loading against -k R (1 - tau_n)/m for wide edges (J/mol/K)")
for k, Em, W in ((1, 45.0, 60.0), (2, 50.0, 80.0), (3, 55.0, 100.0)):
    s = edge("x", "", k, Em, W); row = []
    for th in (1e-6, 1e-4, 1e-3):
        def Q(T, d=0.05): return -R*(s.lnP_at(th, T + d) - s.lnP_at(th, T - d))/(1/(T + d) - 1/(T - d))
        def m(T): return s.slope(s.lnP_at(th, T), T)[0]
        dT = 1.0; dQ = (Q(T0 + dT) - Q(T0 - dT))/(2*dT)
        tn = (np.log(m(T0 + dT)) - np.log(m(T0 - dT)))/(np.log(T0 + dT) - np.log(T0 - dT))
        row.append(f"theta {th:g}: {1e3*dQ:+7.2f} vs {1e3*(-k*R*(1 - tn)/m(T0)):+7.2f} (tau_n {tn:.2f}, a_rec/RT {1/m(T0):.2f})")
    say(f"   edge k = {k}, W = {W}: " + "; ".join(row))

say("\nb') exponential tail (a_E = 8 kJ/mol, E >= 10) with compensation dS/dE = -c/T0 and entropy scatter sd(T0 S)")
xg, wg = np.polynomial.legendre.leggauss(200); sg = 0.5*(xg + 1)*60; ws = 0.5*60*wg*np.exp(-sg)
xh, wh = np.polynomial.hermite_e.hermegauss(40); wh = wh/wh.sum()
for c, sTS in ((0.0, 0.0), (0.3, 0.0), (-0.3, 0.0), (0.3, 3.0), (0.0, 3.0)):
    E = (10.0 + 8.0*sg)[:, None]*np.ones(len(xh))[None, :]; w = (ws[:, None]*wh[None, :]).ravel(); E = E.ravel()
    S = (-c*(E - 10.0) + sTS*np.tile(xh, len(sg)))/T0
    def state(lnP, T):
        x = lnP + S/R + E/(R*T); F = expit(x); n = (w*F).sum(); v = (w*F*(1 - F)).sum(); return n, v/n
    def lnP_at(th, T): return brentq(lambda l: state(l, T)[0] - th, -300, 100)
    row = []
    for th in (1e-3, 1e-2, 0.1):
        d = 1.0
        tn = (np.log(state(lnP_at(th, T0 + d), T0 + d)[1]) - np.log(state(lnP_at(th, T0 - d), T0 - d)[1]))/(np.log((T0 + d)/(T0 - d)))
        lp = lnP_at(th, T0)
        tz = (np.log(state(lp, T0 + d)[1]) - np.log(state(lp, T0 - d)[1]))/(np.log((T0 + d)/(T0 - d)))
        row.append(f"theta {th:g}: tau_n {tn:.3f}, tau {tz:.3f}, a_rec/RT {1/state(lp, T0)[1]:.2f}")
    say(f"   c = {c:+.1f} (1/(1-c) = {1/(1 - c):.3f}), sd(T0 S) = {sTS}: " + "; ".join(row))
open("checks2_output.txt", "w").write("\n".join(out) + "\n")
#!/usr/bin/env python3
"""c') stretched exponential rho = 2 (E0 = 22) and power-law edge k = 2 (Emax = 50, W = 22) with linear compensation
dS/dE = -c/T0 (S = 0 at the deepest relevant energy scale origin E = 0): tau_n, tau and tau/tau_n against
1/(1-c) and the uncompensated values."""
import sys, numpy as np
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "bench"))
from scipy.special import expit
from scipy.optimize import brentq
from systems import stretched, edge, R
out = []
def say(s=""): print(s); out.append(s)
T0 = 300.0
for lab, base in (("stretched rho = 2", stretched("x", "", 2.0, 22.0)), ("edge k = 2", edge("x", "", 2, 50.0, 22.0))):
    for c in (0.0, 0.25, -0.25):
        E, w = base.E, base.w; S = -c*E/T0
        def state(lnP, T):
            F = expit(lnP + S/R + E/(R*T)); n = (w*F).sum(); v = (w*F*(1 - F)).sum(); return n, v/n
        def lnP_at(th, T): return brentq(lambda l: state(l, T)[0] - th, -400, 100)
        row = []
        for th in (1e-3, 1e-2, 0.1):
            d = 1.0; lg = np.log((T0 + d)/(T0 - d))
            tn = (np.log(state(lnP_at(th, T0 + d), T0 + d)[1]) - np.log(state(lnP_at(th, T0 - d), T0 - d)[1]))/lg
            lp = lnP_at(th, T0); tz = (np.log(state(lp, T0 + d)[1]) - np.log(state(lp, T0 - d)[1]))/lg
            row.append(f"theta {th:g}: tau_n {tn:.2f}, tau {tz:.2f}, tau/tau_n {tz/tn:.2f}")
        say(f"{lab}, c = {c:+.2f} (1/(1-c) = {1/(1 - c):.2f}): " + "; ".join(row))
open("checks3_output.txt", "w").write("\n".join(out) + "\n")
