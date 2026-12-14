"""Library for the fingerprints of the heat-slope line (article II): complete-edge curves for the patch form, with
Fowler-Guggenheim (mean-field) or quasi-chemical local isotherms, the random (Bragg-Williams) form, and curve fits in
the (a_rec, Q) plane with errors in both coordinates (each point is matched to the nearest point of the model curve).
The edge sums over s = (Emax - E)/RT are discrete convolutions on a common grid (FFT)."""
import numpy as np
from scipy.signal import fftconvolve
R = 8.314462618e-3
H = 0.01
U = np.arange(-60, 80 + H/2, H)                                   # local variable u = ln y
S = np.arange(H/2, 60, H)                                         # s = (Emax - E)/RT, midpoints
DS = H
_TAB = {}; _CUR = {}; _SUB = {}

def fg_table(w):
    """FG local isotherm on the U grid: theta_l(u), dtheta/du and q/omega_H (= theta_l)"""
    lo = np.zeros_like(U); hi = np.ones_like(U)
    for _ in range(60):
        t = 0.5*(lo + hi); g = t - 0.5*(1 + np.tanh(0.5*(U + w*t)))
        lo = np.where(g < 0, t, lo); hi = np.where(g >= 0, t, hi)
    t = 0.5*(lo + hi); s = t*(1 - t); return t, s/(1 - w*s), t

def xqc(th, b):
    """quasi-chemical local isotherm of the square lattice (z = 4): ln y at coverage th, b = beta eps"""
    bq = np.sqrt(1 - 4*th*(1 - th)*(1 - np.exp(b)))
    return -2*b + np.log(th/(1 - th)) + 2*np.log((bq - 1 + 2*th)*(1 - th)/((bq + 1 - 2*th)*th))

def qc_table(w):
    """QC local isotherm with omega = 4 eps = w RT (eps_S = 0) on the U grid: theta_l, dtheta/du, q/omega_H, where
    q = eps_H (-d ln y/d(beta eps))_theta. Exact to second virial order; particle-hole symmetric, q(theta) + q(1-theta) = omega_H.
    Built for theta <= 1/2 and mirrored (u(1-theta) = 2 u(1/2) - u(theta)) to avoid round-off."""
    b = w/4; L = np.linspace(-40, 0, 40001); hc = 1e-20
    t = 1/(1 + np.exp(-L)); u = xqc(t, b)
    dudL = np.imag(xqc(1/(1 + np.exp(-(L + 1j*hc))), b))/hc             # complex-step derivatives (no round-off)
    st = t*(1 - t)/dudL; q = -np.imag(xqc(t.astype(complex), b + 1j*hc))/hc/4
    uh = xqc(0.5, b)
    uu = np.r_[u, 2*uh - u[::-1][1:]]; tt = np.r_[t, 1 - t[::-1][1:]]; qq = np.r_[q, 1 - q[::-1][1:]]; ss = np.r_[st, st[::-1][1:]]
    tg = np.interp(U, uu, tt, left=0.0, right=1.0); qg = np.interp(U, uu, qq, left=0.0, right=1.0); sg = np.interp(U, uu, ss, left=0.0, right=0.0)
    lo = U < uu[0]; tg[lo] = np.exp(U[lo]); sg[lo] = np.exp(U[lo]); qg[lo] = np.exp(b)*np.exp(U[lo])
    return tg, sg, qg

def table(kind, w):
    key = (kind, round(float(w), 4))
    if key not in _TAB: _TAB[key] = (fg_table if kind == "mf" else qc_table)(w)
    return _TAB[key]

def local_full(k, w, kind="mf"):
    """complete edge, patch form, on the whole x grid: x, a/RT = sum theta_l / sum theta_l', r/omega_H = <q/omega_H>_Ft.
    Exact decomposition Q = Emax - k a + r for independent homogeneous patches, any local isotherm."""
    key = (kind, round(float(k), 4), round(float(w), 4))
    if key not in _CUR:
        t, st, q = table(kind, w); dens = S**(k - 1)
        c = lambda f: fftconvolve(f, dens, mode="full")[:len(U)]     # sum_s f(x - s) dens(s), x on U + S[0]
        n0 = int(round(S[0]/H - 0.5))
        th, dth, qth = c(t), c(st), c(q*st); x = U + S[0]
        sel = (x > -40) & (x < 70) & (dth > 1e-300)
        if len(_CUR) > 4000: _CUR.clear()
        _CUR[key] = (x[sel], th[sel]/dth[sel], qth[sel]/dth[sel])
    return _CUR[key]

def local_curve(k, w, xs, kind="mf"):
    x, A, L = local_full(k, w, kind)
    return np.interp(xs, x, A), np.interp(xs, x, L)

def random_curve(k, w, WRT, xs):
    """random (Bragg-Williams) form on a complete edge of width W (only through (RT/W)^k): returns a/RT, theta"""
    dens = k*S**(k - 1)*DS/WRT**k; A, TH = [], []
    for x in np.atleast_1d(xs):
        lo, hi = 0.0, 1.0
        for _ in range(70):
            th = 0.5*(lo + hi); p = 0.5*(1 + np.tanh(0.5*(x + w*th - S)))
            if (p*dens).sum() > th: lo = th
            else: hi = th
        p = 0.5*(1 + np.tanh(0.5*(x + w*th - S))); psi = (p*(1 - p)*dens).sum()/(p*dens).sum()
        A.append((1 - w*th*psi)/psi); TH.append(th)
    return np.array(A), np.array(TH)

XS = np.linspace(-18, 16, 700)
def fit_curve(groups, k_grid, om_grid, model, kind="mf"):
    """groups: list of (T, a, Q, sa, sQ) arrays per temperature. model 'M0' (line), 'MP' (line + patch step).
    Orthogonal-distance chi2 with the model curve sampled densely in x. Returns chi2, E, k, omega_H."""
    best = None
    for k in k_grid:
        for om in (om_grid if model == "MP" else [0.0]):
            cur = []
            for T, a, Q, sa, sQ in groups:
                RT = R*T
                if model == "M0": ac = np.linspace(0.5*RT, 6*RT, 600); rc = 0*ac
                else: A, L = local_curve(k, om/RT, XS, kind); ac = A*RT; rc = om*L
                cur.append((ac, rc))
            E = 50.0
            for _ in range(4):
                num = den = chi = 0.0; idx = []
                for (T, a, Q, sa, sQ), (ac, rc) in zip(groups, cur):
                    Qc = E - k*ac + rc
                    d2 = ((a[:, None] - ac[None])/sa[:, None])**2 + ((Q[:, None] - Qc[None])/sQ[:, None])**2
                    j = d2.argmin(1); idx.append(j); chi += d2[np.arange(len(a)), j].sum()
                    num += ((Q - (-k*ac[j] + rc[j]))/sQ**2).sum(); den += (1/sQ**2).sum()
                E = num/den
            if best is None or chi < best[0]: best = (chi, E, k, om)
    return best

def fit_param(groups, k_grid, om_grid, model, kind="qc", ugrid=None):
    """Fit in the (a_rec, Q) plane with each point placed on the model curve by its own pressure: x_i = ln P_i + u_T, one
    free offset u_T per temperature (it absorbs Emax/RT and the standard entropy), so the points keep their order and
    spacing along the curve (no nearest-point matching, hence no bias towards curves with a hook). groups: list of
    (T, lnP, a, Q, sa, sQ). model 'M0' (line; then the offsets are irrelevant) or 'MP' (line + patch step).
    Returns chi2, E, k, omega_H."""
    best = None
    for k in k_grid:
        for om in (om_grid if model == "MP" else [0.0]):
            if model == "M0":
                a = np.concatenate([g[2] for g in groups]); Q = np.concatenate([g[3] for g in groups])
                sQ = np.concatenate([np.sqrt(g[5]**2 + (k*g[4])**2) for g in groups]); y = Q + k*a
                E = np.sum(y/sQ**2)/np.sum(1/sQ**2); chi = np.sum(((y - E)/sQ)**2)
                if best is None or chi < best[0]: best = (chi, E, k, om)
                continue
            curves = []
            for T, lnP, a, Q, sa, sQ in groups:
                RT = R*T; x, A, L = local_full(k, om/RT, kind)
                u0 = np.median(x[np.argmin(np.abs(A - a.min()/RT))] - lnP.min())       # rough start
                us = u0 + np.linspace(-12, 12, 481)
                xi = lnP[None, :] + us[:, None]
                curves.append((np.interp(xi, x, A)*RT, om*np.interp(xi, x, L)))
            E = 50.0
            for _ in range(4):
                chi = 0.0; num = den = 0.0
                for (T, lnP, a, Q, sa, sQ), (Ac, Rc) in zip(groups, curves):
                    d2 = (((a - Ac)/sa)**2 + ((Q - (E - k*Ac + Rc))/sQ)**2).sum(1); j = d2.argmin()
                    chi += d2[j]; num += ((Q + k*Ac[j] - Rc[j])/sQ**2).sum(); den += (1/sQ**2).sum()
                E = num/den
            if best is None or chi < best[0]: best = (chi, E, k, om)
    return best

def outer_branch(k, w, kind="qc"):
    """the patch curve as a single-valued function of a/RT: the branch after the turning point of a/RT (for z f > 1 the
    curve first moves to a < RT, m > 1, and turns back); returns increasing a/RT and r/omega_H"""
    x, A, L = local_full(k, w, kind); j = np.argmin(A[x < 5]); A, L = A[j:], L[j:]
    keep = np.r_[True, np.diff(A) > 0]; return A[keep], L[keep]

def fit_branch(groups, k_grid, om_grid, kind="qc"):
    """Fit Q = E - k a + omega_H Phi(a/RT; k, omega_H/RT) in the (a_rec, Q) plane, Phi the outer branch of the patch curve;
    omega_H = 0 is the straight line (M0), so the two are nested. groups: list of (T, a, Q, sa, sQ); the error in a enters
    as k*sa. Returns a dict {omega_H: (chi2, E, k)} minimized over k, and the overall best (chi2, E, k, omega_H)."""
    prof = {}
    for om in om_grid:
        for k in k_grid:
            base = []; wt = []; y = []
            for T, a, Q, sa, sQ in groups:
                RT = R*T
                if om == 0: rr = 0*a
                else: A, L = outer_branch(k, om/RT, kind); rr = om*np.interp(a/RT, A, L)
                base.append(-k*a + rr); y.append(Q); wt.append(1/(sQ**2 + (k*sa)**2))
            base = np.concatenate(base); y = np.concatenate(y); wt = np.concatenate(wt)
            E = np.sum(wt*(y - base))/np.sum(wt); chi = np.sum(wt*(y - base - E)**2)
            if om not in prof or chi < prof[om][0]: prof[om] = (chi, E, k)
    om = min(prof, key=lambda o: prof[o][0]); return prof, (prof[om][0], prof[om][1], prof[om][2], om)

def _ordered_match(d2):
    """minimal sum of d2[i, j_i] over non-decreasing j_i (points in order of pressure along the curve); returns the sum"""
    c = d2[0].copy()
    for i in range(1, d2.shape[0]): c = d2[i] + np.minimum.accumulate(c)
    return c.min()

def fit_order(groups, k_grid, om_grid, kind="qc"):
    """Fit in the (a_rec, Q) plane to the full patch curve (both branches), each isotherm's points matched to the curve in
    their order of pressure (order-preserving nearest matching: no back-and-forth along the hook). omega_H = 0 is the
    straight line (on a >= RT), so the models are nested. groups: list of (T, a, Q, sa, sQ) with points in order of pressure.
    Returns the profile {omega_H: (chi2, E, k)} and the best (chi2, E, k, omega_H)."""
    prof = {}
    for om in om_grid:
        for k in k_grid:
            cur = []
            for T, a, Q, sa, sQ in groups:
                key = (kind, round(float(k), 4), round(float(om), 4), float(T))
                if key not in _SUB:
                    RT = R*T; x, A, L = local_full(k, om/RT, kind); s = (x > -16) & (A < 2.6)
                    idx = np.linspace(0, s.sum() - 1, 900).astype(int); _SUB[key] = (A[s][idx]*RT, om*L[s][idx])
                cur.append(_SUB[key])
            E = 50.0
            for _ in range(3):
                chi = 0.0; num = den = 0.0
                for (T, a, Q, sa, sQ), (ac, rc) in zip(groups, cur):
                    Qc = E - k*ac + rc
                    d2 = ((a[:, None] - ac[None])/sa[:, None])**2 + ((Q[:, None] - Qc[None])/sQ[:, None])**2
                    chi += _ordered_match(d2)
                    j = d2.argmin(1); num += ((Q + k*ac[j] - rc[j])/sQ**2).sum(); den += (1/sQ**2).sum()
                E = num/den
            if om not in prof or chi < prof[om][0]: prof[om] = (chi, E, k)
    om = min(prof, key=lambda o: prof[o][0]); return prof, (prof[om][0], prof[om][1], prof[om][2], om)
