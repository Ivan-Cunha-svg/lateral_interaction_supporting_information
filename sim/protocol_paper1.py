#!/usr/bin/env python3
"""The heat-slope-plot protocol, as stated in the paper, with its two routes to the heat.

analyse(data, Ns, rng, heat=None, n_max=0.3)
  data : {T: (P, n)} arrays, P increasing. Isosteric route: three or more temperatures. Calorimetric route: the isotherm at
         the temperature of the calorimetry is enough; further temperatures are used only for the consistency check.
  heat : None (isosteric route) or (n_start, n_end, Q, sigma_Q), the doses of the calorimeter at the central temperature.
  Ns   : saturation capacity, used only for the cut n <= n_max Ns.
Nothing else is known to the protocol: no noise levels (other than the declared sigma_Q of the calorimeter), no model.

Steps (numbers are the thresholds of the paper):
 1. local slope m(P) at each temperature: linear regression of ln n on ln P in a moving window of 5 points, truncated at the
    ends of the data. The scatter s of the data (in ln n) is estimated once per isotherm, from the pooled residuals of
    local quadratic fits in the same windows; the standard error of m is s / sqrt(Sxx) of its window. a_rec = RT/m.
 2. heat.
    isosteric route: at the loadings of the central isotherm, ln P(n) of the other isotherms by linear interpolation in
      (ln n, ln P); weighted regression of ln P on 1/T; Q_st = -R * slope, with the error propagated from s/m.
    calorimetric route: the heat of each dose is attributed to the mean loading of the dose; ln P, m and a_rec of the
      central isotherm are interpolated (in ln n) to that loading. A dose whose mean loading is outside the measured
      isotherm (the first one, which starts at zero loading) is not used.
 3. two readings of the local scale: a_rec, and a_cal = -dQ_st/dln n, the slope of the weighted regression of Q_st on ln n
    over the admissible points. tau_n = a_cal/<a_rec> is the scale ratio, the thermal index at fixed loading (Maxwell relation).
 4. position index, over the admissible points outside the Henry regime, a_rec > 1.2 RT (at least 4 points):
      Lambda = 1 - slope of ln a_rec against ln Q_st (York regression, errors in both variables),
    the heat-slope plot read in logarithmic coordinates. Lambda = tau/tau_n exactly (tau: thermal index at fixed P), so that it
    needs one temperature in both routes. Its 95 % interval comes from the bootstrap samples of the plot.
    The thermal index itself is still reported, over the same points (at least 3): from the slopes (three or more
    temperatures), the median of the slopes of ln m against ln T at fixed P; from the heat (identity),
    tau = a_cal/<a_rec> - (<Q_st>/RT) dln m/dln P. When both are available their difference checks the two routes.
 5. admissible points: 0.08 <= m <= 1.15, n <= n_max Ns, heat available. Fewer than 5: abstention.
 6. shape:  Q_st increases with n (slope > 3 sigma)   -> lateral interactions, outside the framework
            all a_rec <= 1.2 RT                        -> Henry regime (tail not resolved)
            range of Q_st < max(RT, 5 sigma_Q)         -> homogeneous
            York regression of a_rec on Q_st (errors in both variables), parametric bootstrap for the 95 % intervals;
            interval of xi contains 0      -> exponential tail
            xi > 0:  Lambda <= 0.5 power-law tail;  Lambda > 0.5 Gumbel tail with growing scale
            xi < 0:  Lambda >= 4.25 and (when the dilute end has m >= 0.9) Henry plateau within 1.5 kJ/mol of E_iso - kRT
                                           -> end point;   Lambda < 4.25 -> stretched exponential, rho = Lambda;
                     Lambda not available (fewer than 4 points outside the Henry regime), or Henry plateau
                     inconsistent: "xi < 0, existence not decidable".
            A horizontal or ascending plot (exponential, growing scale, power law) is the scale of a tail only in the
            condensation regime, where the two readings of the scale coincide: with tau_n < 0.7 the verdict is "scales
            inconsistent". A descending plot is not submitted to this test: through the crossover to Henry's law the scale
            ratio falls below one for every tail.
"""
import numpy as np

R = 8.314462618e-3
M_MIN, M_MAX, N_MAX, MIN_PTS = 0.08, 1.15, 0.30, 5
LAM_END, LAM_POWER, M_HENRY, TOL_HENRY, HENRY_A, HOMOG_SIGMAS, TAUN_MIN, LAM_PTS = 4.25, 0.5, 0.90, 1.5, 1.2, 5.0, 0.7, 4
NBOOT = 200

def local_slopes(P, n, half=2):
    """m_i and se_i of the moving linear regressions of ln n on ln P, and the scatter s (in ln n) of the data about a smooth
    curve. The scatter is pooled over the isotherm from the residuals of local quadratic fits in the same windows, so that
    the curvature of the isotherm is not counted as noise."""
    x, y = np.log(P), np.log(n); N = len(x); m = np.empty(N); sxx = np.empty(N); ss = 0.0; dof = 0
    for i in range(N):
        a, b = max(0, i - half), min(N, i + half + 1); xx, yy = x[a:b], y[a:b]; xm = xx.mean()
        sxx[i] = ((xx - xm)**2).sum(); m[i] = ((xx - xm)*(yy - yy.mean())).sum()/sxx[i]
        if len(xx) >= 4:
            A = np.c_[np.ones_like(xx), xx - xm, (xx - xm)**2]; r = yy - A@np.linalg.lstsq(A, yy, rcond=None)[0]
            ss += (r*r).sum(); dof += len(xx) - 3
    s = np.sqrt(ss/max(dof, 1))
    return m, s/np.sqrt(sxx), s

def york(x, y, sx, sy, itmax=60, tol=1e-10):
    """York et al. (2004): best line y = a + b x with errors in both variables. x, y may have a leading batch axis."""
    wx, wy = 1.0/sx**2, 1.0/sy**2
    xm, ym = x.mean(-1, keepdims=True), y.mean(-1, keepdims=True)
    b = ((x - xm)*(y - ym)).sum(-1, keepdims=True)/((x - xm)**2).sum(-1, keepdims=True)
    for _ in range(itmax):
        W = wx*wy/(wx + b*b*wy); xb = (W*x).sum(-1, keepdims=True)/W.sum(-1, keepdims=True); yb = (W*y).sum(-1, keepdims=True)/W.sum(-1, keepdims=True)
        U, V = x - xb, y - yb; beta = W*(U/wy + b*V/wx); bn = (W*beta*V).sum(-1, keepdims=True)/(W*beta*U).sum(-1, keepdims=True)
        done = np.all(np.abs(bn - b) < tol*np.maximum(1.0, np.abs(b))); b = bn
        if done: break
    W = wx*wy/(wx + b*b*wy); xb = (W*x).sum(-1, keepdims=True)/W.sum(-1, keepdims=True); yb = (W*y).sum(-1, keepdims=True)/W.sum(-1, keepdims=True)
    return (yb - b*xb)[..., 0], b[..., 0]

def _isosteric_heat(data, sl, Ts, T0):
    """Q_st and its error at the loadings of the central isotherm"""
    P0, n0 = data[T0]; m0, se0, s0 = sl[T0]; N = len(P0); x = 1.0/Ts; Q = np.full(N, np.nan); sQ = np.full(N, np.nan)
    for i in range(N):
        lp = []; v = []
        for T in Ts:
            P, n = data[T]; m, se, s = sl[T]
            if T == T0:
                lp.append(np.log(P0[i])); v.append((s/max(m0[i], 0.05))**2); continue
            o = np.argsort(n); ln_n = np.log(n[o]); j = np.searchsorted(ln_n, np.log(n0[i]))
            if j == 0 or j == len(ln_n): break
            t = (np.log(n0[i]) - ln_n[j-1])/(ln_n[j] - ln_n[j-1]); lP = np.log(P[o])
            lp.append((1 - t)*lP[j-1] + t*lP[j]); mm = max(0.5*(m[o][j-1] + m[o][j]), 0.05)
            v.append(((1 - t)**2 + t**2)*(s/mm)**2)
        else:
            w = 1.0/np.array(v); xb = (w*x).sum()/w.sum(); sxx = (w*(x - xb)**2).sum()
            b = (w*(x - xb)*np.array(lp)).sum()/sxx; Q[i] = -R*b; sQ[i] = R/np.sqrt(sxx)
    return Q, sQ

def _tau_slopes(data, sl, Ts, T0):
    """thermal index at fixed P, at the pressures of the central isotherm, from the slopes at the several temperatures"""
    P0, n0 = data[T0]; m0 = sl[T0][0]; N = len(P0); tau = np.full(N, np.nan); lnT = np.log(Ts)
    if len(Ts) < 3: return tau
    for i in range(N):
        lm = []
        for T in Ts:
            P, n = data[T]; m = sl[T][0]
            if T == T0: mi = m0[i]
            elif P[0] <= P0[i] <= P[-1]: mi = np.interp(np.log(P0[i]), np.log(P), m)
            else: break
            if mi <= 0: break
            lm.append(np.log(mi))
        else:
            tau[i] = np.polyfit(lnT, lm, 1)[0]
    return tau

def analyse(data, Ns=1.0, rng=None, nboot=NBOOT, heat=None, n_max=N_MAX):
    rng = np.random.default_rng(0) if rng is None else rng
    Ts = np.array(sorted(data)); T0 = Ts[len(Ts)//2]; RT = R*T0
    sl = {T: local_slopes(*data[T]) for T in Ts}
    P0, n0 = data[T0]; m0, se0, s0 = sl[T0]
    tau0 = _tau_slopes(data, sl, Ts, T0)
    if heat is None:                                   # isosteric route: the points are those of the central isotherm
        route = "isosteric"; n, lnP, m, se = n0, np.log(P0), m0, se0; Q, sQ = _isosteric_heat(data, sl, Ts, T0); tau_s = tau0
    else:                                              # calorimetric route: the points are the doses, at their mean loading
        route = "calorimetric"; n1, n2, Q, sQ = (np.asarray(v, float) for v in heat); n = 0.5*(n1 + n2)
        o = np.argsort(n0); x0 = np.log(n0[o]); x = np.log(n); inside = (x >= x0[0]) & (x <= x0[-1])
        n, Q, sQ, x = n[inside], Q[inside], sQ[inside], x[inside]
        lnP = np.interp(x, x0, np.log(P0[o])); m = np.interp(x, x0, m0[o]); se = np.interp(x, x0, se0[o])
        fin = np.isfinite(tau0[o]); tau_s = np.interp(x, x0[fin], tau0[o][fin], left=np.nan, right=np.nan) if fin.sum() >= 2 else np.full(len(x), np.nan)
    a = RT/m; sa = RT*se/m**2
    ok = np.isfinite(Q) & (m >= M_MIN) & (m <= M_MAX) & (n <= n_max*Ns)
    out = dict(route=route, T0=float(T0), npts=int(ok.sum()), m_max=float(np.max(m0)), verdict=None, Eiso=np.nan, k=np.nan, xi=np.nan,
               tau=np.nan, tau_slopes=np.nan, tau_id=np.nan, Lam=np.nan, Lam_lo=np.nan, Lam_hi=np.nan, tau_n=np.nan, tau_n_se=np.nan, tau_id_se=np.nan, E_lo=np.nan, E_hi=np.nan, xi_lo=np.nan, xi_hi=np.nan,
               a_lo=np.nan, a_hi=np.nan, spread=np.nan, sQ=np.nan, henry_gap=np.nan, dQdn=np.nan,
               points=dict(n=n, lnP=lnP, m=m, a=a, sa=sa, Q=Q, sQ=sQ, ok=ok))
    if ok.sum() < MIN_PTS:
        out["verdict"] = "abstain"; return out
    Qw, aw, sQw, saw = Q[ok], a[ok], sQ[ok], sa[ok]
    sel = ok & (a > HENRY_A*RT)                        # outside the Henry regime
    v = tau_s[sel]; v = v[np.isfinite(v)]; tau_slopes = float(np.median(v)) if len(v) >= 3 else np.nan
    def scale_ratio(pts):                              # a_cal/<a_rec> and its standard error (from the errors of the heat)
        x = np.log(n[pts]); w = 1.0/sQ[pts]**2; xb = (w*x).sum()/w.sum(); sxx = (w*(x - xb)**2).sum()
        return -(w*(x - xb)*Q[pts]).sum()/sxx/a[pts].mean(), 1.0/np.sqrt(sxx)/a[pts].mean()
    tau_n, tau_n_se = scale_ratio(ok); tau_id = tau_id_se = np.nan
    if sel.sum() >= 3:
        r, r_se = scale_ratio(sel); x = lnP[sel]; y = np.log(m[sel]); xm = x.mean(); sxx = ((x - xm)**2).sum()
        c = ((x - xm)*(y - y.mean())).sum()/sxx; res = y - y.mean() - c*(x - xm)
        c_se = np.sqrt((res**2).sum()/max(sel.sum() - 2, 1)/sxx); qb = Q[sel].mean()/RT
        tau_id = float(r - qb*c); tau_id_se = float(np.hypot(r_se, qb*c_se))
    tau_med = tau_slopes if route == "isosteric" else tau_id
    lsel = sel & (Q > 0); Lam = np.nan                 # position index: the heat-slope plot in logarithmic coordinates
    if lsel.sum() >= LAM_PTS:
        Lam = 1.0 - float(york(np.log(Q[lsel]), np.log(a[lsel]), sQ[lsel]/Q[lsel], sa[lsel]/a[lsel])[1])
    w = 1.0/sQw**2; nb = (w*n[ok]).sum()/w.sum(); snn = (w*(n[ok] - nb)**2).sum(); dQdn = (w*(n[ok] - nb)*Qw).sum()/snn
    out.update(a_lo=aw.min()/RT, a_hi=aw.max()/RT, spread=Qw.max() - Qw.min(), sQ=float(np.median(sQw)), tau=tau_med,
               tau_slopes=tau_slopes, tau_id=tau_id, Lam=Lam, tau_n=float(tau_n), tau_n_se=float(tau_n_se), tau_id_se=tau_id_se, dQdn=float(dQdn))
    if dQdn > 3.0/np.sqrt(snn):
        out["verdict"] = "lateral"; return out
    if aw.max() <= HENRY_A*RT:
        out.update(verdict="Henry", Eiso=float(np.mean(Qw))); return out
    if out["spread"] < max(RT, HOMOG_SIGMAS*out["sQ"]):
        out.update(verdict="homogeneous", Eiso=float(np.sum(Qw/sQw**2)/np.sum(1/sQw**2))); return out
    a0, b0 = york(Qw, aw, sQw, saw); xi = float(b0); E = float(-a0/b0)
    Qb = Qw + sQw*rng.standard_normal((nboot, len(Qw))); ab = aw + saw*rng.standard_normal((nboot, len(aw)))
    with np.errstate(all="ignore"):
        ia, ib = york(Qb, ab, sQw, saw)
    good = np.isfinite(ib) & (ib != 0); xb_, Eb = ib[good], -ia[good]/ib[good]
    xi_lo, xi_hi = np.percentile(xb_, [2.5, 97.5]); E_lo, E_hi = np.percentile(Eb, [2.5, 97.5])
    out.update(xi=xi, Eiso=E, k=-1.0/xi, xi_lo=xi_lo, xi_hi=xi_hi, E_lo=E_lo, E_hi=E_hi)
    if np.isfinite(Lam):                               # interval of the position index, from the same bootstrap samples
        j = lsel[ok]; Ql, al = Qb[:, j], ab[:, j]; pos = (Ql > 0).all(1) & (al > 0).all(1)
        with np.errstate(all="ignore"):
            lb = 1.0 - york(np.log(Ql[pos]), np.log(al[pos]), sQw[j]/Qw[j], saw[j]/aw[j])[1]
        lb = lb[np.isfinite(lb)]
        if len(lb) >= 20: out["Lam_lo"], out["Lam_hi"] = (float(v) for v in np.percentile(lb, [2.5, 97.5]))
    if xi_lo <= 0.0 <= xi_hi: v = "exponential"
    elif xi_lo > 0: v = "undecided (xi > 0, no Lambda)" if np.isnan(Lam) else ("power law" if Lam <= LAM_POWER else "growing scale")
    else:                                              # descending plot: candidate for an end point
        hen = ok & (m >= M_HENRY); gap = np.nan
        if hen.sum() >= 2: gap = float(np.mean(Q[hen]) - (E + RT/xi)); out["henry_gap"] = gap      # plateau minus (E_iso - k RT)
        henry_ok = np.isfinite(gap) and abs(gap) <= TOL_HENRY
        if np.isnan(Lam): v = "xi < 0, not decidable"
        elif Lam < LAM_END: v = "stretched"
        elif np.isfinite(gap) and not henry_ok: v = "xi < 0, not decidable"
        else: v = "end point"
    if v in ("exponential", "growing scale", "power law") and np.isfinite(tau_n) and tau_n < TAUN_MIN:
        v = "scales inconsistent"
    out["verdict"] = v
    return out
