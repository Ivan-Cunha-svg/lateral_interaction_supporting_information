#!/usr/bin/env python3
"""Grand-canonical Monte Carlo of a lattice gas on a heterogeneous surface (article II, simulation section).

Model. Square lattice L x L, periodic, one molecule per site. Site i has depth E_i (kJ/mol, > 0 = bound). Nearest neighbours
interact with pair energy eps(T) = eps_H - T eps_S (> 0 = attraction); omega = z eps = 4 eps is the interaction per molecule at
full coverage, the omega of the paper. Grand-canonical weight, with ln z the reduced activity (P/P0, P0 constant):
    w(n) = exp[ ln z * N + beta * sum_i n_i E_i + beta * eps(T) * S ],   S = number of occupied nearest-neighbour pairs.
Update: heat bath on the two sublattices of a checkerboard (exact for nearest-neighbour interactions, detailed balance).

Measured per sweep: N and e = sum_i n_i E_i + eps_H S (the energy released, i.e. minus the enthalpy of the configuration).
Estimators (Q_z is the heat on the activity scale; with P0 constant Q_st = Q_z):
    m     = Var(N)/<N>                                   local slope of the isotherm
    Q_z   = Cov(N, e)/Var(N)                             isosteric heat (fluctuation formula)
    d     = e - Q_z N
    tau_n = -beta k(N,N,d)/k(N,N)                        scale ratio  (a_cal = tau_n RT/m, Maxwell relation)
    c     = dQ_z/dT|_n = -R beta^2 k(N,d,d)/k(N,N)        heat coefficient (minus the configurational heat capacity)
k(.,.,.) are joint cumulants. All follow from derivatives of ln w with respect to ln z and beta; d ln w/d beta = e holds
also with an entropic pair term, because eps_S enters w without beta.
Errors: jackknife over B blocks of the production run."""
import numpy as np
from numba import njit

R = 8.314462618e-3   # kJ/mol/K

@njit(cache=True)
def _sweeps(occ, base, coup, ener, epsH, nsweep, record, seed, outN, oute):
    np.random.seed(seed)
    L = occ.shape[0]
    for s in range(nsweep):
        for par in range(2):
            for i in range(L):
                ip = i + 1 if i + 1 < L else 0
                im = i - 1 if i > 0 else L - 1
                j0 = (i + par) % 2
                for j in range(j0, L, 2):
                    jp = j + 1 if j + 1 < L else 0
                    jm = j - 1 if j > 0 else L - 1
                    nb = occ[ip, j] + occ[im, j] + occ[i, jp] + occ[i, jm]
                    x = base[i, j] + coup*nb
                    if x > 0:
                        p = 1.0/(1.0 + np.exp(-x))
                    else:
                        ex = np.exp(x); p = ex/(1.0 + ex)
                    occ[i, j] = 1 if np.random.random() < p else 0
        if record:
            N = 0; e = 0.0; S = 0
            for i in range(L):
                ip = i + 1 if i + 1 < L else 0
                for j in range(L):
                    if occ[i, j] == 1:
                        N += 1; e += ener[i, j]
                        jp = j + 1 if j + 1 < L else 0
                        S += occ[ip, j] + occ[i, jp]
            outN[s] = N; oute[s] = e + epsH*S

def run_point(ener, lnz, T, epsH=0.0, epsS=0.0, nequil=2000, nprod=20000, start="empty", seed=0):
    """One state point. ener: (L, L) site depths in kJ/mol. Returns the time series (N, e) of the production run."""
    L = ener.shape[0]; beta = 1.0/(R*T); eps = epsH - T*epsS
    occ = np.zeros((L, L), np.int64) if start == "empty" else np.ones((L, L), np.int64)
    base = lnz + beta*ener; coup = beta*eps
    dN = np.zeros(1, np.int64); de = np.zeros(1)
    _sweeps(occ, base, coup, ener, epsH, nequil, False, seed, dN, de)
    N = np.zeros(nprod, np.int64); e = np.zeros(nprod)
    _sweeps(occ, base, coup, ener, epsH, nprod, True, seed + 1, N, e)
    return N.astype(float), e

def block_sums(N, e, B=20):
    """Per-block sums of products of the centred series n = N - <N>, h = e - <e> up to third order:
    columns [count, n, h, nn, nh, hh, nnn, nnh, nhh, hhh]. Enough to rebuild every estimator and its jackknife error."""
    n = N - N.mean(); h = e - e.mean(); nb = len(N)//B
    cols = [np.ones_like(n), n, h, n*n, n*h, h*h, n*n*n, n*n*h, n*h*h, h*h*h]
    return np.array([[c[b*nb:(b + 1)*nb].sum() for c in cols] for b in range(B)]), N.mean(), e.mean()

def est_from_sums(S, T, meanN):
    """Estimators from aggregated block sums S (length 10); meanN = the shift that was subtracted from N."""
    beta = 1.0/(R*T); C = S[0]; En, Eh = S[1]/C, S[2]/C
    Enn, Enh, Ehh = S[3]/C, S[4]/C, S[5]/C; Ennn, Ennh, Enhh = S[6]/C, S[7]/C, S[8]/C
    kNN = Enn - En*En; kNe = Enh - En*Eh; Q = kNe/kNN
    k3 = lambda abc, ab_c, ac_b, bc_a, a, b, c: abc - ab_c - ac_b - bc_a + 2*a*b*c
    kNNN = Ennn - 3*Enn*En + 2*En**3
    kNNe = Ennh - Enn*Eh - 2*Enh*En + 2*En*En*Eh
    kNee = Enhh - Ehh*En - 2*Enh*Eh + 2*En*Eh*Eh
    kNNd = kNNe - Q*kNNN                                     # k(N,N,e - Q N)
    kNdd = kNee - 2*Q*kNNe + Q*Q*kNNN                        # k(N,d,d)
    Nm = meanN + En
    return dict(N=Nm, m=kNN/Nm, Q=Q, tau_n=-beta*kNNd/kNN, c=-R*beta**2*kNdd/kNN, s=Nm*kNNN/kNN**2 - 1.0)

def est_blocks(blocks, T, meanN, Ns):
    """Point estimates and jackknife standard errors from the block sums."""
    B = len(blocks); tot = blocks.sum(0); full = est_from_sums(tot, T, meanN)
    jk = [est_from_sums(tot - blocks[b], T, meanN) for b in range(B)]
    out = {}
    for k in ("N", "m", "Q", "tau_n", "c", "s"):
        v = np.array([j[k] for j in jk]); out[k] = full[k]; out[k + "_se"] = np.sqrt((B - 1)/B*((v - v.mean())**2).sum())
    out["theta"], out["theta_se"] = out["N"]/Ns, out["N_se"]/Ns
    h1 = est_from_sums(blocks[:B//2].sum(0), T, meanN)["N"]; h2 = est_from_sums(blocks[B//2:].sum(0), T, meanN)["N"]
    out["theta_half_diff"] = (h2 - h1)/Ns                   # drift check: second half minus first half
    return out

def _est(N, e, T):
    beta = 1.0/(R*T); n = N - N.mean(); h = e - e.mean()
    kNN = (n*n).mean(); kNe = (n*h).mean()
    if kNN <= 0: return dict(theta=np.nan, m=np.nan, Q=np.nan, tau_n=np.nan, c=np.nan)
    Q = kNe/kNN; d = h - Q*n
    return dict(N=N.mean(), m=kNN/N.mean(), Q=Q, tau_n=-beta*(n*n*d).mean()/kNN, c=-R*beta**2*(n*d*d).mean()/kNN)

def estimates(N, e, T, Ns, B=20):
    """Point estimates and jackknife standard errors over B blocks; also the integrated autocorrelation time of N."""
    full = _est(N, e, T); full["theta"] = full["N"]/Ns
    nb = len(N)//B; jk = []
    for b in range(B):
        keep = np.ones(len(N), bool); keep[b*nb:(b + 1)*nb] = False
        jk.append(_est(N[keep], e[keep], T))
    out = {}
    for k in ("m", "Q", "tau_n", "c"):
        v = np.array([j[k] for j in jk]); out[k] = full[k]; out[k + "_se"] = np.sqrt((B - 1)/B*((v - v.mean())**2).sum())
    out["theta"] = full["theta"]; out["theta_se"] = N.reshape(B, -1).mean(1).std(ddof=1)/np.sqrt(B)/Ns
    out["tau_int"] = tau_int(N)
    return out

def tau_int(x, cmax=2000):
    """Integrated autocorrelation time (sweeps), Sokal's automatic window (c = 6)."""
    x = x - x.mean(); n = len(x); f = np.fft.rfft(x, 2*n); ac = np.fft.irfft(f*np.conj(f))[:n]; ac /= ac[0]
    t = 0.5
    for w in range(1, min(cmax, n)):
        t += ac[w]
        if w >= 6*t: break
    return t

# ---------------------------------------------------------------- surfaces
def edge_energies(Ns, k, Emax, W):
    """Stratified sample of a power-law edge, -G' = k (Emax - E)^(k-1)/W^k on [Emax - W, Emax], sorted ascending."""
    u = (np.arange(Ns) + 0.5)/Ns
    return np.sort(Emax - W*u**(1.0/k))

def arrange(Es, L, topo, rng):
    """Place the sorted energies Es on an L x L lattice. topo = 'random' or a correlation length ell (sites): a periodic
    Gaussian random field smoothed over ell, mapped onto the energies by rank, so that the distribution is exactly the same."""
    if topo == "random":
        return rng.permutation(Es).reshape(L, L)
    ell = float(topo)
    g = rng.standard_normal((L, L)); kx = np.fft.fftfreq(L)[:, None]; ky = np.fft.fftfreq(L)[None, :]
    field = np.real(np.fft.ifft2(np.fft.fft2(g)*np.exp(-2*(np.pi*ell)**2*(kx**2 + ky**2))))
    out = np.empty(L*L); out[np.argsort(field.ravel())] = Es
    return out.reshape(L, L)

def exact_independent(ener, lnz, T):
    """Exact theta, m, Q_z, tau_n, c for independent sites (eps = 0) on the given lattice (Langmuir occupation)."""
    beta = 1.0/(R*T); E = ener.ravel(); p = 1.0/(1.0 + np.exp(-(lnz + beta*E)))
    v = p*(1 - p); t3 = v*(1 - 2*p)                       # 2nd and 3rd cumulants of one occupation number
    kNN = v.sum(); Q = (v*E).sum()/kNN; D = E - Q
    return dict(theta=p.mean(), m=kNN/p.sum(), Q=Q, tau_n=-beta*(t3*D).sum()/kNN, c=-R*beta**2*(t3*D*D).sum()/kNN)
