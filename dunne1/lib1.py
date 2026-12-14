#!/usr/bin/env python3
"""Dunne 1996 Part 1 (silicalite): data access and the homogeneous mean-field model in the heat-slope plane.
Model (one kind of site, Fowler-Guggenheim; article II with a single patch): theta/(1-theta) = K P exp(omega_G theta/RT),
a_rec/RT = 1/m = 1/(1-theta) - (omega_G/RT) theta,  Q = E + omega_H theta.  In the (a_rec, Q) plane the curve depends on
E, omega_H and omega_G only (no capacity): it leaves the anchor (RT, E) with slope omega_H/(RT - omega_G) and tends to
the horizontal line E + omega_H."""
import numpy as np, pandas as pd, os
R = 8.314462618e-3
HERE = os.path.dirname(os.path.abspath(__file__))
D = pd.read_csv(os.path.join(HERE, "dunne1_tables.csv"))
def slope(lnP, lnn, h=2):
    """local slope m = dln n/dln P: quadratic in ln P over 2h+1 points (fewer at the ends)"""
    m = np.empty_like(lnP)
    for i in range(len(lnP)):
        j0, j1 = max(0, i-h), min(len(lnP), i+h+1)
        c = np.polyfit(lnP[j0:j1]-lnP[i], lnn[j0:j1], 2 if j1-j0 >= 4 else 1); m[i] = c[-2]
    return m
def sig_m(P, n, rng, N=300, sP=0.01, sn=0.015):
    """standard deviation of the local slope under independent relative errors (those of paper I)"""
    return np.std([slope(np.log(P*(1+sP*rng.standard_normal(len(P)))), np.log(n*(1+sn*rng.standard_normal(len(n))))) for _ in range(N)], axis=0)
def blocks(gas=None, table=None):
    for (tb, b), g in D.groupby(["table", "block"], sort=False):
        if (gas is None or g.gas.iloc[0] == gas) and (table is None or tb == table): yield g
def calor(g, rng):
    """adsorption points of a Table-5 block: P, n, m, sigma_m, a_rec, and per dose with a heat: n_mid, a_mid, sigma_a, Q"""
    a = g[g.desorption == 0]; T = a.T_C.iloc[0] + 273.15; P = a.P_Torr.values; n = a.n_mmol_g.values; Q = a.Qst_kJ_mol.values
    m = slope(np.log(P), np.log(n)); sm = sig_m(P, n, rng); ar = R*T/m
    n0 = np.r_[0.0, n[:-1]]; a0 = np.r_[ar[0], ar[:-1]]; s = ~np.isnan(Q)
    return dict(T=T, P=P, n=n, m=m, sm=sm, a=ar, nmid=(0.5*(n0+n))[s], amid=(0.5*(a0+ar))[s], sa=(ar*sm/m)[s], Q=Q[s])
def curve(E, oH, oG, RT, th=None):
    th = np.linspace(0, 0.995, 3000) if th is None else th
    return th, RT*(1/(1-th) - oG*th/RT), E + oH*th
