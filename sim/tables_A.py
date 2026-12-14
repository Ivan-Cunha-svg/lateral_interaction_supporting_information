#!/usr/bin/env python3
"""LaTeX tables of stage A for the Supporting Information: tables/tabS_A1.tex, tabS_A2.tex, tabS_A3.tex (and tabS_FS.tex)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lattice_mc import R
EMAX, T0, E0 = 50.0, 300.0, 40.0; RT = R*T0
load = lambda p: [json.loads(l) for l in open(f"results/{p}.jsonl")] if os.path.exists(f"results/{p}.jsonl") else []
os.makedirs("tables", exist_ok=True)
A1, A2, A3, FS = load("A1"), load("A2"), load("A3"), load("FS")

# ---- A1: chi2/dof and max |z| of MC vs exact, 25 points per edge
L = [r"\begin{tabular}{l" + "c"*6 + "}", r"\toprule",
     r" & $\theta$ & $m$ & $\Qz$ & $\tau_n$ (direct) & $c$ (direct) & $\acal$ (differences) \\", r"\midrule"]
for k in (1, 2, 3):
    r = sorted([x for x in A1 if x["k"] == k], key=lambda x: x["theta"])
    cells = []
    for q in ("theta", "m", "Q", "tau_n", "c"):
        z = np.array([(x[q] - x["exact"][q])/x[q + "_se"] for x in r]); cells.append(f"{np.mean(z**2):.2f} ({np.abs(z).max():.1f})")
    lt = np.log([x["theta"] for x in r]); Q = np.array([x["Q"] for x in r]); Qx = np.array([x["exact"]["Q"] for x in r])
    Qse = np.array([x["Q_se"] for x in r]); den = lt[2:] - lt[:-2]
    z = (-(Q[2:] - Q[:-2])/den + (Qx[2:] - Qx[:-2])/den)/(np.hypot(Qse[2:], Qse[:-2])/den)
    cells.append(f"{np.mean(z**2):.2f} ({np.abs(z).max():.1f})")
    L.append(f"$k={k}$ & " + " & ".join(cells) + r" \\")
L.append(r"\midrule")
row = []
for k in (1, 2, 3):
    r = [x for x in A1 if x["k"] == k]
    se_t = np.median([x["tau_n_se"]*RT/x["m"] for x in r])
    lt = np.log(sorted(x["theta"] for x in r)); rr = sorted(r, key=lambda x: x["theta"]); Qse = np.array([x["Q_se"] for x in rr])
    se_fd = np.median(np.hypot(Qse[2:], Qse[:-2])/(lt[2:] - lt[:-2]))
    row.append((k, se_t, se_fd))
L.append(r"\multicolumn{7}{l}{median standard error of $\acal$ (kJ/mol): direct, " + ", ".join(f"{a:.2f}" for _, a, _ in row)
         + "; differences, " + ", ".join(f"{b:.2f}" for _, _, b in row) + r" for $k=1,2,3$} \\")
L += [r"\bottomrule", r"\end{tabular}"]
open("tables/tabS_A1.tex", "w").write("\n".join(L) + "\n")

# ---- A2: fluctuation vs Clausius-Clapeyron
L = [r"\begin{tabular}{llr@{\,$\pm$\,}lr@{\,$\pm$\,}lr@{\,$\pm$\,}lr@{\,$\pm$\,}l}", r"\toprule",
     r"system & $\theta$ & \multicolumn{2}{c}{$\Qz$, fluctuation} & \multicolumn{2}{c}{$\Qz$, isosteres} & "
     r"\multicolumn{2}{c}{$c$, fluctuation} & \multicolumn{2}{c}{$c$, isosteres} \\",
     r" & & \multicolumn{2}{c}{(kJ/mol)} & \multicolumn{2}{c}{(kJ/mol)} & \multicolumn{2}{c}{(J\,mol$^{-1}$\,K$^{-1}$)} & \multicolumn{2}{c}{(J\,mol$^{-1}$\,K$^{-1}$)} \\", r"\midrule"]
names = {"hom05": r"homogeneous, $\varepsilon/RT=0.5$", "k2w1": r"edge $k=2$, $\omega/RT=1$"}
for sname in ("hom05", "k2w1"):
    first = True
    for th in sorted(set(x["theta_target"] for x in A2 if x["sys"] == sname)):
        rr = sorted([x for x in A2 if x["sys"] == sname and x["theta_target"] == th and x["pass_"] == 2], key=lambda x: x["T"])
        if len(rr) < 3: continue
        u = np.array([1/x["T"] for x in rr]); y = np.array([-(x["lnz"] + np.log(th/x["theta"])/x["m"]) for x in rr])
        ys = np.array([x["theta_se"]/(x["theta"]*x["m"]) for x in rr])
        A = np.linalg.inv(np.vander(u - 1/T0, 3)); coef = A @ y; cov = A @ np.diag(ys**2) @ A.T
        x3 = rr[1]; Qf = x3["Q"] - x3["tau_n"]*RT/x3["m"]*np.log(th/x3["theta"])
        cc, cc_se = -2*R*coef[0]/T0**2, 2*R*np.sqrt(cov[0, 0])/T0**2
        L.append((names[sname] if first else "") + f" & {th:.2f} & {Qf:.3f} & {x3['Q_se']:.3f} & {R*coef[1]:.3f} & {R*np.sqrt(cov[1,1]):.3f}"
                 f" & {1e3*x3["c"]:.2f} & {1e3*x3["c_se"]:.2f} & {1e3*cc:.2f} & {1e3*cc_se:.2f} \\\\")
        first = False
L += [r"\bottomrule", r"\end{tabular}"]
open("tables/tabS_A2.tex", "w").write("\n".join(L) + "\n")

# ---- FS: law residual by size, topography (omega/RT = 2) and omega = 0
if FS:
    keys = [(0.0, "random"), (2.0, "random"), (2.0, "4"), (2.0, "16")]
    lab = {(0.0, "random"): r"$\omega=0$", (2.0, "random"): r"random", (2.0, "4"): r"$\ell=4$", (2.0, "16"): r"$\ell=16$"}
    L = [r"\begin{tabular}{ll" + "r"*8 + "}", r"\toprule",
         r" & $L$ & \multicolumn{8}{c}{$\theta$} \\", r" & & " + " & ".join(f"{t:g}" for t in (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)) + r" \\", r"\midrule"]
    for key in keys:
        for Ls in (64, 128, 256):
            cells = []
            for th in (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
                rr = [x for x in FS if (x["omega_RT"], str(x["topo"])) == key and x["L"] == Ls and x["theta_target"] == th]
                v = np.array([x["Q"] + 2*RT/x["m"] - EMAX for x in rr])
                se = v.std(ddof=1)/np.sqrt(len(v)) if len(v) > 1 else np.hypot(rr[0]["Q_se"], 2*RT*rr[0]["m_se"]/rr[0]["m"]**2)
                cells.append(f"{v.mean():+.2f}({max(1, round(100*se)):d})")
            L.append((lab[key] if Ls == 64 else "") + f" & {Ls} & " + " & ".join(cells) + r" \\")
        L.append(r"\addlinespace")
    L = L[:-1] + [r"\bottomrule", r"\end{tabular}"]
    open("tables/tabS_FS.tex", "w").write("\n".join(L) + "\n")
print(open("tables/tabS_A1.tex").read()); print(open("tables/tabS_A2.tex").read())
