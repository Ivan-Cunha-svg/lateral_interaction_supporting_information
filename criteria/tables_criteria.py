#!/usr/bin/env python3
"""LaTeX tables of Online Resource 1 built from the outputs of the scripts of this folder:
   tables/tabS_width.tex       width scan in mean field (width_scan_output.txt)
   tables/tabS_criteria_mc.tex criteria on the 30 simulated isotherms (criteria_mc_output.txt, stage B)
   tables/tabS_criteria_cd.tex criteria on the runs with an entropic part and on the design of paper I (stages C, D)
   tables/tabS_isotherms.tex   the 44 measured isotherms (criteria_measured_output.txt)
Usage: python3 tables_criteria.py   (after the scripts that write the outputs)"""
import pathlib, re

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "tables"; OUT.mkdir(exist_ok=True)
num = lambda x: x.replace("-", "$-$").replace("+", "$+$")

# ---------------------------------------------------------------------------------------------- width scan
txt = (HERE / "width_scan_output.txt").read_text()
blocks = {}
for name in ("patchwise (local FG)", "random (BW)"):
    b = txt[txt.index(name):]
    rows = [l.split("|") for l in b.splitlines()[2:15]]
    blocks[name] = [(r[0].split()[0], r[0].split()[1], [c.split()[0] for c in r[1:]]) for r in rows]
lines = [r"\begin{tabular}{cc@{\qquad}cccc@{\qquad}cccc}", r"\toprule",
         r" & & \multicolumn{4}{c}{patchwise, $\omega/RT=$} & \multicolumn{4}{c}{random, $\omega/RT=$} \\",
         r"$W/RT$ & $\sigma_E/RT$ & 0 & 0.3 & 0.5 & 0.8 & 0 & 0.3 & 0.5 & 0.8 \\", r"\midrule"]
for (W, sg, a), (_, _, b) in zip(blocks["patchwise (local FG)"], blocks["random (BW)"]):
    lines.append(f"{W} & {sg} & " + " & ".join(num(x) for x in a + b) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "tabS_width.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------------------------------------- simulations
txt = (HERE / "criteria_mc_output.txt").read_text()
pat = re.compile(r"^\s+(.*?)\s*\| m > 1:\s*(.*?)\s*\| K_ap: (.*)$")


def slope_cell(s):
    q = re.match(r"(\d+) loadings, up to theta = ([\d.]+); m max ([\d.]+) \(\+(\d+) s\)", s)
    if q:
        return f"{q.group(3)} ({q.group(4)}); {q.group(1)}; $\\theta\\le{q.group(2)}$"
    return "--- (" + num(re.search(r"largest ([-+][\d.]+) s", s).group(1)) + ")"


def aff_cell(s):
    q = re.match(r"rises from ([\d.]+) to ([\d.]+): \+([\d.]+) \+- ([\d.]+) \(\+([\d.]+) s\)", s)
    if q:
        met = float(q.group(5)) >= 3
        return (f"$+{q.group(3)}\\pm{q.group(4)}$ ({q.group(5)})", f"{q.group(1)} to {q.group(2)}", "yes" if met else "no")
    return ("no rise (" + num(re.search(r"largest step ([-+][\d.]+) s", s).group(1)) + ")", "---", "no")


def rows_of(section):
    a = txt.index(section); b = txt.find("\n===", a)
    return [pat.match(l).groups() for l in txt[a:b if b > 0 else None].splitlines() if pat.match(l)]


lines = [r"\begin{tabular}{rlrlllc}", r"\toprule",
         r"$k$ & surface & $\omega/RT$ & largest $m$ ($\sigma$); loadings; range & rise of $\ln K_{\mathrm{ap}}$ ($\sigma$) & range of $\theta$ & met \\", r"\midrule"]
last = None
for name, s1, s2 in rows_of("=== Stage B"):
    k, topo, om = re.match(r"k = (\d), (.*?)\s*, ([-+][\d.]+) RT", name).groups()
    if last and last != k:
        lines.append(r"\addlinespace")
    last = k
    a = aff_cell(s2)
    lines.append(f"{k} & {topo.replace('l = ', '$\\ell=') + ('$' if 'l = ' in topo else '')} & {num(om.replace('+', ''))} & {slope_cell(s1)} & {a[0]} & {a[1]} & {a[2]} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "tabS_criteria_mc.tex").write_text("\n".join(lines) + "\n")

lines = [r"\begin{tabular}{llllc}", r"\toprule",
         r"system & largest $m$ ($\sigma$); loadings; range & rise of $\ln K_{\mathrm{ap}}$ ($\sigma$) & range of $\theta$ & met \\", r"\midrule"]
for name, s1, s2 in rows_of("=== Stage C"):
    name = (name.replace("omega_G = ", "$\\omega_G=").replace(" RT", "\\,RT$").replace("omega_S = 10", "$\\omega_S=10$\\,J\\,mol$^{-1}$\\,K$^{-1}$")
            .replace("l = 16", "$\\ell=16$").replace("k = 2", "$k=2$"))
    a = aff_cell(s2)
    lines.append(f"{name} & {slope_cell(s1)} & {a[0]} & {a[1]} & {a[2]} \\\\")
lines.append(r"\midrule")
for name, s1, s2 in rows_of("=== Stage D"):
    om, topo, T = re.match(r"(\d) RT, (.*?)\s*, (\d+) K", name).groups()
    a = aff_cell(s2)
    topo = topo.replace("l = ", "$\\ell=") + ("$" if "l = " in topo else "")
    lines.append(f"edge $k=2$, {topo}, $\\omega={'' if om == '1' else om}RT$, {T}\\,K & {slope_cell(s1)} & {a[0]} & {a[1]} & {a[2]} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "tabS_criteria_cd.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------------------------------------- measured isotherms
txt = (HERE / "criteria_measured_output.txt").read_text()
gasx = lambda g: re.sub(r"(\d)", r"$_\1$", g)
lines = [r"\begin{longtable}{@{}lllrlllll@{}}",
         r"\caption{The 44 measured isotherms of Dunne \emph{et al.}: adsorption points, range of loading, range of the slope $m$, "
         r"largest $(m-1)/\sigma_m$, trend of $\ln K_{\mathrm{ap}}$ per mmol/g in the resolved window (in standard errors in parentheses; "
         r"number of resolved points in brackets) and trend of the heat in kJ/mol per mmol/g (in standard errors in parentheses). "
         r"On silicalite, cal: calorimeter; vol: volumetric apparatus}\label{tab:S-iso}\\", r"\toprule",
         r"adsorbent & gas & $T$ ($^\circ$C) & points & $n$ (mmol/g) & $m$ & $\frac{m-1}{\sigma_m}$ & trend of $\ln K_{\mathrm{ap}}$ [points] & trend of the heat \\",
         r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
p1 = re.compile(r"^\s+(\S+) ([\d.]+) C(?: \((cal|vol)\))?\s*\|\s*(\d+) pts, n ([\d.]+)-([\d.]+) \| m ([\d.]+)-([\d.]+), largest \(m-1\)/s ([-+][\d.]+) \| K_ap: (.*?) \| (.*)$")
prev = None
for l in txt.splitlines():
    q = p1.match(l)
    if not q:
        continue
    name, T, src, npts, n0, n1, m1, m0, z, kap, heat = q.groups()
    gas, solid = (name.split("/") + ["silicalite"])[:2]
    if prev and prev != solid:
        lines.append(r"\addlinespace")
    prev = solid
    qk = re.match(r"\[(\d+) pts from n = ([\d.]+)\]\s+([-+][\d.]+) \+- ([\d.]+) \(\s*([-+][\d.]+) s\)", kap)
    kc = f"${qk.group(3)}\\pm{qk.group(4)}$ ({num(qk.group(5))}) [{qk.group(1)}]" if qk else "not resolved"
    qh = re.match(r"Q: ([-+][\d.]+) \+- ([\d.]+) \(([-+][\d.]+) s\)", heat)
    hc = f"${qh.group(1)}\\pm{qh.group(2)}$ ({num(qh.group(3))})" if qh else "---"
    lines.append(f"{solid}{'' if src is None else ' (' + src + ')'} & {gasx(gas)} & {T} & {npts} & {n0}--{n1} & {m1}--{m0} & {num(z)} & {kc} & {hc} \\\\")
lines.append(r"\end{longtable}")
(OUT / "tabS_isotherms.tex").write_text("\n".join(lines) + "\n")
print("written:", ", ".join(sorted(p.name for p in OUT.iterdir())))
