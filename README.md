# Supporting information: code, outputs and data (Online Resource 2)

**Lateral Interactions on Heterogeneous Adsorbents: Distribution-Free Criteria from the Isotherm and the Heat, Surface Topography and Monte Carlo Tests**

Journal: *Adsorption* (Springer Nature)

Author: Ivan E. Cunha, Department of Biological Sciences, Santa Catarina State University (UDESC), Laguna, Santa Catarina, Brazil.
Corresponding author: ivan.cunha@udesc.br

Repository: https://github.com/Ivan-Cunha-svg/lateral_interaction_supporting_information

This archive contains the code of the lattice Monte Carlo simulations, of the numerical checks and of the analyses of
the measured data, with their outputs, the raw results of every simulation, the transcribed data and the scripts of
the figures and tables. Everything is Python 3 (numpy, scipy, matplotlib; numba for the simulations). Each script is
run from its own folder, for example `cd criteria && python3 criteria_mc.py`. Random seeds are fixed in the scripts.
Section numbers S1 to S8 are those of Online Resource 1 (`Online_Resource_1.pdf`, also in the repository); "article" is the main
text. "Paper I" in the comments of the scripts is I. E. Cunha, *A General Heat–Slope Plot for Heterogeneous Adsorbents*,
ChemRxiv (2026), doi:10.26434/chemrxiv.15013228/v1.

## Contents

| folder | content | where it is used |
|---|---|---|
| `criteria/` | the three criteria: `criteria_measured.py` (apparent affinity and heat trend on the 44 measured isotherms), `criteria_mc.py` (slope and affinity criteria on the simulated isotherms), `criteria_mc_validation.py` (the same on the validation runs; control without interaction), `check_expansion.py` (bound on the apparent affinity; leading-order expansion; the two readings with dispersed site energies, in mean field), `width_scan.py` (mean-field scan of the width of the edge), `gcmc_check.py` with `gcmc_check_points.csv` (independent Monte Carlo check), `robustness_measured.py` (curvature of the Scatchard plot, length of the window of the slope and scatter of the data on the measured isotherms) and `robustness_null.py` (null test of the curvature; replication test), each with its `*_output.txt`; `tables_criteria.py` → `tables/` (Tables S1, S7, S8, S11; `tabS_robust_rows.tex` is written by `robustness_measured.py`, Table S13); `fig_criteria_data.py` → `fig_criteria_data.pdf` (Figure 3) | article Sections 2.2, 2.5, 3.4, 4.2, 4.6, Tables 3 and 6, Appendix A; S2, S4, S6, S7 |
| `sim/` | lattice Monte Carlo: `lattice_mc.py` (sampler and estimators), `mf.py` (mean fields), `stageA.py` (validation), `stageB.py` (production), `stageCD.py` (entropic part on the homogeneous lattice and on the edge; design of the heat–slope protocol), `stageE.py` (Gaussian site energies with athermal and entropic attractions: the two readings beyond mean field), `protocolD.py` with `protocol_paper1.py` and `edge_model.py` (the heat–slope protocol, unchanged), `fingerprints*.py` and `fp_lib.py` (complete-edge curves, fits of the step); `summarize_*.py`, `tables_*.py`; figure scripts `fig_B.py` (Figures 1 and S3), `fig_fingerprints.py` (Figure 2; written to the root of the archive), `fig_S_validation.py` (Figure S2), `figstyle.py` | article Sections 3.1, 4.1 to 4.5; S2 to S5 |
| `sim/results/` | raw block sums of every run (`A1`, `A2`, `A3`, `FS`: validation; `B`: production; `C`: entropic part; `D`: design of the protocol; `E`: Gaussian site energies; one JSON record per state point, with its activity), replicas of the protocol (`stageD_runs.csv.gz`) and the summaries from which the numbers of the text are taken (`stage*_summary.txt`, `stageE_readings.json`, `fingerprints_summary.txt`) | S2 to S5 |
| `sim/tables/` | LaTeX tables written by `tables_*.py` and by `summarize_E.py` (Table 5 of the article; Tables S2 to S6; `tab_E.tex` holds the rows of Table 4 of the article with three decimals) | article Tables 4 and 5; S2, S3, S4 |
| `henry_vs_emax/` | `henry_vs_emax.py` → `henry_vs_emax_output.txt` (protocol with truncated windows; run with `python3 henry_vs_emax.py 300`), `table_trunc.py` → `tabS_trunc.tex` (Table S9), `real_dunne2.py` → `real_dunne2_output.txt` (fixed-window lines on measured data) | article Section 4.4; S4, S6 |
| `dunne1/` | silicalite (Dunne et al. 1996, Part 1): `parse_tables.py` → `dunne1_tables.csv` (432 points), `lib1.py`, `survey1.py`, `fits1.py` (the two readings), `clapeyron1.py`, `sens1.py`, `verify1.py` with their outputs (collected in `resultados_dunne1.txt`), `fig_silicalite.py` (Figure 4) | article Section 4.6; S6 |
| `dunne_lateral/` | NaX and ZSM-5 (Dunne et al. 1996, Part 2): `dunne_data.py` (Tables 4–23, transcribed), `survey.py` (slopes), `forms.py` → `forms_output.txt` (fits in the heat–slope plane), `shape.py` → `shape_output.txt` (slope after the fall of the heat; form of the rise) | article Section 4.6; S6 |
| `figs/` | `lateral_patchwise.py` (patchwise departure in mean field), `interaction_dunne.py` (two readings on NaX), with their outputs; `fig_departure_mf.py` (Figure S1); `fig_toc.py` (graphical abstract); `dunne_data.py`; `style.py` | S1, S6 |
| `checks/tempdep/` | `checks_all.py` → `checks_all_output.txt`: part (c), mean-field interactions on exact integrals, is the check quoted in S1; parts (a), (b) and (d) concern the temperature dependence of site energies and are not used in this article | S1 |
| `checks/bench/` | `systems.py`, `design.py`: exact isotherms of the reference edges, used by `checks_all.py` | S1 |

Comments inside the scripts of `sim/`, `figs/`, `checks/`, `dunne1/`, `dunne_lateral/` and `henry_vs_emax/` were written
for earlier arrangements of the text and may cite their section and table numbers, or call the heat–slope protocol
"the protocol of paper I"; the table above gives the current numbers.

## Reproducing

Fast (seconds to a few minutes each):

```
cd criteria && python3 check_expansion.py > check_expansion_output.txt
python3 criteria_measured.py > criteria_measured_output.txt
python3 criteria_mc.py > criteria_mc_output.txt && python3 criteria_mc_validation.py > criteria_mc_validation_output.txt
python3 width_scan.py > width_scan_output.txt && python3 gcmc_check.py > gcmc_check_output.txt
python3 tables_criteria.py && python3 fig_criteria_data.py
python3 robustness_measured.py > robustness_measured_output.txt && python3 robustness_null.py > robustness_null_output.txt
cd ../figs && python3 lateral_patchwise.py && python3 interaction_dunne.py && python3 fig_departure_mf.py
cd ../checks/tempdep && python3 checks_all.py
cd ../../dunne1 && python3 survey1.py && python3 fits1.py && python3 clapeyron1.py && python3 sens1.py && python3 fig_silicalite.py
cd ../dunne_lateral && python3 survey.py && python3 shape.py
cd ../henry_vs_emax && python3 real_dunne2.py && python3 henry_vs_emax.py 300 && python3 table_trunc.py
cd ../sim && python3 summarize_A.py && python3 summarize_C.py && python3 summarize_E.py && python3 tables_A.py && python3 tables_B.py && python3 tables_D.py
python3 fig_B.py && python3 fig_fingerprints.py && python3 fig_S_validation.py
```

`gcmc_check.py` recomputes only its summary when `gcmc_check_points.csv` is present; delete that file to rerun the 60
points (about 8 minutes).

Slow (several minutes to hours): `dunne1/verify1.py`, `dunne_lateral/forms.py`, `sim/summarize_B.py`, and the simulations
themselves (`sim/stageA.py`, `stageB.py`, `stageCD.py`, `stageE.py` (about one hour on two cores), `protocolD.py`,
`fingerprints.py`, `fingerprints_fit.py`). Their results are included, so that summaries, tables and figures can be
regenerated without rerunning them.

`dunne1/parse_tables.py` takes as its argument a text file with the text layer of the article of Dunne et al.
(Langmuir 1996, 12, 5888), which is not distributed here; the transcribed tables are in `dunne1_tables.csv`.

## Data

No new experimental data were generated. The measured data are those published by J. A. Dunne et al., Langmuir 12,
5888–5895 and 5896–5904 (1996), transcribed in `dunne1/dunne1_tables.csv` and `dunne_lateral/dunne_data.py`.

## Note on the use of AI tools

The scripts were written with the assistance of AI models (Claude, Anthropic) under the author's direction, as stated
in the Declarations of the article. The author checked the results against the derivations of the text.
