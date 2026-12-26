# Inside a Neutron Star: TOV Solver, Nuclear EoS & GW170817 Tidal Deformability

Equinox, IIT Guwahati — Perihelion Compact Objects Project (**Levels 1, 2, and 3 Track A**) by **Ranit Sen** (RKMVCC, Rahara).

## Overview
- **Level 1 (`01_Level1_TOV.ipynb`)**: Geometric unit conversions (`src/units.py`), adaptive RK4 Newtonian and GR TOV solver for a $\Gamma=2, K=100\ \mathrm{km}^2$ polytrope, validated against `scipy.integrate.solve_ivp` and the analytic $n=1$ Lane-Emden solution, with Numba acceleration.
- **Level 2 (`02_Level2_Realistic_EoS.ipynb`)**: Read et al. (2009) piecewise-polytrope tables (SLy4, APR4, MPA1, MS1) interpolated with PCHIP, causality checks (including the MS1 spline-overshoot audit), and screening against PSR J0740+6620, NICER, and GW170817 $R_{1.4}$.
- **Level 3 Track A (`03_Level3_TrackA_Tidal.ipynb`)**: Coupled $l=2$ quadrupolar tidal perturbation ODE (`src/tidal.py`) for Love number $k_2$, dimensionless deformability $\Lambda$, and GW170817 binary parameter $\tilde{\Lambda}(q)$.

## Key Results
| EoS  | $M_{\max}$ [$M_{\\odot}$] | $R_{1.4}$ [km] | L2 Obs. | Causality | $\Lambda_{1.4}$ | $\tilde{\Lambda}_{q=1}$ |
|------|------------------------|----------------|---------|-----------|-----------------|-------------------------|
| SLy4 | 2.0485 | 11.68 | PASS | MARGINAL (causal) | 295.69 | 354.24 |
| APR4 | 2.1880 | 11.29 | PASS | ACAUSAL BEFORE_MMAX | 247.53 | 293.90 |
| MPA1 | 2.4566 | 12.40 | PASS | ACAUSAL BEFORE_MMAX | 479.26 | 560.43 |
| MS1  | 2.7532 | 14.87 | FAIL | CAUSAL THROUGHOUT | 1378.99 | 1602.02 |

## Repository Structure
- `01_Level1_TOV.ipynb`, `02_Level2_Realistic_EoS.ipynb`, `03_Level3_TrackA_Tidal.ipynb`
- `src/` — TOV, unit conversion, verification, EoS, and tidal modules
- `data/` — EoS tables, JSON summaries, and sweeps
- `figures/` — generated PNG plots
- `report/` — LaTeX source (`main.tex`) and compiled PDF report

## Environment & Run Order
- Tested on Google Colab (Python 3.13.18): `numpy==2.4.6`, `scipy==1.16.3`, `numba==0.64.0`, `matplotlib==3.10.0`
- Install dependencies: `pip install -r requirements.txt`
- Run notebooks in order from the repo root: `01_Level1_TOV.ipynb` -> `02_Level2_Realistic_EoS.ipynb` -> `03_Level3_TrackA_Tidal.ipynb`
