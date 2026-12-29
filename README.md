# NeutronStar_Project

Computational general-relativistic astrophysics repository for the Equinox, IIT Guwahati — Perihelion Compact Objects Project (`ranitrik/NeutronStar_Project`), covering Level 1 (polytropic TOV solver), Level 2 (tabulated equations of state and observational screening), and Level 3 Track A (relativistic tidal deformability and GW170817 binary screening).

## Levels Overview
- Level 1 (`notebooks/01_Level1_TOV.ipynb`, `src/units.py`, `src/polytrope_tov.py`): Relativistic TOV integration, unit conversions, polytropic benchmarks, compactness, and solver convergence checks.
- Level 2 (`notebooks/02_Level2_Realistic_EoS.ipynb`, `src/eos_tabulated.py`, `data/eos_*.csv`, `data/observational_constraints.json`): Log-space PCHIP/spline interpolation, M-R curves, maximum mass, sound-speed checks, and observational screening.
- Level 3 Track A (`notebooks/03_Level3_TrackA_Tidal.ipynb`, `src/tidal.py`): Coupled quadrupolar metric perturbation ODE for y(r), Hinderer Love number k2(C, y_R), small-C Taylor series for C < 0.02, dimensionless tidal deformability Lambda, and GW170817 binary screening.

## Headline Results
| EoS | M_max (M_sun) | R_1.4 (km) | Lambda_1.4 | Lambda_tilde (q=1) |
| :--- | :---: | :---: | :---: | :---: |
| SLy4 | 2.0485 | 11.68 | 295.69 | 354.24 |
| APR4 | 2.1880 | 11.29 | 247.53 | 293.90 |
| MPA1 | 2.4566 | 12.40 | 479.26 | 560.43 |
| MS1 | 2.7532 | 14.87 | 1378.99 | 1602.02 |

## Folder Structure
- `notebooks/`: `01_Level1_TOV.ipynb`, `02_Level2_Realistic_EoS.ipynb`, `03_Level3_TrackA_Tidal.ipynb`
- `src/`: `units.py`, `polytrope_tov.py`, `eos_tabulated.py`, `tidal.py`
- `data/`: `eos_*.csv`, `observational_constraints.json`, `level2_summary.json`, `level2_mr_*.csv`, `level3a_summary.json`, `level3a_gw170817_binary.csv`, `level3a_tidal_*.csv`
- `figures/`: `fig_L2_*.png` and `fig_L3a_*.png`
- `report/`: Latest compiled project report PDF

## Run Order & Verification
1. Run `01_Level1_TOV.ipynb`, then `02_Level2_Realistic_EoS.ipynb`, then `03_Level3_TrackA_Tidal.ipynb`.
2. Verify DOP853 / tolerance checks, C = 0.02 Taylor continuity, and MS1 PCHIP behavior.
3. GW170817 screening bounds: Lambda_1.4 <= 580, low-spin Lambda_tilde in [70, 720], high-spin Lambda_tilde in (0, 630).
