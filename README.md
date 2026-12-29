# NeutronStar_Project

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Scientific-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![SciPy](https://img.shields.io/badge/SciPy-ODE%20%26%20Interp-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![Domain](https://img.shields.io/badge/Domain-Relativistic%20Astrophysics-1f2937)](https://github.com/ranitrik/NeutronStar_Project)

End-to-end computational general-relativistic astrophysics codebase for the **Equinox, IIT Guwahati — Perihelion Compact Objects Project**. It builds from hydrostatic equilibrium in polytropic stars (**Level 1**), to realistic tabulated nuclear equations of state and mass–radius screening (**Level 2**), to quadrupolar metric perturbations, tidal deformability, and GW170817 binary constraints (**Level 3 Track A**).

**Author:** Ranit Sen (B.S. Physics Honours with Research, RKMVCC)  
**Program:** Equinox, IIT Guwahati — Perihelion Compact Objects Project

---

## Table of Contents

* [Physics & Pipeline Overview](#physics--pipeline-overview)
* [Headline Benchmarks & GW170817 Screening](#headline-benchmarks--gw170817-screening)
* [Visual Highlights](#visual-highlights)
* [Repository Architecture](#repository-architecture)
* [Quickstart & Execution Order](#quickstart--execution-order)
* [Numerical Verification & Caveats](#numerical-verification--caveats)
* [Author & Attribution](#author--attribution)

---

## Physics & Pipeline Overview

| Stage | Primary Files | Core Physics & Methods | Outputs |
| --- | --- | --- | --- |
| **Level 1: Polytropic TOV** | `notebooks/01_Level1_TOV.ipynb`, `src/units.py`, `src/polytrope_tov.py` | Dimensionless/CGS/geometrized conversions, relativistic TOV integration, compactness $C = GM/(Rc^2)$, solver convergence checks. | Baseline TOV benchmarks & step/tolerance audits |
| **Level 2: Realistic EoS** | `notebooks/02_Level2_Realistic_EoS.ipynb`, `src/eos_tabulated.py`, `data/eos_*.csv` | Monotonic log-space PCHIP/spline interpolation, $M\text{--}R$ sequences, maximum mass $M_{\max}$, sound-speed checks ($c_s^2$), observational screening. | `data/level2_summary.json`, `data/level2_mr_*.csv`, `fig_L2_*.png` |
| **Level 3 Track A: Tidal Response** | `notebooks/03_Level3_TrackA_Tidal.ipynb`, `src/tidal.py` | Coupled quadrupolar perturbation ODE for $y(r)$, Hinderer Love number $k_2(C, y_R)$, small-$C$ Taylor series ($C < 0.02$), $\Lambda = \frac{2}{3}k_2 C^{-5}$, binary $\tilde{\Lambda}$. | `data/level3a_summary.json`, `data/level3a_tidal_*.csv`, `fig_L3a_*.png` |

---

## Headline Benchmarks & GW170817 Screening

| EoS | $M_{\max}$ ($M_\odot$) | $R_{1.4}$ (km) | $\Lambda_{1.4}$ | $\tilde{\Lambda}$ ($q=1$) | GW170817 $\Lambda_{1.4} \le 580$ Check |
| --- | --- | --- | --- | --- | --- |
| **SLy4** | 2.0485 | 11.68 | 295.69 | 354.24 | Pass |
| **APR4** | 2.1880 | 11.29 | 247.53 | 293.90 | Pass |
| **MPA1** | 2.4566 | 12.40 | 479.26 | 560.43 | Pass |
| **MS1** | 2.7532 | 14.87 | 1378.99 | 1602.02 | Exceeds (stiff high-radius EoS) |

Reference screening windows used in the project:
* Tidal deformability cap: $\Lambda_{1.4} \le 580$ (Abbott et al. 2018)
* Binary effective tidal deformability: low-spin $\tilde{\Lambda} \in [70, 720]$, high-spin $\tilde{\Lambda} \in (0, 630)$ (Abbott et al. 2019)

---

## Visual Highlights

| Mass–Radius Comparison | Tidal & Love-Number Scaling | GW170817 Binary Space |
| --- | --- | --- |
| ![M-R Flagship](figures/fig_L2_mr_flagship.png) | ![Lambda and k2](figures/fig_L3a_lambda_k2_vs_m.png) | ![GW170817 Binary](figures/fig_L3a_gw170817_binary.png) |

---

## Repository Architecture

```text
NeutronStar_Project/
├── README.md
├── .gitignore
├── requirements.txt
├── notebooks/
│   ├── 01_Level1_TOV.ipynb
│   ├── 02_Level2_Realistic_EoS.ipynb
│   └── 03_Level3_TrackA_Tidal.ipynb
├── src/
│   ├── units.py
│   ├── polytrope_tov.py
│   ├── eos_tabulated.py
│   └── tidal.py
├── data/
│   ├── eos_SLy4.csv
│   ├── eos_APR4.csv
│   ├── eos_MPA1.csv
│   ├── eos_MS1.csv
│   ├── observational_constraints.json
│   ├── level2_summary.json
│   ├── level2_mr_*.csv
│   ├── level3a_summary.json
│   ├── level3a_gw170817_binary.csv
│   └── level3a_tidal_*.csv
├── figures/
│   ├── fig_L2_m_vs_epsc.png
│   ├── fig_L2_mr_flagship.png
│   ├── fig_L2_eos_interp_compare.png
│   ├── fig_L2_eos_cs2.png
│   ├── fig_L3a_lambda_k2_vs_m.png
│   ├── fig_L3a_gw170817_binary.png
│   └── fig_L3a_diagnostics.png
└── report/
    └── <compiled project report PDF>
```

---

## Quickstart & Execution Order

```bash
git clone [https://github.com/ranitrik/NeutronStar_Project.git](https://github.com/ranitrik/NeutronStar_Project.git)
cd NeutronStar_Project
pip install -r requirements.txt
```

Run notebooks sequentially to regenerate summaries and figures:
1. `notebooks/01_Level1_TOV.ipynb`
2. `notebooks/02_Level2_Realistic_EoS.ipynb`
3. `notebooks/03_Level3_TrackA_Tidal.ipynb`

---

## Numerical Verification & Caveats

* Log-space monotonic interpolation preserves causality/smoothness checks across tabulated nuclear EoS tables without ringing.
* Small-compactness series fallback ($C < 0.02$) guards tidal perturbation integration near the stellar surface.
* All outputs depend on the exact grid tolerances and screening thresholds documented in the Level 2 and Level 3A JSON summaries.

---

## Author & Attribution

- **Author:** Ranit Sen
- **Affiliation:** Department of Physics, Ramakrishna Mission Vivekananda Centenary College (RKMVCC), Rahara
- **Project Context:** Equinox, IIT Guwahati — Perihelion Compact Objects Project (`ranitrik/NeutronStar_Project`)
