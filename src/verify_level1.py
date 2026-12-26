import json
import math
import os
import platform
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import matplotlib
import numba
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

import units
import polytrope_tov as pt
import tov_rk4
import tov_numba

K = 100.0
GAMMA = 2.0
EPS_TEST = 1e-3
P_STOP_FACTOR = 1e-10
R0 = 1e-5
RESULTS = {"hardware_env": {}, "checks": {}}

RESULTS["hardware_env"] = {
    "python": sys.version.split()[0],
    "platform": platform.platform(),
    "processor": platform.processor() or platform.machine(),
    "cpu_count": os.cpu_count(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "numba": numba.__version__,
    "matplotlib": matplotlib.__version__,
}

unit_vals = [1e-6, 1.0, 150.0, 1e3, 1e15, 1e34]
pairs = [
    ("msun<->km", units.msun_to_km, units.km_to_msun),
    ("mev<->geom", units.mev_fm3_to_geom, units.geom_to_mev_fm3),
    ("dyn<->mev", units.dyn_cm2_to_mev_fm3, units.mev_fm3_to_dyn_cm2),
    ("dyn<->geom", units.dyn_cm2_to_geom, units.geom_to_dyn_cm2),
    ("gcm3<->mev", units.g_cm3_to_mev_fm3, units.mev_fm3_to_g_cm3),
    ("gcm3<->geom", units.g_cm3_to_geom, units.geom_to_g_cm3),
]
max_unit_err = 0.0
for _, fwd, inv in pairs:
    for v in unit_vals:
        max_unit_err = max(max_unit_err, abs(inv(fwd(v)) - v) / v)
assert max_unit_err < 1e-12, f"Unit round-trip failed: {max_unit_err}"
RESULTS["checks"]["units_max_rel_err"] = max_unit_err

_, _, _, ok_rk4_neg = tov_rk4.integrate_star(-1e-3, K=K, gamma=GAMMA)
_, _, _, ok_nb_neg = tov_numba.integrate_star_njit(-1e-3, K=K, gamma=GAMMA)
assert (not ok_rk4_neg) and (not ok_nb_neg), "Negative eps_c guard failed"
RESULTS["checks"]["rk4_neg_eps_rejected"] = not ok_rk4_neg
RESULTS["checks"]["numba_neg_eps_rejected"] = not ok_nb_neg

def bench_solve_ivp(eps_c, use_gr=True):
    p_c = pt.poly_p_from_eps(eps_c, K, GAMMA)
    p_stop = P_STOP_FACTOR * p_c
    m0 = (4.0 / 3.0) * math.pi * (R0 ** 3) * eps_c
    rhs_fn = pt.tov_rhs if use_gr else pt.newtonian_rhs

    def ode(r, y):
        m, p = y
        if p <= 0.0 or (use_gr and r <= 2.0 * m):
            return [0.0, 0.0]
        return list(rhs_fn(r, m, p, K, GAMMA))

    def surface(r, y):
        return y[1] - p_stop

    surface.terminal = True
    surface.direction = -1

    sol = solve_ivp(
        ode,
        (R0, 30.0),
        [m0, p_c],
        method="RK45",
        events=surface,
        rtol=1e-10,
        atol=[1e-12, 0.1 * p_stop],
        max_step=0.05,
    )
    assert sol.status == 1 and len(sol.t_events[0]) > 0
    return float(sol.t_events[0][0]), float(sol.y_events[0][0][0])

ivp_bench = {}
for mode, use_gr in [("gr", True), ("newtonian", False)]:
    R_ivp, M_ivp = bench_solve_ivp(EPS_TEST, use_gr=use_gr)
    R_rk4, M_rk4, n_rk4, ok_rk4 = tov_rk4.integrate_star(EPS_TEST, K=K, gamma=GAMMA, use_gr=use_gr)
    assert ok_rk4
    rel_R = abs(R_rk4 - R_ivp) / R_ivp
    rel_M = abs(M_rk4 - M_ivp) / M_ivp
    assert max(rel_R, rel_M) < 1e-4, f"{mode} exceeds 1e-4: {rel_R}, {rel_M}"
    ivp_bench[mode] = {
        "R_rk4_km": R_rk4,
        "R_ivp_km": R_ivp,
        "rel_err_R": rel_R,
        "M_rk4_msun": units.km_to_msun(M_rk4),
        "M_ivp_msun": units.km_to_msun(M_ivp),
        "rel_err_M": rel_M,
        "n_steps": n_rk4,
    }
RESULTS["checks"]["solve_ivp_benchmark"] = ivp_bench

step_table = []
for sf, hmax, hmin in [(0.1, 0.05, 1e-6), (0.05, 0.025, 5e-7), (0.025, 0.0125, 2.5e-7)]:
    R, M, ns, ok = tov_rk4.integrate_star(
        EPS_TEST, K=K, gamma=GAMMA, use_gr=True, scale_frac=sf, h_max=hmax, h_min=hmin
    )
    assert ok
    step_table.append({"scale_frac": sf, "h_max": hmax, "R_km": R, "M_km": M, "steps": ns})

r0_table = []
for r0_val in [1e-4, 1e-5, 1e-6]:
    R, M, ns, ok = tov_rk4.integrate_star(EPS_TEST, K=K, gamma=GAMMA, use_gr=True, r0=r0_val)
    assert ok
    r0_table.append({"r0_km": r0_val, "R_km": R, "M_km": M, "steps": ns})

pstop_table = []
for ps in [1e-8, 1e-10, 1e-12]:
    R, M, ns, ok = tov_rk4.integrate_star(EPS_TEST, K=K, gamma=GAMMA, use_gr=True, p_stop_factor=ps)
    assert ok
    pstop_table.append({"p_stop_factor": ps, "R_km": R, "M_km": M, "steps": ns})

RESULTS["checks"]["convergence"] = {
    "step_halving": step_table,
    "r0_sensitivity": r0_table,
    "p_stop_sensitivity": pstop_table,
    "rel_diff_step_halve_R": abs(step_table[0]["R_km"] - step_table[1]["R_km"]) / step_table[1]["R_km"],
    "rel_diff_step_halve_M": abs(step_table[0]["M_km"] - step_table[1]["M_km"]) / step_table[1]["M_km"],
}

R_exact = math.sqrt(math.pi * K / 2.0)
M_exact_msun = units.km_to_msun((4.0 / math.pi) * EPS_TEST * (R_exact ** 3))
R_nw, M_nw, _, ok_nw = tov_rk4.integrate_star(EPS_TEST, K=K, gamma=GAMMA, use_gr=False)
assert ok_nw
R_expected_trunc = R_exact * (1.0 - math.sqrt(P_STOP_FACTOR))
RESULTS["checks"]["lane_emden_n1"] = {
    "R_exact_km": R_exact,
    "R_expected_pstop_trunc_km": R_expected_trunc,
    "R_num_km": R_nw,
    "rel_err_vs_exact": abs(R_nw - R_exact) / R_exact,
    "rel_err_vs_trunc": abs(R_nw - R_expected_trunc) / R_expected_trunc,
    "M_exact_msun": M_exact_msun,
    "M_num_msun": units.km_to_msun(M_nw),
    "rel_err_M": abs(units.km_to_msun(M_nw) - M_exact_msun) / M_exact_msun,
}

eps_100 = np.geomspace(1e-4, 2e-2, 100)
eps_200 = np.geomspace(1e-4, 2e-2, 200)
_ = tov_numba.sweep_stars_njit(eps_100[:5], K, GAMMA, True)

t0 = time.perf_counter()
Rs_100, Ms_100, _, ok_100 = tov_numba.sweep_stars_njit(eps_100, K, GAMMA, True)
t_nb_100 = time.perf_counter() - t0
assert np.all(ok_100)

t0 = time.perf_counter()
Rs_200, Ms_200, _, ok_200 = tov_numba.sweep_stars_njit(eps_200, K, GAMMA, True)
t_nb_200 = time.perf_counter() - t0
assert np.all(ok_200)

t0 = time.perf_counter()
py_pairs = [tov_rk4.integrate_star(float(e), K=K, gamma=GAMMA, use_gr=True) for e in eps_200]
t_py_200 = time.perf_counter() - t0
py_R = np.array([x[0] for x in py_pairs])
py_M = np.array([x[1] for x in py_pairs])

RESULTS["checks"]["numba_parity_and_speed"] = {
    "max_rel_diff_R": float(np.max(np.abs(Rs_200 - py_R) / py_R)),
    "max_rel_diff_M": float(np.max(np.abs(Ms_200 - py_M) / py_M)),
    "numba_100_star_sec": t_nb_100,
    "numba_200_star_sec": t_nb_200,
    "python_200_star_sec": t_py_200,
    "speedup_200": t_py_200 / t_nb_200,
    "under_0p1s_target_100": (t_nb_100 < 0.1),
}

def neg_M(log10_eps):
    _, M_km, _, ok = tov_numba.integrate_star_njit(10.0 ** log10_eps, K, GAMMA, True)
    return -M_km if ok else 0.0

res = minimize_scalar(
    neg_M,
    bounds=(math.log10(1e-4), math.log10(2e-2)),
    method="bounded",
    options={"xatol": 1e-9},
)
eps_c_max = 10.0 ** res.x
R_max_km, M_max_km, _, ok_max = tov_numba.integrate_star_njit(eps_c_max, K, GAMMA, True)
assert ok_max
eps_causal = 1.0 / (2.0 * K)
RESULTS["checks"]["mmax_and_causality"] = {
    "eps_c_mmax_km2": eps_c_max,
    "eps_c_mmax_mev_fm3": units.geom_to_mev_fm3(eps_c_max),
    "M_max_km": M_max_km,
    "M_max_msun": units.km_to_msun(M_max_km),
    "R_at_Mmax_km": R_max_km,
    "C_at_Mmax": M_max_km / R_max_km,
    "eps_causal_km2": eps_causal,
    "eps_causal_mev_fm3": units.geom_to_mev_fm3(eps_causal),
    "stable_branch_fully_causal": (eps_c_max < eps_causal),
}

csv_path = ROOT_DIR / "data" / "level1_polytrope_sequence.csv"
if csv_path.exists():
    data = np.genfromtxt(csv_path, delimiter=",", names=True)
    names_map = {n.lower(): n for n in data.dtype.names}
    r_col = next((names_map[k] for k in ("r_gr_km", "r_gr", "r_km") if k in names_map), None)
    m_col = next((names_map[k] for k in ("m_gr_km", "m_gr_msun", "m_gr", "m_km") if k in names_map), None)
    sync = {"n_rows": int(len(data)), "columns": list(data.dtype.names)}
    if r_col is not None and len(data) == len(Rs_200):
        sync["max_rel_diff_R_vs_numba"] = float(np.max(np.abs(data[r_col] - Rs_200) / Rs_200))
    if m_col is not None and len(data) == len(Ms_200):
        ref_M = units.km_to_msun(Ms_200) if "msun" in m_col.lower() else Ms_200
        sync["max_rel_diff_M_vs_numba"] = float(np.max(np.abs(data[m_col] - ref_M) / ref_M))
    RESULTS["checks"]["csv_sync"] = sync

out_path = ROOT_DIR / "data" / "level1_summary.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(RESULTS, f, indent=2, default=lambda o: o.item())

print(json.dumps(RESULTS, indent=2, default=lambda o: o.item()))
print(f"\nSaved -> {out_path}")
