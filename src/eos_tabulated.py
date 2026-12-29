import math
import numpy as np
from numba import njit
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.optimize import brentq

try:
    from units import R_G_KM
except ImportError:
    from src.units import R_G_KM

M_SUN_KM = R_G_KM


def load_eos_table(csv_path):
    arr = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    rho = np.ascontiguousarray(arr[:, 0], dtype=np.float64)
    p_mev = np.ascontiguousarray(arr[:, 1], dtype=np.float64)
    eps_mev = np.ascontiguousarray(arr[:, 2], dtype=np.float64)
    p_geom = np.ascontiguousarray(arr[:, 3], dtype=np.float64)
    eps_geom = np.ascontiguousarray(arr[:, 4], dtype=np.float64)

    if not np.all(np.diff(eps_geom) > 0.0):
        raise ValueError(f"eps_geom_km2 not strictly increasing in {csv_path}")
    if not np.all(np.diff(p_geom) > 0.0):
        raise ValueError(f"P_geom_km2 not strictly increasing in {csv_path}")

    mev_to_km2 = float(np.median(p_geom / p_mev))
    return {
        "rho_gcm3": rho,
        "p_mev_fm3": p_mev,
        "eps_mev_fm3": eps_mev,
        "p_geom_km2": p_geom,
        "eps_geom_km2": eps_geom,
        "mev_fm3_to_km2": mev_to_km2,
    }


def cs2_spline_at_logeps(log_eps_val, spline):
    u = float(log_eps_val)
    lp = float(spline(u))
    dlp_du = float(spline.derivative()(u))
    return (10.0 ** (lp - u)) * dlp_du


def cs2_spline_array(log_eps_arr, spline):
    u = np.asarray(log_eps_arr, dtype=np.float64)
    lp = spline(u)
    dlp_du = spline.derivative()(u)
    return (10.0 ** (lp - u)) * dlp_du


def build_eos_interpolants(table, n_grid=4096):
    log_eps = np.log10(table["eps_geom_km2"])
    log_p = np.log10(table["p_geom_km2"])

    pchip = PchipInterpolator(log_eps, log_p)
    cspline = CubicSpline(log_eps, log_p)

    log_eps_grid = np.ascontiguousarray(np.linspace(log_eps[0], log_eps[-1], n_grid), dtype=np.float64)
    log_p_grid = np.ascontiguousarray(pchip(log_eps_grid), dtype=np.float64)
    if not np.all(np.diff(log_p_grid) > 0.0):
        raise ValueError("Master PCHIP log10(P) grid is not strictly increasing.")

    u_mid = 0.5 * (log_eps[:-1] + log_eps[1:])
    p_pc_mid = 10.0 ** pchip(u_mid)
    p_cs_mid = 10.0 ** cspline(u_mid)
    max_rel_diff_p = float(np.max(np.abs(p_cs_mid - p_pc_mid) / p_pc_mid))

    u_dense_cmp = np.linspace(log_eps[0], log_eps[-1], 4000)
    cs2_pc = cs2_spline_array(u_dense_cmp, pchip)
    cs2_cs = cs2_spline_array(u_dense_cmp, cspline)
    max_abs_diff_cs2 = float(np.max(np.abs(cs2_cs - cs2_pc)))
    pchip_neg_cs2 = int(np.sum(cs2_pc <= 0.0))
    cspline_neg_cs2 = int(np.sum(cs2_cs <= 0.0))

    u_rt = np.linspace(log_eps[0], log_eps[-1], 1000)
    lp_rt = np.interp(u_rt, log_eps_grid, log_p_grid)
    u_rt_back = np.interp(lp_rt, log_p_grid, log_eps_grid)
    rt_max_rel_err_eps = float(np.max(np.abs(10.0 ** u_rt_back - 10.0 ** u_rt) / (10.0 ** u_rt)))

    return {
        "pchip": pchip,
        "cspline": cspline,
        "log_eps_raw": log_eps,
        "log_p_raw": log_p,
        "log_eps_grid": log_eps_grid,
        "log_p_grid": log_p_grid,
        "eps_min": float(table["eps_geom_km2"][0]),
        "eps_max": float(table["eps_geom_km2"][-1]),
        "p_min": float(table["p_geom_km2"][0]),
        "p_max": float(table["p_geom_km2"][-1]),
        "diagnostics": {
            "n_grid": int(n_grid),
            "pchip_vs_cspline_max_rel_diff_P_midpoints": max_rel_diff_p,
            "pchip_vs_cspline_max_abs_diff_cs2": max_abs_diff_cs2,
            "pchip_non_monotone_points": pchip_neg_cs2,
            "cspline_non_monotone_points": cspline_neg_cs2,
            "lookup_roundtrip_max_rel_err_eps": rt_max_rel_err_eps,
        },
    }


def find_causality_limit(table, interp):
    p_geom = table["p_geom_km2"]
    eps_geom = table["eps_geom_km2"]
    log_eps = interp["log_eps_raw"]
    pchip = interp["pchip"]
    mev_to_km2 = table["mev_fm3_to_km2"]

    dp_fd = np.diff(p_geom) / np.diff(eps_geom)
    max_fd = float(np.max(dp_fd))
    bad = np.where(dp_fd > 1.0)[0]

    u_fine_all = np.linspace(log_eps[0], log_eps[-1], 6000)
    cs2_all = cs2_spline_array(u_fine_all, pchip)
    max_spline = float(np.max(cs2_all))

    eps_causal = None
    source = "causal_throughout"
    first_fd_idx = None
    spline_overshoot_eps_mev_fm3 = None

    if bad.size > 0:
        first_fd_idx = int(bad[0])
        u_lo = float(log_eps[max(0, first_fd_idx - 1)])
        u_hi = float(log_eps[min(len(log_eps) - 1, first_fd_idx + 2)])
        u_scan = np.linspace(u_lo, u_hi, 2000)
        f_scan = cs2_spline_array(u_scan, pchip) - 1.0
        cross = np.where((f_scan[:-1] <= 0.0) & (f_scan[1:] > 0.0))[0]
        if cross.size > 0:
            j = int(cross[0])
            u_root = brentq(
                lambda u: cs2_spline_at_logeps(u, pchip) - 1.0,
                float(u_scan[j]),
                float(u_scan[j + 1]),
                xtol=1e-12,
            )
            eps_causal = float(10.0 ** u_root)
            source = "table_fd_bracket_spline_root"
        else:
            u_scan_full = np.linspace(float(log_eps[0]), u_hi, 4000)
            f_full = cs2_spline_array(u_scan_full, pchip) - 1.0
            cross2 = np.where((f_full[:-1] <= 0.0) & (f_full[1:] > 0.0))[0]
            if cross2.size > 0:
                j = int(cross2[0])
                u_root = brentq(
                    lambda u: cs2_spline_at_logeps(u, pchip) - 1.0,
                    float(u_scan_full[j]),
                    float(u_scan_full[j + 1]),
                    xtol=1e-12,
                )
                eps_causal = float(10.0 ** u_root)
                source = "table_fd_extended_spline_root"
            else:
                eps_causal = float(eps_geom[first_fd_idx])
                source = "table_fd_interval_left"
    elif max_spline > 1.0:
        # Ignore isolated PCHIP derivative overshoot when all table finite differences <= 1.0
        cross = np.where((cs2_all[:-1] <= 1.0) & (cs2_all[1:] > 1.0))[0]
        if cross.size > 0:
            j = int(cross[0])
            u_root = brentq(
                lambda u: cs2_spline_at_logeps(u, pchip) - 1.0,
                float(u_fine_all[j]),
                float(u_fine_all[j + 1]),
                xtol=1e-12,
            )
            spline_overshoot_eps_mev_fm3 = float((10.0 ** u_root) / mev_to_km2)
        eps_causal = None
        source = "none_table_causal_spline_overshoot_ignored"

    return {
        "eps_causal_km2": eps_causal,
        "eps_causal_mev_fm3": (None if eps_causal is None else float(eps_causal / mev_to_km2)),
        "max_cs2_table_fd": max_fd,
        "max_cs2_spline": max_spline,
        "first_fd_acausal_idx": first_fd_idx,
        "source": source,
        "spline_overshoot_eps_mev_fm3": spline_overshoot_eps_mev_fm3,
    }


@njit(cache=True)
def p_from_eps_njit(eps, log_eps_grid, log_p_grid):
    return 10.0 ** np.interp(math.log10(eps), log_eps_grid, log_p_grid)


@njit(cache=True)
def eps_from_p_njit(p, p_surface_min, log_eps_grid, log_p_grid):
    pq = p if p > p_surface_min else p_surface_min
    return 10.0 ** np.interp(math.log10(pq), log_p_grid, log_eps_grid)


@njit(cache=True)
def tov_rhs_njit(r, m, p, p_surface_min, log_eps_grid, log_p_grid):
    if r <= 0.0:
        return 0.0, 0.0, False
    denom = r * (r - 2.0 * m)
    if denom <= 1e-18 or r <= 2.0 * m:
        return 0.0, 0.0, False
    pq = p if p > p_surface_min else p_surface_min
    eps = 10.0 ** np.interp(math.log10(pq), log_p_grid, log_eps_grid)
    four_pi = 4.0 * math.pi
    r2 = r * r
    dm_dr = four_pi * r2 * eps
    dp_dr = -(eps + pq) * (m + four_pi * r2 * r * pq) / denom
    return dm_dr, dp_dr, True


@njit(cache=True)
def integrate_tov_tabulated_njit(
    eps_c,
    log_eps_grid,
    log_p_grid,
    eps_min,
    eps_max,
    p_surface_min,
    r0=1e-5,
    scale_frac=0.05,
    h_min=1e-6,
    h_max=0.025,
    r_max=60.0,
    p_stop_factor=1e-10,
    max_steps=300000,
):
    if not (eps_c > 0.0) or eps_c < eps_min or eps_c > eps_max:
        raise ValueError("eps_c must be positive and within the tabulated EoS domain.")

    p_c = p_from_eps_njit(eps_c, log_eps_grid, log_p_grid)
    p_stop = p_stop_factor * p_c
    if p_stop < p_surface_min:
        p_stop = p_surface_min

    r = r0
    m = (4.0 / 3.0) * math.pi * (r0 ** 3) * eps_c
    p = p_c - (2.0 * math.pi / 3.0) * (eps_c + p_c) * (eps_c + 3.0 * p_c) * (r0 ** 2)

    if p <= p_stop:
        return r, m, 0, False, True

    for step in range(1, max_steps + 1):
        k1_m, k1_p, ok1 = tov_rhs_njit(r, m, p, p_surface_min, log_eps_grid, log_p_grid)
        if not ok1:
            return r, m, step, True, False

        dp_abs = abs(k1_p)
        h_scale = (p / dp_abs) if dp_abs > 0.0 else r
        h = scale_frac * (r if r < h_scale else h_scale)
        if h < h_min:
            h = h_min
        if h > h_max:
            h = h_max
        if r + h > r_max:
            h = r_max - r

        if h <= 0.0:
            return r, m, step, True, False

        half_h = 0.5 * h
        k2_m, k2_p, ok2 = tov_rhs_njit(
            r + half_h, m + half_h * k1_m, p + half_h * k1_p,
            p_surface_min, log_eps_grid, log_p_grid,
        )
        if not ok2:
            return r, m, step, True, False

        k3_m, k3_p, ok3 = tov_rhs_njit(
            r + half_h, m + half_h * k2_m, p + half_h * k2_p,
            p_surface_min, log_eps_grid, log_p_grid,
        )
        if not ok3:
            return r, m, step, True, False

        k4_m, k4_p, ok4 = tov_rhs_njit(
            r + h, m + h * k3_m, p + h * k3_p,
            p_surface_min, log_eps_grid, log_p_grid,
        )
        if not ok4:
            return r, m, step, True, False

        m_new = m + (h / 6.0) * (k1_m + 2.0 * k2_m + 2.0 * k3_m + k4_m)
        p_new = p + (h / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
        r_new = r + h

        if p_new <= p_stop:
            denom = p - p_new
            frac = (p - p_stop) / denom if denom > 0.0 else 0.0
            if frac < 0.0:
                frac = 0.0
            if frac > 1.0:
                frac = 1.0
            R_out = r + frac * (r_new - r)
            M_out = m + frac * (m_new - m)
            return R_out, M_out, step, False, True

        r = r_new
        m = m_new
        p = p_new

        if r >= r_max:
            return r, m, step, True, False

    return r, m, max_steps, True, False


@njit(cache=True)
def sweep_tov_tabulated_njit(
    eps_arr,
    log_eps_grid,
    log_p_grid,
    eps_min,
    eps_max,
    p_surface_min,
    r0=1e-5,
    scale_frac=0.05,
    h_min=1e-6,
    h_max=0.025,
    r_max=60.0,
    p_stop_factor=1e-10,
    max_steps=300000,
):
    n = eps_arr.shape[0]
    r_out = np.empty(n, dtype=np.float64)
    m_out = np.empty(n, dtype=np.float64)
    steps_out = np.empty(n, dtype=np.int64)
    hit_cap_out = np.empty(n, dtype=np.bool_)
    ok_out = np.empty(n, dtype=np.bool_)
    for i in range(n):
        R, M, st, cap, ok = integrate_tov_tabulated_njit(
            eps_arr[i], log_eps_grid, log_p_grid, eps_min, eps_max, p_surface_min,
            r0, scale_frac, h_min, h_max, r_max, p_stop_factor, max_steps,
        )
        r_out[i] = R
        m_out[i] = M
        steps_out[i] = st
        hit_cap_out[i] = cap
        ok_out[i] = ok
    return r_out, m_out, steps_out, hit_cap_out, ok_out
