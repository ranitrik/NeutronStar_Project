"""
Level 3 Track A: Relativistic quadrupolar (l=2) tidal Love number k2,
dimensionless tidal deformability Lambda, and binary Lambda_tilde.
All integrations in geometric units (G = c = 1, lengths in km).
"""
import math
import numpy as np
from numba import njit
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, minimize_scalar

try:
    from units import R_G_KM
except Exception:
    R_G_KM = 1.47662504

try:
    from eos_tabulated import cs2_spline_array
except Exception:
    cs2_spline_array = None


def build_tidal_eos_data(interp):
    """Add smooth PCHIP log10(cs^2) lookup grid matching build_eos_interpolants()."""
    if cs2_spline_array is not None:
        cs2_grid = cs2_spline_array(interp["log_eps_grid"], interp["pchip"])
    else:
        u = np.asarray(interp["log_eps_grid"], dtype=np.float64)
        lp = interp["pchip"](u)
        dlp_du = interp["pchip"].derivative()(u)
        cs2_grid = (10.0 ** (lp - u)) * dlp_du

    if not np.all(np.isfinite(cs2_grid)) or not np.all(cs2_grid > 0.0):
        raise ValueError("Non-positive or non-finite cs^2 on master PCHIP grid.")

    log_cs2_grid = np.ascontiguousarray(np.log10(cs2_grid), dtype=np.float64)
    return {
        "log_eps_grid": interp["log_eps_grid"],
        "log_p_grid": interp["log_p_grid"],
        "log_cs2_grid": log_cs2_grid,
        "eps_min": float(interp["eps_min"]),
        "eps_max": float(interp["eps_max"]),
        "p_min": float(interp["p_min"]),
        "p_max": float(interp["p_max"]),
    }


@njit(cache=True)
def k2_from_c_yr(C, y_R):
    """Hinderer (2008, v4) / Postnikov et al. (2010) quadrupolar Love number k2(C, y_R).
    Uses exact cancellation-free Taylor series in x = 2C for C < 0.02.
    """
    if C <= 0.0 or C >= 0.5:
        return 0.0
    x = 2.0 * C
    omx = 1.0 - x
    num_poly = (2.0 - y_R) + x * (y_R - 1.0)

    if C < 0.02:
        a0 = 2.0 - y_R
        a1 = 3.0 * y_R - 5.0
        a2 = 4.0 - 3.0 * y_R
        a3 = y_R - 1.0
        denom_scaled = 0.1 * (3.0 + y_R)
        xp = x
        for n in range(6, 22):
            dn = -3.0 * (a0 / n + a1 / (n - 1) + a2 / (n - 2) + a3 / (n - 3))
            denom_scaled += dn * xp
            xp *= x
        if denom_scaled == 0.0:
            return 0.0
        return (0.05 * omx * omx * num_poly) / denom_scaled

    omx2 = omx * omx
    term1 = 2.0 * C * (6.0 - 3.0 * y_R + 3.0 * C * (5.0 * y_R - 8.0))
    term2 = 4.0 * (C ** 3) * (
        13.0 - 11.0 * y_R + C * (3.0 * y_R - 2.0) + 2.0 * C * C * (1.0 + y_R)
    )
    term3 = 3.0 * omx2 * num_poly * math.log1p(-x)
    denom = term1 + term2 + term3
    if denom == 0.0:
        return 0.0
    return (8.0 / 5.0) * (C ** 5) * omx2 * num_poly / denom


@njit(cache=True)
def lambda_from_k2_c(k2, C):
    """Dimensionless tidal deformability Lambda = (2/3) * k2 * C^-5."""
    if C <= 0.0:
        return 0.0
    return (2.0 / 3.0) * k2 / (C ** 5)


@njit(cache=True)
def tov_tidal_rhs_poly_njit(r, m, p, y, K, gamma, use_gr):
    """Coupled (dm/dr, dP/dr, dy/dr) for energy-density polytrope P = K * eps^gamma."""
    if p <= 0.0 or r <= 0.0:
        return 0.0, 0.0, 0.0, False
    eps = (p / K) ** (1.0 / gamma)
    four_pi = 4.0 * math.pi
    r2 = r * r
    dm_dr = four_pi * r2 * eps

    if use_gr:
        r_minus_2m = r - 2.0 * m
        denom = r * r_minus_2m
        if denom <= 1e-18 or r_minus_2m <= 0.0:
            return 0.0, 0.0, 0.0, False
        r3 = r2 * r
        e_lam = r / r_minus_2m
        ex_lam = (2.0 * m) / r_minus_2m
        dp_dr = -(eps + p) * (m + four_pi * r3 * p) / denom
        dnu_dr = 2.0 * (m + four_pi * r3 * p) / denom
        term_cs2 = (eps + p) * eps / (gamma * p)
        r2_q_body = e_lam * four_pi * r2 * (5.0 * eps + 9.0 * p + term_cs2) - r2 * dnu_dr * dnu_dr
        rhs_num = (
            (y * y + y - 6.0)
            + (y - 6.0) * ex_lam
            - y * e_lam * four_pi * r2 * (eps - p)
            + r2_q_body
        )
        dy_dr = -rhs_num / r
    else:
        dp_dr = -(m * eps) / r2
        term_cs2 = (eps * eps) / (gamma * p)
        rhs_num = (y * y + y - 6.0) + four_pi * r2 * term_cs2
        dy_dr = -rhs_num / r

    return dm_dr, dp_dr, dy_dr, True


@njit(cache=True)
def integrate_tov_tidal_poly_njit(
    eps_c,
    K=100.0,
    gamma=2.0,
    use_gr=True,
    r0=1e-5,
    scale_frac=0.05,
    h_min=1e-6,
    h_max=0.025,
    growth=0.1,
    p_stop_factor=1e-10,
    max_steps=500000,
):
    """Integrate polytrope (m, P, y) from r0 to P_stop.
    Returns (R_km, M_km, y_R, k2, Lambda, n_steps, converged).
    """
    if eps_c <= 0.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0, False

    p_c = K * (eps_c ** gamma)
    p_stop = p_stop_factor * p_c
    r = r0
    m = (4.0 / 3.0) * math.pi * (r0 ** 3) * eps_c
    if use_gr:
        p = p_c - (2.0 * math.pi / 3.0) * (eps_c + p_c) * (eps_c + 3.0 * p_c) * (r0 ** 2)
    else:
        p = p_c - (2.0 * math.pi / 3.0) * (eps_c * eps_c) * (r0 ** 2)
    y = 2.0

    for step in range(1, max_steps + 1):
        k1_m, k1_p, k1_y, ok1 = tov_tidal_rhs_poly_njit(r, m, p, y, K, gamma, use_gr)
        if not ok1:
            return r, m, y, 0.0, 0.0, step, False

        dp_abs = abs(k1_p)
        h_scale = (scale_frac * p / dp_abs) if dp_abs > 0.0 else h_max
        h_center = max(r0, growth * r)
        h = min(h_max, h_center, h_scale)
        if h < h_min:
            h = h_min

        hh = 0.5 * h
        k2_m, k2_p, k2_y, ok2 = tov_tidal_rhs_poly_njit(
            r + hh, m + hh * k1_m, p + hh * k1_p, y + hh * k1_y, K, gamma, use_gr
        )
        if not ok2:
            return r, m, y, 0.0, 0.0, step, False

        k3_m, k3_p, k3_y, ok3 = tov_tidal_rhs_poly_njit(
            r + hh, m + hh * k2_m, p + hh * k2_p, y + hh * k2_y, K, gamma, use_gr
        )
        if not ok3:
            return r, m, y, 0.0, 0.0, step, False

        k4_m, k4_p, k4_y, ok4 = tov_tidal_rhs_poly_njit(
            r + h, m + h * k3_m, p + h * k3_p, y + h * k3_y, K, gamma, use_gr
        )
        if not ok4:
            return r, m, y, 0.0, 0.0, step, False

        r_new = r + h
        m_new = m + (h / 6.0) * (k1_m + 2.0 * k2_m + 2.0 * k3_m + k4_m)
        p_new = p + (h / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
        y_new = y + (h / 6.0) * (k1_y + 2.0 * k2_y + 2.0 * k3_y + k4_y)

        if p_new <= p_stop:
            denom = p - p_new
            frac = (p - p_stop) / denom if denom > 0.0 else 0.0
            if frac < 0.0:
                frac = 0.0
            elif frac > 1.0:
                frac = 1.0
            R_out = r + frac * h
            M_out = m + frac * (m_new - m)
            y_out = y + frac * (y_new - y)
            C = M_out / R_out
            if use_gr:
                k2 = k2_from_c_yr(C, y_out)
            else:
                k2 = (2.0 - y_out) / (2.0 * (3.0 + y_out))
            lam = lambda_from_k2_c(k2, C)
            return R_out, M_out, y_out, k2, lam, step, True

        r = r_new
        m = m_new
        p = p_new
        y = y_new

    return r, m, y, 0.0, 0.0, max_steps, False


@njit(cache=True)
def tov_tidal_rhs_tab_njit(
    r, m, p, y, p_surface_min, log_eps_grid, log_p_grid, log_cs2_grid
):
    """Coupled GR (dm/dr, dP/dr, dy/dr) for tabulated EoS using PCHIP lookup grids."""
    if r <= 0.0:
        return 0.0, 0.0, 0.0, False
    r_minus_2m = r - 2.0 * m
    denom = r * r_minus_2m
    if denom <= 1e-18 or r_minus_2m <= 0.0:
        return 0.0, 0.0, 0.0, False

    pq = p if p > p_surface_min else p_surface_min
    lq = math.log10(pq)
    eps = 10.0 ** np.interp(lq, log_p_grid, log_eps_grid)
    cs2 = 10.0 ** np.interp(lq, log_p_grid, log_cs2_grid)
    if cs2 <= 1e-30:
        return 0.0, 0.0, 0.0, False

    four_pi = 4.0 * math.pi
    r2 = r * r
    r3 = r2 * r
    e_lam = r / r_minus_2m
    ex_lam = (2.0 * m) / r_minus_2m

    dm_dr = four_pi * r2 * eps
    dp_dr = -(eps + pq) * (m + four_pi * r3 * pq) / denom
    dnu_dr = 2.0 * (m + four_pi * r3 * pq) / denom

    r2_q_body = e_lam * four_pi * r2 * (
        5.0 * eps + 9.0 * pq + (eps + pq) / cs2
    ) - r2 * dnu_dr * dnu_dr
    rhs_num = (
        (y * y + y - 6.0)
        + (y - 6.0) * ex_lam
        - y * e_lam * four_pi * r2 * (eps - pq)
        + r2_q_body
    )
    dy_dr = -rhs_num / r
    return dm_dr, dp_dr, dy_dr, True


@njit(cache=True)
def integrate_tov_tidal_tabulated_njit(
    eps_c,
    log_eps_grid,
    log_p_grid,
    log_cs2_grid,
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
    """Integrate tabulated GR star (m, P, y) from r0 to P_stop.
    Returns (R_km, M_km, y_raw, y_corr, k2, Lambda, n_steps, hit_r_max, converged).
    """
    if not (eps_c > 0.0) or eps_c < eps_min or eps_c > eps_max:
        raise ValueError("eps_c must be positive and within the tabulated EoS domain.")

    p_c = 10.0 ** np.interp(math.log10(eps_c), log_eps_grid, log_p_grid)
    p_stop = p_stop_factor * p_c
    if p_stop < p_surface_min:
        p_stop = p_surface_min

    r = r0
    m = (4.0 / 3.0) * math.pi * (r0 ** 3) * eps_c
    p = p_c - (2.0 * math.pi / 3.0) * (eps_c + p_c) * (eps_c + 3.0 * p_c) * (r0 ** 2)
    y = 2.0

    if p <= p_stop:
        return r, m, y, y, 0.0, 0.0, 0, False, True

    for step in range(1, max_steps + 1):
        k1_m, k1_p, k1_y, ok1 = tov_tidal_rhs_tab_njit(
            r, m, p, y, p_surface_min, log_eps_grid, log_p_grid, log_cs2_grid
        )
        if not ok1:
            return r, m, y, y, 0.0, 0.0, step, True, False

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
            return r, m, y, y, 0.0, 0.0, step, True, False

        hh = 0.5 * h
        k2_m, k2_p, k2_y, ok2 = tov_tidal_rhs_tab_njit(
            r + hh, m + hh * k1_m, p + hh * k1_p, y + hh * k1_y,
            p_surface_min, log_eps_grid, log_p_grid, log_cs2_grid,
        )
        if not ok2:
            return r, m, y, y, 0.0, 0.0, step, True, False

        k3_m, k3_p, k3_y, ok3 = tov_tidal_rhs_tab_njit(
            r + hh, m + hh * k2_m, p + hh * k2_p, y + hh * k2_y,
            p_surface_min, log_eps_grid, log_p_grid, log_cs2_grid,
        )
        if not ok3:
            return r, m, y, y, 0.0, 0.0, step, True, False

        k4_m, k4_p, k4_y, ok4 = tov_tidal_rhs_tab_njit(
            r + h, m + h * k3_m, p + h * k3_p, y + h * k3_y,
            p_surface_min, log_eps_grid, log_p_grid, log_cs2_grid,
        )
        if not ok4:
            return r, m, y, y, 0.0, 0.0, step, True, False

        m_new = m + (h / 6.0) * (k1_m + 2.0 * k2_m + 2.0 * k3_m + k4_m)
        p_new = p + (h / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
        y_new = y + (h / 6.0) * (k1_y + 2.0 * k2_y + 2.0 * k3_y + k4_y)
        r_new = r + h

        if p_new <= p_stop:
            denom = p - p_new
            frac = (p - p_stop) / denom if denom > 0.0 else 0.0
            if frac < 0.0:
                frac = 0.0
            elif frac > 1.0:
                frac = 1.0
            R_out = r + frac * (r_new - r)
            M_out = m + frac * (m_new - m)
            y_raw = y + frac * (y_new - y)
            eps_surf = 10.0 ** np.interp(math.log10(p_stop), log_p_grid, log_eps_grid)
            y_corr = y_raw - (4.0 * math.pi * (R_out ** 3) * eps_surf) / M_out
            C = M_out / R_out
            k2 = k2_from_c_yr(C, y_corr)
            lam = lambda_from_k2_c(k2, C)
            return R_out, M_out, y_raw, y_corr, k2, lam, step, False, True

        r = r_new
        m = m_new
        p = p_new
        y = y_new
        if r >= r_max:
            return r, m, y, y, 0.0, 0.0, step, True, False

    return r, m, y, y, 0.0, 0.0, max_steps, True, False


@njit(cache=True)
def sweep_tov_tidal_tabulated_njit(
    eps_arr,
    log_eps_grid,
    log_p_grid,
    log_cs2_grid,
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
    yr_raw_out = np.empty(n, dtype=np.float64)
    yr_corr_out = np.empty(n, dtype=np.float64)
    k2_out = np.empty(n, dtype=np.float64)
    lam_out = np.empty(n, dtype=np.float64)
    steps_out = np.empty(n, dtype=np.int64)
    hit_cap_out = np.empty(n, dtype=np.bool_)
    ok_out = np.empty(n, dtype=np.bool_)

    for i in range(n):
        R, M, y_raw, y_corr, k2, lam, st, cap, ok = integrate_tov_tidal_tabulated_njit(
            eps_arr[i],
            log_eps_grid,
            log_p_grid,
            log_cs2_grid,
            eps_min,
            eps_max,
            p_surface_min,
            r0,
            scale_frac,
            h_min,
            h_max,
            r_max,
            p_stop_factor,
            max_steps,
        )
        r_out[i] = R
        m_out[i] = M
        yr_raw_out[i] = y_raw
        yr_corr_out[i] = y_corr
        k2_out[i] = k2
        lam_out[i] = lam
        steps_out[i] = st
        hit_cap_out[i] = cap
        ok_out[i] = ok

    return r_out, m_out, yr_raw_out, yr_corr_out, k2_out, lam_out, steps_out, hit_cap_out, ok_out


def lambda_tilde(m1, m2, lam1, lam2):
    """Binary effective tidal deformability Lambda_tilde (equal-mass check: == Lambda)."""
    mt = m1 + m2
    num = (m1 + 12.0 * m2) * (m1 ** 4) * lam1 + (m2 + 12.0 * m1) * (m2 ** 4) * lam2
    return (16.0 / 13.0) * num / (mt ** 5)


def component_masses_from_chirp_q(m_chirp, q):
    """Return (m1, m2) with m1 >= m2 given chirp mass and q = m2 / m1."""
    m1 = m_chirp * ((1.0 + q) ** 0.2) * (q ** (-0.6))
    m2 = q * m1
    return m1, m2


def refine_mmax_and_star_at_mass(tidal_eos, eps_arr, m_msun_arr, target_mass=1.4, p_floor_mult=1.0):
    """Locate M_max on the first stable branch and solve exact target_mass properties."""
    valid = np.isfinite(m_msun_arr) & (m_msun_arr > 0.0)
    eps_v = eps_arr[valid]
    m_v = m_msun_arr[valid]

    # Locate first local maximum (first turning point)
    peak_idx = int(np.argmax(m_v))
    for i in range(1, len(m_v) - 1):
        if m_v[i] >= m_v[i - 1] and m_v[i] >= m_v[i + 1]:
            peak_idx = i
            break

    lo_idx = max(0, peak_idx - 2)
    hi_idx = min(len(eps_v) - 1, peak_idx + 2)
    log_lo = math.log10(float(eps_v[lo_idx]))
    log_hi = math.log10(float(eps_v[hi_idx]))
    p_floor = float(tidal_eos["p_min"]) * p_floor_mult

    def neg_mass(log_eps):
        _, M_km, _, _, _, _, _, _, ok = integrate_tov_tidal_tabulated_njit(
            10.0 ** log_eps,
            tidal_eos["log_eps_grid"],
            tidal_eos["log_p_grid"],
            tidal_eos["log_cs2_grid"],
            tidal_eos["eps_min"],
            tidal_eos["eps_max"],
            p_floor,
        )
        return -(M_km / R_G_KM) if ok else 0.0

    opt = minimize_scalar(neg_mass, bounds=(log_lo, log_hi), method="bounded", options={"xatol": 1e-9})
    eps_mmax = 10.0 ** float(opt.x)
    R_mm, M_mm_km, yr_mm_raw, yr_mm_corr, k2_mm, lam_mm, _, _, ok_mm = integrate_tov_tidal_tabulated_njit(
        eps_mmax,
        tidal_eos["log_eps_grid"],
        tidal_eos["log_p_grid"],
        tidal_eos["log_cs2_grid"],
        tidal_eos["eps_min"],
        tidal_eos["eps_max"],
        p_floor,
    )
    assert ok_mm, "M_max integration failed."

    # Root-find target_mass on stable branch (eps_c <= eps_mmax)
    eps_st = eps_v[eps_v <= eps_mmax]
    m_st = m_v[eps_v <= eps_mmax]
    diff = m_st - target_mass
    cross = np.where((diff[:-1] <= 0.0) & (diff[1:] >= 0.0))[0]
    if cross.size == 0:
        raise ValueError(f"target_mass={target_mass} not bracketed on stable branch.")
    j = int(cross[0])

    def mass_res(log_eps):
        _, M_km, _, _, _, _, _, _, ok = integrate_tov_tidal_tabulated_njit(
            10.0 ** log_eps,
            tidal_eos["log_eps_grid"],
            tidal_eos["log_p_grid"],
            tidal_eos["log_cs2_grid"],
            tidal_eos["eps_min"],
            tidal_eos["eps_max"],
            p_floor,
        )
        if not ok:
            return np.nan
        return (M_km / R_G_KM) - target_mass

    log_eps_t = brentq(
        mass_res, math.log10(float(eps_st[j])), math.log10(float(eps_st[j + 1])), xtol=1e-12
    )
    eps_t = 10.0 ** log_eps_t
    R_t, M_t_km, yr_t_raw, yr_t_corr, k2_t, lam_t, _, _, ok_t = integrate_tov_tidal_tabulated_njit(
        eps_t,
        tidal_eos["log_eps_grid"],
        tidal_eos["log_p_grid"],
        tidal_eos["log_cs2_grid"],
        tidal_eos["eps_min"],
        tidal_eos["eps_max"],
        p_floor,
    )
    assert ok_t, f"target_mass={target_mass} integration failed."

    return {
        "mmax": {
            "eps_c_km2": float(eps_mmax),
            "M_msun": float(M_mm_km / R_G_KM),
            "R_km": float(R_mm),
            "C": float(M_mm_km / R_mm),
            "y_R_raw": float(yr_mm_raw),
            "y_R_corr": float(yr_mm_corr),
            "k2": float(k2_mm),
            "Lambda": float(lam_mm),
        },
        "target": {
            "target_M_msun": float(target_mass),
            "eps_c_km2": float(eps_t),
            "M_msun": float(M_t_km / R_G_KM),
            "M_residual": float((M_t_km / R_G_KM) - target_mass),
            "R_km": float(R_t),
            "C": float(M_t_km / R_t),
            "y_R_raw": float(yr_t_raw),
            "y_R_corr": float(yr_t_corr),
            "k2": float(k2_t),
            "Lambda": float(lam_t),
        },
        "peak_idx_raw": peak_idx,
    }


def make_stable_lambda_interpolant(m_stable, lam_stable):
    """Monotone PCHIP interpolator mapping M -> log10(Lambda) on the stable branch."""
    order = np.argsort(m_stable)
    m_s = m_stable[order]
    l_s = lam_stable[order]
    keep = np.concatenate(([True], np.diff(m_s) > 1e-10))
    return PchipInterpolator(m_s[keep], np.log10(l_s[keep])), float(m_s[keep][0]), float(m_s[keep][-1])
