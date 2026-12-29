"""
Numba-accelerated adaptive RK4 integrator for Level 1 polytropic stars
(GR TOV and Newtonian hydrostatic equilibrium).
"""
import math
import numpy as np
from numba import njit

PI4 = 4.0 * math.pi


@njit
def _poly_p_from_eps(eps, K, gamma):
    if eps <= 0.0:
        return 0.0
    return K * (eps ** gamma)


@njit
def _poly_eps_from_p(p, K, gamma):
    if p <= 0.0:
        return 0.0
    return (p / K) ** (1.0 / gamma)


@njit
def _rhs(r, m, p, K, gamma, use_gr):
    if p <= 0.0 or r <= 0.0:
        return 0.0, 0.0
    eps = _poly_eps_from_p(p, K, gamma)
    dmdr = PI4 * r * r * eps
    if use_gr:
        denom = r * (r - 2.0 * m)
        if denom <= 0.0:
            return 0.0, 0.0
        dpdr = -((eps + p) * (m + PI4 * r * r * r * p)) / denom
    else:
        dpdr = -(m * eps) / (r * r)
    return dmdr, dpdr


@njit
def integrate_star_njit(
    eps_c,
    K=100.0,
    gamma=2.0,
    use_gr=True,
    r0=1e-5,
    scale_frac=0.1,
    h_min=1e-6,
    h_max=0.05,
    growth=0.1,
    p_stop_factor=1e-10,
    max_steps=500000,
):
    """Integrate one polytropic star from r0 out to P = p_stop_factor * P_c.

    Returns (R_km, M_km, n_steps, converged).
    """
    if r0 <= 0.0:
        return 0.0, 0.0, 0, False

    r = r0
    p_c = _poly_p_from_eps(eps_c, K, gamma)
    if p_c <= 0.0:
        return 0.0, 0.0, 0, False

    p_stop = p_stop_factor * p_c
    m = (4.0 / 3.0) * math.pi * (r0 ** 3) * eps_c
    p = p_c

    for step in range(1, max_steps + 1):
        if use_gr and (r <= 2.0 * m):
            return r, m, step, False

        k1_m, k1_p = _rhs(r, m, p, K, gamma, use_gr)

        if abs(k1_p) > 0.0:
            h_scale = scale_frac * p / abs(k1_p)
        else:
            h_scale = h_max
        h_center = max(r0, growth * r)
        h = min(h_max, h_center, h_scale)
        if h < h_min:
            h = h_min

        k2_m, k2_p = _rhs(r + 0.5 * h, m + 0.5 * h * k1_m, p + 0.5 * h * k1_p, K, gamma, use_gr)
        k3_m, k3_p = _rhs(r + 0.5 * h, m + 0.5 * h * k2_m, p + 0.5 * h * k2_p, K, gamma, use_gr)
        k4_m, k4_p = _rhs(r + h, m + h * k3_m, p + h * k3_p, K, gamma, use_gr)

        r_next = r + h
        m_next = m + (h / 6.0) * (k1_m + 2.0 * k2_m + 2.0 * k3_m + k4_m)
        p_next = p + (h / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)

        if p_next <= p_stop:
            denom = p - p_next
            alpha = (p - p_stop) / denom if denom > 0.0 else 0.0
            if alpha < 0.0:
                alpha = 0.0
            elif alpha > 1.0:
                alpha = 1.0
            R = r + alpha * h
            M = m + alpha * (m_next - m)
            return R, M, step, True

        r = r_next
        m = m_next
        p = p_next

    return r, m, max_steps, False


@njit
def sweep_stars_njit(
    eps_array,
    K=100.0,
    gamma=2.0,
    use_gr=True,
    r0=1e-5,
    scale_frac=0.1,
    h_min=1e-6,
    h_max=0.05,
    growth=0.1,
    p_stop_factor=1e-10,
    max_steps=500000,
):
    """Sweep an array of central energy densities (km^-2)."""
    n = eps_array.shape[0]
    Rs = np.empty(n, dtype=np.float64)
    Ms = np.empty(n, dtype=np.float64)
    steps_arr = np.empty(n, dtype=np.int64)
    ok_arr = np.empty(n, dtype=np.bool_)

    for i in range(n):
        R, M, steps, ok = integrate_star_njit(
            eps_array[i],
            K,
            gamma,
            use_gr,
            r0,
            scale_frac,
            h_min,
            h_max,
            growth,
            p_stop_factor,
            max_steps,
        )
        Rs[i] = R
        Ms[i] = M
        steps_arr[i] = steps
        ok_arr[i] = ok

    return Rs, Ms, steps_arr, ok_arr
