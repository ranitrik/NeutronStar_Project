"""
Pure-Python adaptive RK4 integrator for Level 1 polytropic stars
(GR TOV and Newtonian hydrostatic equilibrium).
Uses pressure scale height H_P = P / |dP/dr| with a near-centre cap.
"""
import math
import polytrope_tov as pt


def integrate_star(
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
    dr_min=None,
    dr_max=None,
):
    """Integrate one star from r0 out to P = p_stop_factor * P_c.

    Returns (R_km, M_km, n_steps, converged).
    """
    if dr_min is not None:
        h_min = dr_min
    if dr_max is not None:
        h_max = dr_max

    if r0 <= 0.0 or eps_c <= 0.0 or h_min <= 0.0 or h_max <= 0.0:
        return 0.0, 0.0, 0, False

    rhs = pt.tov_rhs if use_gr else pt.newtonian_rhs

    r = r0
    p_c = pt.poly_p_from_eps(eps_c, K, gamma)
    if p_c <= 0.0:
        return 0.0, 0.0, 0, False

    p_stop = p_stop_factor * p_c
    m = (4.0 / 3.0) * math.pi * (r0 ** 3) * eps_c
    p = p_c

    for step in range(1, max_steps + 1):
        if use_gr and (r <= 2.0 * m):
            return r, m, step, False

        k1_m, k1_p = rhs(r, m, p, K, gamma)

        if abs(k1_p) > 0.0:
            h_scale = scale_frac * p / abs(k1_p)
        else:
            h_scale = h_max
        h_center = max(r0, growth * r)
        h = min(h_max, h_center, h_scale)
        if h < h_min:
            h = h_min

        k2_m, k2_p = rhs(r + 0.5 * h, m + 0.5 * h * k1_m, p + 0.5 * h * k1_p, K, gamma)
        k3_m, k3_p = rhs(r + 0.5 * h, m + 0.5 * h * k2_m, p + 0.5 * h * k2_p, K, gamma)
        k4_m, k4_p = rhs(r + h, m + h * k3_m, p + h * k3_p, K, gamma)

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

        r, m, p = r_next, m_next, p_next

    return r, m, max_steps, False


def integrate_star_profile(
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
    dr_min=None,
    dr_max=None,
):
    """Integrate one star and return full radial profiles.

    Returns (rs_km, ms_km, ps_km2, converged).
    """
    if dr_min is not None:
        h_min = dr_min
    if dr_max is not None:
        h_max = dr_max

    if r0 <= 0.0 or eps_c <= 0.0 or h_min <= 0.0 or h_max <= 0.0:
        return [], [], [], False

    rhs = pt.tov_rhs if use_gr else pt.newtonian_rhs

    r = r0
    p_c = pt.poly_p_from_eps(eps_c, K, gamma)
    if p_c <= 0.0:
        return [], [], [], False

    p_stop = p_stop_factor * p_c
    m = (4.0 / 3.0) * math.pi * (r0 ** 3) * eps_c
    p = p_c

    rs = [r]
    ms = [m]
    ps = [p]

    for _ in range(1, max_steps + 1):
        if use_gr and (r <= 2.0 * m):
            return rs, ms, ps, False

        k1_m, k1_p = rhs(r, m, p, K, gamma)

        if abs(k1_p) > 0.0:
            h_scale = scale_frac * p / abs(k1_p)
        else:
            h_scale = h_max
        h_center = max(r0, growth * r)
        h = min(h_max, h_center, h_scale)
        if h < h_min:
            h = h_min

        k2_m, k2_p = rhs(r + 0.5 * h, m + 0.5 * h * k1_m, p + 0.5 * h * k1_p, K, gamma)
        k3_m, k3_p = rhs(r + 0.5 * h, m + 0.5 * h * k2_m, p + 0.5 * h * k2_p, K, gamma)
        k4_m, k4_p = rhs(r + h, m + h * k3_m, p + h * k3_p, K, gamma)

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
            rs.append(R)
            ms.append(M)
            ps.append(p_stop)
            return rs, ms, ps, True

        r, m, p = r_next, m_next, p_next
        rs.append(r)
        ms.append(m)
        ps.append(p)

    return rs, ms, ps, False
