"""
Level 1 toy polytrope and hydrostatic equilibrium ODEs
in geometric units (G = c = 1, lengths in km).
"""
import math

PI4 = 4.0 * math.pi


def poly_p_from_eps(eps, K=100.0, gamma=2.0):
    """P = K * eps^gamma (clamped to 0 if eps <= 0)."""
    if eps <= 0.0:
        return 0.0
    return K * (eps ** gamma)


def poly_eps_from_p(p, K=100.0, gamma=2.0):
    """eps = (P / K)^(1/gamma) (clamped to 0 if P <= 0)."""
    if p <= 0.0:
        return 0.0
    return (p / K) ** (1.0 / gamma)


def tov_rhs(r, m, p, K=100.0, gamma=2.0):
    """General-relativistic TOV derivatives (dm/dr, dP/dr)."""
    if p <= 0.0 or r <= 0.0:
        return 0.0, 0.0
    denom = r * (r - 2.0 * m)
    if denom <= 0.0:
        return 0.0, 0.0
    eps = poly_eps_from_p(p, K, gamma)
    dmdr = PI4 * r * r * eps
    dpdr = -((eps + p) * (m + PI4 * r * r * r * p)) / denom
    return dmdr, dpdr


def newtonian_rhs(r, m, p, K=100.0, gamma=2.0):
    """Newtonian derivatives (dm/dr, dP/dr), with eps standing in for rho."""
    if p <= 0.0 or r <= 0.0:
        return 0.0, 0.0
    eps = poly_eps_from_p(p, K, gamma)
    dmdr = PI4 * r * r * eps
    dpdr = -(m * eps) / (r * r)
    return dmdr, dpdr
