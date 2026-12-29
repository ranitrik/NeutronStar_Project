"""
Geometric unit conversions (G = c = 1, length in km) for the
Inside a Neutron Star project.

Values match Guide_Neutron_Star_EoS_L1.pdf exactly.
"""

# --- Adopted constants ---
R_G_KM = 1.47662504                # km per solar mass (GM_sun / c^2, IAU 2015)
MEV_FM3_TO_KM2 = 1.3237904e-6      # km^-2 per (MeV fm^-3)
MEV_FM3_TO_DYN_CM2 = 1.60218e33    # dyn cm^-2 (or erg cm^-3) per (MeV fm^-3)
MEV_FM3_TO_G_CM3 = 1.78266e12      # g cm^-3 per (MeV fm^-3 / c^2)


# --- Mass: M_sun <-> km ---
def msun_to_km(m_msun):
    return m_msun * R_G_KM


def km_to_msun(m_km):
    return m_km / R_G_KM


# --- Pressure / energy density: MeV fm^-3 <-> km^-2 ---
def mev_fm3_to_geom(x_mev_fm3):
    return x_mev_fm3 * MEV_FM3_TO_KM2


def geom_to_mev_fm3(x_geom):
    return x_geom / MEV_FM3_TO_KM2


# --- Pressure (or energy density): dyn cm^-2 <-> MeV fm^-3 <-> km^-2 ---
def dyn_cm2_to_mev_fm3(p_cgs):
    return p_cgs / MEV_FM3_TO_DYN_CM2


def mev_fm3_to_dyn_cm2(p_mev_fm3):
    return p_mev_fm3 * MEV_FM3_TO_DYN_CM2


def dyn_cm2_to_geom(p_cgs):
    return mev_fm3_to_geom(dyn_cm2_to_mev_fm3(p_cgs))


def geom_to_dyn_cm2(p_geom):
    return mev_fm3_to_dyn_cm2(geom_to_mev_fm3(p_geom))


# --- Mass density (rho or epsilon/c^2): g cm^-3 <-> MeV fm^-3 <-> km^-2 ---
def g_cm3_to_mev_fm3(rho_cgs):
    return rho_cgs / MEV_FM3_TO_G_CM3


def mev_fm3_to_g_cm3(eps_mev_fm3):
    return eps_mev_fm3 * MEV_FM3_TO_G_CM3


def g_cm3_to_geom(rho_cgs):
    return mev_fm3_to_geom(g_cm3_to_mev_fm3(rho_cgs))


def geom_to_g_cm3(eps_geom):
    return mev_fm3_to_g_cm3(geom_to_mev_fm3(eps_geom))
