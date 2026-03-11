import numpy as np
from fluids.base import FluidProperties

# NIST saturation data for O2 (oxygen)
# Columns: T [K], P_sat [Pa], rho_l [kg/m^3], rho_v [kg/m^3], h_fg [J/kg], Cp_l [J/kg*K]
_SAT = np.array([
    #  T        P_sat       rho_l   rho_v    h_fg        Cp_l
    [ 70.0,    6_263,      1207.0,   0.342,  221_500,    1_659],
    [ 80.0,   30_100,      1169.0,   1.47,   215_400,    1_673],
    [ 90.0,   99_350,      1129.0,   4.47,   208_100,    1_699],
    [100.0,  254_000,      1083.0,  10.40,   199_200,    1_738],
    [110.0,  543_000,      1030.0,  21.00,   188_000,    1_800],
    [120.0, 1_022_000,      970.0,  38.40,   173_600,    1_906],
    [130.0, 1_765_000,      900.0,  65.70,   155_600,    2_100],
    [140.0, 2_854_000,      815.0, 108.00,   131_800,    2_500],
    [150.0, 4_340_000,      705.0, 174.00,    99_000,    3_500],
])

_T      = _SAT[:, 0]
_P      = _SAT[:, 1]
_RHOL   = _SAT[:, 2]
_RHOV   = _SAT[:, 3]
_HFG    = _SAT[:, 4]
_CPL    = _SAT[:, 5]


class LOX(FluidProperties):
    """Liquid oxygen (LOX) properties based on NIST saturation data."""

    name = "LOX"

    # O2 molecular mass 32.00 g/mol
    @property
    def R_specific(self) -> float:
        return 8_314.46 / 32.00     # 259.8 J/kg*K
    
    @property
    def normal_boiling_point(self) -> float:
        return 90.19                # K at 101 325 Pa
    
    @property
    def critical_temperature(self) -> float:
        return 154.58               # K
    
    @property
    def critical_pressure(self) -> float:
        return 5_043_000            # Pa
    
    # -------------------------------------------------------------- #

    def density(self, T: float, P: float) -> float:
        """Liquid density [kg/m^3] table lookup on T, P ignored (incompressibe)"""
        T = np.clip(T, _T[0], _T[-1])
        return float(np.interp(T, _T, _RHOL))
    
    def vapour_density(self, T: float) -> float:
        """Saturated vapour density [kg/m³]."""
        T = np.clip(T, _T[0], _T[-1])
        return float(np.interp(T, _T, _RHOV))

    def boiling_point(self, P: float) -> float:
        """Saturation temperature at P [K]."""
        P = np.clip(P, _P[0], _P[-1])
        return float(np.interp(P, _P, _T))

    def saturation_pressure(self, T: float) -> float:
        """Direct table lookup — faster than bisection base method."""
        T = np.clip(T, _T[0], _T[-1])
        return float(np.interp(T, _T, _P))

    def latent_heat(self, T: float) -> float:
        """Latent heat of vaporisation [J/kg]."""
        T = np.clip(T, _T[0], _T[-1])
        return float(np.interp(T, _T, _HFG))

    def specific_heat(self, T: float, P: float) -> float:
        """Liquid Cp [J/kg·K]."""
        T = np.clip(T, _T[0], _T[-1])
        return float(np.interp(T, _T, _CPL))