import numpy as np
from fluids.base import FluidProperties


# NIST saturation data for CH₄ (methane)
# Columns: T [K], P_sat [Pa], rho_l [kg/m³], rho_v [kg/m³], h_fg [J/kg], Cp_l [J/kg·K]
_SAT = np.array([
    #  T        P_sat        rho_l   rho_v    h_fg        Cp_l
    [ 90.69,    11_700,      451.0,   0.252,  512_000,    3_368],  # triple point
    [100.0,     34_400,      438.0,   0.675,  505_000,    3_408],
    [111.66,   101_325,      422.6,   1.820,  509_500,    3_481],  # NBP
    [120.0,    191_000,      406.0,   3.250,  494_000,    3_550],
    [130.0,    368_000,      385.0,   5.930,  473_000,    3_657],
    [140.0,    642_000,      363.0,   9.960,  449_000,    3_810],
    [150.0,  1_040_000,      340.0,  15.900,  421_000,    4_030],
    [160.0,  1_592_000,      316.0,  24.200,  389_000,    4_360],
    [170.0,  2_331_000,      290.0,  35.800,  351_000,    4_900],
    [180.0,  3_285_000,      260.0,  52.500,  305_000,    5_900],
    [190.0,  4_519_000,      224.0,  77.500,  243_000,    8_500],
])

_T    = _SAT[:, 0]
_P    = _SAT[:, 1]
_RHOL = _SAT[:, 2]
_RHOV = _SAT[:, 3]
_HFG  = _SAT[:, 4]
_CPL  = _SAT[:, 5]


class LCH4(FluidProperties):
    """Liquid Methane thermodynamic properties via NIST saturation tables."""

    name = "LCH4"

    # CH₄ molecular mass 16.04 g/mol
    @property
    def R_specific(self) -> float:
        return 8_314.46 / 16.04          # 518.3 J/kg·K

    @property
    def normal_boiling_point(self) -> float:
        return 111.66                    # K

    @property
    def critical_temperature(self) -> float:
        return 190.56                    # K

    @property
    def critical_pressure(self) -> float:
        return 4_599_000.0               # Pa

    # ------------------------------------------------------------------ #

    def density(self, T: float, P: float) -> float:
        T = np.clip(T, _T[0], _T[-1])
        return float(np.interp(T, _T, _RHOL))

    def vapour_density(self, T: float) -> float:
        T = np.clip(T, _T[0], _T[-1])
        return float(np.interp(T, _T, _RHOV))

    def boiling_point(self, P: float) -> float:
        P = np.clip(P, _P[0], _P[-1])
        return float(np.interp(P, _P, _T))

    def saturation_pressure(self, T: float) -> float:
        T = np.clip(T, _T[0], _T[-1])
        return float(np.interp(T, _T, _P))

    def latent_heat(self, T: float) -> float:
        T = np.clip(T, _T[0], _T[-1])
        return float(np.interp(T, _T, _HFG))

    def specific_heat(self, T: float, P: float) -> float:
        T = np.clip(T, _T[0], _T[-1])
        return float(np.interp(T, _T, _CPL))