import numpy as np
from fluids.base import FluidProperties


# NIST saturation data for N₂ (nitrogen)
# Columns: T [K], P_sat [Pa], rho_l [kg/m³], rho_v [kg/m³], h_fg [J/kg], Cp_l [J/kg·K]
_SAT = np.array([
    #  T       P_sat        rho_l    rho_v    h_fg        Cp_l
    [ 65.0,   17_400,       838.0,   0.597,  201_600,    2_031],
    [ 70.0,   38_600,       821.0,   1.250,  199_200,    2_028],
    [ 77.36, 101_325,       806.1,   3.050,  198_600,    2_042],  # NBP
    [ 80.0,  136_900,       795.0,   4.040,  196_600,    2_051],
    [ 90.0,  361_400,       754.0,   9.960,  186_300,    2_105],
    [100.0,  778_800,       706.0,  21.800,  172_700,    2_230],
    [110.0, 1_467_000,      649.0,  42.300,  154_400,    2_490],
    [120.0, 2_513_000,      581.0,  75.700,  128_300,    3_110],
    [125.0, 3_207_000,      535.0, 104.000,  108_000,    4_200],
])

_T    = _SAT[:, 0]
_P    = _SAT[:, 1]
_RHOL = _SAT[:, 2]
_RHOV = _SAT[:, 3]
_HFG  = _SAT[:, 4]
_CPL  = _SAT[:, 5]


class LN2(FluidProperties):
    """Liquid Nitrogen thermodynamic properties via NIST saturation tables."""

    name = "LN2"

    # N₂ molecular mass 28.01 g/mol
    @property
    def R_specific(self) -> float:
        return 8_314.46 / 28.01          # 296.8 J/kg·K

    @property
    def normal_boiling_point(self) -> float:
        return 77.36                     # K

    @property
    def critical_temperature(self) -> float:
        return 126.19                    # K

    @property
    def critical_pressure(self) -> float:
        return 3_396_000.0               # Pa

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