from fluids.base import FluidProperties


class _IdealGas(FluidProperties):
    """
    Ideal gas base — shared by GN2 and GHe.
    density() uses P*M / (R*T).
    Saturation methods raise NotImplementedError: these fluids
    are never condensed in the tank farm.
    """

    _M:    float   # kg/mol
    _Cp:   float   # J/kg·K  (approx constant over operating range)
    _Tc:   float   # K  (critical — for reference only)
    _Pc:   float   # Pa

    @property
    def R_specific(self) -> float:
        return 8_314.46 / self._M

    def density(self, T: float, P: float) -> float:
        """Ideal gas density ρ = P / (R_specific * T) [kg/m³]."""
        return P / (self.R_specific * T)

    def specific_heat(self, T: float, P: float) -> float:
        return self._Cp

    # Saturation properties — not applicable for supercritical gases
    def vapour_density(self, T: float) -> float:
        raise NotImplementedError(f"{self.name} is always gaseous in the tank farm.")

    def boiling_point(self, P: float) -> float:
        raise NotImplementedError(f"{self.name} is always gaseous in the tank farm.")

    def latent_heat(self, T: float) -> float:
        raise NotImplementedError(f"{self.name} is always gaseous in the tank farm.")

    @property
    def critical_temperature(self) -> float:
        return self._Tc

    @property
    def critical_pressure(self) -> float:
        return self._Pc

    @property
    def normal_boiling_point(self) -> float:
        raise NotImplementedError(f"{self.name} does not have a liquid phase here.")


class GN2(_IdealGas):
    """Gaseous Nitrogen — pressurisation and purge gas."""

    name = "GN2"
    _M   = 28.014   # g/mol → kg/kmol
    _Cp  = 1_040.0  # J/kg·K
    _Tc  = 126.19   # K
    _Pc  = 3_396_000.0


class GHe(_IdealGas):
    """Gaseous Helium — high-pressure pressurant."""

    name = "GHe"
    _M   = 4.0026
    _Cp  = 5_193.0  # J/kg·K
    _Tc  = 5.19     # K  (essentially never liquid)
    _Pc  = 227_600.0