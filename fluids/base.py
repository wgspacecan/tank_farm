from abc import ABC, abstractmethod

class FluidProperties(ABC):
    """
    Abstract interface for all fluids used in the tank farm.
    Implementations use real NIST saturation-table data with
    numpy linear interpolation between reference points
    """

    name: str

    # --------------------------------------------------------------- #
    # Required overrides
    # --------------------------------------------------------------- #

    @abstractmethod
    def density(self, T: float, P: float) -> float:
        """Liquid (or gas) density [kg/m^3]"""
    
    @abstractmethod
    def vapour_density(self, T: float) -> float:
        """Saturated vapour density at temperature T [kg/m^3]"""

    @abstractmethod
    def boiling_point(self, P: float) -> float:
        """Saturation temperature at pressure P [K]"""
    
    @abstractmethod
    def latent_heat(self, T: float) -> float:
        """Latent heat of vaporisation at T [J/kg]"""
    
    @abstractmethod
    def specific_heat(self, T: float, P: float) -> float:
        """Isobaric specific heat Cp [J/kg*K]"""
    
    @property
    @abstractmethod
    def R_specific(self) -> float:
        """Specific gas constant R = R_universal / M [J/kg*K]"""
    
    @property
    @abstractmethod
    def normal_boiling_point(self) -> float:
        """Saturation temperature at 101 325 Pa [K]"""
    
    @property
    @abstractmethod
    def critical_temperature(self) -> float:
        """Critical temperature [K]"""
    
    @property
    @abstractmethod
    def critical_pressure(self) -> float:
        """Critical pressure [Pa]"""

    # --------------------------------------------------------------- #
    # Convenience helpers (default implementations)
    # --------------------------------------------------------------- #

    def saturation_pressure(self, T: float) -> float:
        """
        Invert boiling_point() numerically to get P_sat(T).
        Subclasses may override with a direct table lookup.
        """
        import numpy as np
        # Binary search over [100 Pa, critical_pressure]
        lo, hi = 100.0, self.critical_pressure
        for _ in range(60): # 60 bisections -> ~1 Pa accuracy
            mid = 0.5 * (lo + hi)
            if self.boiling_point(mid) < T:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)