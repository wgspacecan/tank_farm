from dataclasses import dataclass, field
from enum import Enum
from fluids.base import FluidProperties

class TankFluid(Enum):
    LOX = "lox"
    LCH4 = "lch4"
    LN2 = "ln2"
    GN2 = "gn2"
    GHE = "ghe"

@dataclass
class Tank:
    """
    Single fluid cryogenic or pressure vessel.
    
    State variables (integrated by simulation engine):
        mass          kg      total fluid mass in tank
        temperature   K       bulk fluid temperature
        pressure      Pa      ullage pressure
    
    Geometry / config (seta at contsruction, do not change):
        volume        m^3     total internal volume
        fluid         FluidProperties
        max_pressure  Pa      relief valve hard setpoint
        insulation_u  W/m^2K  overall heat transfer coefficient (U-value)
        surface_area  m^2     external surface area for heat leak calk
        ambient_temp  K       surroundings temperature (default 300 K)
    """

    name:           str
    fluid:          FluidProperties
    volume:         float           # m^3
    max_pressure:   float           # Pa
    insulation_u:   float           # W/m^2K
    surface_area:   float           # m^2

    # Initial conditions
    mass:           float           # kg
    temperature:    float           # K
    pressure:       float           # Pa

    ambiant_temp:   float = 300.0   # K

    # Runtime bookkeeping (not constructor args)
    vented_mass:    float = field(default=0.0, init=False)  # kg cumulative vent loss

    # --------------------------------------------------------------- #
    # Derived state
    # --------------------------------------------------------------- #

    @property
    def liquid_volume(self) -> float:
        """Volume occupied by liquid [m^3]"""
        return self.mass / self.fluid.density(self.temperature, self.pressure)

    @property
    def fill_level(self) -> float:
        """Fill fration 0.0 - 1.0"""
        return min(self.liquid_volume / self.volume, 1.0)
    
    @property
    def ullage_volume(self) -> float:
        """Volume occupied by gas (ullage) [m^3]"""
        return max(self.volume - self.liquid_volume, 0.0)
    
    @property
    def is_overpressure(self) -> bool:
        return self.pressure > self.max_pressure
    
    # --------------------------------------------------------------- #
    # Heat Leak
    # --------------------------------------------------------------- #
    
    def heat_leak(self) -> float:
        """
        Parasitic heat into tank from environment [W]
        Q = U * A * (T_ambient - T_fluid)
        """
        delta_T = self.ambiant_temp - self.temperature
        return self.insulation_u * self.surface_area * delta_T

    # --------------------------------------------------------------- #
    # Boilofff
    # --------------------------------------------------------------- #

    def boiloff_rate(self, heat_in: float) -> float:
        """
        Mass boiloff rate [kg/s] driven by net heat input.
        Uses latent heat of vaporisation.
        Returns 0 if heat_in <= 0 (condensation not modelled here)
        """
        if heat_in <= 0:
            return 0.0
        return heat_in / self.fluid.latent_heat(self.temperature)
    
    # --------------------------------------------------------------- #
    # Step (called by simulation engine each timestep)
    # --------------------------------------------------------------- #

    def step(
        self,
        dt: float,
        mass_inflow: float  = 0.0,  # kg/s  positive = into tank
        mass_outflow: float = 0.0,  # kg/s  positive = out of tank
        extra_heat: float   = 0.0,  # W     external heat (eq solar, fire)
    ) -> dict:
        """
        Advance tank state by dt seconds.
        Returns a dict of instantaneous rates for logging.
        """
        q_total = self.heat_leak() + extra_heat
        m_boiloff = self.boiloff_rate(q_total)

        # Net mass change
        dm_dt = mass_inflow - mass_outflow - m_boiloff
        self.mass = max(self.mass + dm_dt * dt, 0.0)

        # Pressure update: ideal gas law on ullage volume
        # P * V_ullage = n * R * T
        if self.ullage_volume > 1e-6:
            # dP = dm * R * T / V  (ideal gas law, V and T approx constant over dt)
            m_added_gas = m_boiloff * dt
            dP = m_added_gas * self.fluid.R_specific * self.temperature / self.ullage_volume
            self.pressure += dP
        
        # Relief vent: clamp to max_pressure, track lost mass
        if self.pressure > self.max_pressure:
            vent_mass = (
                (self.pressure - self.max_pressure)
                * self.ullage_volume
                / (self.fluid.R_specific * self.temperature)
            )
            self.vented_mass += vent_mass
            self.pressure = self.max_pressure
        
        # Simple temperature model: bulk temp tracks boiling point at current pressure
        self.temperature = self.fluid.boiling_point(self.pressure)

        return {
            "heat_leak_W":      q_total,
            "boiloff_kg_s":     m_boiloff,
            "fill_level":       self.fill_level,
            "pressure_Pa":      self.pressure,
            "temperature_K":    self.temperature,
            "mass_kg":          self.mass,
        }