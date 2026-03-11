import math
from dataclasses import dataclass
from enum import Enum, auto
from fluids.base import FluidProperties

class ValveType(Enum):
    BALL        = auto()    # on/off, fast
    SOLENOID    = auto()    # on/off, electrical
    NEEDLE      = auto()    # throttling
    CHECK       = auto()    # one-way, no command
    RELIEF      = auto()    # passive, opens at set pressure

class ValveState(Enum):
    OPEN        = auto()
    CLOSED      = auto()
    FAULT       = auto()    # stuck - ignores commands

@dataclass
class Valve:
    """
    Flow element modelled via the ISA Cv equation:
    
        Q = Cv * sqrt(dP * SG)      (liquid, US customary origin)
    
    Converted here to SI mass flow:
        
        m_dot = Cv_si * sqrt(dP * rho) [kg/s]
        
    where Cv_si is the SI-unit flow coefficient.
    
    For check valves: command is ignored; opens only when dP > 0.
    For relief valves: opens when upstream pressure >= setpoint.
    """

    name:               str
    valve_type:         ValveType
    Cv_si:              float           # SI flow coefficient (m^3/s / sqrt(Pa))
    state:              ValveState = ValveState.CLOSED

    # Throttle position 0.0 (closed) -1.0 (full open); used by NEEDLE type
    position:           float = 0.0

    # Relief / check configuration
    relief_setpoint:    float = 0.0    # Pa - only used by RELIEF type
    cracking_dP:        float = 0.0    # Pa - minimum dP for CHECK to open

    # Fault injection
    stuck:              bool = False

    # --------------------------------------------------------------- #
    # Command interface
    # --------------------------------------------------------------- #

    def open(self) -> None:
        if not self.stuck:
            self.state      = ValveState.OPEN
            self.position   = 1.0
    
    def close(self) -> None:
        if not self.stuck:
            self.state      = ValveState.CLOSED
            self.position   = 0.0
    
    def set_position(self, pos: float) -> None:
        if not self.stuck and self.valve_type == ValveType.NEEDLE:
            self.position   = max(0.0, min(1.0, pos))
            self.state      = ValveState.OPEN if self.position > 0.0 else ValveState.CLOSED
    
    def inject_fault(self) -> None:
        self.stuck = True
        self.state = ValveState.FAULT
    
    def clear_fault(self) -> None:
        self.stuck = False
    
    # --------------------------------------------------------------- #
    # Effective Cv (accounts for throttle type)
    # --------------------------------------------------------------- #

    def _effective_Cv(self) -> float:
        if self.valve_type == ValveType.NEEDLE:
            # Equal-percentage characteristic: Cv = Cv_max * position^2
            return self.Cv_si * (self.position ** 2)
        return self.Cv_si
    
    # --------------------------------------------------------------- #
    # Flow calculation
    # --------------------------------------------------------------- #

    def flow_rate(
        self,
        P_upstream:     float,          # Pa
        P_downstream:   float,          # Pa
        fluid:          FluidProperties,
        temperature:    float,          # K
    ) -> float:
        """
        Returns mass flow rate [kg/s]
        Positive = upstream -> downstream
        Returns 0.0 if valve is closed or dP is wrong direction for valve type.
        """
        dP = P_upstream - P_downstream

        # --- CHECK valve: one-directional ---
        if self.valve_type == ValveType.CHECK:
            if dP <= self.cracking_dP:
                return 0.0
        # --- RELIEF valve: passive ---
        elif self.valve_type == ValveType.RELIEF:
            if P_upstream < self.relief_setpoint:
                return 0.0
        # --- Normal commanded valves ---
        else:
            if self.state != ValveState.OPEN:
                return 0.0
            if dP <= 0.0:
                return 0.0
        
        rho = fluid.density(temperature, P_upstream)
        if rho <= 0.0 or dP <= 0.0:
            return 0.0

        Cv = self._effective_Cv()
        return Cv * math.sqrt(dP * rho)     # kg/s