
"""
Generic discrete PID controller

Features:
- Anti-windup: integrator clamped when output saturates
- Derivative filter: first-order low-pass on the derivative term
- Bumpless transfer: pre-load integral to match manual output on enable
- Independent setpoint / measurement weighting (b, c)
"""

from dataclasses import dataclass, field

@dataclass
class PIDConfig:
    """Tuning parameters - pass one of these to PID()"""
    Kp:         float           # proportional gain
    Ki:         float           # integral gain     [1/s]
    Kd:         float           # derivative gain   [s]
    out_min:    float = 0.0     # output lower limit
    out_max:    float = 1.0     # output upper limit
    Tf:         float = 0.05    # derivative filter time constant [s]
    b:          float = 1.0     # setpoint weight on proportional term
    c:          float = 0.0     # setpoint weight on derivative term (0=no  SP kick)

class PID:
    """
    Discrete PID in standard ISA form:
    
        u(t) = Kp * [b*SP - PV]
            + Ki * ∫(SP - PV) dt        (anti-windup clamped)
            Kd * d(c*SP - PV)/dt        (filtered)
    
    Call update(sp, pv, dt) every simulation step
    Output is normalised to [out_min, out_max]
    """

    def __init__(self, name: str, cfg: PIDConfig):
        self.name       = name
        self.cfg        = cfg
        self.enabled    = False

        self._integral:     float = 0.0
        self._deriv_prev:   float = 0.0     # filtered derivative state
        self._pv_prev:      float = 0.0     # previous measurement (for d-on-PV)
        self._output:       float = 0.0
    
    # ------------------------------------------------------------------ #
    # Enable / disable

    def enable(self, pv: float, manual_output: float = 0.0) -> None:
        """
        Enable with bumpless transfer.
        Pre-loads the integral so output starts at manual_output.
        """

        self.enabled        = True
        self._pv_prev       = pv
        self._deriv_prev    = 0.0
        # I-term = desired_output - P-term (at current PV, SP=PV so P=0)
        self._integral      = self._clamp(manual_output)
    
    def disable(self) -> None:
        self.enabled = False
    
    def reset(self) -> None:
        self._integral   = 0.0
        self._deriv_prev = 0.0
        self._output     = 0.0
    
    # ------------------------------------------------------------------ #
    # Core update

    def update(self, sp: float, pv: float, dt: float) -> float:
        """
        Compute new output given setpoint SP, proces variable PV, timestamp dt
        Returns current output (also stared in self._output)
        """
        if not self.enabled or dt <= 0.0:
            return self._output
        
        cfg = self.cfg
        e   = sp - pv           # error

        # --- Proportional ---
        P = cfg.Kp * (cfg.b * sp - pv)

        # --- Derivvative (filtered, on c*SP - PV to avoid SP kick) ---
        d_input = cfg.c * sp - pv
        d_raw   = (d_input - self._pv_prev) /dt
        # First-order low-pass filter on derivative
        alpha   = cfg.Tf / (cfg.Tf + dt)
        D_filt  = alpha * self._deriv_prev + (1.0 - alpha) * d_raw
        D       = cfg.Kd * D_filt
        self._deriv_prev = D_filt
        self._pv_prev    = d_input

        # --- Integral with anti-windup ---
        # Only integrate if not saturated, or error pushes away from rail
        raw_out = P + cfg.Ki * self._integral + D
        saturated_hi = raw_out >= cfg.out_max and e > 0
        saturated_lo = raw_out <= cfg.out_min and e < 0
        if not (saturated_hi or saturated_lo):
            self._integral += e * dt
        
        # --- Clamp output ---
        self._output = self._clamp(P + cfg.Ki * self._integral + D)
        return self._output

    # ------------------------------------------------------------------ #
    # Helpers

    def _clamp(self, v: float) -> float:
        return(max(self.cfg.out_min, min(self.cfg.out_max, v)))
    
    @property
    def output(self) -> float:
        return self._output
    
    @property
    def integral(self) -> float:
        return self._integral
    
    def __repr__(self) -> str:
        return (f"PID({self.name} {'ON' if self.enabled else 'OFF'} "
                f"out={self._output:.3f})")    
