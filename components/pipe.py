"""
Pipe model — Darcy-Weisbach pressure drop for flow connections.

Difficulty: Medium (~1 day)

Design
------
Currently FlowConnection has zero pipe resistance — source and destination
pressures are used directly in the Cv equation.  A Pipe object attached to a
FlowConnection subtracts the pipe ΔP from the available driving pressure,
giving realistic flow limitation for long or narrow transfer lines.

Planned class: Pipe
-------------------
Fields (YAML-configurable):
    name         : str    — e.g. "PIPE_LOX_FILL_01"
    length_m     : float  — pipe length [m]
    diameter_m   : float  — inner diameter [m]
    roughness_m  : float  — surface roughness [m], e.g. 4.6e-5 for stainless steel
    k_fittings   : float  — sum of minor loss coefficients (bends, tees, etc.)

Key methods:
    friction_factor(Re: float) -> float
        Colebrook–White equation (iterative) for turbulent flow;
        Hagen-Poiseuille (64/Re) for laminar (Re < 2300).

    pressure_drop(m_dot: float, rho: float, mu: float) -> float
        Darcy-Weisbach:
            v     = m_dot / (rho * A)               # mean velocity [m/s]
            Re    = rho * v * D / mu                 # Reynolds number
            f     = friction_factor(Re)
            ΔP    = (f * L/D + k_fittings) * rho * v²/2  [Pa]
        Returns 0.0 if m_dot == 0.

Integration plan
----------------
1. Add optional `pipe:` sub-key to each connection in starship_farm.yaml:
       LOX_FILL:
         valve: FV_LOX_FILL
         source: LOX_STORAGE
         dest:   VEH_LOX
         pipe:
           length_m:    15.0
           diameter_m:  0.08
           roughness_m: 4.6e-5

2. Extend FlowConnection dataclass with an optional `pipe: Optional[Pipe]` field.

3. In SimEngine._compute_flows(), when pipe is present, reduce the effective
   driving pressure before the valve Cv equation:
       P_effective = P_up - pipe.pressure_drop(m_dot_prev, rho, fluid.viscosity(T))
   Note: m_dot_prev is the previous tick's flow rate (explicit integration).
   If P_effective <= P_down: no flow.

4. Extend config/loader._build_connection() to call _build_pipe() when the
   `pipe:` key is present.

5. Tests (~8):
   - zero_length: ΔP = 0 for L=0 pipe
   - laminar_regime: Re < 2300 uses f = 64/Re
   - turbulent_regime: Re > 4000 uses Colebrook-White f
   - mass_conservation: total mass in + out still balanced
   - no_backflow: ΔP is always non-negative (resistance only)
   - fitting_loss: k_fittings adds to ΔP proportionally
   - fill_rate_reduction: pipe reduces fill rate vs. zero-pipe baseline
   - roughness_effect: higher roughness → higher f → larger ΔP

Caveats / implementation notes
-------------------------------
- Colebrook-White is implicit in f; use 4-5 Newton iterations (converges fast).
- For cryogenic fluids, dynamic viscosity μ is needed:
    LOX at 90K:  μ ≈ 1.96e-4 Pa·s
    LCH4 at 112K: μ ≈ 1.0e-4 Pa·s
  These can be added as fluid.viscosity(T) to the FluidProperties base class.
- The explicit m_dot_prev coupling introduces one-tick lag; acceptable at dt=0.1s.

Dependencies
------------
- FluidProperties: needs viscosity(T) added (currently missing).
- FlowConnection: needs optional `pipe` field.
"""
