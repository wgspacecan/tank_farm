"""
Pump model — active propellant transfer with pump curve and power tracking.

Difficulty: Hard (~2-3 days)

Design
------
Pumps are active components that add head (energy) to the flow, enabling
transfer against an adverse pressure gradient.  They replace the passive Cv
valve equation for their connection when in RUNNING state.

The pump curve (head vs. volumetric flow) is the core model.  The operating
point is the intersection of the pump curve and the system resistance curve.

Planned classes
---------------

PumpCurve
    Fields:
        coeffs : list[float]   — polynomial coefficients [a0, a1, a2, ...]
                                 head_m = a0 + a1*Q + a2*Q² + ...  (Q in m³/s)
        Q_max  : float         — maximum flow rate before shut-off [m³/s]
        Q_min  : float         — minimum stable flow (recirculation limit) [m³/s]

    Key method:
        head(Q: float) -> float
            Returns pump head [m] at volumetric flow rate Q.
            Clamps to [Q_min, Q_max]; returns 0 outside range (or at shut-off).

Pump
    Fields (YAML-configurable):
        name          : str
        curve         : PumpCurve
        efficiency    : float        — hydraulic efficiency 0–1 (typical 0.6–0.8)
        rated_rpm     : float        — nominal operating speed [rpm]
        state         : PumpState    — OFF | STARTING | RUNNING | FAULT
        start_time_s  : float        — time to reach full speed from OFF [s]
        cavitation_margin_Pa : float — minimum inlet pressure above vapour pressure [Pa]

    Key methods:
        operating_point(P_src: float, P_dst: float, fluid, T: float)
            -> (m_dot: float, head_m: float, power_W: float)
            1. Build system curve: H_sys = (P_dst - P_src) / (rho*g)  [m]
            2. Find Q where pump_curve.head(Q) == H_sys (bisection search)
            3. Check cavitation: if P_src < fluid.vapour_pressure(T) + margin → Q=0
            4. power_W = rho * g * Q * head_m / efficiency

        start() / stop() / fault()
            Transition between PumpState values.

        step(dt: float) -> float
            During STARTING state: ramp speed from 0→1 linearly over start_time_s.
            Returns current speed fraction (0–1).

Integration plan
----------------
1. Add optional `pump:` sub-key to connections in starship_farm.yaml:
       LOX_FILL:
         valve:  FV_LOX_FILL
         source: LOX_STORAGE
         dest:   VEH_LOX
         pump:
           curve_coeffs: [45.0, -120.0, -800.0]   # H = 45 - 120Q - 800Q²
           efficiency:   0.72
           rated_rpm:    3600
           start_time_s: 5.0

2. Add `PumpCmd` to sequencer command types:
       @dataclass
       class PumpCmd:
           pump_name : str
           action    : str    # "start" | "stop"

3. Extend FlowConnection with optional `pump: Optional[Pump]` field.

4. In SimEngine._compute_flows(): when pump is RUNNING, replace the Cv flow
   equation with pump.operating_point().  When STARTING, scale flow by speed
   fraction.  When OFF/FAULT: zero flow (valve still blocks).

5. Add pump state and power to engine step log:
       log["PUMP_LOX.state"]   = pump.state.name
       log["PUMP_LOX.power_W"] = pump.power_W

6. Extend Dashboard._apply_commands() to handle PumpCmd.

7. Add pump indicators to mimic (small circle with P label, colour = state).

8. Tests (~12):
   - curve_shape: head decreases monotonically with increasing Q
   - operating_point_zero_dP: Q at max efficiency when no resistance
   - operating_point_adverse: pump overcomes back-pressure up to shut-off head
   - cavitation_blocks_flow: low inlet pressure → Q=0
   - start_ramp: speed fraction 0→1 over start_time_s steps
   - power_calculation: P = rho*g*Q*H/eta
   - fault_stops_flow: FAULT state → Q=0 regardless of pressure
   - system_curve_intersection: verify bisection finds correct Q numerically
   - mass_conservation: mass in = mass out (no creation)
   - high_efficiency_less_power: same Q, higher eta → lower power
   - reverse_pressure_no_flow: pump never drives reverse flow
   - start_stop_sequence: OFF→STARTING→RUNNING→OFF cycle works cleanly

Caveats / implementation notes
-------------------------------
- The operating point bisection assumes a strictly decreasing pump curve.
  Add a check that coeffs produce a monotonically decreasing head(Q) curve.
- Cavitation model is simplified; a full model would use NPSH (Net Positive
  Suction Head).  The margin_Pa check is a reasonable approximation.
- Pump curves are typically given in manufacturer data at rated RPM.  For
  off-design RPM (during startup), use affinity laws:
      Q  ∝ N,  H  ∝ N²,  P  ∝ N³
  This is important during the start ramp.
- If a pump is used, the downstream fill valve (FV_LOX_FILL) should still be
  present as a shutoff valve; the pump just provides the driving head.

Dependencies
------------
- FluidProperties: needs vapour_pressure(T) method (already partially available
  via boiling_point inverse, but a direct method is cleaner).
- PumpCmd must be added to control/sequencer.py Command type union.
- Pipe (optional): a pipe after the pump adds realistic discharge resistance.
"""
