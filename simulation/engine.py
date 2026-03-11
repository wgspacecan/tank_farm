
"""
Simuation engine
Fixed-step RK4 integrator with discrete event queue.

State vector layout (per tank, packed into numpy array for RK4):
    [ mass_0, pressure_0, mass_1, pressure_1, ... ]

Temperature is NOT in the state vector, it is a derived quantity
computed from pressure via fluid.bioling_piont() after each step.

Events (valve commands, fault injections, sequence trasitions) are
discrete and applied between RK4 steps, never mid-step (simplification)
"""

import heapq
import time as wall_clock
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from components.tank import Tank
from components.valve import Valve

# --------------------------------------------------------------- #
# Event system
# --------------------------------------------------------------- #

@dataclass(order=True)
class SimEvent:
    """
    A discrete event to be executed at sim_time t.
    callback receives the engine instance so it can modify any state.
    """
    t:           float # sim time [s]
    callback:    Callable[["SimEngine"], None]  = field(compare=False)
    description: str                            = field(default="", compare=False)

    def execute(self, engine: "SimEngine"):
        self.callback(engine)

class EventQueue:
    """Min-heap priority queue ordered by event time"""

    def __init__(self):
        self._heap: list[SimEvent] = []

    def push(self, event: SimEvent) -> None:
        heapq.heappush(self._heap, event)
    
    def schedule(
        self,
        t: float,
        callback: Callable,
        description: str = "",
    ) -> None:
        self.push(SimEvent(t=t, callback=callback, description=description))
    
    def pop_due(self, t: float) -> list[SimEvent]:
        """Return all events with t_event <= t, in order"""
        due = []
        while self._heap and self._heap[0].t <= t:
            due.append(heapq.heappop(self._heap))
        return due

    def __len__(self):
        return len(self._heap)

# --------------------------------------------------------------- #
# Flow connection
# --------------------------------------------------------------- #

@dataclass
class FlowConnection:
    """
    A directed flow path: source_tank → valve → dest_tank
    Either source or dest may be None (open vent / external supply).

    Flags
    -----
    is_vapour : vent/purge line — flow rate is scaled to vapour density
    is_press  : pressurisation gas line (GN2/GHe into ullage) —
                mass inflow adds directly to ullage pressure via ideal gas,
                does NOT add to liquid mass.  Requires source_fluid to be
                set to the pressurisation gas (e.g. GN2()).
    """
    name:              str
    valve:             Valve
    source:            Optional[Tank]           # None = infinite external source
    dest:              Optional[Tank]           # None = vent to atmosphere / flare
    source_temp:       float = 293.0            # K  — used when source is None
    source_pressure_Pa: float = 2.0e6          # Pa — external supply pressure (source=None)
    is_vapour:         bool  = False            # vent/purge line
    is_press:          bool  = False            # pressurisation gas line
    source_fluid: "Optional[object]" = None    # fluid for is_press connections

# --------------------------------------------------------------- #
# Simulation engine
# --------------------------------------------------------------- #

class SimEngine:
    """
    Integrates all tank states forward in time using RK4.
    
    Usage:
        engine = SimEngine(dt=0.1)
        engine.add_tank(lox_tank)
        engine.add_connection(FlowConnection(...))
        engine.events.schedule(t=10.0, callback=lambda e: valve.open())
        engine.run_until(t=60.0)    # blocking
        engine.step()               # single step (GUI mode)
    """

    def __init__(self, dt: float = 0.1):
        self.dt:        float       = dt
        self.t:         float       = 0.0
        self.tick:      int         = 0
        
        self.tanks:     list[Tank]  = []
        self.connections: list[FlowConnection] = []
        self.events:    EventQueue  = EventQueue()

        # Per-step callback - called after each RK4 step with current state
        # Signature: on_step(engine, log_row: dict)
        self.on_step: Optional[Callable] = None

        # Fault injection: extra heat per tank name {name: W}
        self.extra_heat: dict[str, float] = {}

        self._tank_index: dict[str, int] = {}   # name > index in self.tanks

    # --------------------------------------------------------------- #
    # Registration

    def add_tank(self, tank: Tank) -> None:
        self._tank_index[tank.name] = len(self.tanks)
        self.tanks.append(tank)

    def add_connection(self, conn: FlowConnection) -> None:
        self.connections.append(conn)

    # --------------------------------------------------------------- #
    # State vector packing / unpacking

    def _pack(self) -> np.ndarray:
        """Pack [mass, pressure] for every tank into a flat array"""
        out = np.empty(len(self.tanks)*2)
        for i, tank in enumerate(self.tanks):
            out[2*i]    = tank.mass
            out[2*i+1]  = tank.pressure
        return out
    
    def _unpack(self, state: np.ndarray) -> None:
        """Write a packed state array back into tank objects"""
        for i, tank in enumerate(self.tanks):
            tank.mass       = max(state[2*i],   0.0)
            tank.pressure   = max(state[2*i+1], 0.0)
            # Derived: temperature tracks saturation at current pressure
            tank.temperature = tank.fluid.boiling_point(tank.pressure)

    # --------------------------------------------------------------- #
    # Derivation computation (the "physics")

    def _compute_flows(self) -> tuple[dict, dict]:
        """
        Evaluate every FlowConnection.

        Returns
        -------
        flows : {tank_name: (inflow_kg_s, outflow_kg_s)}
            Liquid / vapour mass flows for dm/dt.
        press_dP : {tank_name: dP_dt_Pa_s}
            Pressurisation gas contribution to dP/dt (is_press connections).
        """
        flows:    dict[str, list] = {t.name: [0.0, 0.0] for t in self.tanks}
        press_dP: dict[str, float] = {t.name: 0.0        for t in self.tanks}

        for conn in self.connections:
            src = conn.source
            dst = conn.dest

            P_up   = src.pressure    if src else conn.source_pressure_Pa
            P_down = dst.pressure    if dst else 101_325.0
            T_src  = src.temperature if src else conn.source_temp

            if conn.is_press:
                # ── Pressurisation gas (GN2/GHe → ullage) ──────────────
                # Use the explicit source_fluid (ideal gas); fall back to GN2 R.
                gas_fluid = conn.source_fluid or (src or dst).fluid
                m_dot = conn.valve.flow_rate(P_up, P_down, gas_fluid, T_src)
                if dst and dst.ullage_volume > 1e-6:
                    # Gas injected into ullage raises pressure directly:
                    #   dP = dm * R_gas * T / V_ullage
                    press_dP[dst.name] += (
                        m_dot * gas_fluid.R_specific * T_src / dst.ullage_volume
                    )
                # Note: we intentionally do NOT add to liquid mass flows —
                # pressurisation gas stays in the ullage.

            elif conn.is_vapour:
                # ── Vent/purge: vapour-density correction ───────────────
                fluid      = (src or dst).fluid
                rho_vapour = fluid.vapour_density(T_src)
                m_dot      = conn.valve.flow_rate(P_up, P_down, fluid, T_src)
                rho_liq    = fluid.density(T_src, P_up)
                if rho_liq > 0:
                    m_dot = m_dot * (rho_vapour / rho_liq) ** 0.5
                if src:
                    flows[src.name][1] += m_dot
                if dst:
                    flows[dst.name][0] += m_dot

            else:
                # ── Normal liquid fill ───────────────────────────────────
                fluid = (src or dst).fluid
                m_dot = conn.valve.flow_rate(P_up, P_down, fluid, T_src)
                if src:
                    flows[src.name][1] += m_dot
                if dst:
                    flows[dst.name][0] += m_dot

        return (
            {name: (v[0], v[1]) for name, v in flows.items()},
            press_dP,
        )
    
    def _derivatives(self, state: np.ndarray) -> np.ndarray:
        """
        Core RD4 derivative function.
        Temporarily applies 'state', computes dm/dt and dP/dt, then
        restores original state.
        Assumes dt is small enough that valve position do not change
        within a single RK4 evaluation
        """
        # Save current state
        saved_mass  = [t.mass        for t in self.tanks]
        saved_press = [t.pressure    for t in self.tanks]
        saved_temp  = [t.temperature for t in self.tanks]

        # Apply candidate state
        self._unpack(state)

        flows, press_dP = self._compute_flows()
        derivs = np.zeros_like(state)

        for i, tank in enumerate(self.tanks):
            inflow, outflow = flows[tank.name]
            q_total   = tank.heat_leak() + self.extra_heat.get(tank.name, 0.0)
            m_boiloff = tank.boiloff_rate(q_total)

            dm_dt = inflow - outflow - m_boiloff

            # dP/dt: boiloff gas + pressurisation gas injection
            if tank.ullage_volume > 1e-6:
                dP_dt = (
                    m_boiloff * tank.fluid.R_specific * tank.temperature
                    / tank.ullage_volume
                    + press_dP[tank.name]          # GN2/GHe injection contribution
                )
            else:
                dP_dt = 0.0

            derivs[2*i]   = dm_dt
            derivs[2*i+1] = dP_dt

        # Restore
        for i, tank in enumerate(self.tanks):
            tank.mass        = saved_mass[i]
            tank.pressure    = saved_press[i]
            tank.temperature = saved_temp[i]

        return derivs

    # --------------------------------------------------------------- #
    # RK4 integrator

    def _rk4_step(self) -> None:
        """Advance continuous state by one dt using classic RK4"""
        h  = self.dt
        y0 = self._pack()

        k1 = self._derivatives(y0)
        k2 = self._derivatives(y0 + 0.5 * h * k1)
        k3 = self._derivatives(y0 + 0.5 * h * k2)
        k4 = self._derivatives(y0 +       h * k3)

        y1 = y0 + (h / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        self._unpack(y1)

    # --------------------------------------------------------------- #
    # Relief venting (discrete, applied after RK4)

    def _apply_relief_venting(self) -> None:
        """
        Clamp any over-pressure tanks to max_pressure and account
        for vented mass. Applied once per step after RK4
        """
        for tank in self.tanks:
            if tank.pressure > tank.max_pressure:
                excess_P = tank.pressure - tank.max_pressure
                vent_mass = (
                    excess_P * tank.ullage_volume
                    / (tank.fluid.R_specific * tank.temperature)
                )
                tank.vented_mass += vent_mass
                tank.pressure     = tank.max_pressure


    # --------------------------------------------------------------- #
    # Single step (public)

    def step(self) -> dict:
        """
        Advance simulation by one dt
        Returns a log row dict - convenient for GUI and logger
        """
        # 1. Process all events due at or before current time
        for event in self.events.pop_due(self.t):
            event.execute(self)
        
        # 2. RK4 integration
        self._rk4_step()

        # 3. Discrete post-step corrections
        self._apply_relief_venting()

        # 4. Advance time
        self.t    += self.dt
        self.tick += 1

        # 5. Build log  row
        log = {"t": self.t, "tick": self.tick}
        for tank in self.tanks:
            prefix = tank.name
            log[f"{prefix}.mass_kg"]        = tank.mass
            log[f"{prefix}.pressure_Pa"]    = tank.pressure
            log[f"{prefix}.temp_K"]         = tank.temperature
            log[f"{prefix}.fill_pct"]       = tank.fill_level * 100.0
            log[f"{prefix}.vented_kg"]      = tank.vented_mass

        # 6. Notify listener (GUI, logger)
        if self.on_step:
            self.on_step(self, log)
        
        return log

    # --------------------------------------------------------------- #
    # Batch run

    def run_until(
        self,
        t_end: float,
        real_time: bool = False,
        speed: float    = 1.0,
    ) -> list[dict]:
        """
        Run simulation to t_end
        If real_time=True, paces output to wall-clock * speed
        Returns list of log rows
        """
        logs = []
        wall_start = wall_clock.monotonic()
        sim_start = self.t

        while self.t < t_end:
            log = self.step()
            logs.append(log)

            if real_time:
                sim_elapsed  = self.t - sim_start
                wall_elapsed = wall_clock.monotonic() - wall_start
                sleep_for    = (sim_elapsed / speed) - wall_elapsed
                if sleep_for > 0:
                    wall_clock.sleep(sleep_for)
        return logs

    # --------------------------------------------------------------- #
    # Convenience: inject a fault at a given time

    def schedule_heat_fault(
        self,
        tank_name: str,
        t_start: float,
        heat_W: float,
        t_end: Optional[float] = None,
    ) -> None:
        """Add an extra heat source to a tank (fire, insulation breach)"""
        self.events.schedule(
            t=t_start,
            callback=lambda e: e.extra_heat.update({tank_name: heat_W}),
            description=f"heat fault {tank_name} +{heat_W}W",
        )
        if t_end is not None:
            self.events.schedule(
                t=t_end,
                callback=lambda e: e.extra_heat.pop(tank_name, None),
                description=f"heat_fault {tank_name} cleared",
            )
    
    def schedule_valve(
        self,
        t: float,
        valve: Valve,
        action: str,           # "open" | "close"
        position: float = 1.0, # for needle valves
    ) -> None:
        """Schedule a valve command at sim time t"""
        if action == "open":
            cb = lambda e: valve.open()
        elif action == "close":
            cb = lambda e: valve.close()
        else:
            cb = lambda e: valve.set_position(position)
        
        self.events.schedule(
            t=t,
            callback=cb,
            description=f"valve {valve.name} {action}",
        )