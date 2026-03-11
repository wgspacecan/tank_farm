

"""
Launch sequence state machine for the Starship tank farm

States (in nominal order)
    IDLE > TANKING > CHILL_DOWN > PRESS > T_MINUS_30
    > T_MINUS_10 > IGNITION > LIFTOFF

Abort path:
    Any state > ABORT (via abort() call or interlock trigger)

Each state defines:
    - entry()   : called once when the state is entered
    - step()    : called every sim tick; returns True to advance
    - exit()    : called once when the state is left
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Optional

class SeqState(Enum):
    IDLE        = auto()
    TANKING     = auto()
    CHILL_DOWN  = auto()
    PRESS       = auto()
    T_MINUS_30  = auto()
    T_MINUS_10  = auto()
    IGNITION    = auto()
    LIFTOFF     = auto()
    ABORT       = auto()

# ------------------------------------------------------------------ #
# Command types issued to the rest of the system
# ------------------------------------------------------------------ #

@dataclass
class ValveCmd:
    valve_name: str
    action:     str     # "open" | "close" | "set"
    position:   float = 1.0

@dataclass
class PressSetpoint:
    system:     str     # "LOX" | "LCH4" | "LN2"
    target_Pa:  float

@dataclass
class PIDCmd:
    controller: str     # PID name
    setpoint:   float
    enable:     bool = True

@dataclass
class LogMsg:
    text: str

# Union of all command types
Command = ValveCmd | PressSetpoint | PIDCmd | LogMsg

# ------------------------------------------------------------------ #
# Transition conditions
# ------------------------------------------------------------------ #

@dataclass
class Transition:
    """
    Advance to 'next_state' when condition(ctx) returns True
    ctx is the dict of live readings passed to Sequencer.step()
    """
    next_state: SeqState
    condition:  Callable[[dict], bool]
    description: str = ""

# ------------------------------------------------------------------ #
# Single state definition
# ------------------------------------------------------------------ #

@dataclass
class StateConfig:
    state:          SeqState
    entry_cmds:     list[Command]       # issued once every entry
    transitions:    list[Transition]    # evaluated in order each tick
    abort_cmds:     list[Command] = field(default_factory=list) # on abort from this state
    description:    str = ""

# ------------------------------------------------------------------ #
# Sequencer
# ------------------------------------------------------------------ #

class Sequencer:
    """
    Table-driven state machine

    Usage:
        seq = Sequncer(states=build_starship_states())
        seq.start()
        # each sim step
        cmds = seq.step(t=engine.t, ctx=live_readings)
        for cmd in cmds: apply(cmd)
    """

    def __init__(self, states: list[StateConfig]):
        self._states:   dict[SeqState, StateConfig] = {s.state: s for s in states}
        self._current:  SeqState                    = SeqState.IDLE
        self._t_entry:  float                       = 0.0
        self._hold:     bool                        = False
        self._started:  bool                        = False
        self._history:  list[tuple[float, SeqState]] = []
        self._pending_cmds: list[Command]            = []

    # ------------------------------------------------------------------ #
    # Control

    def start(self, t: float = 0.0) -> list[Command]:
        """Enter IDLE state and return its entry commands"""
        self._started = True
        cmds = self._enter(SeqState.IDLE, t)
        self._pending_cmds.extend(cmds)   # defer to first step() call
        return cmds

    def hold(self) -> None:
        """Freeze sequence — no transitions evaluated until resume()."""
        self._hold = True

    def resume(self) -> None:
        self._hold = False

    def abort(self, t: float = 0.0) -> list[Command]:
        """Immediately transition to ABORT regardless of current state."""
        cmds = self._enter(SeqState.ABORT, t)
        self._pending_cmds.extend(cmds)   # flush on next step() call
        return cmds

    def advance(self, t: float = 0.0) -> list[Command]:
        """Manually step to the next state (operator override)."""
        order = list(SeqState)
        idx = order.index(self._current)
        if self._current in (SeqState.ABORT, SeqState.LIFTOFF):
            return []
        next_s = order[idx + 1]
        cmds = self._enter(next_s, t)
        self._pending_cmds.extend(cmds)
        return cmds

    # ------------------------------------------------------------------ #
    # Per-tick update

    def step(self, t: float, ctx: dict) -> list[Command]:
        """
        Evaluate transitions for the current state.
        ctx: dict of live sensor readings — e.g.
             {"LOX.fill_pct": 95.2, "LOX.pressure_Pa": 3.5e5, ...}
        Returns list of Commands to apply this tick.
        """
        if not self._started or self._hold:
            return []

        cmds: list[Command] = []

        # Flush any queued entry commands
        cmds.extend(self._pending_cmds)
        self._pending_cmds.clear()

        cfg = self._states.get(self._current)
        if cfg is None:
            return cmds

        # Add time-in-state to context for duration-based transitions
        ctx["_t_in_state"] = t - self._t_entry
        ctx["_state"]      = self._current

        # Evaluate transitions in priority order
        for tx in cfg.transitions:
            if tx.condition(ctx):
                cmds.extend(self._enter(tx.next_state, t))
                break   # only one transition per tick

        return cmds

    # ------------------------------------------------------------------ #
    # Internal

    def _enter(self, state: SeqState, t: float) -> list[Command]:
        self._current = state
        self._t_entry = t
        self._history.append((t, state))
        cfg = self._states.get(state)
        return list(cfg.entry_cmds) if cfg else []

    # ------------------------------------------------------------------ #
    # Inspection

    @property
    def state(self) -> SeqState:
        return self._current

    @property
    def on_hold(self) -> bool:
        return self._hold

    def time_in_state(self, t: float) -> float:
        return t - self._t_entry

    def history(self) -> list[tuple[float, str]]:
        return [(t, s.name) for t, s in self._history]

    def __repr__(self) -> str:
        return f"Sequencer({self._current.name} hold={self._hold})"



# ------------------------------------------------------------------ #
# Starship tank farm state table
# ------------------------------------------------------------------ #

def build_starship_states(
    lox_fill_target:  float = 95.0,   # % fill level
    lch4_fill_target: float = 95.0,
    lox_flight_press: float = 3.5e5,  # Pa flight ullage pressure
    lch4_flight_press: float = 3.0e5,
    chill_temp_limit: float = 100.0,  # K: chill-down complete below this
) -> list[StateConfig]:
    """
    Builds the nominal Starship tanking > launch state table.
    Valve/PID names must match those registered in SimEngine.
    """

    return [

        # ---------------------------------------------------------- #
        StateConfig(
            state=SeqState.IDLE,
            description="All systems safe, awaiting tanking command",
            entry_cmds=[
                ValveCmd("FV_LOX_FILL",  "close"),
                ValveCmd("FV_LCH4_FILL", "close"),
                ValveCmd("FV_LN2_CHILL", "close"),
                ValveCmd("FV_LOX_VENT",  "open"),
                ValveCmd("FV_LCH4_VENT", "open"),
                LogMsg("SEQUENCER: IDLE — all fill valves closed"),
            ],
            transitions=[
                Transition(
                    next_state=SeqState.TANKING,
                    condition=lambda ctx: ctx.get("cmd_start_tanking", False),
                    description="Operator initiates tanking",
                ),
            ],
        ),

        # ---------------------------------------------------------- #
        StateConfig(
            state=SeqState.TANKING,
            description="Filling LOX and LCH4 tanks to target level",
            entry_cmds=[
                # Vents stay OPEN during fill — displaced vapour must escape
                ValveCmd("FV_LOX_VENT",  "open"),
                ValveCmd("FV_LCH4_VENT", "open"),
                ValveCmd("FV_LOX_FILL",  "open"),
                ValveCmd("FV_LCH4_FILL", "open"),
                PIDCmd("PID_LOX_LEVEL",  setpoint=lox_fill_target,  enable=True),
                PIDCmd("PID_LCH4_LEVEL", setpoint=lch4_fill_target, enable=True),
                LogMsg("SEQUENCER: TANKING — fill valves open, vents open"),
            ],
            transitions=[
                Transition(
                    next_state=SeqState.ABORT,
                    condition=lambda ctx: ctx.get("LOX.pressure_Pa", 0) > 4.0e5,
                    description="LOX overpressure abort",
                ),
                Transition(
                    next_state=SeqState.ABORT,
                    condition=lambda ctx: ctx.get("LCH4.pressure_Pa", 0) > 3.5e5,
                    description="LCH4 overpressure abort",
                ),
                Transition(
                    next_state=SeqState.CHILL_DOWN,
                    condition=lambda ctx: (
                        ctx.get("LOX.fill_pct", 0)  >= lox_fill_target  * 0.98
                        and ctx.get("LCH4.fill_pct", 0) >= lch4_fill_target * 0.98
                    ),
                    description="Both tanks at target fill level",
                ),
            ],
        ),

        # ---------------------------------------------------------- #
        StateConfig(
            state=SeqState.CHILL_DOWN,
            description="LN2 chill-down of engine feed lines",
            entry_cmds=[
                ValveCmd("FV_LOX_FILL",  "close"),
                ValveCmd("FV_LCH4_FILL", "close"),
                ValveCmd("FV_LOX_VENT",  "close"),   # seal tanks before pressurisation
                ValveCmd("FV_LCH4_VENT", "close"),
                ValveCmd("FV_LN2_CHILL", "open"),
                PIDCmd("PID_LOX_LEVEL",  setpoint=lox_fill_target,  enable=False),
                PIDCmd("PID_LCH4_LEVEL", setpoint=lch4_fill_target, enable=False),
                LogMsg("SEQUENCER: CHILL_DOWN — LN2 flowing, vents sealed"),
            ],
            transitions=[
                Transition(
                    next_state=SeqState.PRESS,
                    condition=lambda ctx: (
                        ctx.get("LINE_TEMP_K", 300) <= chill_temp_limit
                        and ctx.get("_t_in_state", 0) >= 30.0
                    ),
                    description="Lines chilled, minimum soak time met",
                ),
                Transition(
                    next_state=SeqState.PRESS,
                    condition=lambda ctx: ctx.get("_t_in_state", 0) >= 120.0,
                    description="Chill-down timeout — advance anyway",
                ),
            ],
        ),

        # ---------------------------------------------------------- #
        StateConfig(
            state=SeqState.PRESS,
            description="Raise ullage pressure to flight setpoints",
            entry_cmds=[
                ValveCmd("FV_LN2_CHILL",  "close"),
                ValveCmd("FV_LOX_PRESS",  "open"),
                ValveCmd("FV_LCH4_PRESS", "open"),
                PressSetpoint("LOX",  lox_flight_press),
                PressSetpoint("LCH4", lch4_flight_press),
                LogMsg("SEQUENCER: PRESS — pressurising to flight setpoints"),
            ],
            transitions=[
                Transition(
                    next_state=SeqState.ABORT,
                    condition=lambda ctx: (
                        ctx.get("VEH_LOX.pressure_Pa",  0) > lox_flight_press  * 1.15
                        or ctx.get("VEH_LCH4.pressure_Pa", 0) > lch4_flight_press * 1.15
                    ),
                    description="Overpressure during pressurisation",
                ),
                Transition(
                    next_state=SeqState.T_MINUS_30,
                    condition=lambda ctx: (
                        ctx.get("VEH_LOX.pressure_Pa",  0) >= lox_flight_press  * 0.98
                        and ctx.get("VEH_LCH4.pressure_Pa", 0) >= lch4_flight_press * 0.98
                    ),
                    description="Both tanks at flight pressure",
                ),
            ],
        ),

        # ---------------------------------------------------------- #
        StateConfig(
            state=SeqState.T_MINUS_30,
            description="T-30s: final system checks, arm ignition",
            entry_cmds=[
                # Close GN2 press valves — tank pressure is at flight setpoint.
                # Sealed ullage + boiloff will maintain pressure passively.
                ValveCmd("FV_LOX_PRESS",  "close"),
                ValveCmd("FV_LCH4_PRESS", "close"),
                LogMsg("SEQUENCER: T-30 — press valves closed, arming ignition system"),
            ],
            transitions=[
                Transition(
                    next_state=SeqState.T_MINUS_10,
                    condition=lambda ctx: ctx.get("_t_in_state", 0) >= 20.0,
                    description="T-10s",
                ),
            ],
        ),

        # ---------------------------------------------------------- #
        StateConfig(
            state=SeqState.T_MINUS_10,
            description="T-10s: engine purge, final arm",
            entry_cmds=[
                ValveCmd("FV_ENGINE_PURGE", "open"),
                LogMsg("SEQUENCER: T-10 — engine purge active"),
            ],
            transitions=[
                Transition(
                    next_state=SeqState.IGNITION,
                    condition=lambda ctx: ctx.get("_t_in_state", 0) >= 8.0,
                    description="T-2s ignition command",
                ),
            ],
        ),

        # ---------------------------------------------------------- #
        StateConfig(
            state=SeqState.IGNITION,
            description="T-0: ignition sequence",
            entry_cmds=[
                ValveCmd("FV_ENGINE_PURGE",    "close"),
                ValveCmd("FV_MAIN_LOX_VALVE",  "open"),
                ValveCmd("FV_MAIN_LCH4_VALVE", "open"),
                LogMsg("SEQUENCER: IGNITION — main propellant valves open"),
            ],
            transitions=[
                Transition(
                    next_state=SeqState.ABORT,
                    condition=lambda ctx: (
                        not ctx.get("ignition_confirmed", False)
                        and ctx.get("_t_in_state", 0) >= 2.0
                    ),
                    description="No ignition confirmation — ABORT",
                ),
                Transition(
                    next_state=SeqState.LIFTOFF,
                    condition=lambda ctx: (
                        ctx.get("ignition_confirmed", False)
                        and ctx.get("_t_in_state", 0) >= 2.0
                    ),
                    description="Ignition confirmed — LIFTOFF",
                ),
            ],
        ),

        # ---------------------------------------------------------- #
        StateConfig(
            state=SeqState.LIFTOFF,
            description="Vehicle has lifted off",
            entry_cmds=[
                LogMsg("SEQUENCER: LIFTOFF"),
            ],
            transitions=[],   # terminal state
        ),

        # ---------------------------------------------------------- #
        StateConfig(
            state=SeqState.ABORT,
            description="Safe all systems",
            entry_cmds=[
                ValveCmd("FV_LOX_FILL",        "close"),
                ValveCmd("FV_LCH4_FILL",       "close"),
                ValveCmd("FV_LN2_CHILL",       "close"),
                ValveCmd("FV_LOX_PRESS",       "close"),
                ValveCmd("FV_LCH4_PRESS",      "close"),
                ValveCmd("FV_ENGINE_PURGE",    "close"),
                ValveCmd("FV_MAIN_LOX_VALVE",  "close"),
                ValveCmd("FV_MAIN_LCH4_VALVE", "close"),
                ValveCmd("FV_LOX_VENT",        "open"),
                ValveCmd("FV_LCH4_VENT",       "open"),
                PIDCmd("PID_LOX_LEVEL",  setpoint=0, enable=False),
                PIDCmd("PID_LCH4_LEVEL", setpoint=0, enable=False),
                LogMsg("SEQUENCER: ABORT — all systems safed"),
            ],
            transitions=[],   # terminal — operator must reset
        ),
    ]