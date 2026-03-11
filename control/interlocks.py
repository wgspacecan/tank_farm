"""
Interlock system for the Starship tank farm.

Architecture
------------
Interlocks are independent of the sequencer — they run every simulation
tick and can override any sequence state.  Three tiers:

    ADVISORY  — log only, no action
    WARNING   — alarm + optional valve command, sequence continues
    CRITICAL  — immediate abort + safing actions

Each interlock has:
    - A condition function evaluated against the live ctx dict
    - A latch: once tripped it stays active until manually cleared
    - An inhibit flag: suppresses evaluation (maintenance mode)
    - A trip counter: how many consecutive ticks condition was True
    - A confirmation delay (ticks): must be True for N ticks before firing
      (prevents spurious trips from sensor noise)

Separation from Sequencer
--------------------------
The sequencer owns the nominal path.
Interlocks own the abort path.
They communicate via the same Command types from sequencer.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable

from control.sequencer import Command, ValveCmd, LogMsg


# ------------------------------------------------------------------ #
#  Interlock priority                                                  #
# ------------------------------------------------------------------ #

class ILLevel(Enum):
    ADVISORY  = auto()   # log only
    WARNING   = auto()   # alarm, optional safing action, no abort
    CRITICAL  = auto()   # immediate abort + safing commands


# ------------------------------------------------------------------ #
#  Single interlock definition                                         #
# ------------------------------------------------------------------ #

@dataclass
class Interlock:
    """
    One monitored condition.

    Args:
        tag         : unique identifier, e.g. "IL_LOX_HI_PRESS"
        description : human-readable label for HMI / alarms
        level       : ADVISORY | WARNING | CRITICAL
        condition   : fn(ctx) -> bool — True means ABNORMAL
        actions     : Commands issued when interlock trips (CRITICAL level
                      will also force a sequencer abort externally)
        confirm_ticks: how many consecutive True ticks before tripping
                       (0 = immediate)
    """
    tag:            str
    description:    str
    level:          ILLevel
    condition:      Callable[[dict], bool]
    actions:        list[Command] = field(default_factory=list)
    confirm_ticks:  int  = 0     # confirmation delay in ticks

    # Runtime state — not constructor args
    tripped:        bool = field(default=False, init=False)
    inhibited:      bool = field(default=False, init=False)
    _consec:        int  = field(default=0,     init=False)
    trip_count:     int  = field(default=0,     init=False)
    trip_time:      float = field(default=0.0,  init=False)

    def inhibit(self) -> None:
        """Suppress evaluation — use during maintenance / testing."""
        self.inhibited = True

    def enable(self) -> None:
        self.inhibited = False

    def clear(self) -> None:
        """Manually reset a latched trip."""
        self.tripped   = False
        self._consec   = 0

    def evaluate(self, ctx: dict, t: float) -> list[Command]:
        """
        Evaluate condition against ctx.
        Returns list of Commands if newly tripped, else empty list.
        Latched — will not re-issue commands once tripped.
        """
        if self.inhibited or self.tripped:
            return []

        if self.condition(ctx):
            self._consec += 1
        else:
            self._consec = 0

        if self._consec > self.confirm_ticks:
            self.tripped    = True
            self.trip_count += 1
            self.trip_time  = t
            return list(self.actions)

        return []

    def __repr__(self) -> str:
        status = "TRIPPED" if self.tripped else ("INHIBIT" if self.inhibited else "OK")
        return f"IL[{self.tag}] {self.level.name} {status}"


# ------------------------------------------------------------------ #
#  Interlock manager                                                   #
# ------------------------------------------------------------------ #

class InterlockManager:
    """
    Owns all interlocks.  Call evaluate() every sim tick.

    Returns a TripReport that the main loop uses to:
        - Apply safing commands
        - Force sequencer.abort() if any CRITICAL trip occurred
        - Display alarms on HMI
    """

    def __init__(self, interlocks: list[Interlock]):
        self._ils: dict[str, Interlock] = {il.tag: il for il in interlocks}

    def evaluate(self, ctx: dict, t: float) -> "TripReport":
        """Run all interlocks against ctx. Returns TripReport."""
        new_trips:  list[Interlock] = []
        all_cmds:   list[Command]   = []
        has_critical = False

        for il in self._ils.values():
            cmds = il.evaluate(ctx, t)
            if cmds or (il.tripped and il.trip_time == t):
                if il.tripped and il.trip_time == t:   # just tripped this tick
                    new_trips.append(il)
                    all_cmds.extend(cmds)
                    if il.level == ILLevel.CRITICAL:
                        has_critical = True

        return TripReport(
            t=t,
            new_trips=new_trips,
            commands=all_cmds,
            abort_required=has_critical,
        )

    def clear(self, tag: str) -> None:
        il = self._ils.get(tag)
        if il:
            il.clear()

    def clear_all(self) -> None:
        for il in self._ils.values():
            il.clear()

    def inhibit(self, tag: str) -> None:
        il = self._ils.get(tag)
        if il:
            il.inhibit()

    def uninhibit(self, tag: str) -> None:
        il = self._ils.get(tag)
        if il:
            il.enable()

    def active_trips(self) -> list[Interlock]:
        return [il for il in self._ils.values() if il.tripped]

    def __getitem__(self, tag: str) -> Interlock:
        return self._ils[tag]

    def __iter__(self):
        return iter(self._ils.values())

    def summary(self) -> str:
        lines = []
        for il in self._ils.values():
            lines.append(f"  {il}")
        return "\n".join(lines)


# ------------------------------------------------------------------ #
#  Trip report (returned each tick)                                    #
# ------------------------------------------------------------------ #

@dataclass
class TripReport:
    t:             float
    new_trips:     list[Interlock]
    commands:      list[Command]
    abort_required: bool

    @property
    def any_trip(self) -> bool:
        return bool(self.new_trips)

    def __repr__(self) -> str:
        if not self.new_trips:
            return f"TripReport(t={self.t:.1f} clean)"
        tags = [il.tag for il in self.new_trips]
        return f"TripReport(t={self.t:.1f} TRIPPED={tags} abort={self.abort_required})"


# ------------------------------------------------------------------ #
#  Starship tank farm interlock table                                  #
# ------------------------------------------------------------------ #

def build_starship_interlocks(
    lox_press_hi_crit:  float = 4.2e5,   # Pa — CRITICAL abort
    lox_press_hi_warn:  float = 3.8e5,   # Pa — WARNING alarm
    lch4_press_hi_crit: float = 3.8e5,
    lch4_press_hi_warn: float = 3.4e5,
    lox_fill_hi:        float = 97.0,    # % — close fill valve
    lch4_fill_hi:       float = 97.0,
    lox_fill_lo_warn:   float = 20.0,    # % — low-level alarm
    lch4_fill_lo_warn:  float = 20.0,
    lox_temp_hi_warn:   float = 100.0,   # K — LOX warming
    lch4_temp_hi_warn:  float = 125.0,   # K — LCH4 warming
    gch4_ppm_abort:     float = 500.0,   # ppm — gas detect abort
    gch4_ppm_warn:      float = 100.0,   # ppm — gas detect warning
) -> list[Interlock]:
    """
    Returns the full interlock table for the Starship tank farm.
    All tags follow the convention: IL_<FLUID>_<CONDITION>_<LEVEL>
    """

    return [

        # ---------------------------------------------------------------- #
        #  LOX — pressure                                                   #
        # ---------------------------------------------------------------- #

        Interlock(
            tag="IL_LOX_PRESS_HI_CRIT",
            description="LOX tank high pressure — CRITICAL abort",
            level=ILLevel.CRITICAL,
            condition=lambda ctx: ctx.get("LOX.pressure_Pa", 0) >= lox_press_hi_crit,
            confirm_ticks=2,
            actions=[
                ValveCmd("FV_LOX_FILL",  "close"),
                ValveCmd("FV_LOX_PRESS", "close"),
                ValveCmd("FV_LOX_VENT",  "open"),
                LogMsg("IL TRIP: IL_LOX_PRESS_HI_CRIT — LOX overpressure ABORT"),
            ],
        ),

        Interlock(
            tag="IL_LOX_PRESS_HI_WARN",
            description="LOX tank high pressure — WARNING",
            level=ILLevel.WARNING,
            condition=lambda ctx: ctx.get("LOX.pressure_Pa", 0) >= lox_press_hi_warn,
            confirm_ticks=3,
            actions=[
                ValveCmd("FV_LOX_FILL", "close"),
                LogMsg("IL WARN: IL_LOX_PRESS_HI_WARN — close fill, monitor"),
            ],
        ),

        # ---------------------------------------------------------------- #
        #  LCH4 — pressure                                                  #
        # ---------------------------------------------------------------- #

        Interlock(
            tag="IL_LCH4_PRESS_HI_CRIT",
            description="LCH4 tank high pressure — CRITICAL abort",
            level=ILLevel.CRITICAL,
            condition=lambda ctx: ctx.get("LCH4.pressure_Pa", 0) >= lch4_press_hi_crit,
            confirm_ticks=2,
            actions=[
                ValveCmd("FV_LCH4_FILL",  "close"),
                ValveCmd("FV_LCH4_PRESS", "close"),
                ValveCmd("FV_LCH4_VENT",  "open"),
                LogMsg("IL TRIP: IL_LCH4_PRESS_HI_CRIT — LCH4 overpressure ABORT"),
            ],
        ),

        Interlock(
            tag="IL_LCH4_PRESS_HI_WARN",
            description="LCH4 tank high pressure — WARNING",
            level=ILLevel.WARNING,
            condition=lambda ctx: ctx.get("LCH4.pressure_Pa", 0) >= lch4_press_hi_warn,
            confirm_ticks=3,
            actions=[
                ValveCmd("FV_LCH4_FILL", "close"),
                LogMsg("IL WARN: IL_LCH4_PRESS_HI_WARN — close fill, monitor"),
            ],
        ),

        # ---------------------------------------------------------------- #
        #  LOX — level                                                      #
        # ---------------------------------------------------------------- #

        Interlock(
            tag="IL_LOX_FILL_HI",
            description="LOX tank high level — close fill valve",
            level=ILLevel.WARNING,
            condition=lambda ctx: ctx.get("LOX.fill_pct", 0) >= lox_fill_hi,
            confirm_ticks=1,
            actions=[
                ValveCmd("FV_LOX_FILL", "close"),
                LogMsg("IL WARN: IL_LOX_FILL_HI — LOX fill valve closed (high level)"),
            ],
        ),

        Interlock(
            tag="IL_LOX_FILL_LO",
            description="LOX tank low level — advisory alarm",
            level=ILLevel.ADVISORY,
            condition=lambda ctx: ctx.get("LOX.fill_pct", 100) <= lox_fill_lo_warn,
            confirm_ticks=5,
            actions=[
                LogMsg("IL ADVISORY: IL_LOX_FILL_LO — LOX low level"),
            ],
        ),

        # ---------------------------------------------------------------- #
        #  LCH4 — level                                                     #
        # ---------------------------------------------------------------- #

        Interlock(
            tag="IL_LCH4_FILL_HI",
            description="LCH4 tank high level — close fill valve",
            level=ILLevel.WARNING,
            condition=lambda ctx: ctx.get("LCH4.fill_pct", 0) >= lch4_fill_hi,
            confirm_ticks=1,
            actions=[
                ValveCmd("FV_LCH4_FILL", "close"),
                LogMsg("IL WARN: IL_LCH4_FILL_HI — LCH4 fill valve closed (high level)"),
            ],
        ),

        Interlock(
            tag="IL_LCH4_FILL_LO",
            description="LCH4 tank low level — advisory alarm",
            level=ILLevel.ADVISORY,
            condition=lambda ctx: ctx.get("LCH4.fill_pct", 100) <= lch4_fill_lo_warn,
            confirm_ticks=5,
            actions=[
                LogMsg("IL ADVISORY: IL_LCH4_FILL_LO — LCH4 low level"),
            ],
        ),

        # ---------------------------------------------------------------- #
        #  Temperature — fluid warming                                      #
        # ---------------------------------------------------------------- #

        Interlock(
            tag="IL_LOX_TEMP_HI",
            description="LOX temperature above saturation limit",
            level=ILLevel.WARNING,
            condition=lambda ctx: ctx.get("LOX.temp_K", 0) >= lox_temp_hi_warn,
            confirm_ticks=10,
            actions=[
                LogMsg("IL WARN: IL_LOX_TEMP_HI — LOX warming, check insulation"),
            ],
        ),

        Interlock(
            tag="IL_LCH4_TEMP_HI",
            description="LCH4 temperature above saturation limit",
            level=ILLevel.WARNING,
            condition=lambda ctx: ctx.get("LCH4.temp_K", 0) >= lch4_temp_hi_warn,
            confirm_ticks=10,
            actions=[
                LogMsg("IL WARN: IL_LCH4_TEMP_HI — LCH4 warming, check insulation"),
            ],
        ),

        # ---------------------------------------------------------------- #
        #  Gas detection — methane leak                                     #
        # ---------------------------------------------------------------- #

        Interlock(
            tag="IL_GCH4_DETECT_CRIT",
            description="Methane gas detected above abort threshold",
            level=ILLevel.CRITICAL,
            condition=lambda ctx: ctx.get("GCH4_PPM", 0) >= gch4_ppm_abort,
            confirm_ticks=1,      # very short confirm — fire risk
            actions=[
                ValveCmd("FV_LCH4_FILL",       "close"),
                ValveCmd("FV_LCH4_PRESS",      "close"),
                ValveCmd("FV_MAIN_LCH4_VALVE", "close"),
                ValveCmd("FV_LCH4_VENT",       "open"),
                LogMsg("IL TRIP: IL_GCH4_DETECT_CRIT — METHANE LEAK ABORT"),
            ],
        ),

        Interlock(
            tag="IL_GCH4_DETECT_WARN",
            description="Methane gas detected above warning threshold",
            level=ILLevel.WARNING,
            condition=lambda ctx: ctx.get("GCH4_PPM", 0) >= gch4_ppm_warn,
            confirm_ticks=3,
            actions=[
                LogMsg("IL WARN: IL_GCH4_DETECT_WARN — methane detected, investigating"),
            ],
        ),

        # ---------------------------------------------------------------- #
        #  Quick-disconnect — vehicle not mated                             #
        # ---------------------------------------------------------------- #

        Interlock(
            tag="IL_QD_NOT_MATED",
            description="Vehicle quick-disconnect not confirmed mated",
            level=ILLevel.WARNING,
            condition=lambda ctx: (
                ctx.get("_state_name", "IDLE") in ("PRESS", "T_MINUS_30", "T_MINUS_10")
                and not ctx.get("QD_MATED", True)
            ),
            confirm_ticks=0,
            actions=[
                LogMsg("IL WARN: IL_QD_NOT_MATED — QD not confirmed, HOLD"),
            ],
        ),
    ]