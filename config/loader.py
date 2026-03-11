"""
YAML-driven system loader.

Reads config/starship_farm.yaml and config/sequences.yaml and constructs
every simulation object (tanks, valves, connections, engine, PIDs,
sequencer, interlock manager).

Design principles
-----------------
- All units are SI internally; YAML keys carry a suffix when disambiguation
  is needed (e.g. volume_m3, pressure_Pa, temp_K).
- yaml.safe_load() only — no executable YAML tags.
- Objects are built in dependency order so reference errors surface early.
- The returned SystemConfig dataclass gives typed access to everything;
  main.py and tests never need to call yaml.safe_load themselves.

Usage
-----
    from config.loader import load_system

    sys = load_system(
        farm_yaml      = "config/starship_farm.yaml",
        sequences_yaml = "config/sequences.yaml",
    )
    # sys.engine, sys.valve_map, sys.pid_map,
    # sys.sequencer, sys.il_manager, sys.speed
"""

from __future__ import annotations

import yaml
from dataclasses import dataclass
from pathlib import Path

from fluids import LOX, LCH4, LN2
from fluids.gases import GN2, GHe
from fluids.base import FluidProperties

from components.tank  import Tank
from components.valve import Valve, ValveType

from simulation.engine import SimEngine, FlowConnection

from control.pid        import PID, PIDConfig
from control.sequencer  import Sequencer, build_starship_states
from control.interlocks import InterlockManager, build_starship_interlocks


# ------------------------------------------------------------------ #
#  Registries — maps YAML string → Python class / enum value          #
# ------------------------------------------------------------------ #

_FLUID_MAP: dict[str, type] = {
    "LOX":  LOX,
    "LCH4": LCH4,
    "LN2":  LN2,
    "GN2":  GN2,
    "GHe":  GHe,
}

_VALVE_TYPE_MAP: dict[str, ValveType] = {
    "BALL":     ValveType.BALL,
    "SOLENOID": ValveType.SOLENOID,
    "NEEDLE":   ValveType.NEEDLE,
    "CHECK":    ValveType.CHECK,
    "RELIEF":   ValveType.RELIEF,
}


# ------------------------------------------------------------------ #
#  Return type                                                         #
# ------------------------------------------------------------------ #

@dataclass
class SystemConfig:
    """All simulation objects built from YAML, ready to hand to Dashboard."""
    engine:     SimEngine
    valve_map:  dict[str, Valve]
    pid_map:    dict[str, PID]
    sequencer:  Sequencer
    il_manager: InterlockManager
    speed:      float


# ------------------------------------------------------------------ #
#  Public entry point                                                  #
# ------------------------------------------------------------------ #

def load_system(
    farm_yaml:      str = "config/starship_farm.yaml",
    sequences_yaml: str = "config/sequences.yaml",
) -> SystemConfig:
    """
    Parse YAML files and return a fully wired SystemConfig.

    Raises
    ------
    FileNotFoundError  if farm_yaml is missing.
    KeyError / ValueError  if required keys are absent or have wrong types.
    """
    farm    = _load_yaml(farm_yaml, required=True)
    seq_cfg = _load_yaml(sequences_yaml, required=False)

    fluid_cache: dict[str, FluidProperties] = {}

    # ── 1. Tanks ──────────────────────────────────────────────────────
    tank_map: dict[str, Tank] = {}
    for name, cfg in farm.get("tanks", {}).items():
        tank_map[name] = _build_tank(name, cfg, fluid_cache)

    # ── 2. Valves ─────────────────────────────────────────────────────
    valve_map: dict[str, Valve] = {}
    for name, cfg in farm.get("valves", {}).items():
        valve_map[name] = _build_valve(name, cfg)

    # ── 3. Engine + connections ───────────────────────────────────────
    sim_cfg = farm.get("simulation", {})
    engine  = SimEngine(dt=float(sim_cfg.get("dt", 0.1)))
    speed   = float(sim_cfg.get("speed", 10.0))

    for tank in tank_map.values():
        engine.add_tank(tank)

    for name, cfg in farm.get("connections", {}).items():
        engine.add_connection(_build_connection(name, cfg, valve_map, tank_map))

    # ── 4. PIDs ───────────────────────────────────────────────────────
    pid_map: dict[str, PID] = {}
    for name, cfg in farm.get("pids", {}).items():
        pid_map[name] = _build_pid(name, cfg)

    # ── 5. Sequencer ──────────────────────────────────────────────────
    tank_p  = seq_cfg.get("tanking", {})
    press_p = seq_cfg.get("pressurization", {})

    sequencer = Sequencer(build_starship_states(
        lox_fill_target   = float(tank_p.get("lox_fill_target_pct",   95.0)),
        lch4_fill_target  = float(tank_p.get("lch4_fill_target_pct",  95.0)),
        lox_flight_press  = float(press_p.get("lox_flight_press_Pa",  3.5e5)),
        lch4_flight_press = float(press_p.get("lch4_flight_press_Pa", 3.0e5)),
        chill_temp_limit  = float(press_p.get("chill_temp_limit_K",   100.0)),
    ))
    sequencer.start()

    # ── 6. Interlocks ─────────────────────────────────────────────────
    il_p = seq_cfg.get("interlocks", {})

    il_manager = InterlockManager(build_starship_interlocks(
        lox_press_hi_crit  = float(il_p.get("lox_press_hi_crit_Pa",  4.2e5)),
        lox_press_hi_warn  = float(il_p.get("lox_press_hi_warn_Pa",  3.8e5)),
        lch4_press_hi_crit = float(il_p.get("lch4_press_hi_crit_Pa", 3.8e5)),
        lch4_press_hi_warn = float(il_p.get("lch4_press_hi_warn_Pa", 3.4e5)),
        lox_fill_hi        = float(il_p.get("lox_fill_hi_pct",       97.0)),
        lch4_fill_hi       = float(il_p.get("lch4_fill_hi_pct",      97.0)),
        lox_fill_lo_warn   = float(il_p.get("lox_fill_lo_warn_pct",  20.0)),
        lch4_fill_lo_warn  = float(il_p.get("lch4_fill_lo_warn_pct", 20.0)),
        lox_temp_hi_warn   = float(il_p.get("lox_temp_hi_warn_K",    100.0)),
        lch4_temp_hi_warn  = float(il_p.get("lch4_temp_hi_warn_K",   125.0)),
        gch4_ppm_abort     = float(il_p.get("gch4_ppm_abort",        500.0)),
        gch4_ppm_warn      = float(il_p.get("gch4_ppm_warn",         100.0)),
    ))

    return SystemConfig(
        engine     = engine,
        valve_map  = valve_map,
        pid_map    = pid_map,
        sequencer  = sequencer,
        il_manager = il_manager,
        speed      = speed,
    )


# ------------------------------------------------------------------ #
#  Internal helpers                                                    #
# ------------------------------------------------------------------ #

def _load_yaml(path: str, required: bool) -> dict:
    p = Path(path)
    if not p.exists():
        if required:
            raise FileNotFoundError(f"Required config file not found: {path}")
        return {}
    with p.open() as fh:
        data = yaml.safe_load(fh)
    return data or {}


def _get_fluid(name: str, cache: dict[str, FluidProperties]) -> FluidProperties:
    if name not in cache:
        cls = _FLUID_MAP.get(name)
        if cls is None:
            raise ValueError(
                f"Unknown fluid {name!r}. Valid options: {list(_FLUID_MAP)}"
            )
        cache[name] = cls()
    return cache[name]


def _build_tank(name: str, cfg: dict, fluid_cache: dict) -> Tank:
    init = cfg.get("init", {})
    return Tank(
        name         = name,
        fluid        = _get_fluid(cfg["fluid"], fluid_cache),
        volume       = float(cfg["volume_m3"]),
        max_pressure = float(cfg["max_pressure_Pa"]),
        insulation_u = float(cfg["insulation_u_Wm2K"]),
        surface_area = float(cfg["surface_area_m2"]),
        mass         = float(init["mass_kg"]),
        temperature  = float(init["temperature_K"]),
        pressure     = float(init["pressure_Pa"]),
        ambiant_temp = float(cfg.get("ambient_temp_K", 300.0)),
    )


def _build_valve(name: str, cfg: dict) -> Valve:
    vtype = _VALVE_TYPE_MAP.get(cfg.get("type", "BALL").upper())
    if vtype is None:
        raise ValueError(
            f"Valve {name!r}: unknown type {cfg['type']!r}. "
            f"Valid: {list(_VALVE_TYPE_MAP)}"
        )
    v = Valve(name=name, valve_type=vtype, Cv_si=float(cfg["Cv_si"]))
    if cfg.get("init_state", "CLOSED").upper() == "OPEN":
        v.open()
    else:
        v.close()
    return v


def _build_connection(
    name: str,
    cfg: dict,
    valve_map: dict[str, Valve],
    tank_map:  dict[str, Tank],
) -> FlowConnection:
    valve_name = cfg.get("valve")
    if valve_name not in valve_map:
        raise KeyError(f"Connection {name!r}: valve {valve_name!r} not defined")

    src_name = cfg.get("source")
    dst_name = cfg.get("dest")

    source = tank_map[src_name] if src_name else None
    dest   = tank_map[dst_name] if dst_name else None

    if src_name and src_name not in tank_map:
        raise KeyError(f"Connection {name!r}: source tank {src_name!r} not defined")
    if dst_name and dst_name not in tank_map:
        raise KeyError(f"Connection {name!r}: dest tank {dst_name!r} not defined")

    # Optional source fluid override (GN2/GHe for pressurisation lines)
    src_fluid_name = cfg.get("source_fluid")
    src_fluid = None
    if src_fluid_name:
        cls = _FLUID_MAP.get(src_fluid_name)
        if cls is None:
            raise ValueError(
                f"Connection {name!r}: unknown source_fluid {src_fluid_name!r}"
            )
        src_fluid = cls()

    return FlowConnection(
        name               = name,
        valve              = valve_map[valve_name],
        source             = source,
        dest               = dest,
        is_vapour          = bool(cfg.get("is_vapour", False)),
        is_press           = bool(cfg.get("is_press",  False)),
        source_temp        = float(cfg.get("source_temp_K",       293.0)),
        source_pressure_Pa = float(cfg.get("source_pressure_Pa", 2.0e6)),
        source_fluid       = src_fluid,
    )


def _build_pid(name: str, cfg: dict) -> PID:
    pid_cfg = PIDConfig(
        Kp      = float(cfg["Kp"]),
        Ki      = float(cfg["Ki"]),
        Kd      = float(cfg.get("Kd",      0.0)),
        out_min = float(cfg.get("out_min", 0.0)),
        out_max = float(cfg.get("out_max", 1.0)),
        Tf      = float(cfg.get("Tf",      0.05)),
        b       = float(cfg.get("b",       1.0)),
        c       = float(cfg.get("c",       0.0)),
    )
    pid = PID(name, pid_cfg)
    pid._setpoint = float(cfg.get("init_setpoint", 95.0))
    return pid
