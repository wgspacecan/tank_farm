# Starship Tank Farm Simulator

A physics-based cryogenic propellant loading simulation with a real-time PyQt5 dashboard. Models the full tanking sequence for a Starship-class vehicle using LOX (liquid oxygen) and LCH4 (liquid methane).

## Overview

The simulator covers the ground support equipment (GSE) side of propellant loading:

- **Ground storage tanks** — LOX (500 m³) and LCH4 (900 m³)
- **Vehicle tanks** — VEH_LOX (300 m³) and VEH_LCH4 (500 m³)
- **Flow connections** — fill lines, vent lines, GN2 ullage pressurisation
- **Automated launch sequence** — IDLE → CHILL_DOWN → TANKING → PRESS → READY → ABORT

The physics engine uses 4th-order Runge-Kutta (RK4) integration at 0.1 s timesteps, modelling mass transfer, heat exchange with ambient, and thermodynamic state changes for cryogenic fluids.

## Screenshot

```
┌─────────────────────────────────────┬──────────────────────────────┐
│   P&ID Mimic (tank schematic)       │  Trend plots (4 tanks each): │
│                                     │    · Pressure (bar)          │
│  LOX STORAGE    LCH4 STORAGE        │    · Fill level (%)          │
│  [=======]      [=======]           │    · Temperature (K)         │
│     ↓                ↓              │                              │
│  FV-LOX-FILL    FV-LCH4-FILL        │  Legend:                     │
│     ↓                ↓              │    ─── LOX Storage           │
│  SHIP LOX       SHIP LCH4           │    ─── LCH4 Storage          │
│  [  2%   ]      [  2%   ]           │    ╌╌╌ VEH LOX              │
│     ↑                ↑              │    ╌╌╌ VEH LCH4             │
│  FV-LOX-PRESS   FV-LCH4-PRESS       │                              │
│     GN2 ════════════                │                              │
├─────────────────────────────────────┴──────────────────────────────┤
│  STATE: TANKING  |  T+0245.30s      ALARMS          [CLR SEL][CLR ALL] │
│                                     ● [WARN] LOX temp hi          │
│  [▶ START TANKING] [⏸ HOLD]          ○ [ADVS] LCH4 fill lo        │
│  [▶ RESUME] [⏹ ABORT] [⚡ 10×]                                     │
└──────────────────────────────────────────────────────────────────────┘
```

## Launch Sequence

| State | Description |
|---|---|
| `IDLE` | All valves closed, vents open |
| `CHILL_DOWN` | LN2 chill circulated through engine manifold until < 100 K |
| `TANKING` | Fill valves open, PID-controlled to 95% fill target |
| `PRESS` | Vent valves close, GN2 pressurises vehicle tanks to flight pressure |
| `READY` | LOX at 3.5 bar, LCH4 at 3.0 bar — ready for engine start |
| `ABORT` | All fills close, vents open, safe state |

## Project Structure

```
tank_farm/
├── main.py                  # Entry point
├── config/
│   ├── starship_farm.yaml   # Tanks, valves, connections, PIDs
│   ├── sequences.yaml       # Sequence setpoints & interlock limits
│   └── loader.py            # YAML → Python objects
├── simulation/
│   ├── engine.py            # RK4 physics loop (SimEngine)
│   ├── logger.py            # HDF5 data recording
│   └── faults.py            # Fault injection utilities
├── components/
│   ├── tank.py              # CryoTank — mass/energy balance
│   ├── valve.py             # Valve types (BALL, NEEDLE, SOLENOID)
│   ├── pipe.py              # Pipe model — planned (Darcy-Weisbach)
│   ├── pump.py              # Pump model — planned (pump curve)
│   └── sensor.py            # Sensor model — planned (noise + faults)
├── fluids/
│   ├── lox.py               # LOX thermodynamic properties
│   ├── lch4.py              # LCH4 thermodynamic properties
│   ├── ln2.py               # LN2 properties
│   └── gases.py             # GN2, GHe ideal-gas models
├── control/
│   ├── sequencer.py         # State machine (SeqState enum)
│   ├── interlocks.py        # Safety interlocks (ADVISORY/WARNING/CRITICAL)
│   ├── pid.py               # PID controller with derivative filter
│   └── autosequence.py      # Automatic sequence transitions
├── systems/
│   ├── lox_system.py        # LOX-specific sequence logic
│   ├── lch4_system.py       # LCH4-specific sequence logic
│   ├── pressurization.py    # GN2 press sequence
│   └── prepress.py          # Pre-pressurisation checks
├── visualization/
│   ├── dashboard.py         # Main Qt window
│   ├── mimic.py             # P&ID schematic (QPainter)
│   └── trends.py            # Real-time trend plots (pyqtgraph)
└── tests/
    ├── test_tank.py
    ├── test_valve.py
    ├── test_fluids.py
    ├── test_engine.py
    ├── test_sequencer.py
    ├── test_interlocks.py
    ├── test_pid.py
    └── test_sequence_integration.py
```

## Installation

```bash
# Clone and set up virtual environment
git clone <repo>
cd tank_farm
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Requirements

```
numpy>=2.0
PyQt5>=5.15
PyYAML>=6.0
pyqtgraph>=0.14
h5py>=3.0
pytest>=9.0
```

## Running

```bash
cd tank_farm
source .venv/bin/activate
python main.py
```

Press **START TANKING** in the dashboard to begin the automated launch sequence.

## Controls

| Button | Action |
|---|---|
| ▶ START TANKING | Begin CHILL_DOWN → TANKING sequence |
| ⏸ HOLD | Pause sequence (valves freeze in place) |
| ▶ RESUME | Continue from HOLD |
| ⏹ ABORT | Emergency stop — all fills close, vents open |
| ⚡ N× | Toggle simulation speed (1×, 5×, 10×, 50×, 100×) |

### Alarm Panel

- **● [CRIT/WARN/ADVS]** — interlock currently tripped (condition still active)
- **○ [CRIT/WARN/ADVS]** — interlock cleared (condition has resolved)
- Right-click an alarm to **Clear**, **Inhibit**, or **Un-inhibit** the interlock

## Physics Notes

### Cryogenic thermal expansion during pressurisation

When GN2 ullage pressurisation begins, the saturation temperature of the cryogen rises with pressure. This decreases liquid density, so the same mass occupies more volume — the fill percentage rises without any liquid being added. This is physically correct behaviour, not a bug.

### Heat leak model

All tanks use insulation conductance `U [W/m²·K]`:

| Tank | U [W/m²·K] | Type |
|---|---|---|
| LOX_STORAGE | 0.05 | Vacuum-jacketed + foam |
| LCH4_STORAGE | 0.05 | Vacuum-jacketed + foam |
| VEH_LOX | 0.08 | Spray-on foam (SOFI) |
| VEH_LCH4 | 0.08 | Spray-on foam (SOFI) |

### GN2 pressurisation supply

| System | Supply pressure | Flight target | Abort limit |
|---|---|---|---|
| LOX | 3.8 bar | 3.5 bar | 4.025 bar |
| LCH4 | 3.15 bar | 3.0 bar | 3.45 bar |

## Tests

```bash
source .venv/bin/activate
pytest tests/ -v
```

139 tests covering: fluid properties, tank thermodynamics, valve behaviour, PID controller, interlock logic, sequencer state machine, and full end-to-end integration scenarios.

## Planned Features

- **Pipe model** (`components/pipe.py`) — Darcy-Weisbach pressure drop, Colebrook-White friction factor, fitting losses
- **Pump model** (`components/pump.py`) — pump curve operating point, cavitation guard, startup ramp with affinity laws
- **Sensor model** (`components/sensor.py`) — Gaussian noise, deadband, range clamping, configurable fault modes

See the docstrings in each of those files for full implementation plans.
