"""
Integration test — headless full sequence run.

Drives the complete IDLE → TANKING → CHILL_DOWN → PRESS → T_MINUS_30
→ T_MINUS_10 → IGNITION → ABORT path without any GUI.

Verification points at every state transition:
  - Correct state reached within a time budget
  - Entry commands issued (valves in correct positions)
  - Physics coherent (fill levels, pressures moving in right direction)
  - Interlock manager stays silent during nominal run

Usage:  pytest tests/test_sequence_integration.py -v -s  (to see diagnostics)
"""

import pytest
from config.loader     import load_system
from control.sequencer import SeqState
from control.interlocks import ILLevel


# ------------------------------------------------------------------ #
#  Helpers
# ------------------------------------------------------------------ #

def _build_ctx(log: dict, seq, line_temp_K=300.0) -> dict:
    """Minimal context builder matching dashboard._build_ctx logic."""
    return {
        "LOX.pressure_Pa":      log.get("LOX_STORAGE.pressure_Pa",  0),
        "LCH4.pressure_Pa":     log.get("LCH4_STORAGE.pressure_Pa", 0),
        "LOX.temp_K":           log.get("LOX_STORAGE.temp_K",        0),
        "LCH4.temp_K":          log.get("LCH4_STORAGE.temp_K",       0),
        "VEH_LOX.pressure_Pa":  log.get("VEH_LOX.pressure_Pa",       0),
        "VEH_LCH4.pressure_Pa": log.get("VEH_LCH4.pressure_Pa",      0),
        "LOX.fill_pct":         log.get("VEH_LOX.fill_pct",           0),
        "LCH4.fill_pct":        log.get("VEH_LCH4.fill_pct",          0),
        "LINE_TEMP_K":          line_temp_K,
        "GCH4_PPM":             0.0,
        "QD_MATED":             True,
        "ignition_confirmed":   False,
        "cmd_start_tanking":    False,
        "_state_name":          seq.state.name,
    }


def _run_until_state(
    sys,
    target: SeqState,
    max_sim_seconds: float,
    ctx_overrides: dict = None,
    verbose: bool = False,
) -> tuple[bool, float, dict]:
    """
    Step engine + sequencer until target state is reached.
    Returns (reached: bool, t_reached: float, last_log: dict).
    """
    line_temp_K = 300.0
    dt = sys.engine.dt

    while sys.engine.t < max_sim_seconds:
        log = sys.engine.step()

        # LN2 chill model
        ln2_v = sys.valve_map.get("FV_LN2_CHILL")
        if ln2_v and ln2_v.state.name == "OPEN":
            line_temp_K += (77.36 - line_temp_K) / 30.0 * dt
        else:
            line_temp_K += (300.0 - line_temp_K) / 120.0 * dt

        ctx = _build_ctx(log, sys.sequencer, line_temp_K)
        if ctx_overrides:
            ctx.update(ctx_overrides)

        # Interlocks
        report = sys.il_manager.evaluate(ctx, sys.engine.t)
        if report.abort_required:
            for cmd in report.commands:
                _apply(cmd, sys)
            sys.sequencer.abort(sys.engine.t)

        # Sequencer
        cmds = sys.sequencer.step(sys.engine.t, ctx)
        for cmd in cmds:
            _apply(cmd, sys)

        # PID
        _update_pids(sys, log)

        if verbose and sys.engine.tick % 100 == 0:
            lox_fill  = log.get("VEH_LOX.fill_pct",   0)
            lch4_fill = log.get("VEH_LCH4.fill_pct",  0)
            veh_lox_p = log.get("VEH_LOX.pressure_Pa",  0) / 1e5
            print(
                f"  t={sys.engine.t:7.1f}s  state={sys.sequencer.state.name:<14}"
                f"  LOX_fill={lox_fill:5.1f}%  LCH4_fill={lch4_fill:5.1f}%"
                f"  VEH_LOX_P={veh_lox_p:.2f}bar"
                f"  line_T={line_temp_K:.1f}K"
            )

        if sys.sequencer.state == target:
            return True, sys.engine.t, log

    return False, sys.engine.t, log


def _apply(cmd, sys):
    from control.sequencer import ValveCmd, PIDCmd
    if isinstance(cmd, ValveCmd):
        v = sys.valve_map.get(cmd.valve_name)
        if v:
            if cmd.action == "open":   v.open()
            elif cmd.action == "close": v.close()
            else:                       v.set_position(cmd.position)
    elif isinstance(cmd, PIDCmd):
        pid = sys.pid_map.get(cmd.controller)
        if pid:
            pid._setpoint = cmd.setpoint
            if cmd.enable: pid.enable(pv=0.0, manual_output=0.5)
            else:          pid.disable()


def _update_pids(sys, log):
    for name, pid in sys.pid_map.items():
        if not pid.enabled:
            continue
        if "LOX_LEVEL" in name:
            pv  = log.get("VEH_LOX.fill_pct", 0)
            pos = pid.update(getattr(pid, "_setpoint", 95.0), pv, sys.engine.dt)
            v   = sys.valve_map.get("FV_LOX_FILL")
            if v: v.set_position(pos)
        elif "LCH4_LEVEL" in name:
            pv  = log.get("VEH_LCH4.fill_pct", 0)
            pos = pid.update(getattr(pid, "_setpoint", 95.0), pv, sys.engine.dt)
            v   = sys.valve_map.get("FV_LCH4_FILL")
            if v: v.set_position(pos)


# ------------------------------------------------------------------ #
#  Fixture
# ------------------------------------------------------------------ #

@pytest.fixture
def sys():
    return load_system("config/starship_farm.yaml", "config/sequences.yaml")


# ------------------------------------------------------------------ #
#  Test 1 — Loader produces correct initial state
# ------------------------------------------------------------------ #

class TestInitialConditions:
    def test_storage_tanks_near_full(self, sys):
        lox  = next(t for t in sys.engine.tanks if t.name == "LOX_STORAGE")
        lch4 = next(t for t in sys.engine.tanks if t.name == "LCH4_STORAGE")
        assert lox.fill_level  * 100 == pytest.approx(95.0, abs=1.0)
        assert lch4.fill_level * 100 == pytest.approx(95.0, abs=1.0)

    def test_vehicle_tanks_near_empty(self, sys):
        veh_lox  = next(t for t in sys.engine.tanks if t.name == "VEH_LOX")
        veh_lch4 = next(t for t in sys.engine.tanks if t.name == "VEH_LCH4")
        assert veh_lox.fill_level  * 100 == pytest.approx(2.0, abs=0.1)
        assert veh_lch4.fill_level * 100 == pytest.approx(2.0, abs=0.1)

    def test_fill_valves_closed(self, sys):
        assert sys.valve_map["FV_LOX_FILL"].state.name  == "CLOSED"
        assert sys.valve_map["FV_LCH4_FILL"].state.name == "CLOSED"

    def test_vent_valves_open(self, sys):
        assert sys.valve_map["FV_LOX_VENT"].state.name  == "OPEN"
        assert sys.valve_map["FV_LCH4_VENT"].state.name == "OPEN"

    def test_sequencer_starts_in_idle(self, sys):
        assert sys.sequencer.state == SeqState.IDLE

    def test_six_connections_registered(self, sys):
        # LOX_FILL, LCH4_FILL, LOX_VENT, LCH4_VENT, LOX_PRESS, LCH4_PRESS
        assert len(sys.engine.connections) == 6


# ------------------------------------------------------------------ #
#  Test 2 — IDLE → TANKING transition
# ------------------------------------------------------------------ #

class TestIdleToTanking:
    def test_tanking_commanded_transitions(self, sys):
        # Manually inject start command into context
        log = sys.engine.step()
        ctx = _build_ctx(log, sys.sequencer)
        ctx["cmd_start_tanking"] = True
        cmds = sys.sequencer.step(sys.engine.t, ctx)
        for cmd in cmds:
            _apply(cmd, sys)
        assert sys.sequencer.state == SeqState.TANKING

    def test_fill_valves_open_after_tanking_entry(self, sys):
        log = sys.engine.step()
        ctx = _build_ctx(log, sys.sequencer)
        ctx["cmd_start_tanking"] = True
        cmds = sys.sequencer.step(sys.engine.t, ctx)
        for cmd in cmds:
            _apply(cmd, sys)
        assert sys.valve_map["FV_LOX_FILL"].state.name  == "OPEN"
        assert sys.valve_map["FV_LCH4_FILL"].state.name == "OPEN"

    def test_vent_valves_stay_open_during_tanking(self, sys):
        log = sys.engine.step()
        ctx = _build_ctx(log, sys.sequencer)
        ctx["cmd_start_tanking"] = True
        cmds = sys.sequencer.step(sys.engine.t, ctx)
        for cmd in cmds:
            _apply(cmd, sys)
        # Vents must remain open during fill (allows displaced vapour to escape)
        assert sys.valve_map["FV_LOX_VENT"].state.name  == "OPEN"
        assert sys.valve_map["FV_LCH4_VENT"].state.name == "OPEN"


# ------------------------------------------------------------------ #
#  Test 3 — TANKING: vehicle tanks fill, storage drains
# ------------------------------------------------------------------ #

class TestTankingPhysics:
    def test_vehicle_lox_fills_during_tanking(self, sys):
        """After 300 sim-seconds of tanking, LOX vehicle should be well above 2%."""
        log = sys.engine.step()
        ctx = _build_ctx(log, sys.sequencer)
        ctx["cmd_start_tanking"] = True
        cmds = sys.sequencer.step(sys.engine.t, ctx)
        for cmd in cmds:
            _apply(cmd, sys)

        # Enable PIDs manually for this test
        sys.pid_map["PID_LOX_LEVEL"].enable(pv=2.0, manual_output=0.5)
        sys.pid_map["PID_LCH4_LEVEL"].enable(pv=2.0, manual_output=0.5)

        for _ in range(3000):   # 300 s
            log = sys.engine.step()
            _update_pids(sys, log)

        veh_lox_fill  = log.get("VEH_LOX.fill_pct",  0)
        veh_lch4_fill = log.get("VEH_LCH4.fill_pct", 0)
        lox_storage   = log.get("LOX_STORAGE.fill_pct", 100)

        assert veh_lox_fill  > 15.0, f"LOX vehicle only at {veh_lox_fill:.1f}% after 300s"
        assert veh_lch4_fill > 10.0, f"LCH4 vehicle only at {veh_lch4_fill:.1f}% after 300s"
        assert lox_storage   < 95.0, "LOX storage should have decreased"

    def test_storage_drains_during_fill(self, sys):
        """Storage tanks lose mass while fill valve is open."""
        lox_storage = next(t for t in sys.engine.tanks if t.name == "LOX_STORAGE")
        m0 = lox_storage.mass

        sys.valve_map["FV_LOX_FILL"].set_position(1.0)
        for _ in range(100):
            sys.engine.step()

        assert lox_storage.mass < m0


# ------------------------------------------------------------------ #
#  Test 4 — PRESS: vehicle tank reaches flight pressure
# ------------------------------------------------------------------ #

class TestPressurisation:
    def test_vehicle_pressure_rises_when_press_valve_open(self, sys):
        """Opening FV_LOX_PRESS should raise VEH_LOX pressure toward 5 bar supply."""
        from fluids import LOX
        veh_lox = next(t for t in sys.engine.tanks if t.name == "VEH_LOX")

        # Pre-fill to 95% so ullage is small (~15 m³) and pressure rises quickly
        veh_lox.mass = veh_lox.volume * LOX().density(90.19, 1.2e5) * 0.95
        p0 = veh_lox.pressure

        sys.valve_map["FV_LOX_VENT"].close()   # seal the tank first
        sys.valve_map["FV_LOX_PRESS"].open()

        for _ in range(200):   # 20 s at dt=0.1
            sys.engine.step()

        assert veh_lox.pressure > p0 * 1.5, (
            f"Pressure did not rise: {p0/1e5:.2f} → {veh_lox.pressure/1e5:.2f} bar"
        )

    def test_press_connection_is_vapour_type_is_false(self, sys):
        """LOX_PRESS connection must be is_press=True."""
        press_conn = next(
            c for c in sys.engine.connections if c.name == "LOX_PRESS"
        )
        assert press_conn.is_press
        assert not press_conn.is_vapour

    def test_press_conn_has_gn2_source_fluid(self, sys):
        press_conn = next(
            c for c in sys.engine.connections if c.name == "LOX_PRESS"
        )
        assert press_conn.source_fluid is not None
        assert "GN2" in press_conn.source_fluid.name.upper()


# ------------------------------------------------------------------ #
#  Test 5 — Interlock stays silent during nominal sequence
# ------------------------------------------------------------------ #

class TestInterlockNominal:
    def test_no_critical_trips_during_idle(self, sys):
        """Under nominal conditions at idle, no interlocks should trip."""
        for _ in range(50):
            log = sys.engine.step()
            ctx = _build_ctx(log, sys.sequencer)
            report = sys.il_manager.evaluate(ctx, sys.engine.t)
            assert not report.abort_required, (
                f"Unexpected CRITICAL trip at t={sys.engine.t:.1f}s: "
                f"{[il.tag for il in report.new_trips]}"
            )

    def test_lox_overpressure_trips_after_confirm_ticks(self, sys):
        """IL_LOX_PRESS_HI_CRIT should trip when LOX_STORAGE exceeds threshold."""
        ctx = _build_ctx(sys.engine.step(), sys.sequencer)
        ctx["LOX.pressure_Pa"] = 4.5e5   # above 4.2e5 critical

        trips = 0
        for i in range(5):
            report = sys.il_manager.evaluate(ctx, float(i))
            if report.abort_required:
                trips += 1

        assert trips >= 1, "LOX overpressure interlock did not trip"

    def test_methane_detect_trips_quickly(self, sys):
        """IL_GCH4_DETECT_CRIT (confirm_ticks=1) trips on 2nd consecutive high reading."""
        ctx = _build_ctx(sys.engine.step(), sys.sequencer)
        ctx["GCH4_PPM"] = 600.0

        sys.il_manager.evaluate(ctx, 0.0)
        report = sys.il_manager.evaluate(ctx, 0.1)
        assert report.abort_required


# ------------------------------------------------------------------ #
#  Test 6 — Full sequence walkthrough (state ordering, print diagnostics)
# ------------------------------------------------------------------ #

@pytest.mark.slow
class TestFullSequence:
    """
    Runs the complete sequence headlessly.  Marked 'slow' — skipped unless
    invoked with  pytest -m slow  or  pytest -v -s  (shows print output).

    Adjust max_sim_seconds per state if your Cv values differ.
    """

    def test_tanking_completes(self, sys, capsys):
        # Kick off tanking
        log = sys.engine.step()
        ctx = _build_ctx(log, sys.sequencer)
        ctx["cmd_start_tanking"] = True
        cmds = sys.sequencer.step(sys.engine.t, ctx)
        for cmd in cmds:
            _apply(cmd, sys)

        reached, t, log = _run_until_state(
            sys, SeqState.CHILL_DOWN,
            max_sim_seconds=3600,   # 1 hour budget
            verbose=True,
        )
        lox_fill  = log.get("VEH_LOX.fill_pct",  0)
        lch4_fill = log.get("VEH_LCH4.fill_pct", 0)
        print(f"\n  → CHILL_DOWN reached at t={t:.0f}s  LOX={lox_fill:.1f}%  LCH4={lch4_fill:.1f}%")
        assert reached, f"CHILL_DOWN not reached in budget (stuck in {sys.sequencer.state.name})"
        # Cold-density fill targets are 89.5% (LOX) and 88.5% (LCH4) to leave
        # ullage room for thermal expansion during PRESS (~95% at flight pressure).
        assert lox_fill  >= 87.0   # >= 89.5% * 0.98 transition threshold
        assert lch4_fill >= 86.0   # >= 88.5% * 0.98 transition threshold

    def test_press_completes(self, sys, capsys):
        # Fast-forward: set vehicle fills to 95% at FLIGHT pressure density.
        # Using flight-pressure density ensures ~5% ullage is still available when
        # the tank reaches flight pressure (avoids thermal expansion overflow).
        veh_lox  = next(t for t in sys.engine.tanks if t.name == "VEH_LOX")
        veh_lch4 = next(t for t in sys.engine.tanks if t.name == "VEH_LCH4")
        from fluids import LOX, LCH4
        lox_obj  = LOX();  lch4_obj = LCH4()
        lox_T_flight  = lox_obj.boiling_point(3.5e5)     # 103.32 K
        lch4_T_flight = lch4_obj.boiling_point(3.0e5)    # 126.16 K
        veh_lox.mass  = veh_lox.volume  * lox_obj.density(lox_T_flight,  3.5e5) * 0.95
        veh_lch4.mass = veh_lch4.volume * lch4_obj.density(lch4_T_flight, 3.0e5) * 0.95

        # Jump straight to PRESS state (bypass CHILL_DOWN)
        sys.il_manager.clear_all()
        # Directly set state without queuing ABORT/IDLE entry commands
        cmds = sys.sequencer._enter(SeqState.PRESS, 0)
        sys.sequencer._started = True
        sys.sequencer._pending_cmds.clear()   # discard any stale pending commands
        # Seal tanks as CHILL_DOWN would have done
        sys.valve_map["FV_LOX_VENT"].close()
        sys.valve_map["FV_LCH4_VENT"].close()
        for cmd in cmds:
            _apply(cmd, sys)

        reached, t, log = _run_until_state(
            sys, SeqState.T_MINUS_30,
            max_sim_seconds=300,
            ctx_overrides={"ignition_confirmed": True},
            verbose=True,
        )
        veh_p = log.get("VEH_LOX.pressure_Pa", 0) / 1e5
        print(f"\n  → T_MINUS_30 reached at t={t:.0f}s  VEH_LOX_P={veh_p:.2f}bar")
        assert reached, (
            f"T_MINUS_30 not reached (state={sys.sequencer.state.name}, "
            f"VEH_LOX_P={veh_p:.2f}bar)"
        )
        assert veh_p >= 3.5 * 0.98
