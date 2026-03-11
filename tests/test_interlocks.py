"""
Unit tests — InterlockManager and Interlock.

Critical paths:
  - Below threshold: no trip
  - confirm_ticks=N: trips only after N+1 consecutive True ticks
  - Latching: second evaluation after trip returns no new commands
  - Inhibited: never trips regardless of condition
  - clear() resets latch, allows re-trip
  - CRITICAL level → TripReport.abort_required=True
  - WARNING/ADVISORY level → TripReport.abort_required=False
  - Full Starship interlock table: LOX overpressure, high level, gas detection
"""

import pytest
from control.interlocks import (
    Interlock, InterlockManager, ILLevel, TripReport,
    build_starship_interlocks,
)
from control.sequencer import ValveCmd, LogMsg


# ------------------------------------------------------------------ #
#  Single Interlock
# ------------------------------------------------------------------ #

def _il(level=ILLevel.WARNING, confirm=0, actions=None):
    if actions is None:
        actions = [LogMsg("test trip")]
    return Interlock(
        tag="IL_TEST",
        description="Test interlock",
        level=level,
        condition=lambda ctx: ctx.get("value", 0) > 100.0,
        confirm_ticks=confirm,
        actions=actions,
    )


class TestInterlockBasic:
    def test_no_trip_below_threshold(self):
        il = _il()
        cmds = il.evaluate({"value": 50.0}, t=1.0)
        assert cmds == []
        assert not il.tripped

    def test_immediate_trip_confirm_zero(self):
        """confirm_ticks=0 → trips on first True evaluation."""
        il = _il(confirm=0)
        cmds = il.evaluate({"value": 200.0}, t=1.0)
        assert il.tripped
        assert len(cmds) > 0

    def test_confirm_delay_requires_n_plus_1_ticks(self):
        """confirm_ticks=2 → must be True for 3 consecutive ticks."""
        il = _il(confirm=2)
        il.evaluate({"value": 200.0}, t=0.1)
        assert not il.tripped
        il.evaluate({"value": 200.0}, t=0.2)
        assert not il.tripped
        il.evaluate({"value": 200.0}, t=0.3)
        assert il.tripped

    def test_confirm_counter_resets_on_false(self):
        """If condition goes False mid-confirm, counter resets."""
        il = _il(confirm=2)
        il.evaluate({"value": 200.0}, t=0.1)
        il.evaluate({"value": 200.0}, t=0.2)
        il.evaluate({"value": 50.0},  t=0.3)   # goes False → reset
        il.evaluate({"value": 200.0}, t=0.4)   # restart confirm
        il.evaluate({"value": 200.0}, t=0.5)
        assert not il.tripped   # only 2 ticks since reset

    def test_latching_no_repeat_commands(self):
        """After trip, subsequent evaluations return empty list."""
        il = _il(confirm=0)
        cmds1 = il.evaluate({"value": 200.0}, t=1.0)
        cmds2 = il.evaluate({"value": 200.0}, t=2.0)
        assert len(cmds1) > 0
        assert cmds2 == []

    def test_inhibited_never_trips(self):
        il = _il(confirm=0)
        il.inhibit()
        for _ in range(10):
            cmds = il.evaluate({"value": 200.0}, t=1.0)
        assert not il.tripped
        assert cmds == []

    def test_enable_after_inhibit(self):
        il = _il(confirm=0)
        il.inhibit()
        il.enable()
        il.evaluate({"value": 200.0}, t=1.0)
        assert il.tripped

    def test_clear_allows_re_trip(self):
        il = _il(confirm=0)
        il.evaluate({"value": 200.0}, t=1.0)
        assert il.tripped

        il.clear()
        assert not il.tripped

        cmds = il.evaluate({"value": 200.0}, t=2.0)
        assert il.tripped
        assert len(cmds) > 0

    def test_trip_count_increments(self):
        il = _il(confirm=0)
        il.evaluate({"value": 200.0}, t=1.0)
        il.clear()
        il.evaluate({"value": 200.0}, t=2.0)
        assert il.trip_count == 2

    def test_trip_time_recorded(self):
        il = _il(confirm=0)
        il.evaluate({"value": 200.0}, t=42.5)
        assert il.trip_time == pytest.approx(42.5)


# ------------------------------------------------------------------ #
#  TripReport and abort_required
# ------------------------------------------------------------------ #

class TestTripReport:
    def test_critical_sets_abort_required(self):
        il = _il(level=ILLevel.CRITICAL, confirm=0)
        mgr = InterlockManager([il])
        report = mgr.evaluate({"value": 200.0}, t=1.0)
        assert report.abort_required

    def test_warning_does_not_abort(self):
        il = _il(level=ILLevel.WARNING, confirm=0)
        mgr = InterlockManager([il])
        report = mgr.evaluate({"value": 200.0}, t=1.0)
        assert not report.abort_required

    def test_advisory_does_not_abort(self):
        il = _il(level=ILLevel.ADVISORY, confirm=0)
        mgr = InterlockManager([il])
        report = mgr.evaluate({"value": 200.0}, t=1.0)
        assert not report.abort_required

    def test_clean_report_when_no_trips(self):
        il = _il(confirm=0)
        mgr = InterlockManager([il])
        report = mgr.evaluate({"value": 50.0}, t=1.0)
        assert not report.any_trip
        assert report.commands == []
        assert not report.abort_required

    def test_new_trips_in_report(self):
        il = _il(confirm=0)
        mgr = InterlockManager([il])
        report = mgr.evaluate({"value": 200.0}, t=1.0)
        assert len(report.new_trips) == 1
        assert report.new_trips[0].tag == "IL_TEST"


# ------------------------------------------------------------------ #
#  InterlockManager — multiple interlocks
# ------------------------------------------------------------------ #

class TestInterlockManager:
    def test_multiple_interlocks_evaluated(self):
        il1 = Interlock("IL1", "test1", ILLevel.WARNING,
                        lambda ctx: ctx.get("a", 0) > 10, confirm_ticks=0,
                        actions=[LogMsg("il1")])
        il2 = Interlock("IL2", "test2", ILLevel.WARNING,
                        lambda ctx: ctx.get("b", 0) > 20, confirm_ticks=0,
                        actions=[LogMsg("il2")])
        mgr = InterlockManager([il1, il2])

        report = mgr.evaluate({"a": 50, "b": 50}, t=1.0)
        assert len(report.new_trips) == 2

    def test_clear_by_tag(self):
        il = _il(confirm=0)
        mgr = InterlockManager([il])
        mgr.evaluate({"value": 200.0}, t=1.0)
        mgr.clear("IL_TEST")
        assert not il.tripped

    def test_inhibit_by_tag(self):
        il = _il(confirm=0)
        mgr = InterlockManager([il])
        mgr.inhibit("IL_TEST")
        mgr.evaluate({"value": 200.0}, t=1.0)
        assert not il.tripped

    def test_active_trips(self):
        il = _il(confirm=0)
        mgr = InterlockManager([il])
        assert mgr.active_trips() == []
        mgr.evaluate({"value": 200.0}, t=1.0)
        assert len(mgr.active_trips()) == 1


# ------------------------------------------------------------------ #
#  Starship interlock table
# ------------------------------------------------------------------ #

class TestStarshipInterlocks:
    def setup_method(self):
        self.mgr = InterlockManager(build_starship_interlocks())
        self.ctx_nominal = {
            "LOX.pressure_Pa":  1.2e5,
            "LCH4.pressure_Pa": 1.2e5,
            "LOX.fill_pct":     50.0,
            "LCH4.fill_pct":    50.0,
            "LOX.temp_K":       90.0,
            "LCH4.temp_K":      111.0,
            "GCH4_PPM":         0.0,
            "QD_MATED":         True,
            "_state_name":      "TANKING",
        }

    def test_nominal_no_trips(self):
        report = self.mgr.evaluate(self.ctx_nominal, t=1.0)
        assert not report.any_trip

    def test_lox_overpressure_critical_aborts(self):
        ctx = dict(self.ctx_nominal)
        ctx["LOX.pressure_Pa"] = 4.5e5   # above 4.2e5 crit threshold
        # confirm_ticks=2 → need 3 ticks
        for i in range(3):
            report = self.mgr.evaluate(ctx, t=float(i))
        assert report.abort_required
        assert any(il.tag == "IL_LOX_PRESS_HI_CRIT" for il in report.new_trips)

    def test_lox_overpressure_issues_vent_command(self):
        ctx = dict(self.ctx_nominal)
        ctx["LOX.pressure_Pa"] = 4.5e5
        for i in range(3):
            report = self.mgr.evaluate(ctx, t=float(i))
        vent_open = [c for c in report.commands
                     if isinstance(c, ValveCmd)
                     and c.valve_name == "FV_LOX_VENT"
                     and c.action == "open"]
        assert len(vent_open) == 1

    def test_lox_high_level_closes_fill_valve(self):
        ctx = dict(self.ctx_nominal)
        ctx["LOX.fill_pct"] = 98.0   # above 97% threshold
        # confirm_ticks=1 → need 2 ticks
        self.mgr.evaluate(ctx, t=0.0)
        report = self.mgr.evaluate(ctx, t=0.1)
        assert any(il.tag == "IL_LOX_FILL_HI" for il in report.new_trips)
        close_fill = [c for c in report.commands
                      if isinstance(c, ValveCmd)
                      and c.valve_name == "FV_LOX_FILL"
                      and c.action == "close"]
        assert len(close_fill) == 1

    def test_methane_detect_critical_aborts(self):
        ctx = dict(self.ctx_nominal)
        ctx["GCH4_PPM"] = 600.0   # above 500 ppm abort threshold
        # confirm_ticks=1 → need 2 ticks
        self.mgr.evaluate(ctx, t=0.0)
        report = self.mgr.evaluate(ctx, t=0.1)
        assert report.abort_required
        assert any(il.tag == "IL_GCH4_DETECT_CRIT" for il in report.new_trips)

    def test_qd_not_mated_warning_in_press_state(self):
        ctx = dict(self.ctx_nominal)
        ctx["_state_name"] = "PRESS"
        ctx["QD_MATED"]    = False
        report = self.mgr.evaluate(ctx, t=0.0)
        assert any(il.tag == "IL_QD_NOT_MATED" for il in report.new_trips)
        assert not report.abort_required   # WARNING, not CRITICAL
