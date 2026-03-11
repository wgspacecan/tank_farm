"""
Unit tests — Sequencer state machine.

Critical paths:
  - Starts in IDLE, entry commands issued on start()
  - IDLE → TANKING when cmd_start_tanking=True
  - Entry commands issued exactly once on transition, not every tick
  - Hold: no transitions evaluated while on_hold=True
  - Resume: transitions re-evaluated after resume()
  - Abort: transitions to ABORT from any state, issues safing commands
  - Tanking → CHILL_DOWN when both fills >= 98% of target
  - time_in_state increments correctly
"""

import pytest
from control.sequencer import (
    Sequencer, SeqState, ValveCmd, PIDCmd, LogMsg,
    build_starship_states,
)


def _seq() -> Sequencer:
    seq = Sequencer(build_starship_states())
    seq.start(t=0.0)
    return seq


def _ctx_idle():
    return {
        "cmd_start_tanking": False,
        "LOX.fill_pct": 2.0,
        "LCH4.fill_pct": 2.0,
        "LOX.pressure_Pa": 1.2e5,
        "LCH4.pressure_Pa": 1.2e5,
        "LINE_TEMP_K": 200.0,
        "GCH4_PPM": 0.0,
        "QD_MATED": True,
        "ignition_confirmed": False,
    }


# ------------------------------------------------------------------ #
#  Initial state
# ------------------------------------------------------------------ #

class TestInitialState:
    def test_starts_in_idle(self):
        seq = _seq()
        assert seq.state == SeqState.IDLE

    def test_idle_entry_closes_fill_valves(self):
        """IDLE entry_cmds must close fill valves."""
        seq = Sequencer(build_starship_states())
        cmds = seq.start(t=0.0)
        valve_names = [c.valve_name for c in cmds if isinstance(c, ValveCmd)]
        assert "FV_LOX_FILL"  in valve_names
        assert "FV_LCH4_FILL" in valve_names

    def test_idle_entry_opens_vents(self):
        seq = Sequencer(build_starship_states())
        cmds = seq.start(t=0.0)
        open_valves = [c.valve_name for c in cmds
                       if isinstance(c, ValveCmd) and c.action == "open"]
        assert "FV_LOX_VENT"  in open_valves
        assert "FV_LCH4_VENT" in open_valves


# ------------------------------------------------------------------ #
#  IDLE → TANKING transition
# ------------------------------------------------------------------ #

class TestIdleToTanking:
    def test_no_transition_without_command(self):
        seq = _seq()
        ctx = _ctx_idle()
        ctx["cmd_start_tanking"] = False
        cmds = seq.step(t=1.0, ctx=ctx)
        assert seq.state == SeqState.IDLE

    def test_transitions_when_tanking_commanded(self):
        seq = _seq()
        ctx = _ctx_idle()
        ctx["cmd_start_tanking"] = True
        seq.step(t=1.0, ctx=ctx)
        assert seq.state == SeqState.TANKING

    def test_tanking_entry_opens_fill_valves(self):
        seq = _seq()
        ctx = _ctx_idle()
        ctx["cmd_start_tanking"] = True
        cmds = seq.step(t=1.0, ctx=ctx)
        open_valves = {c.valve_name for c in cmds
                       if isinstance(c, ValveCmd) and c.action == "open"}
        assert "FV_LOX_FILL"  in open_valves
        assert "FV_LCH4_FILL" in open_valves

    def test_tanking_entry_enables_pids(self):
        seq = _seq()
        ctx = _ctx_idle()
        ctx["cmd_start_tanking"] = True
        cmds = seq.step(t=1.0, ctx=ctx)
        pid_enables = [c for c in cmds if isinstance(c, PIDCmd) and c.enable]
        assert any("LOX"  in c.controller for c in pid_enables)
        assert any("LCH4" in c.controller for c in pid_enables)

    def test_tanking_entry_vents_open(self):
        """After sequencer fix: vents must stay OPEN during tanking."""
        seq = _seq()
        ctx = _ctx_idle()
        ctx["cmd_start_tanking"] = True
        cmds = seq.step(t=1.0, ctx=ctx)
        vent_cmds = {c.valve_name: c.action for c in cmds
                     if isinstance(c, ValveCmd)
                     and "VENT" in c.valve_name}
        assert vent_cmds.get("FV_LOX_VENT")  == "open"
        assert vent_cmds.get("FV_LCH4_VENT") == "open"

    def test_entry_commands_issued_only_once(self):
        """Entry commands must not repeat on subsequent ticks in same state."""
        seq = _seq()
        ctx = _ctx_idle()
        ctx["cmd_start_tanking"] = True
        cmds_first = seq.step(t=1.0, ctx=ctx)  # triggers transition

        assert seq.state == SeqState.TANKING
        ctx2 = _ctx_idle()
        ctx2["LOX.fill_pct"]  = 50.0
        ctx2["LCH4.fill_pct"] = 50.0
        cmds_second = seq.step(t=1.1, ctx=ctx2)

        # Entry commands (ValveCmd, PIDCmd) must not appear in second tick
        entry_types = [c for c in cmds_second if isinstance(c, (ValveCmd, PIDCmd))]
        assert len(entry_types) == 0


# ------------------------------------------------------------------ #
#  Hold / Resume
# ------------------------------------------------------------------ #

class TestHoldResume:
    def test_hold_prevents_transition(self):
        seq = _seq()
        seq.hold()
        ctx = _ctx_idle()
        ctx["cmd_start_tanking"] = True
        seq.step(t=1.0, ctx=ctx)
        assert seq.state == SeqState.IDLE   # still IDLE, held

    def test_resume_allows_transition(self):
        seq = _seq()
        seq.hold()
        ctx = _ctx_idle()
        ctx["cmd_start_tanking"] = True
        seq.step(t=1.0, ctx=ctx)
        assert seq.state == SeqState.IDLE

        seq.resume()
        seq.step(t=1.1, ctx=ctx)
        assert seq.state == SeqState.TANKING


# ------------------------------------------------------------------ #
#  Abort
# ------------------------------------------------------------------ #

class TestAbort:
    def test_abort_from_idle_enters_abort(self):
        seq = _seq()
        seq.abort(t=0.0)
        assert seq.state == SeqState.ABORT

    def test_abort_from_tanking_enters_abort(self):
        seq = _seq()
        ctx = _ctx_idle()
        ctx["cmd_start_tanking"] = True
        seq.step(t=1.0, ctx=ctx)
        assert seq.state == SeqState.TANKING

        seq.abort(t=1.5)
        assert seq.state == SeqState.ABORT

    def test_abort_entry_closes_all_fill_valves(self):
        seq = _seq()
        cmds = seq.abort(t=0.0)
        closed = {c.valve_name for c in cmds
                  if isinstance(c, ValveCmd) and c.action == "close"}
        for name in ("FV_LOX_FILL", "FV_LCH4_FILL", "FV_LOX_PRESS",
                     "FV_LCH4_PRESS", "FV_ENGINE_PURGE"):
            assert name in closed, f"{name} must be closed on ABORT"

    def test_abort_entry_opens_vents(self):
        seq = _seq()
        cmds = seq.abort(t=0.0)
        opened = {c.valve_name for c in cmds
                  if isinstance(c, ValveCmd) and c.action == "open"}
        assert "FV_LOX_VENT"  in opened
        assert "FV_LCH4_VENT" in opened

    def test_abort_disables_pids(self):
        seq = _seq()
        cmds = seq.abort(t=0.0)
        disabled = [c for c in cmds if isinstance(c, PIDCmd) and not c.enable]
        assert len(disabled) >= 2


# ------------------------------------------------------------------ #
#  TANKING → CHILL_DOWN
# ------------------------------------------------------------------ #

class TestTankingToChillDown:
    def _in_tanking(self) -> Sequencer:
        seq = _seq()
        ctx = _ctx_idle()
        ctx["cmd_start_tanking"] = True
        seq.step(t=1.0, ctx=ctx)
        assert seq.state == SeqState.TANKING
        return seq

    def test_no_advance_until_both_full(self):
        seq = self._in_tanking()
        ctx = _ctx_idle()
        ctx["LOX.fill_pct"]  = 80.0
        ctx["LCH4.fill_pct"] = 94.0   # one not yet at 98% of 95
        seq.step(t=2.0, ctx=ctx)
        assert seq.state == SeqState.TANKING

    def test_advances_when_both_at_target(self):
        seq = self._in_tanking()
        ctx = _ctx_idle()
        ctx["LOX.fill_pct"]  = 93.2    # >= 95 * 0.98 = 93.1
        ctx["LCH4.fill_pct"] = 93.2
        seq.step(t=2.0, ctx=ctx)
        assert seq.state == SeqState.CHILL_DOWN

    def test_chill_down_closes_vents(self):
        """CHILL_DOWN entry must seal the tanks (close vent valves)."""
        seq = self._in_tanking()
        ctx = _ctx_idle()
        ctx["LOX.fill_pct"]  = 94.0
        ctx["LCH4.fill_pct"] = 94.0
        cmds = seq.step(t=2.0, ctx=ctx)
        assert seq.state == SeqState.CHILL_DOWN
        closed = {c.valve_name for c in cmds
                  if isinstance(c, ValveCmd) and c.action == "close"}
        assert "FV_LOX_VENT"  in closed
        assert "FV_LCH4_VENT" in closed


# ------------------------------------------------------------------ #
#  Time in state
# ------------------------------------------------------------------ #

class TestTimeInState:
    def test_time_in_state_increments(self):
        seq = _seq()
        ctx = _ctx_idle()
        ctx["cmd_start_tanking"] = False
        seq.step(t=10.0, ctx=ctx)
        assert seq.time_in_state(t=10.0) == pytest.approx(10.0, abs=1e-9)
