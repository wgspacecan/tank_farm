"""
Unit tests — Valve flow model.

Critical paths:
  - Closed valve: zero flow
  - Open ball valve: m_dot = Cv * sqrt(dP * rho)
  - Needle valve Cv scales as position²
  - No reverse flow when dP ≤ 0
  - FAULT state: ignores open/close, returns 0 flow
  - set_position only works on NEEDLE type
"""

import math
import pytest
from fluids import LOX
from components.valve import Valve, ValveType, ValveState


def _open_ball(Cv=0.01) -> Valve:
    v = Valve("TEST_BALL", ValveType.BALL, Cv_si=Cv)
    v.open()
    return v


def _needle(Cv=0.06, position=1.0) -> Valve:
    v = Valve("TEST_NEEDLE", ValveType.NEEDLE, Cv_si=Cv)
    v.set_position(position)
    return v


_lox = LOX()
_T   = 90.0    # K
_P_UP   = 2.0e5   # Pa
_P_DOWN = 1.0e5   # Pa
_dP     = _P_UP - _P_DOWN   # 1e5 Pa
_rho    = _lox.density(_T, _P_UP)   # ≈ 1129 kg/m³


# ------------------------------------------------------------------ #
#  Closed valve
# ------------------------------------------------------------------ #

class TestClosedValve:
    def test_ball_closed_no_flow(self):
        v = Valve("V", ValveType.BALL, Cv_si=0.01)
        # state defaults to CLOSED
        assert v.flow_rate(_P_UP, _P_DOWN, _lox, _T) == pytest.approx(0.0)

    def test_needle_at_zero_position(self):
        v = Valve("V", ValveType.NEEDLE, Cv_si=0.06)
        v.set_position(0.0)
        assert v.flow_rate(_P_UP, _P_DOWN, _lox, _T) == pytest.approx(0.0)

    def test_close_command_stops_flow(self):
        v = _open_ball()
        assert v.flow_rate(_P_UP, _P_DOWN, _lox, _T) > 0.0
        v.close()
        assert v.flow_rate(_P_UP, _P_DOWN, _lox, _T) == pytest.approx(0.0)


# ------------------------------------------------------------------ #
#  Open ball valve — Cv equation
# ------------------------------------------------------------------ #

class TestBallValveFlow:
    def test_cv_equation(self):
        """m_dot = Cv_si * sqrt(dP * rho)."""
        Cv = 0.01
        v  = _open_ball(Cv)
        expected = Cv * math.sqrt(_dP * _rho)
        assert v.flow_rate(_P_UP, _P_DOWN, _lox, _T) == pytest.approx(expected, rel=1e-6)

    def test_flow_increases_with_dP(self):
        v = _open_ball()
        low  = v.flow_rate(1.5e5, 1.0e5, _lox, _T)
        high = v.flow_rate(3.0e5, 1.0e5, _lox, _T)
        assert high > low

    def test_no_reverse_flow(self):
        """dP ≤ 0: flow must be zero."""
        v = _open_ball()
        assert v.flow_rate(_P_DOWN, _P_UP, _lox, _T) == pytest.approx(0.0)

    def test_no_flow_at_zero_dP(self):
        v = _open_ball()
        assert v.flow_rate(1.0e5, 1.0e5, _lox, _T) == pytest.approx(0.0)


# ------------------------------------------------------------------ #
#  Needle valve throttling
# ------------------------------------------------------------------ #

class TestNeedleValve:
    def test_full_open_equals_ball(self):
        """At position=1.0, NEEDLE behaves like BALL (same Cv)."""
        Cv = 0.05
        ball   = _open_ball(Cv)
        needle = _needle(Cv, 1.0)
        assert needle.flow_rate(_P_UP, _P_DOWN, _lox, _T) == pytest.approx(
            ball.flow_rate(_P_UP, _P_DOWN, _lox, _T), rel=1e-9
        )

    def test_position_squared_characteristic(self):
        """Cv_eff = Cv_max * position²  →  m_dot ∝ position."""
        Cv = 0.06
        full   = _needle(Cv, 1.0).flow_rate(_P_UP, _P_DOWN, _lox, _T)
        half   = _needle(Cv, 0.5).flow_rate(_P_UP, _P_DOWN, _lox, _T)
        # At pos=0.5: Cv_eff = 0.06*0.25, m_dot = full * 0.25
        assert half == pytest.approx(full * 0.25, rel=1e-6)

    def test_set_position_clamps_0_1(self):
        v = Valve("V", ValveType.NEEDLE, Cv_si=0.06)
        v.set_position(-0.5)
        assert v.position == pytest.approx(0.0)
        v.set_position(1.5)
        assert v.position == pytest.approx(1.0)

    def test_set_position_ignored_on_ball(self):
        """set_position does nothing to non-NEEDLE valves."""
        v = Valve("V", ValveType.BALL, Cv_si=0.01)
        v.open()
        v.set_position(0.3)    # should be silently ignored
        assert v.state == ValveState.OPEN
        assert v.position == pytest.approx(1.0)

    def test_state_tracks_position(self):
        """Needle set to 0 → CLOSED state; >0 → OPEN state."""
        v = Valve("V", ValveType.NEEDLE, Cv_si=0.06)
        v.set_position(0.5)
        assert v.state == ValveState.OPEN
        v.set_position(0.0)
        assert v.state == ValveState.CLOSED


# ------------------------------------------------------------------ #
#  Fault state
# ------------------------------------------------------------------ #

class TestFaultedValve:
    def test_fault_ignores_open(self):
        v = Valve("V", ValveType.BALL, Cv_si=0.01)
        v.inject_fault()
        v.open()
        assert v.state == ValveState.FAULT

    def test_fault_ignores_close(self):
        v = _open_ball()
        v.inject_fault()
        v.close()
        # Stuck open: state should still show FAULT (close was ignored)
        assert v.state == ValveState.FAULT

    def test_fault_valve_returns_zero_flow(self):
        v = _open_ball()
        v.inject_fault()
        assert v.flow_rate(_P_UP, _P_DOWN, _lox, _T) == pytest.approx(0.0)

    def test_clear_fault_restores_operation(self):
        v = Valve("V", ValveType.BALL, Cv_si=0.01)
        v.inject_fault()
        v.clear_fault()
        v.open()
        assert v.flow_rate(_P_UP, _P_DOWN, _lox, _T) > 0.0
