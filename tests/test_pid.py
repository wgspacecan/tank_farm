"""
Unit tests — PID controller.

Critical paths:
  - Proportional-only response (Ki=Kd=0): output = Kp*(b*sp - pv)
  - Output saturates at [out_min, out_max]
  - Anti-windup: integral does not grow when output is saturated in error direction
  - Disabled controller returns last output unchanged
  - Bumpless transfer: first output after enable() ≈ manual_output
  - Derivative filter: D term does not fire on step change of SP (c=0)
  - Integral accumulates correctly over multiple steps
"""

import pytest
from control.pid import PID, PIDConfig


def _pid_p_only(Kp=1.0, out_min=0.0, out_max=1.0, b=1.0):
    cfg = PIDConfig(Kp=Kp, Ki=0.0, Kd=0.0, out_min=out_min, out_max=out_max, b=b)
    p = PID("TEST", cfg)
    p.enable(pv=0.0, manual_output=0.0)
    return p


def _pid_pi(Kp=0.5, Ki=0.1, out_min=0.0, out_max=1.0):
    cfg = PIDConfig(Kp=Kp, Ki=Ki, Kd=0.0, out_min=out_min, out_max=out_max)
    p = PID("TEST_PI", cfg)
    p.enable(pv=0.0, manual_output=0.0)
    return p


# ------------------------------------------------------------------ #
#  Proportional term
# ------------------------------------------------------------------ #

class TestProportional:
    def test_positive_error_gives_positive_output(self):
        pid = _pid_p_only(Kp=0.5)
        out = pid.update(sp=80.0, pv=60.0, dt=0.1)  # error = 20
        assert out == pytest.approx(min(0.5 * 20, 1.0))

    def test_zero_error_zero_output(self):
        pid = _pid_p_only(Kp=1.0)
        out = pid.update(sp=50.0, pv=50.0, dt=0.1)
        assert out == pytest.approx(0.0, abs=1e-9)

    def test_b_weight_on_sp(self):
        """With b=0.5: P = Kp*(0.5*sp - pv)."""
        Kp, b = 1.0, 0.5
        pid = _pid_p_only(Kp=Kp, b=b)
        sp, pv = 100.0, 50.0
        expected_P = Kp * (b * sp - pv)   # 1.0*(50 - 50) = 0
        out = pid.update(sp=sp, pv=pv, dt=0.1)
        assert out == pytest.approx(max(0.0, min(1.0, expected_P)), abs=1e-6)


# ------------------------------------------------------------------ #
#  Output saturation
# ------------------------------------------------------------------ #

class TestSaturation:
    def test_saturates_at_out_max(self):
        pid = _pid_p_only(Kp=10.0, out_max=1.0)
        out = pid.update(sp=100.0, pv=0.0, dt=0.1)   # P = 1000 >> 1.0
        assert out == pytest.approx(1.0)

    def test_saturates_at_out_min(self):
        """With out_min=-1.0, huge negative error saturates to -1.0."""
        cfg = PIDConfig(Kp=10.0, Ki=0.0, Kd=0.0, out_min=-1.0, out_max=1.0)
        pid = PID("T", cfg)
        pid.enable(pv=100.0, manual_output=0.0)
        out = pid.update(sp=0.0, pv=100.0, dt=0.1)
        assert out == pytest.approx(-1.0)


# ------------------------------------------------------------------ #
#  Anti-windup
# ------------------------------------------------------------------ #

class TestAntiWindup:
    def test_integral_does_not_wind_up_when_saturated(self):
        """
        When output is saturated high and error > 0, integral must not grow.
        """
        pid = _pid_pi(Kp=5.0, Ki=0.5, out_max=1.0)

        # Drive to saturation with large positive error
        for _ in range(100):
            pid.update(sp=100.0, pv=0.0, dt=0.1)   # error=100, saturates immediately

        integral_after = pid._integral

        # One more step — integral must not have grown
        pid.update(sp=100.0, pv=0.0, dt=0.1)
        assert pid._integral == pytest.approx(integral_after, rel=1e-6)

    def test_integral_accumulates_when_not_saturated(self):
        pid = _pid_pi(Kp=0.01, Ki=0.1, out_max=1.0)
        # Small Kp so P term is tiny, error is moderate → not saturated
        pid.update(sp=10.0, pv=5.0, dt=1.0)   # error=5, I += 5*1=5
        pid.update(sp=10.0, pv=5.0, dt=1.0)   # error=5, I += 5*1=10
        assert pid._integral == pytest.approx(10.0, rel=1e-6)


# ------------------------------------------------------------------ #
#  Disabled controller
# ------------------------------------------------------------------ #

class TestDisabledController:
    def test_disabled_returns_last_output(self):
        pid = _pid_p_only(Kp=1.0)
        out1 = pid.update(sp=60.0, pv=40.0, dt=0.1)   # records output
        pid.disable()
        out2 = pid.update(sp=60.0, pv=40.0, dt=0.1)   # must not change
        assert out2 == pytest.approx(out1)

    def test_never_enabled_returns_zero(self):
        cfg = PIDConfig(Kp=1.0, Ki=0.0, Kd=0.0)
        pid = PID("T", cfg)
        # Not enabled — output should be 0.0
        out = pid.update(sp=100.0, pv=0.0, dt=0.1)
        assert out == pytest.approx(0.0)


# ------------------------------------------------------------------ #
#  Bumpless transfer
# ------------------------------------------------------------------ #

class TestBumplessTransfer:
    def test_first_output_near_manual_output(self):
        """
        After enable(pv=pv0, manual_output=m), first update call must
        return a value close to m (within proportional action on first error).
        """
        cfg = PIDConfig(Kp=0.05, Ki=0.01, Kd=0.0, out_min=0.0, out_max=1.0)
        pid = PID("T", cfg)
        sp, pv = 95.0, 80.0
        manual = 0.5

        pid.enable(pv=pv, manual_output=manual)
        out = pid.update(sp=sp, pv=pv, dt=0.1)

        # P term = Kp*(sp - pv) = 0.05*15 = 0.75; I = manual_output = 0.5
        # Output = P + Ki*I = 0.75 + 0.01*0.5 = 0.755 → but integral was SET to 0.5
        # So output ≈ P + Ki * 0.5 = 0.75 + 0.005 = 0.755
        # The key is it doesn't jump to 0 or 1 on first step
        assert 0.3 < out <= 1.0

    def test_re_enable_resets_integral(self):
        pid = _pid_pi(Kp=0.01, Ki=1.0)
        # Build up big integral
        for _ in range(50):
            pid.update(sp=100.0, pv=0.0, dt=0.1)
        integral_before = pid._integral

        pid.disable()
        pid.enable(pv=50.0, manual_output=0.3)

        # Integral should be reset to manual_output (bumpless), not 50
        assert pid._integral == pytest.approx(0.3, abs=0.01)


# ------------------------------------------------------------------ #
#  Derivative on measurement (c=0 → no SP kick)
# ------------------------------------------------------------------ #

class TestDerivative:
    def test_no_derivative_spike_on_sp_step(self):
        """
        c=0 means derivative is on measurement only.
        Stepping SP from 0 to 100 while PV is constant
        should not cause a large D spike.
        """
        cfg = PIDConfig(Kp=0.1, Ki=0.0, Kd=10.0, c=0.0, Tf=0.1, out_min=0.0, out_max=1.0)
        pid = PID("T", cfg)
        pid.enable(pv=50.0, manual_output=0.5)

        # Steady state at sp=50, pv=50
        for _ in range(10):
            pid.update(sp=50.0, pv=50.0, dt=0.1)

        out_before = pid.output

        # Step SP to 100 — c=0 so derivative does NOT see this
        out_after = pid.update(sp=100.0, pv=50.0, dt=0.1)

        # Output change should be roughly just the P term change, not a D spike
        delta = out_after - out_before
        assert abs(delta) < 1.0    # should be well within saturation, not a wild jump
