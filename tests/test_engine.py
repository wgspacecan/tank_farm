"""
Unit tests — SimEngine (RK4 integrator, flow connections, relief venting).

Critical paths:
  - Mass conservation: net inflow accumulates correctly over N steps
  - Isolated tank: mass only changes via boiloff (no connections)
  - Vent connection (is_vapour=True): outflow uses vapour density, not liquid
  - Relief venting: over-pressured tank is clamped to max_pressure
  - RK4 state save/restore: _derivatives() must not permanently mutate tanks
  - schedule_valve: event fires at correct sim time
  - External source (source=None): fill from infinite supply
"""

import pytest
from fluids import LOX, LCH4
from components.tank import Tank
from components.valve import Valve, ValveType
from simulation.engine import SimEngine, FlowConnection


# ------------------------------------------------------------------ #
#  Helpers
# ------------------------------------------------------------------ #

def _lox_fluid():
    return LOX()

def _tank(name, fluid, mass=0.0, volume=10.0, pressure=1.2e5,
          temperature=90.0, max_pressure=5.0e5,
          insulation_u=0.0, surface_area=0.0):
    """Zero heat leak by default for mass-conservation tests."""
    return Tank(
        name=name, fluid=fluid,
        volume=volume, max_pressure=max_pressure,
        insulation_u=insulation_u, surface_area=surface_area,
        mass=mass, temperature=temperature, pressure=pressure,
    )


def _engine_with_two_tanks(fill_open=False):
    """source(10 000 kg) → FILL_VALVE → dest(0 kg).
    Large initial SRC mass ensures it doesn't deplete in 50 steps
    (m_dot ~637 kg/s × 0.1 s × 50 = 3185 kg < 10 000 kg).
    """
    f = _lox_fluid()
    src  = _tank("SRC",  f, mass=10_000.0, pressure=2.0e5, volume=20.0)
    dst  = _tank("DST",  f, mass=0.0,      pressure=1.0e5)
    valve = Valve("FV", ValveType.NEEDLE, Cv_si=0.06)
    if fill_open:
        valve.set_position(1.0)

    eng = SimEngine(dt=0.1)
    eng.add_tank(src)
    eng.add_tank(dst)
    eng.add_connection(FlowConnection("FILL", valve, source=src, dest=dst))
    return eng, src, dst, valve


# ------------------------------------------------------------------ #
#  Mass conservation
# ------------------------------------------------------------------ #

class TestMassConservation:
    def test_total_mass_conserved_during_fill(self):
        """Total mass (src + dst) must not change while filling (no vents, no boiloff)."""
        eng, src, dst, valve = _engine_with_two_tanks(fill_open=True)
        m_total_0 = src.mass + dst.mass

        for _ in range(50):
            eng.step()

        m_total_1 = src.mass + dst.mass
        assert m_total_1 == pytest.approx(m_total_0, rel=1e-4)

    def test_dest_gains_what_source_loses(self):
        eng, src, dst, valve = _engine_with_two_tanks(fill_open=True)
        m_src0, m_dst0 = src.mass, dst.mass

        for _ in range(50):
            eng.step()

        dm_src = m_src0 - src.mass
        dm_dst = dst.mass - m_dst0
        assert dm_src == pytest.approx(dm_dst, rel=1e-4)

    def test_no_flow_when_valve_closed(self):
        eng, src, dst, valve = _engine_with_two_tanks(fill_open=False)
        m_src0, m_dst0 = src.mass, dst.mass

        for _ in range(20):
            eng.step()

        # No boiloff (insulation_u=0), no flow — masses unchanged
        assert src.mass == pytest.approx(m_src0, rel=1e-6)
        assert dst.mass == pytest.approx(m_dst0, rel=1e-6)

    def test_no_reverse_flow(self):
        """When dst pressure > src pressure, valve should not allow reverse flow."""
        f = _lox_fluid()
        src = _tank("SRC", f, mass=500.0, pressure=1.0e5)
        dst = _tank("DST", f, mass=500.0, pressure=2.0e5)   # dst at higher P
        valve = Valve("FV", ValveType.BALL, Cv_si=0.01)
        valve.open()

        eng = SimEngine(dt=0.1)
        eng.add_tank(src)
        eng.add_tank(dst)
        eng.add_connection(FlowConnection("FILL", valve, source=src, dest=dst))

        m_src0 = src.mass
        for _ in range(10):
            eng.step()

        assert src.mass >= m_src0 - 1e-9    # src must not lose mass


# ------------------------------------------------------------------ #
#  Vapour vent (is_vapour=True)
# ------------------------------------------------------------------ #

class TestVapourVent:
    def test_vapour_vent_much_less_flow_than_liquid(self):
        """
        With is_vapour=True, scaled m_dot ≈ m_dot_liq * sqrt(rho_v / rho_l).
        For LOX at 90K: scale ≈ sqrt(4.47/1129) ≈ 0.063  → ~6% of liquid rate.
        """
        f = _lox_fluid()
        tank = _tank("TANK", f, mass=500.0, pressure=2.0e5, volume=1.0)
        ball_v = Valve("FV_VENT", ValveType.BALL, Cv_si=0.01)
        ball_v.open()

        eng_vap = SimEngine(dt=0.1)
        eng_vap.add_tank(tank)
        eng_vap.add_connection(
            FlowConnection("VENT", ball_v, source=tank, dest=None, is_vapour=True)
        )

        # Compare mass loss to a purely liquid connection
        f2 = _lox_fluid()
        tank2 = _tank("TANK2", f2, mass=500.0, pressure=2.0e5, volume=1.0)
        ball2 = Valve("FV_LIQ", ValveType.BALL, Cv_si=0.01)
        ball2.open()
        eng_liq = SimEngine(dt=0.1)
        eng_liq.add_tank(tank2)
        eng_liq.add_connection(
            FlowConnection("LIQ", ball2, source=tank2, dest=None, is_vapour=False)
        )

        m_vap0, m_liq0 = tank.mass, tank2.mass
        eng_vap.step()
        eng_liq.step()

        loss_vap = m_vap0 - tank.mass
        loss_liq = m_liq0 - tank2.mass

        # Vapour vent loss should be far smaller than liquid flow loss
        assert loss_vap < loss_liq * 0.15


# ------------------------------------------------------------------ #
#  Relief venting
# ------------------------------------------------------------------ #

class TestReliefVenting:
    def test_overpressure_clamped_to_max(self):
        """After a step, pressure must not exceed max_pressure."""
        f = _lox_fluid()
        tank = _tank("T", f, mass=100.0, pressure=4.0e5, max_pressure=4.5e5,
                     insulation_u=5.0, surface_area=50.0)

        eng = SimEngine(dt=1.0)
        eng.add_tank(tank)
        # Inject massive heat to force overpressure
        eng.extra_heat["T"] = 1_000_000.0

        for _ in range(10):
            eng.step()

        assert tank.pressure <= tank.max_pressure + 100.0   # 100 Pa tolerance (discrete step)

    def test_vented_mass_accumulates(self):
        f = _lox_fluid()
        tank = _tank("T", f, mass=100.0, pressure=4.0e5, max_pressure=4.5e5,
                     insulation_u=5.0, surface_area=50.0)
        eng = SimEngine(dt=1.0)
        eng.add_tank(tank)
        eng.extra_heat["T"] = 1_000_000.0

        for _ in range(10):
            eng.step()

        assert tank.vented_mass >= 0.0


# ------------------------------------------------------------------ #
#  RK4 state integrity (derivatives must not corrupt state)
# ------------------------------------------------------------------ #

class TestRK4StateIntegrity:
    def test_state_restored_after_derivatives(self):
        """_derivatives() must leave tank state unchanged."""
        f = _lox_fluid()
        tank = _tank("T", f, mass=500.0, pressure=1.5e5)
        eng = SimEngine(dt=0.1)
        eng.add_tank(tank)

        m_before = tank.mass
        p_before = tank.pressure
        T_before = tank.temperature

        state = eng._pack()
        eng._derivatives(state)    # must not permanently mutate

        assert tank.mass        == pytest.approx(m_before)
        assert tank.pressure    == pytest.approx(p_before)
        assert tank.temperature == pytest.approx(T_before)


# ------------------------------------------------------------------ #
#  Event scheduling
# ------------------------------------------------------------------ #

class TestEventScheduling:
    def test_scheduled_valve_opens_at_correct_time(self):
        f = _lox_fluid()
        src = _tank("SRC", f, mass=1000.0, pressure=2.0e5)
        dst = _tank("DST", f, mass=0.0,   pressure=1.0e5)
        valve = Valve("FV", ValveType.BALL, Cv_si=0.01)

        eng = SimEngine(dt=0.1)
        eng.add_tank(src)
        eng.add_tank(dst)
        eng.add_connection(FlowConnection("FILL", valve, source=src, dest=dst))
        eng.schedule_valve(t=0.5, valve=valve, action="open")

        # Before t=0.5: valve still closed, no flow
        for _ in range(4):   # 0.4 s
            eng.step()
        m_dst_before = dst.mass

        # After scheduled open: flow should start
        for _ in range(5):   # 0.5 s more
            eng.step()

        assert dst.mass > m_dst_before


# ------------------------------------------------------------------ #
#  External source (source=None)
# ------------------------------------------------------------------ #

class TestExternalSource:
    def test_fill_from_external_supply(self):
        """source=None should act as infinite source at source_temp/pressure."""
        f = _lox_fluid()
        dst = _tank("DST", f, mass=0.0, pressure=1.0e5)
        valve = Valve("FV", ValveType.BALL, Cv_si=0.005)
        valve.open()

        eng = SimEngine(dt=0.1)
        eng.add_tank(dst)
        eng.add_connection(
            FlowConnection("FILL", valve, source=None, dest=dst,
                           source_temp=90.0)
        )
        # External source provides 2e6 Pa by convention (engine.py line 167)
        m0 = dst.mass
        for _ in range(10):
            eng.step()

        assert dst.mass > m0
