"""
Unit tests — Tank physics.

Critical paths:
  - heat_leak() = U * A * (T_amb - T_fluid)
  - boiloff_rate() = Q / h_fg, zero when Q <= 0
  - fill_level() = min(m / (rho * V), 1.0), capped at 1.0
  - ullage_volume() = max(V - liquid_volume, 0)
  - is_overpressure flag
"""

import pytest
from fluids import LOX, LCH4
from components.tank import Tank


def _lox_tank(**overrides) -> Tank:
    defaults = dict(
        name="TEST_LOX",
        fluid=LOX(),
        volume=10.0,          # m³
        max_pressure=4.5e5,   # Pa
        insulation_u=1.0,     # W/m²K
        surface_area=20.0,    # m²
        mass=1000.0,          # kg  (→ ~0.88 m³ liquid, 88% fill)
        temperature=90.0,     # K
        pressure=1.2e5,       # Pa
    )
    defaults.update(overrides)
    return Tank(**defaults)


# ------------------------------------------------------------------ #
#  Heat leak
# ------------------------------------------------------------------ #

class TestHeatLeak:
    def test_formula(self):
        """Q = U * A * (T_amb - T_fluid)."""
        tank = _lox_tank(insulation_u=2.0, surface_area=10.0,
                         temperature=90.0, ambiant_temp=300.0)
        expected = 2.0 * 10.0 * (300.0 - 90.0)   # 4200 W
        assert tank.heat_leak() == pytest.approx(expected)

    def test_zero_delta_T(self):
        """No heat leak when fluid equals ambient."""
        tank = _lox_tank(temperature=300.0, ambiant_temp=300.0)
        assert tank.heat_leak() == pytest.approx(0.0)

    def test_negative_when_fluid_warmer(self):
        """Returns negative heat (cooling) if fluid somehow warmer than ambient."""
        tank = _lox_tank(temperature=310.0, ambiant_temp=300.0)
        assert tank.heat_leak() < 0.0


# ------------------------------------------------------------------ #
#  Boiloff rate
# ------------------------------------------------------------------ #

class TestBoiloffRate:
    def test_proportional_to_heat(self):
        """m_boiloff = Q / h_fg."""
        tank = _lox_tank(temperature=90.0)
        h_fg = tank.fluid.latent_heat(90.0)   # ≈ 208 100 J/kg
        Q = 1000.0    # W
        expected = Q / h_fg
        assert tank.boiloff_rate(Q) == pytest.approx(expected, rel=1e-6)

    def test_zero_when_no_heat(self):
        tank = _lox_tank()
        assert tank.boiloff_rate(0.0) == 0.0

    def test_zero_when_negative_heat(self):
        """Condensation not modelled — returns 0."""
        tank = _lox_tank()
        assert tank.boiloff_rate(-500.0) == 0.0


# ------------------------------------------------------------------ #
#  Fill level and derived geometry
# ------------------------------------------------------------------ #

class TestFillLevel:
    def test_fill_level_approximate(self):
        """1000 kg in 10 m³, LOX density ~1129 kg/m³ → ~0.0886 m³ / 10 m³ ≈ 8.86%."""
        tank = _lox_tank(mass=1000.0, volume=10.0)
        rho = tank.fluid.density(90.0, 1.2e5)
        expected_fill = (1000.0 / rho) / 10.0
        assert tank.fill_level == pytest.approx(expected_fill, rel=1e-4)

    def test_fill_level_capped_at_one(self):
        """Over-filling must not report > 100%."""
        tank = _lox_tank(mass=200_000.0, volume=10.0)   # absurdly heavy
        assert tank.fill_level == pytest.approx(1.0)

    def test_ullage_volume_complement(self):
        """ullage_volume = volume - liquid_volume."""
        tank = _lox_tank(mass=1000.0, volume=10.0)
        assert tank.ullage_volume == pytest.approx(10.0 - tank.liquid_volume, rel=1e-9)

    def test_ullage_volume_not_negative(self):
        """Over-filled tank: ullage_volume clamps to zero."""
        tank = _lox_tank(mass=200_000.0, volume=10.0)
        assert tank.ullage_volume == pytest.approx(0.0)

    def test_empty_tank_full_ullage(self):
        tank = _lox_tank(mass=0.0, volume=10.0)
        assert tank.fill_level == pytest.approx(0.0, abs=1e-9)
        assert tank.ullage_volume == pytest.approx(10.0, rel=1e-9)


# ------------------------------------------------------------------ #
#  Overpressure flag
# ------------------------------------------------------------------ #

class TestOverpressure:
    def test_not_overpressure_below_max(self):
        tank = _lox_tank(pressure=4.0e5, max_pressure=4.5e5)
        assert not tank.is_overpressure

    def test_overpressure_above_max(self):
        tank = _lox_tank(pressure=5.0e5, max_pressure=4.5e5)
        assert tank.is_overpressure

    def test_not_overpressure_at_max(self):
        tank = _lox_tank(pressure=4.5e5, max_pressure=4.5e5)
        assert not tank.is_overpressure


# ------------------------------------------------------------------ #
#  Integration consistency (step method)
# ------------------------------------------------------------------ #

class TestTankStep:
    def test_mass_increases_with_inflow(self):
        tank = _lox_tank(mass=1000.0)
        m0 = tank.mass
        tank.step(dt=1.0, mass_inflow=10.0, mass_outflow=0.0)
        assert tank.mass > m0

    def test_mass_decreases_with_outflow(self):
        tank = _lox_tank(mass=1000.0)
        m0 = tank.mass
        tank.step(dt=1.0, mass_inflow=0.0, mass_outflow=5.0)
        assert tank.mass < m0

    def test_mass_never_negative(self):
        """Outflow larger than available mass: clamp to zero."""
        tank = _lox_tank(mass=1.0)
        tank.step(dt=1.0, mass_inflow=0.0, mass_outflow=1000.0)
        assert tank.mass == pytest.approx(0.0)

    def test_pressure_rises_with_heat(self):
        """Extra heat → boiloff → more ullage gas → pressure rises."""
        tank = _lox_tank(mass=500.0, pressure=1.2e5)
        p0 = tank.pressure
        tank.step(dt=10.0, extra_heat=50_000.0)   # large heat pulse
        assert tank.pressure > p0

    def test_relief_clamps_pressure(self):
        """step() must clamp pressure to max_pressure on overpressure."""
        tank = _lox_tank(mass=500.0, pressure=4.0e5, max_pressure=4.5e5)
        # Inject huge heat to drive pressure above max
        for _ in range(20):
            tank.step(dt=1.0, extra_heat=500_000.0)
        assert tank.pressure <= tank.max_pressure + 1.0   # allow 1 Pa tolerance
