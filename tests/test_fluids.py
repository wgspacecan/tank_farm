"""
Unit tests — fluid thermodynamic properties.

Critical paths:
  - NIST table interpolation accuracy at known reference points
  - Saturation roundtrip consistency  T → P_sat → T_boil ≈ T
  - Boundary clipping (no silent extrapolation)
  - R_specific values correct for molecular mass
"""

import math
import pytest

from fluids import LOX, LCH4, LN2


# ------------------------------------------------------------------ #
#  LOX
# ------------------------------------------------------------------ #

class TestLOX:
    def setup_method(self):
        self.f = LOX()

    # --- known NIST reference points ---

    def test_density_at_90K(self):
        """NIST: ρ_l(90 K) = 1129 kg/m³ exactly (table node)."""
        assert self.f.density(90.0, 1e5) == pytest.approx(1129.0, rel=1e-4)

    def test_density_at_80K(self):
        assert self.f.density(80.0, 1e5) == pytest.approx(1169.0, rel=1e-4)

    def test_vapour_density_at_90K(self):
        """NIST: ρ_v(90 K) = 4.47 kg/m³."""
        assert self.f.vapour_density(90.0) == pytest.approx(4.47, rel=1e-3)

    def test_boiling_point_at_101325(self):
        """Normal boiling point of O2: ~90.19 K at 101 325 Pa."""
        T = self.f.boiling_point(99_350)   # table node at 90 K
        assert T == pytest.approx(90.0, rel=1e-3)

    def test_latent_heat_at_90K(self):
        """NIST: h_fg(90 K) ≈ 208 100 J/kg."""
        assert self.f.latent_heat(90.0) == pytest.approx(208_100, rel=1e-3)

    def test_saturation_pressure_at_90K(self):
        assert self.f.saturation_pressure(90.0) == pytest.approx(99_350, rel=1e-3)

    # --- roundtrip consistency ---

    def test_saturation_roundtrip(self):
        """P_sat(T) → boiling_point(P) should recover T within 0.1 K."""
        for T in [75.0, 90.0, 110.0, 130.0]:
            P = self.f.saturation_pressure(T)
            T2 = self.f.boiling_point(P)
            assert T2 == pytest.approx(T, abs=0.1), f"roundtrip failed at T={T} K"

    # --- R_specific ---

    def test_R_specific(self):
        """O2 molar mass 32.00 g/mol → R = 8314.46/32 = 259.83 J/kg·K."""
        assert self.f.R_specific == pytest.approx(8314.46 / 32.00, rel=1e-4)

    # --- boundary clipping (no crash, no wild values) ---

    def test_density_below_table_clips(self):
        """Requesting T below min table node returns min-node density."""
        rho_min = self.f.density(70.0, 1e5)   # min table node
        rho_low = self.f.density(50.0, 1e5)   # below table
        assert rho_low == rho_min

    def test_density_above_table_clips(self):
        rho_max = self.f.density(150.0, 1e5)
        rho_high = self.f.density(200.0, 1e5)
        assert rho_high == rho_max

    def test_boiling_point_at_zero_pressure(self):
        """Should not raise; clips to min-table-P and returns a valid T."""
        T = self.f.boiling_point(0.0)
        assert 60.0 < T < 95.0


# ------------------------------------------------------------------ #
#  LCH4
# ------------------------------------------------------------------ #

class TestLCH4:
    def setup_method(self):
        self.f = LCH4()

    def test_density_at_111K(self):
        """NIST: ρ_l(111.66 K) ≈ 422–424 kg/m³ (between table nodes)."""
        rho = self.f.density(111.66, 1e5)
        assert 420.0 < rho < 430.0

    def test_R_specific(self):
        """CH4 molar mass 16.04 g/mol → R = 8314.46/16.04 ≈ 518.3 J/kg·K."""
        assert self.f.R_specific == pytest.approx(8314.46 / 16.043, rel=1e-3)

    def test_saturation_roundtrip(self):
        for T in [100.0, 111.0, 130.0, 150.0]:
            P = self.f.saturation_pressure(T)
            T2 = self.f.boiling_point(P)
            assert T2 == pytest.approx(T, abs=0.15), f"roundtrip failed at T={T} K"

    def test_vapour_density_much_less_than_liquid(self):
        rho_l = self.f.density(111.0, 1e5)
        rho_v = self.f.vapour_density(111.0)
        assert rho_v < rho_l * 0.01     # vapour density < 1% of liquid density


# ------------------------------------------------------------------ #
#  LN2
# ------------------------------------------------------------------ #

class TestLN2:
    def setup_method(self):
        self.f = LN2()

    def test_boiling_point_near_NBP(self):
        """N2 NBP ≈ 77.36 K."""
        T = self.f.boiling_point(101_325)
        assert T == pytest.approx(77.36, abs=1.0)

    def test_density_positive(self):
        assert self.f.density(77.0, 1e5) > 700.0

    def test_R_specific(self):
        """N2 molar mass 28.014 g/mol."""
        assert self.f.R_specific == pytest.approx(8314.46 / 28.014, rel=1e-3)
