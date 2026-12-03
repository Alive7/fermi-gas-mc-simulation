"""Two-body scattering: every potential's effective-range parameters against
closed forms, published values and each other's independent numerics.

Conventions (hbar = m = 1, relative motion H = -lap + V):
  s wave  k cot delta_0 = -1/a + r_e k^2/2
  p wave  k^3 cot delta_1 = -1/v - k^2/(2R)      (HS: v = Rs^3/3, R = 5 Rs/18)
"""
import numpy as np
import pytest

import qmc_balanced_fermi_gas as bal
import qmc_polarized_fermi_gas as core


def soft_sphere(K0, Rs=1.0):
    return lambda r: np.where(np.asarray(r) < Rs, K0**2 / Rs**2, 0.0)


# ---- soft sphere: closed forms -----------------------------------------------

@pytest.mark.parametrize("K0", [0.3, 1.0, 2.5, 7.0])
def test_soft_sphere_volume_closed_form(K0):
    """v/Rs^3 = 1/3 - coth K0/K0 + 1/K0^2 (and it scales as Rs^3)."""
    expect = 1 / 3 - 1 / (np.tanh(K0) * K0) + 1 / K0**2
    assert core.v_exact(K0) == pytest.approx(expect, rel=1e-12)
    assert core.v_exact(K0, 2.0) == pytest.approx(8 * expect, rel=1e-12)


@pytest.mark.parametrize("K0", [0.5, 1.5, 4.0])
def test_soft_sphere_s_wave_closed_form(K0):
    """a_s = Rs (1 - tanh K0/K0); r_s from Eq. A6; both against integration."""
    a, r_s = core.soft_sphere_s_wave(K0)
    assert a == pytest.approx(1 - np.tanh(K0) / K0, rel=1e-12)
    a_num, re_num = core.s_wave_scattering(soft_sphere(K0), 3.0, 0.2)
    assert a_num == pytest.approx(a, rel=1e-8)
    assert re_num == pytest.approx(r_s, rel=1e-5, abs=1e-8)


def test_soft_sphere_hard_sphere_limits():
    """K0 -> infinity: v -> Rs^3/3, R -> 5 Rs/18, a_s -> Rs, r_s -> 2 Rs/3,
    each approached as 1 - O(1/K0)."""
    for K0 in (100.0, 300.0):
        assert abs(3 * core.v_exact(K0) - 1) < 4 / K0
        assert abs(core.R_via_residual(K0) / (5 / 18) - 1) < 2 / K0
        a, r_s = core.soft_sphere_s_wave(K0)
        assert abs(a - 1) < 2 / K0 and abs(r_s / (2 / 3) - 1) < 4 / K0


@pytest.mark.parametrize("K0", [0.02, 0.1])
def test_soft_sphere_weak_limits(K0):
    """K0 -> 0: v -> K0^2/45 and R -> 7 K0^2/90 (Born)."""
    v, R = core.p_wave_effective_range(soft_sphere(K0), 3.0, 0.2)
    assert v == pytest.approx(K0**2 / 45, rel=K0**2)
    assert R == pytest.approx(7 * K0**2 / 90, rel=K0**2)
    assert core.v_exact(K0) == pytest.approx(v, rel=1e-6)


@pytest.mark.parametrize("K0", [0.5, 1.0, 2.5, 10.0])
def test_soft_sphere_effective_range_two_methods(K0):
    """R from the phase-shift residual and from the exact k^2 expansion."""
    v, R = core.p_wave_effective_range(soft_sphere(K0), 3.0, 0.2)
    assert v == pytest.approx(core.v_exact(K0), rel=1e-8)
    assert core.R_via_residual(K0) == pytest.approx(R, rel=1e-4)


def test_soft_sphere_effective_range_residual_at_weak_coupling():
    K0 = 0.05
    R = core.p_wave_effective_range(soft_sphere(K0), 3.0, 0.2)[1]
    assert core.R_via_residual(K0) == pytest.approx(R, rel=1e-3)


def test_soft_sphere_phase_shift_low_energy():
    """tan delta_1 -> -v q^3 at low q, closed form and integrated alike."""
    K0, q = 2.0, 1e-3
    v = core.v_exact(K0)
    assert core.tan_delta1(q, K0, 1.0) == pytest.approx(-v * q**3, rel=1e-4)
    assert np.tan(core.p_wave_phase_shift(soft_sphere(K0), q, 3.0, 0.2)) == pytest.approx(
        -v * q**3, rel=1e-4)


# ---- the named potentials ----------------------------------------------------

def test_presets():
    """HS, SS12, SS24 and SS<n> carry v = Rs^3/n and their own R."""
    K0, v, R = core.resolve_potential("HS")
    assert K0 is None and v == pytest.approx(1 / 3) and R == pytest.approx(5 / 18)
    for name, n in (("SS12", 12), ("SS24", 24), ("SS40", 40)):
        K0, v, R = core.resolve_potential(name)
        assert v == pytest.approx(1 / n, rel=1e-12)
        assert core.v_exact(K0) == pytest.approx(v, rel=1e-10)
        assert R == pytest.approx(core.R_via_residual(K0), rel=1e-12)
    K0, v, R = core.resolve_potential("SS12", Rs=0.5)
    assert v == pytest.approx(0.5**3 / 12, rel=1e-10)
    assert core.resolve_potential(2.0)[1] == pytest.approx(core.v_exact(2.0))
    assert core.resolve_potential({"K0": 2.0})[1] == pytest.approx(core.v_exact(2.0))
    with pytest.raises(ValueError):
        core.resolve_potential("SS2")


def test_pwave_parameters_any_object():
    """pwave_parameters reads a preset or a potential object alike."""
    assert core.pwave_parameters("HS") == pytest.approx((1 / 3, 5 / 18))
    P = core.PoschlTellerPotential(0.8, 1.2)
    assert core.pwave_parameters(P) == (P.pwave_scattering_volume(), P.pwave_effective_range())


# ---- Poschl-Teller -----------------------------------------------------------

@pytest.mark.parametrize("v0", [0.3, 0.8, 1.5, 2.2])
def test_poschl_teller_scattering_length(v0):
    """Closed-form mu a = (pi/2) cot(pi lambda/2) + psi(lambda) + gamma_E against
    integration of the zero-energy equation."""
    P = core.PoschlTellerPotential(v0, 1.3)
    a_num, _ = core.s_wave_scattering(P.V, 40 / 1.3, 1 / 1.3)
    assert P.scattering_length() == pytest.approx(a_num, rel=1e-9)
    assert (P.scattering_length() < 0) == (v0 < 1)


def test_poschl_teller_unitarity():
    """v0 = 1: 1/a = 0 and r_e = 2/mu exactly."""
    for mu in (0.7, 2.0):
        P = core.PoschlTellerPotential.unitary(mu)
        assert np.isinf(P.scattering_length())
        assert P.effective_range() == pytest.approx(2 / mu, rel=1e-9)


def test_poschl_teller_bound_state():
    """E = -mu^2 (lambda - 2)^2 for v0 > 1, against a radial finite-difference
    diagonalization; no bound state for v0 <= 1."""
    from scipy.linalg import eigh_tridiagonal
    P = core.PoschlTellerPotential(1.8, 1.0)
    h = 0.002
    r = np.arange(1, 20000) * h
    E = eigh_tridiagonal(2 / h**2 + P.V(r), -np.ones(len(r) - 1) / h**2, eigvals_only=True,
                         select="i", select_range=(0, 0))[0]
    assert P.bound_state_energy() == pytest.approx(E, rel=1e-5)
    assert core.PoschlTellerPotential(0.9, 1.0).bound_state_energy() == 0.0


def test_poschl_teller_constructors():
    """from_scattering_length and from_a_and_re return what they were asked."""
    P = core.PoschlTellerPotential.from_scattering_length(-3.0, 1.5)
    assert P.scattering_length() == pytest.approx(-3.0, rel=1e-10) and P.mu == 1.5
    P = core.PoschlTellerPotential.from_scattering_length(3.0, 1.0)
    assert P.scattering_length() == pytest.approx(3.0, rel=1e-10)
    P = core.PoschlTellerPotential.from_a_and_re(-18.5, 2.7)
    assert P.scattering_length() == pytest.approx(-18.5, rel=1e-9)
    assert P.effective_range() == pytest.approx(2.7, rel=1e-8)
    P = core.PoschlTellerPotential.from_a_and_re(4.0, 1.0)
    assert P.scattering_length() == pytest.approx(4.0, rel=1e-9) and P.v0 > 1


def test_poschl_teller_pwave_is_attractive():
    """An attractive well attracts in the p wave too: v < 0; tan delta_1 -> -v q^3."""
    P = core.PoschlTellerPotential(0.8, 1.0)
    v = P.pwave_scattering_volume()
    assert v < 0
    q = 1e-3
    assert np.tan(core.p_wave_phase_shift(P.V, q, 40.0, 1.0)) == pytest.approx(-v * q**3, rel=1e-4)


# ---- the BCS models -----------------------------------------------------------

def test_neutron_model_matches_its_label():
    """The 'neutron' Poschl-Teller well: kF a is the label and r_e/a is
    [GC10]'s 2.7/(-18.5) at every density."""
    for kFa in (-1.0, -5.0):
        P = bal.bcs_potential(kFa, model="neutron")
        assert P.scattering_length() == pytest.approx(kFa, rel=1e-8)
        assert P.effective_range() / P.scattering_length() == pytest.approx(2.7 / -18.5, rel=1e-7)


def test_cold_atom_model():
    """'cold-atom': range fixed by mu r0, kF a the label, either side."""
    for kFa in (-2.5, 2.0, np.inf):
        P = bal.bcs_potential(kFa, model="cold-atom", mu_r0=24.0)
        a = P.scattering_length()
        assert (np.isinf(a) if np.isinf(kFa) else a == pytest.approx(kFa, rel=1e-8))
        assert P.mu * (9 * np.pi / 4) ** (1 / 3) == pytest.approx(24.0, rel=1e-12)


def test_fixed_re_family():
    P = bal.bcs_potential(np.inf, model="fixed-re", kF_re=0.3)
    assert P.effective_range() == pytest.approx(0.3, rel=1e-8)
    P = bal.bcs_potential(-2.0, model="fixed-re", kF_re=0.3)
    assert P.scattering_length() == pytest.approx(-2.0, rel=1e-8)
    assert P.effective_range() == pytest.approx(0.3, rel=1e-7)


def test_hard_sphere_ere_parameters():
    """The balanced HS gas: a = Rs, r_e = 2 Rs/3, v = Rs^3/3 where the sphere acts."""
    p = bal.hs_ere_parameters(0.6, include_same_species=False)
    assert p["kF_a"] == 0.6 and p["kF_re"] == pytest.approx(0.4)
    assert p["kF3_v_opp"] == pytest.approx(0.072) and p["kF3_v_same"] == 0


@pytest.mark.slow
def test_av18_1s0_published_values():
    """AV18 1S0 nn: a = -18.487 fm, r_e = 2.840 fm (Wiringa, Stoks & Schiavilla 1995)."""
    A = core.ArgonnePotential("av18_1s0")
    assert A.scattering_length() == pytest.approx(-18.487, abs=2e-3)
    assert A.effective_range() == pytest.approx(2.840, abs=2e-3)


@pytest.mark.slow
def test_av4p_triplet_pwave():
    """AV4' triplet (odd L): repulsive in the p wave at low energy, v = +0.2251 fm^3."""
    A = core.ArgonnePotential("av4_triplet")
    assert A.pwave_scattering_volume() == pytest.approx(0.2251, abs=2e-4)
