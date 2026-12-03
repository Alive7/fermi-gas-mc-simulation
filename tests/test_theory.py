"""The closed-form theory curves the simulations are compared with: their
published coefficients, their limits, and their agreement with one another."""
import numpy as np
import pytest

import qmc_balanced_fermi_gas as bal
import qmc_polarized_fermi_gas as core
import qmc_polarized_quasi2d_fermi_gas as slab

LEE_YANG = 10 / (9 * np.pi)
HUANG_YANG = 4 * (11 - 2 * np.log(2)) / (21 * np.pi**2)


# ---- polarized gas ---------------------------------------------------------------

def test_delta_linear():
    """Mean field of the polarized p-wave gas: Delta = 6 alpha/(5 pi)."""
    assert core.delta_linear(0.1) == pytest.approx(0.6 / (5 * np.pi), rel=1e-14)


@pytest.mark.parametrize("potential", ["HS", "SS12", "SS24"])
def test_delta_bmf_terms(potential):
    """Ding & Zhang through alpha^2, term by term."""
    v, R = core.pwave_parameters(potential)
    for a in (1e-3, 0.05, 0.3):
        expect = (6 * a / (5 * np.pi) - 9 * v ** (1 / 3) * a ** (5 / 3) / (35 * np.pi * R)
                  + (2066 - 312 * np.log(2)) / (1155 * np.pi**2) * a**2)
        assert core.delta_bmf(a, potential) == pytest.approx(expect, rel=1e-12)
    assert core.delta_bmf(1e-7, potential) / core.delta_linear(1e-7) == pytest.approx(1, abs=1e-3)


def test_delta_bmf_attractive_channel():
    """v < 0 needs alpha < 0, and the range term is kF^5 v^2/R for either sign."""
    P = core.PoschlTellerPotential(0.8, 1.0)
    v, R = core.pwave_parameters(P)
    a = 0.05 * np.sign(v)
    kF = (a / v) ** (1 / 3)
    expect = (6 * a / (5 * np.pi) - 9 * kF**5 * v**2 / (35 * np.pi * R)
              + (2066 - 312 * np.log(2)) / (1155 * np.pi**2) * a**2)
    assert core.delta_bmf(a, P) == pytest.approx(expect, rel=1e-10)
    with pytest.raises(ValueError):
        core.delta_bmf(-a, P)


# ---- balanced gas ------------------------------------------------------------

def test_wellenhofer_coefficients():
    """C = (1, 10/9pi, 4(11 - 2 ln 2)/21pi^2, 0.384, 0.001), quoted to three decimals."""
    x = np.array([1e-4, 2e-4])
    lin = (bal.eps_wellenhofer(x, jmax=1) / 0.6 - 1) / x
    assert lin == pytest.approx(LEE_YANG, abs=5e-4)
    quad = (bal.eps_wellenhofer(1.0, jmax=2) - bal.eps_wellenhofer(1.0, jmax=1)) / 0.6
    assert quad == pytest.approx(HUANG_YANG, abs=5e-4)
    assert bal.delta_wellenhofer(0.3) == pytest.approx(bal.eps_wellenhofer(0.3) - 0.6)


def test_dilute_expansion_reproduces_wellenhofer_for_hard_spheres():
    """With the HS channel parameters the general expansion is Wellenhofer's."""
    x = np.linspace(0.05, 0.6, 7)
    p = bal.hs_ere_parameters(x, include_same_species=True)
    ours = bal.eps_dilute_ere(**p)
    # the quoted C_j carry three decimals: agreement to that rounding, order by order
    rounding = 0.6 * 5e-4 * (x + x**2 + x**3 + x**4)
    assert np.all(np.abs(ours - bal.eps_wellenhofer(x)) <= rounding)
    assert bal.eps_dilute_expansion(x, 2 / 3, 1.0) == pytest.approx(ours, rel=1e-12)


def test_dilute_expansion_is_sign_agnostic():
    """Odd orders flip with a: the attractive side mirrors the repulsive one."""
    x = 0.2
    e_plus, e_minus = bal.eps_dilute_ere(x, jmax=2), bal.eps_dilute_ere(-x, jmax=2)
    assert (e_plus - e_minus) / 0.6 == pytest.approx(2 * LEE_YANG * x, rel=1e-12)
    assert (e_plus + e_minus) / 0.6 == pytest.approx(2 + 2 * HUANG_YANG * x**2, rel=1e-12)


def test_unitary_reference():
    """[FGG12] xi(kF r_e) = 0.3897 + 0.127 kF r_e."""
    assert bal.xi_unitary_fgg12(0.0) == pytest.approx(0.3897, abs=2e-4)
    assert bal.xi_unitary_fgg12(0.2) - bal.xi_unitary_fgg12(0.0) == pytest.approx(0.0254, abs=1e-4)


# ---- the periodic slab -------------------------------------------------------

def test_slab_density_limits():
    """rho(K, Lz): K^2/(4 pi Lz) with one band, K^3/(6 pi^2) as Lz -> infinity."""
    K = 1.3
    Lz = 0.9 * 2 * np.pi / K
    assert slab._rho_periodic_at(K, Lz) == pytest.approx(K**2 / (4 * np.pi * Lz), rel=1e-14)
    Lz = (400.5) * 2 * np.pi / K
    assert slab._rho_periodic_at(K, Lz) == pytest.approx(K**3 / (6 * np.pi**2), rel=1e-4)


def test_slab_mean_field_reaches_bulk():
    """Thick slab: c1 -> 6/(5 pi) and the range coefficient -> -9/(35 pi zeta)."""
    kF = 0.8
    v, R = core.pwave_parameters("HS")
    c = slab.theory_coefficients_q2d_periodic(kF, 2 * np.pi * 300.5 / kF, "HS")
    assert c["c1"] == pytest.approx(6 / (5 * np.pi), rel=1e-4)
    assert c["c2_range"] == pytest.approx(-9 / (35 * np.pi * kF * R), rel=1e-4)


def test_slab_single_band_second_order():
    """eps_bmf2 against its docstring formula, and eps_mf_range equal to its
    first and range terms at n0 = 0 (X = 5/12)."""
    kF, zeta3 = 0.7, 1.2020569031595943
    v, R = core.pwave_parameters("SS12")
    a, zeta = kF**3 * v, kF * R
    for gamma in (0.2, 0.5, 0.9):
        Lz = 2 * np.pi * gamma / kF
        expect = 2 * (3 / (8 * np.pi) * a / gamma
                      - 9 * zeta3 / (2 * (2 * np.pi)**4) * a**2 / gamma**4
                      + 1 / (2 * np.pi)**2 * ((187 - 120 * np.log(2)
                                               + 120 * np.log(2 * np.pi * gamma)) / 128
                                              - 5 * np.pi / 16 * gamma / zeta) * a**2 / gamma**2)
        assert slab.eps_bmf2_q2d_periodic(kF, Lz, "SS12") == pytest.approx(expect, rel=1e-12)
        mf = 2 * (3 / (8 * np.pi) * a / gamma - 5 / (64 * np.pi) * a**2 / (gamma * zeta))
        assert slab.eps_mf_range_q2d(kF, Lz, "SS12") == pytest.approx(mf, rel=1e-12)


def test_slab_theory_bands():
    """Below gamma = 1 the mean-field band is the known rest of c2 exactly; above
    it the single-band domain error appears."""
    kF = 0.7
    b = slab.theory_bands_q2d_periodic(kF, 2 * np.pi * 0.6 / kF, "HS")
    assert b["domain"] == 0.0
    assert abs(b["mf_range"] - b["bmf2"]) == pytest.approx(b["sigma_mf_range"], rel=1e-12)
    b = slab.theory_bands_q2d_periodic(kF, 2 * np.pi * 1.6 / kF, "HS")
    assert b["domain"] > 0


def test_resolve_Lz_round_trip():
    Lz, g = slab.resolve_Lz(0.1, "HS", gamma=0.7)
    assert slab.resolve_Lz(0.1, "HS", Lz=Lz)[1] == pytest.approx(0.7, rel=1e-14)
    with pytest.raises(ValueError):
        slab.resolve_Lz(0.1, "HS")
