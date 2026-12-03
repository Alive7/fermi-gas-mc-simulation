"""The pair density matrix rho/rho_0 of the pair-product DMC step, for one
pair with H = -lap + V (relative motion), at separations r, r' and angle
cos(theta) = c between them.

Checks that need no second implementation: the free limit, Feynman-Kac
bounds (rho <= rho_0 for V >= 0, >= for V <= 0), symmetry, the far field, the
semiclassical limit for a smooth weak V, and the image approximation near a
large hard sphere.
"""
import numpy as np
import pytest

import adapter as A
import qmc_polarized_fermi_gas as core

TAU = 0.01


def grid(r_lo, r_hi, n=9):
    r = np.linspace(r_lo, r_hi, n)
    R, Rp, C = np.meshgrid(r, r, np.linspace(-1, 1, 7), indexing="ij")
    return R.ravel(), Rp.ravel(), C.ravel()


@pytest.fixture(scope="module")
def hard_sphere():
    return A.pair_propagator(TAU, "all", hard_core=1.0)


@pytest.fixture(scope="module")
def pt_well():
    # a larger step: the table for a smooth well costs ~15 s at TAU
    V = core.PoschlTellerPotential(0.8, 2.0)
    return V, A.pair_propagator(0.03, "all", V=V)


def test_free_pair_is_free():
    for channel in ("all", "odd"):
        P = A.pair_propagator(TAU, channel)
        r, rp, c = grid(0.05, 2.0)
        np.testing.assert_allclose(P.log_ratio(r, rp, c), 0.0, atol=1e-6)


def test_hard_core_is_excluded(hard_sphere):
    r = np.array([0.5, 1.0, 1.2, 0.99])
    rp = np.array([1.2, 1.2, 0.8, 1.5])
    assert np.all(np.isneginf(hard_sphere.log_ratio(r, rp, np.ones(4))))


def test_feynman_kac_bounds(hard_sphere, pt_well):
    """rho/rho_0 = <exp(-int V)> over Brownian bridges: <= 1 for a repulsive
    V, >= 1 for an attractive one."""
    r, rp, c = grid(1.0 + 1e-3, 1.4)
    lr = hard_sphere.log_ratio(r, rp, c)
    finite = np.isfinite(lr)
    assert finite.mean() > 0.5
    assert np.all(lr[finite] <= 1e-6)
    V, P = pt_well
    r, rp, c = grid(0.01, 1.5)
    lr = P.log_ratio(r, rp, c)
    finite = np.isfinite(lr)
    assert finite.mean() > 0.5
    assert np.all(lr[finite] >= -1e-6)


def test_symmetric_in_the_pair(hard_sphere, pt_well):
    for P in (hard_sphere, pt_well[1]):
        r, rp, c = grid(1.01, 1.5)
        a, b = P.log_ratio(r, rp, c), P.log_ratio(rp, r, c)
        both = np.isfinite(a) & np.isfinite(b)
        np.testing.assert_allclose(a[both], b[both], atol=1e-5)


def test_far_field_is_free(hard_sphere):
    r, rp, c = grid(1.0 + 12 * np.sqrt(TAU), 2.5)
    np.testing.assert_allclose(hard_sphere.log_ratio(r, rp, c), 0.0, atol=1e-6)


@pytest.mark.slow
def test_weak_smooth_potential_is_semiclassical():
    """A smooth well, weak on the scale of one step: ln(rho/rho_0) -> minus tau
    times V averaged along the straight path, to O(tau^2)."""
    V = core.PoschlTellerPotential(0.3, 1.0)
    P = A.pair_propagator(TAU, "all", V=V)
    r = np.array([0.3, 0.6, 1.0, 1.5])
    rp = r + 0.05
    s = np.linspace(0, 1, 201)
    path = -TAU * np.array([np.trapezoid(V(a + s * (b - a)), s) for a, b in zip(r, rp)])
    lr = P.log_ratio(r, rp, np.ones_like(r))
    np.testing.assert_allclose(lr, path, rtol=0.02, atol=2e-6)
    # and the primitive (end-point) form agrees to the same order
    np.testing.assert_allclose(P.primitive_log(r, rp), path, rtol=0.02, atol=2e-6)


def test_image_approximation_near_a_large_sphere():
    """For a core radius a >> sqrt(tau) the sphere is locally a wall, and for a
    radial pair of paths rho/rho_0 = 1 - exp(-(r - a)(r' - a)/tau), up to
    O(sqrt(tau)/a) curvature corrections (measured: 1.1 sqrt(tau)/a at most)."""
    tau, a = 1e-3, 1.0
    P = A.pair_propagator(tau, "all", hard_core=a)
    x = np.array([0.3, 0.6, 1.0, 1.5, 2.5]) * np.sqrt(tau)
    r, rp = a + x, a + 1.4 * x
    ratio = np.exp(P.log_ratio(r, rp, np.ones_like(r)))
    image = 1 - np.exp(-(r - a) * (rp - a) / tau)
    np.testing.assert_allclose(ratio, image, rtol=2 * np.sqrt(tau) / a)
    # a convex core excludes less than its tangent plane
    assert np.all(ratio >= image * (1 - 1e-6))


def test_odd_channel_excludes_the_core_too():
    P = A.pair_propagator(TAU, "odd", hard_core=1.0)
    assert np.isneginf(P.log_ratio(np.array([0.9]), np.array([1.3]), np.array([0.5])))[0]
    r, rp, c = grid(1.0 + 12 * np.sqrt(TAU), 2.5)
    np.testing.assert_allclose(P.log_ratio(r, rp, c), 0.0, atol=1e-6)
