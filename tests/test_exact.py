"""Problems with exact answers, run through the engine's own samplers and
DMC: the free determinant, an isolated LOCV pair, two particles with a
Poschl-Teller attraction in a periodic box (nodeless, so DMC is exact), and two
identical fermions with a repulsive core whose determinant has the exact node
(so fixed-node DMC is exact, and the pair sits on its own node at contact)."""
import numpy as np
import pytest

import adapter as A
import qmc_polarized_fermi_gas as core

# the two-body problem: L = 5, v0 = 0.95 (a < 0, kF-free), mu = 1.6
TWO_BODY = dict(L=5.0, v0=0.95, mu=1.6)


@pytest.fixture(scope="module")
def two_body_exact():
    return A.pt_box_ground_state(**TWO_BODY, n_grid=32)


def test_dmc_refuses_a_walk_that_never_sampled_the_interaction():
    """With Psi_T the free determinant every walker has E_L = T0 exactly; the
    zero-variance result is what a walk that cannot reach the interaction
    returns too, and DMC raises rather than report it as Delta = 0."""
    t = A.free_slater()
    with pytest.raises(ValueError, match="zero-variance"):
        A.dmc_energy(t, tau=0.01, n_walkers=20, n_equil=10, n_prod=40)


def test_locv_pair_local_energy_is_lambda():
    """One up-down pair with Psi_T = f_LOCV(r): E_L = lambda for r < d (the
    LOCV equation is the pair's Schroedinger equation there) and V(r) beyond."""
    P = core.PoschlTellerPotential(0.8, 2.0)
    t, J = A.locv_pair(P, d=1.5, L=6.0)
    rng = np.random.default_rng(4)
    checked_in = checked_out = 0
    while checked_in < 20 or checked_out < 5:
        r_up = rng.uniform(0, t.box[0], 3)
        rel = rng.normal(size=3)
        rel *= rng.uniform(0.02, 2.5) / np.linalg.norm(rel)
        R = [r_up[None, :], ((r_up + rel) % t.box)[None, :]]
        r = np.linalg.norm(rel)
        if abs(r - J.d) < 1e-3:
            continue
        E = t.local(R)[0]
        if r < J.d:
            assert E == pytest.approx(J.lam, abs=1e-6 * abs(J.lam) + 1e-8)
            checked_in += 1
        else:
            assert E == pytest.approx(float(P(r)), abs=1e-9)
            checked_out += 1


def test_two_body_exact_reference_is_converged(two_body_exact):
    """The plane-wave reference itself: converged in the grid."""
    finer = A.pt_box_ground_state(**TWO_BODY, n_grid=40)
    assert two_body_exact == pytest.approx(finer, abs=1e-5)
    assert -0.17 < two_body_exact < -0.15


def test_two_body_vmc_is_an_upper_bound(two_body_exact):
    t = A.two_body_pt(**TWO_BODY, seed=2)
    E, err = A.vmc_energy(t, n_sweeps=6000)
    assert E > two_body_exact - 4 * err
    assert E < two_body_exact + 0.05      # a sensible trial function, not merely a bound


@pytest.mark.slow
def test_two_body_dmc_is_exact(two_body_exact):
    """Standard drift-diffusion DMC at a small step, against the exact energy."""
    t = A.two_body_pt(**TWO_BODY, seed=3)
    E, err = A.dmc_energy(t, tau=0.02, n_walkers=100, n_equil=100, n_prod=800, seed=7)
    assert abs(E - two_body_exact) < 4 * err + 2e-3, (E, err, two_body_exact)


@pytest.mark.slow
def test_two_body_pair_product_dmc_is_exact(two_body_exact):
    """For two particles the pair density matrix is the exact propagator, so
    the pair-product step has no time-step error even at a step where the
    standard one would."""
    t = A.two_body_pt(**TWO_BODY, seed=4)
    E, err = A.dmc_energy(t, tau=0.08, n_walkers=100, n_equil=40, n_prod=300, seed=8,
                          pair_product=True)
    assert abs(E - two_body_exact) < 4 * err + 2e-3, (E, err, two_body_exact)


# two identical fermions, Gaussian core V0 exp(-(r/b)^2), orbitals 1 and cos(2 pi x/L)
SAME_SPIN = dict(L=8.0, V0=400.0, b=0.5)


@pytest.fixture(scope="module")
def same_spin_exact():
    return A.same_spin_pair_ground_state(**SAME_SPIN)


def test_same_spin_reference_is_converged(same_spin_exact):
    """The sine x plane-wave reference: converged in the grid, and above the
    free energy (2 pi/L)^2/2 by the pair's p-wave shift (~24 pi^3 v/L^5)."""
    assert A.same_spin_pair_ground_state(**SAME_SPIN, n_grid=40) == pytest.approx(
        same_spin_exact, abs=1e-7)
    assert 0.004 < same_spin_exact - (2 * np.pi / SAME_SPIN["L"]) ** 2 / 2 < 0.005


@pytest.mark.slow
def test_same_spin_pair_product_node_treatments(same_spin_exact):
    """At sqrt(tau) = 2b the pair crosses its nodal plane and comes back within
    one step. Killing only on a sign change misses those paths and comes out
    high (by ~10% of the interaction energy); the image factor (the exact
    half-space propagator with the core) and the planar crossing weight are
    exact here."""
    t = A.same_spin_pair(**SAME_SPIN, d=3.0, seed=6)
    run = dict(tau=1.0, n_walkers=200, n_equil=50, n_prod=800, seed=9, pair_product=True)
    for node in ("image", "planar"):
        E, err = A.dmc_energy(t, node=node, **run)
        assert abs(E - same_spin_exact) < 4 * err + 5e-5, (node, E, err, same_spin_exact)
    E, err = A.dmc_energy(t, node="kill", **run)
    assert E - same_spin_exact > max(4 * err, 2e-4), (E, err, same_spin_exact)
