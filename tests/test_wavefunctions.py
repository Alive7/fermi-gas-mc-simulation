"""Every trial wavefunction against its own definition.

The local energy and drift the samplers and DMC use are checked against
finite differences of ln Psi_T built from the trial's ingredients (orbitals,
f(r), V(r)), at configurations drawn from |Psi_T|^2. Then the exact symmetries
(antisymmetry, translation, periodicity), the samplers' incremental updates,
and the pair functions' boundary conditions.
"""
import numpy as np
import pytest

import adapter as A

FAST = list(A.TRIAL_BUILDERS)
TRIALS = FAST + [pytest.param(n, marks=pytest.mark.slow) for n in A.SLOW_TRIALS]
N_CONFIGS = 4
FD_STEP = 2e-4


def fd_local(t, R, h=FD_STEP):
    """E_L = -1/2 sum (lap ln Psi + |grad ln Psi|^2) + V and the drift
    grad ln Psi, by fourth-order central differences of ln|Psi_T|."""
    l0 = t.log_psi(R)[1]
    lap, grads = 0.0, []
    for sp, Rs in enumerate(R):
        G = np.zeros_like(Rs)
        for i in range(len(Rs)):
            for a in range(3):
                vals = []
                for k in (-2, -1, 1, 2):
                    Rk = [x.copy() for x in R]
                    Rk[sp][i, a] += k * h
                    vals.append(t.log_psi(Rk)[1])
                m2, m1, p1, p2 = vals
                G[i, a] = (m2 - 8 * m1 + 8 * p1 - p2) / (12 * h)
                lap += (-m2 + 16 * m1 - 30 * l0 + 16 * p1 - p2) / (12 * h**2)
        grads.append(G)
    g2 = sum(float(np.sum(G * G)) for G in grads)
    return -0.5 * (lap + g2) + t.potential(R), grads


_CONFIGS = {}


def trial_and_configs(name):
    if name not in _CONFIGS:
        t = A.trial(name)
        _CONFIGS[name] = (t, t.configs(N_CONFIGS))
    return _CONFIGS[name]


@pytest.mark.parametrize("name", TRIALS)
def test_local_energy_and_drift_match_finite_differences(name):
    t, configs = trial_and_configs(name)
    for R in configs:
        E, drift = t.local(R)
        E_fd, drift_fd = fd_local(t, R)
        scale = abs(E) + abs(t.potential(R)) + (t.T0 or 0.0) + 1.0
        assert abs(E - E_fd) < 1e-6 * scale, f"{name}: E_L {E} vs finite differences {E_fd}"
        for d, d_fd in zip(drift, drift_fd):
            np.testing.assert_allclose(d, d_fd, atol=1e-6 * max(1.0, np.max(np.abs(d_fd))))


@pytest.mark.parametrize("name", TRIALS)
def test_configurations_exercise_the_correlations(name):
    """The checked configurations have pairs inside the correlation range, so
    the finite-difference test above is not vacuous."""
    t, configs = trial_and_configs(name)
    reach = max(t.radii)
    n_close = 0
    for R in configs:
        same, cross = t.pair_distances(R)
        d = np.concatenate([x for x in same] + ([cross.ravel()] if cross is not None else []))
        n_close += int(np.sum(d < reach))
    assert n_close >= len(configs)


@pytest.mark.parametrize("name", TRIALS)
def test_antisymmetry(name):
    """Exchanging two equal-spin particles flips the sign and nothing else."""
    t, configs = trial_and_configs(name)
    R = configs[0]
    s0, l0 = t.log_psi(R)
    E0, drift0 = t.local(R)
    for sp in range(len(R)):
        if len(R[sp]) < 2:
            continue
        Rx = [x.copy() for x in R]
        Rx[sp][[0, 1]] = Rx[sp][[1, 0]]
        s1, l1 = t.log_psi(Rx)
        assert s1 == -s0 and l1 == pytest.approx(l0, abs=1e-9)
        E1, drift1 = t.local(Rx)
        assert E1 == pytest.approx(E0, rel=1e-9, abs=1e-9)
        np.testing.assert_allclose(drift1[sp][[1, 0]], drift0[sp][[0, 1]], atol=1e-8)


@pytest.mark.parametrize("name", TRIALS)
def test_translation_and_periodicity(name):
    """Psi_T, E_L and the drift are unchanged by a rigid translation of every
    particle and by moving one particle through a box period."""
    t, configs = trial_and_configs(name)
    R = configs[1]
    s0, l0 = t.log_psi(R)
    E0, drift0 = t.local(R)
    shift = np.random.default_rng(0).uniform(0, 1, 3) * t.box
    through = [x.copy() for x in R]
    through[0][0] += t.box * np.array([1, -2, 1])
    moved = [[(x + shift) % t.box for x in R], through]
    for Rm in moved:
        s1, l1 = t.log_psi(Rm)
        assert s1 == s0 and l1 == pytest.approx(l0, abs=1e-8)
        E1, drift1 = t.local(Rm)
        assert E1 == pytest.approx(E0, rel=1e-8, abs=1e-8)
        for d0, d1 in zip(drift0, drift1):
            np.testing.assert_allclose(d1, d0, atol=1e-7 * max(1.0, np.max(np.abs(d0))))


@pytest.mark.parametrize("name", TRIALS)
def test_sampler_state_matches_full_recompute(name):
    """After many accepted single-particle moves the sampler's incremental
    inverse and its local energy agree with a fresh computation."""
    t, _ = trial_and_configs(name)
    t.sweep(40)
    assert t.incremental_drift() < 1e-8
    assert t.vmc_local_energy() == pytest.approx(t.local(t.config())[0], rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("box", ["cubic", "slab"])
def test_free_determinant_has_constant_local_energy(box):
    """A plane-wave determinant is an eigenfunction: E_L = T0 = sum k^2/2 at
    any configuration, sampled or not."""
    t = A.free_slater() if box == "cubic" else A.free_slater_slab()
    rng = np.random.default_rng(3)
    for _ in range(5):
        R = [rng.uniform(0, 1, (t.species[0], 3)) * t.box]
        E, (drift,) = t.local(R)
        assert E == pytest.approx(t.T0, rel=1e-10)
        np.testing.assert_allclose(drift, fd_local(t, R)[1][0], atol=1e-6)


# ---- pair functions --------------------------------------------------------------

def _check_pair_function(f, r_lo, r_hi, n=40):
    """f solves -f'' - 2f'/r + V f = E f on (r_lo, r_hi), and its derivatives
    are those of f itself."""
    r = np.linspace(r_lo, r_hi, n + 2)[1:-1]
    F, Fp, Fpp = f(r)
    V = 0.0 if f.V is None else f.V(r)
    np.testing.assert_allclose(-Fpp - 2 * Fp / r + V * F, f.E * F, rtol=1e-6, atol=1e-8)
    h = 1e-5 * (r_hi - r_lo)
    Fh, Fph, _ = f(r + h)
    Fm, Fpm, _ = f(r - h)
    np.testing.assert_allclose((Fh - Fm) / (2 * h), Fp, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose((Fph - Fpm) / (2 * h), Fpp, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(f.f_array(r), F, rtol=1e-12)


def _check_healing(f):
    F, Fp, Fpp = f(np.array([f.heal - 1e-12, f.heal, 1.5 * f.heal]))
    assert F == pytest.approx([1, 1, 1], abs=1e-9) and Fp == pytest.approx([0, 0, 0], abs=1e-7)


def test_hard_sphere_jastrow():
    f = A.hard_sphere_f(1.0, 2.5)
    _check_pair_function(f, 1.0, 2.5)
    _check_healing(f)
    F, _, _ = f(np.array([1.0 + 1e-8, 0.5]))
    assert F[0] < 1e-6 and F[1] == 0.0


def test_soft_sphere_jastrow():
    f = A.soft_sphere_f(1.0, 2.0, 2.5)
    _check_pair_function(f, 0.01, 0.99)
    _check_pair_function(f, 1.01, 2.49)
    _check_healing(f)
    inside, outside = f(np.array([1 - 1e-9])), f(np.array([1 + 1e-9]))
    assert inside[0] == pytest.approx(outside[0], rel=1e-7)      # f continuous at Rs
    assert inside[1] == pytest.approx(outside[1], rel=1e-6)      # and f'


def test_soft_sphere_jastrow_tends_to_hard_sphere():
    """K0 -> infinity: the soft-sphere f becomes the hard-sphere one, its
    penetration depth Rs/K0 shrinking as 1/K0."""
    hs = A.hard_sphere_f(1.0, 2.5)
    r = np.linspace(1.2, 2.4, 7)
    err = {}
    for K0 in (100.0, 400.0):
        ss = A.soft_sphere_f(1.0, K0, 2.5)
        assert ss.E == pytest.approx(hs.E, rel=4 / K0)
        err[K0] = np.max(np.abs(ss(r)[0] - hs(r)[0]))
    assert err[400.0] < 5e-3 and err[400.0] < 0.35 * err[100.0]


@pytest.mark.parametrize("K0,Rbar", [(None, 2.5), (None, 9.0), (2.0, 2.5), (0.3, 1.8)])
def test_pwave_sphere_jastrow_pair_energy(K0, Rbar):
    """A pair whose determinant is linear in r, psi = (r.a) f(r): -lap psi/psi
    + v = -(f'' + 4f'/r)/f + v = k^2 everywhere inside Rbar, interior included;
    f healed and continuous at Rs. (Near a hard core u'' + u'^2 cancels terms of
    order (r - Rs)^-2, hence the start 1e-3 from contact.)"""
    from qmc.pairfunctions import PWaveSphereJastrow
    from qmc.potentials import HardSphere, SoftSphere
    J = PWaveSphereJastrow(1.0, K0, Rbar)
    V = HardSphere(1.0) if K0 is None else SoftSphere(1.0, K0)
    lo = 1.0 + 1e-3 if K0 is None else 1e-3
    r = np.concatenate([np.linspace(lo, 0.999, 30), np.linspace(1.001, Rbar * 0.999, 40)])
    r = r[r > lo - 1e-12]
    u, up, upp = J.u_derivs(r)
    EL = -(upp + up**2 + 4 * up / r) + np.where(r > 1.0, 0.0, V(np.minimum(r, 0.999)))
    np.testing.assert_allclose(EL, J.k**2, rtol=1e-6, atol=1e-12)
    u, up, _ = J.u_derivs(np.array([Rbar * (1 - 1e-9), Rbar]))
    assert np.all(np.abs(u) < 1e-8) and np.all(np.abs(up) < 1e-6)
    if K0 is not None:
        a, b = J.u_derivs(np.array([1 - 1e-9])), J.u_derivs(np.array([1 + 1e-9]))
        assert a[0][0] == pytest.approx(b[0][0], abs=1e-7) and a[1][0] == pytest.approx(b[1][0], rel=1e-6)


def test_pwave_sphere_jastrow_limits():
    """Rbar -> infinity: f -> 1 - 3v/r^3 (the zero-energy p-wave solution, v
    the scattering volume) and k^2 -> 45 v/Rbar^5; K0 -> infinity: the hard sphere."""
    from qmc.pairfunctions import PWaveSphereJastrow
    from qmc.potentials import resolve_potential
    r = np.array([1.5, 2.0, 4.0, 8.0])
    for name in ("HS", "SS12"):
        K0, v, _ = resolve_potential(name)
        J = PWaveSphereJastrow(1.0, K0, 400.0)
        np.testing.assert_allclose(np.exp(J.u(r)), 1 - 3 * v / r**3, atol=2e-7)
        assert J.k**2 * 400.0**5 / v == pytest.approx(45.0, rel=1e-4)
    hs = PWaveSphereJastrow(1.0, None, 2.5)
    near = np.linspace(1.2, 2.4, 7)
    assert np.max(np.abs(PWaveSphereJastrow(1.0, 400.0, 2.5).u(near) - hs.u(near))) < 1e-2


@pytest.mark.parametrize("v0", [0.6, 1.0, 1.8])
def test_locv_jastrow(v0):
    """LOCV: the lowest eigenfunction of the pair problem inside d, nodeless,
    with f(d) = 1 and f'(d) = 0."""
    import qmc_polarized_fermi_gas as core
    P = core.PoschlTellerPotential(v0, 2.0)
    f = A.locv_f(P, d=2.0)
    _check_pair_function(f, 0.02, 1.98)
    _check_healing(f)
    assert np.all(f(np.linspace(0, 2, 200))[0] > 0)
    assert min(P(np.linspace(0, 2, 200))) <= f.E <= 0


def test_locv_normalization():
    """One partner inside d: n * int_0^d f^2 4 pi r^2 dr = 1."""
    import qmc_polarized_fermi_gas as core
    P = core.PoschlTellerPotential(0.8, 2.0)
    n = 0.02
    f = A.locv_f(P, n_partner=n, d_max=6.0)
    r = np.linspace(0, f.heal, 4001)
    assert n * np.trapezoid(4 * np.pi * r**2 * f.f_array(r) ** 2, r) == pytest.approx(1, abs=1e-5)


def test_carlson_pairing_orbital():
    """beta_tilde'(0) = 0, beta_tilde = beta_tilde' = 0 at r_c, and its
    derivatives are its own."""
    b, rc = 0.6, 3.5
    beta = A.carlson_beta(b, rc)
    B, B1, B2 = beta(np.array([0.0, rc]))
    assert B1[0] == pytest.approx(0, abs=1e-9)
    assert B[1] == pytest.approx(0, abs=1e-12) and B1[1] == pytest.approx(0, abs=1e-9)
    r = np.linspace(0.05, rc - 0.05, 30)
    h = 1e-5
    B, B1, B2 = beta(r)
    np.testing.assert_allclose((beta(r + h)[0] - beta(r - h)[0]) / (2 * h), B1, atol=1e-7)
    np.testing.assert_allclose((beta(r + h)[1] - beta(r - h)[1]) / (2 * h), B2, atol=1e-6)
