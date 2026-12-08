"""The qmc engine's components, each against its protocol.

Contract tests run over every implementation of a protocol, using the
examples in EXAMPLES; test_every_implementation_has_examples fails for a new
subclass that has none, so a new component is tested once it has examples.
"""
import importlib
import pkgutil

import numpy as np
import pytest

import adapter as A
import qmc
from qmc.examples import GaussianCore
from qmc.geometry import Geometry, PeriodicBox
from qmc.orbitals import OrbitalSet, RealPlaneWaves
from qmc.pairfunctions import (HardSphereJastrow, LOCVJastrow, PairFunction,
                               PWaveSphereJastrow, SoftSphereJastrow)
from qmc.pairing import BCSPairingFunction, pairing_shells_cubic
from qmc.potentials import (ArgonnePotential, HardSphere, PairPotential, PoschlTellerPotential,
                            SoftSphere)
from qmc.observables import exchange_sum
from qmc.system import Composition, System
from qmc.wavefunctions import (Antisymmetric, BCSDeterminant, Jastrow, SlaterProduct, Trial,
                               local_energy)

for _m in pkgutil.walk_packages(qmc.__path__, "qmc."):
    importlib.import_module(_m.name)


# ---- examples of every implementation -------------------------------------------

def _plane_waves_2d(L):
    """Five orbitals of the 2D square box: 1, cos/sin(2 pi x/L), cos/sin(2 pi y/L)."""
    k = 2 * np.pi / L * np.array([[0, 0], [1, 0], [1, 0], [0, 1], [0, 1]], float)
    return RealPlaneWaves(k, [["1"], ["c"], ["s"], ["c"], ["s"]], ((0, 1),))


def _pairing(L, beta_amp=0.6):
    kv, sh, mult, _ = pairing_shells_cubic(L, 3)
    return BCSPairingFunction(kv, sh, mult, [1.0, 0.4, 0.1], beta_amp, 0.5, L / 2)


def _systems():
    """name -> (System, Trial): small trials of every antisymmetric part, a
    polarized, an unbalanced, a 2D and a paired one."""
    pt = PoschlTellerPotential(0.9, 2.0)
    out = {}
    L = 4.0
    out["polarized_cube"] = (
        System(PeriodicBox.cube(L), Composition((7,)), {0: HardSphere(0.3)}),
        Trial(SlaterProduct([RealPlaneWaves.closed_shells(7, L)]),
              Jastrow({0: HardSphereJastrow(0.3, 1.4)})))
    out["unbalanced"] = (
        System(PeriodicBox.cube(L), Composition((7, 1)), {(0, 1): pt}),
        Trial(SlaterProduct([RealPlaneWaves.closed_shells(7, L), RealPlaneWaves.closed_shells(1, L)]),
              Jastrow({(0, 1): LOCVJastrow(pt, 1.6), 0: SoftSphereJastrow(0.3, 1.5, 1.2)})))
    out["slab"] = (
        System(PeriodicBox((5.0, 5.0, 2.2)), Composition((9,)), {0: SoftSphere(0.4, 2.0)}),
        Trial(SlaterProduct([RealPlaneWaves.slab(9, 5.0, 2.2)]),
              Jastrow({0: SoftSphereJastrow(0.4, 2.0, 1.0)})))
    out["2d"] = (
        System(PeriodicBox((4.0, 4.0)), Composition((5,)), {0: SoftSphere(0.5, 1.0)}),
        Trial(SlaterProduct([_plane_waves_2d(4.0)]), Jastrow({0: SoftSphereJastrow(0.5, 1.0, 1.5)})))
    ss = HardSphereJastrow(0.3, 1.3)            # one object: up-up and down-down share Rbar
    out["two_species_tied"] = (
        System(PeriodicBox.cube(L), Composition((7, 7)),
               {(0, 1): HardSphere(0.3), 0: HardSphere(0.3), 1: HardSphere(0.3)}),
        Trial(SlaterProduct([RealPlaneWaves.closed_shells(7, L)] * 2),
              Jastrow({(0, 1): HardSphereJastrow(0.3, 1.6), 0: ss, 1: ss})))
    out["bcs"] = (
        System(PeriodicBox.cube(L), Composition((3, 3)), {(0, 1): pt}),
        Trial(BCSDeterminant(_pairing(L)), Jastrow({(0, 1): LOCVJastrow(pt, 1.6)})))
    return out


SYSTEMS = _systems()

# protocol -> implementation -> callable giving a list of examples. Pair
# functions come with the radii where they are not smooth.
EXAMPLES = {
    PairFunction: {
        HardSphereJastrow: lambda: [(HardSphereJastrow(1.0, 2.4), (1.0, 2.4))],
        SoftSphereJastrow: lambda: [(SoftSphereJastrow(1.0, 2.0, 2.4), (1.0, 2.4)),
                                    (SoftSphereJastrow(1.0, 0.3, 1.8), (1.0, 1.8))],
        LOCVJastrow: lambda: [(LOCVJastrow(PoschlTellerPotential(0.9, 2.0), 2.0), (2.0,))],
        PWaveSphereJastrow: lambda: [(PWaveSphereJastrow(1.0, None, 2.4), (1.0, 2.4)),
                                     (PWaveSphereJastrow(1.0, 2.0, 2.4), (1.0, 2.4)),
                                     (PWaveSphereJastrow(1.0, 0.3, 1.8), (1.0, 1.8))],
    },
    PairPotential: {
        HardSphere: lambda: [HardSphere(1.0)],
        SoftSphere: lambda: [SoftSphere(1.0, 2.0)],
        PoschlTellerPotential: lambda: [PoschlTellerPotential(0.8, 2.0)],
        ArgonnePotential: lambda: [ArgonnePotential("av18_1s0", 1.0)],
        GaussianCore: lambda: [GaussianCore(50.0, 0.5)],
    },
    OrbitalSet: {
        RealPlaneWaves: lambda: [RealPlaneWaves.closed_shells(7, 4.0),
                                 RealPlaneWaves.slab(9, 5.0, 2.2), _plane_waves_2d(4.0)],
    },
    Geometry: {
        PeriodicBox: lambda: [PeriodicBox.cube(4.0), PeriodicBox((5.0, 5.0, 2.2)),
                              PeriodicBox((3.0, 4.0))],
    },
    Antisymmetric: {
        SlaterProduct: lambda: [SYSTEMS[k] for k in ("polarized_cube", "unbalanced", "slab", "2d")],
        BCSDeterminant: lambda: [SYSTEMS["bcs"]],
    },
}


def _subclasses(base):
    out, todo = [], [base]
    while todo:
        for c in todo.pop().__subclasses__():
            todo.append(c)
            if c.__module__.startswith("qmc."):
                out.append(c)
    return out


@pytest.mark.parametrize("base", list(EXAMPLES), ids=lambda b: b.__name__)
def test_every_implementation_has_examples(base):
    missing = [c.__name__ for c in _subclasses(base) if c not in EXAMPLES[base]]
    assert not missing, f"add examples of {missing} to EXAMPLES in tests/test_engine.py"


def _cases(base):
    return [pytest.param(ex, id=f"{cls.__name__}-{k}")
            for cls, make in EXAMPLES[base].items() for k, ex in enumerate(make())]


# ---- pair functions -------------------------------------------------------------

def _smooth_points(lo, hi, kinks, n=40, gap=1e-3, seed=0):
    r = np.random.default_rng(seed).uniform(lo, hi, 4 * n)
    keep = np.all(np.abs(r[:, None] - np.asarray(kinks, float)[None, :]) > gap, axis=1)
    return r[keep][:n]


@pytest.mark.parametrize("ex", _cases(PairFunction))
def test_pair_function_derivatives(ex):
    f, kinks = ex
    hi = min(f.cutoff, 6.0) if np.isfinite(f.cutoff) else 6.0
    r = _smooth_points(f.hard_core + 1e-2, hi, kinks)
    u, up, upp = f.u_derivs(r)
    h = 1e-4
    m2, m1, p1, p2 = (f.u(r + k * h) for k in (-2, -1, 1, 2))
    np.testing.assert_allclose(up, (m2 - 8 * m1 + 8 * p1 - p2) / (12 * h), rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(upp, (-m2 + 16 * m1 - 30 * u + 16 * p1 - p2) / (12 * h**2),
                               rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(f.u(r), u, rtol=1e-13, atol=1e-13)
    # shapes broadcast
    assert np.shape(f.u_derivs(np.array(1.7))[0]) == ()
    assert f.u_derivs(np.full((2, 3), 1.7))[2].shape == (2, 3)


@pytest.mark.parametrize("ex", _cases(PairFunction))
def test_pair_function_boundaries(ex):
    """u = -inf (and finite derivatives) inside a hard core, u = u' = 0 beyond
    the cutoff and healed continuously onto it."""
    f, _ = ex
    if f.hard_core > 0:
        u, up, upp = f.u_derivs(np.array([0.5 * f.hard_core, f.hard_core]))
        assert np.all(np.isneginf(u)) and np.all(up == 0) and np.all(upp == 0)
    if np.isfinite(f.cutoff):
        u, up, upp = f.u_derivs(np.array([f.cutoff, 1.5 * f.cutoff]))
        assert np.all(u == 0) and np.all(up == 0) and np.all(upp == 0)
        u_in, up_in, _ = f.u_derivs(np.array([f.cutoff * (1 - 1e-7)]))
        assert abs(u_in[0]) < 1e-9 and abs(up_in[0]) < 1e-5


@pytest.mark.parametrize("ex", _cases(PairFunction))
def test_pair_function_parameters(ex):
    """with_params(params) is the same function; dlog_dparams matches central
    differences at a different step."""
    f, kinks = ex
    p = np.asarray(f.params, float)
    hi = min(f.cutoff, 6.0) if np.isfinite(f.cutoff) else 6.0
    r = _smooth_points(f.hard_core + 1e-2, hi, kinks, n=12, gap=1e-2)
    np.testing.assert_allclose(f.with_params(p).u(r), f.u(r), rtol=1e-12, atol=1e-12)
    O = f.dlog_dparams(r)
    assert O.shape == (len(p),) + r.shape
    for k in range(len(p)):
        h = np.zeros_like(p)
        h[k] = 3e-4
        fd = (f.with_params(p + h).u(r) - f.with_params(p - h).u(r)) / 6e-4
        np.testing.assert_allclose(O[k], fd, rtol=1e-4, atol=1e-5)


# ---- pair potentials ------------------------------------------------------------

@pytest.mark.parametrize("ex", _cases(PairPotential))
def test_pair_potential_protocol(ex):
    V = ex
    r = np.linspace(V.hard_core + 1e-3, 5.0, 12)
    assert V(r).shape == r.shape and V(r.reshape(3, 4)).shape == (3, 4)
    assert np.all(np.isfinite(V(r)))
    assert np.shape(V(np.array(1.5))) == ()
    assert V.range > 0 and V.hard_core >= 0
    assert 0 < V.feature_length <= V.range


def test_soft_sphere_closed_forms_match_numerical_scattering():
    """SoftSphere's closed forms against the integration every PairPotential
    without them falls back on."""
    V = SoftSphere(1.0, 1.7)
    for name in ("scattering_length", "effective_range", "pwave_scattering_volume",
                 "pwave_effective_range"):
        closed = getattr(V, name)()
        numeric = getattr(PairPotential, name)(V)
        assert numeric == pytest.approx(closed, rel=2e-5), name


# ---- orbital sets ---------------------------------------------------------------

@pytest.mark.parametrize("ex", _cases(OrbitalSet))
def test_orbital_set_derivatives(ex):
    orb = ex
    d = orb.k.shape[1] if hasattr(orb, "k") else 3
    rng = np.random.default_rng(3)
    r = rng.uniform(0, 4, (6, d))
    phi, g, lap = orb.values_derivs(r)
    assert phi.shape == (6, orb.n) and g.shape == (6, orb.n, d) and lap.shape == (6, orb.n)
    np.testing.assert_allclose(orb.values(r), phi, atol=1e-14)
    h = 1e-4
    lap_fd = -2 * d * phi
    for a in range(d):
        e = np.zeros(d)
        e[a] = h
        p, m = orb.values(r + e), orb.values(r - e)
        np.testing.assert_allclose(g[..., a], (p - m) / (2 * h), atol=1e-7)
        lap_fd = lap_fd + p + m
    np.testing.assert_allclose(lap, lap_fd / h**2, atol=1e-4 * max(1.0, np.max(np.abs(lap))))
    # batched over a walker axis
    np.testing.assert_allclose(orb.values(r[None])[0], phi, atol=1e-14)
    # the n orbitals are independent
    assert abs(np.linalg.det(orb.values(rng.uniform(0, 4, (orb.n, d))))) > 1e-8


# ---- geometries -----------------------------------------------------------------

@pytest.mark.parametrize("ex", _cases(Geometry))
def test_geometry_protocol(ex):
    geo = ex
    L = np.asarray(geo.lengths)
    rng = np.random.default_rng(5)
    dr = rng.uniform(-3, 3, (50, geo.dim)) * L
    mi = geo.min_image(dr)
    assert np.all(np.abs(mi) <= L / 2 + 1e-12)
    np.testing.assert_allclose(geo.min_image(mi + L * rng.integers(-3, 4, mi.shape)), mi,
                               atol=1e-9)
    w = geo.wrap(dr)
    assert np.all((w >= 0) & (w < L))
    R = geo.lattice(11, rng)
    assert R.shape == (11, geo.dim) and np.all((R >= 0) & (R < L))
    d = np.linalg.norm(geo.min_image(R[:, None] - R[None]), axis=-1) + np.eye(11) * 1e9
    assert d.min() > 0.05 * (geo.volume / 11) ** (1 / geo.dim)
    assert geo.volume == pytest.approx(np.prod(L)) and geo.max_radius == pytest.approx(L.min() / 2)


# ---- systems --------------------------------------------------------------------

@pytest.mark.parametrize("name", list(SYSTEMS))
def test_system_pairs_and_potential(name):
    system, _ = SYSTEMS[name]
    comp = system.composition
    R = system.geometry.lattice(comp.N, np.random.default_rng(1))[None]
    V_brute = 0.0
    for (s, t), (i, j) in comp.pair_indices.items():
        n = comp.counts[s] * (comp.counts[t] - (s == t))
        assert len(i) == n // (2 if s == t else 1)
        assert np.all(comp.species[i] == s) and np.all(comp.species[j] == t)
        if s == t:
            assert np.all(i < j)
        pot = system.potentials.get((s, t))
        if pot is not None:
            for a, b in zip(i, j):
                V_brute += float(pot(np.linalg.norm(system.geometry.min_image(R[0, a] - R[0, b]))))
    assert system.potential_energy(R)[0] == pytest.approx(V_brute, rel=1e-12, abs=1e-12)


# ---- trials ---------------------------------------------------------------------

def _kinks(trial):
    """channel -> radii where Psi_T is not smooth (hard cores, healing
    distances, inner steps, the pairing cutoff)."""
    out = {}
    for ch, f in trial.jastrow.factors.items():
        out[ch] = [x for x in (f.hard_core, f.cutoff, getattr(f, "RS", None))
                   if x and np.isfinite(x)]
    pairing = getattr(trial.antisymmetric, "pairing", None)
    if pairing is not None:
        out.setdefault(trial.antisymmetric.species, []).append(pairing.r_cut)
    return out


def _clear(system, trial, R, gap=2e-3):
    """Per walker: every pair at least gap from its channel's kinks."""
    ok = np.ones(R.shape[0], dtype=bool)
    for ch, radii in _kinks(trial).items():
        r = system.pair_geometry(R, ch)[1]
        ok &= np.all(np.abs(r[..., None] - np.asarray(radii)) > gap, axis=(-2, -1))
    return ok


def _configs(system, trial, n=3, seed=2):
    """n configurations from a short Metropolis walk of single-particle moves,
    each clear of the trial's non-smooth radii."""
    rng = np.random.default_rng(seed)
    geo = system.geometry
    n_walk = 4 * n
    R = np.stack([geo.lattice(system.N, rng) for _ in range(n_walk)])
    st = trial.evaluate(system, R)
    assert np.all(st.valid), "lattice start inside a hard core"
    step = 0.3 * (geo.volume / system.N) ** (1 / geo.dim)
    for _ in range(40):
        for i in range(system.N):
            r_new = geo.wrap(R[:, i] + rng.uniform(-step, step, (n_walk, geo.dim)))
            ratio, move = trial.propose(system, st, R, i, r_new)
            acc = rng.uniform(size=n_walk) < ratio**2
            trial.accept(st, move, acc)
            R[acc, i] = r_new[acc]
    clear = np.flatnonzero(_clear(system, trial, R))
    assert len(clear) >= n, "too few configurations clear of the kinks"
    return R[clear[:n]]


def _fd_local(system, trial, R, h=2e-4):
    """E_L and grad ln Psi by fourth-order central differences of ln|Psi|, all
    displaced configurations in one batch."""
    W, N, d = R.shape
    shifts = (-2, -1, 1, 2)
    batch = np.repeat(R[:, None], N * d * 4, axis=1).reshape(W, N, d, 4, N, d)
    for i in range(N):
        for a in range(d):
            for k, s in enumerate(shifts):
                batch[:, i, a, k, i, a] += s * h
    lp = trial.evaluate(system, batch.reshape(-1, N, d)).logpsi.reshape(W, N, d, 4)
    l0 = trial.evaluate(system, R).logpsi
    m2, m1, p1, p2 = (lp[..., k] for k in range(4))
    grad = (m2 - 8 * m1 + 8 * p1 - p2) / (12 * h)
    lap = (-m2 + 16 * m1 - 30 * l0[:, None, None] + 16 * p1 - p2) / (12 * h**2)
    pref = system.kinetic_prefactor()
    E = -np.sum(pref * (lap.sum(-1) + np.sum(grad**2, -1)), axis=-1) + system.potential_energy(R)
    return E, grad


@pytest.mark.parametrize("name", list(SYSTEMS))
def test_local_energy_matches_finite_differences(name):
    system, trial = SYSTEMS[name]
    trial.check(system)
    R = _configs(system, trial)
    st = trial.evaluate(system, R)
    E = local_energy(system, st, R)
    E_fd, g_fd = _fd_local(system, trial, R)
    np.testing.assert_allclose(st.grad, g_fd, atol=1e-6 * max(1.0, np.max(np.abs(g_fd))))
    np.testing.assert_allclose(E, E_fd, rtol=1e-6, atol=1e-6 * (1 + np.max(np.abs(E))))


@pytest.mark.parametrize("name", list(SYSTEMS))
def test_single_particle_moves(name):
    """propose's ratio is Psi(R')/Psi(R) from scratch, and accepted moves keep
    the state (inverse, sign, ln|Psi|) equal to a fresh evaluation."""
    system, trial = SYSTEMS[name]
    R = _configs(system, trial)
    st = trial.evaluate(system, R)
    rng = np.random.default_rng(7)
    for i in rng.permutation(system.N)[:5]:
        r_new = system.geometry.wrap(R[:, i] + rng.uniform(-0.4, 0.4, R[:, i].shape))
        ratio, move = trial.propose(system, st, R, i, r_new)
        R2 = R.copy()
        R2[:, i] = r_new
        fresh = trial.evaluate(system, R2)
        expect = np.where(fresh.valid, fresh.sign * st.sign * np.exp(fresh.logpsi - st.logpsi), 0.0)
        np.testing.assert_allclose(ratio, expect, rtol=1e-9, atol=1e-12)
        acc = np.array([True, False, True])[:R.shape[0]] & fresh.valid
        trial.accept(st, move, acc)
        R[acc, i] = r_new[acc]
    fresh = trial.evaluate(system, R)
    np.testing.assert_allclose(st.logpsi, fresh.logpsi, rtol=1e-10, atol=1e-10)
    assert np.all(st.sign == fresh.sign)
    invs = zip(*(x.inv if isinstance(x.inv, list) else [x.inv] for x in (st.A, fresh.A)))
    for a, b in invs:
        if a is not None:
            np.testing.assert_allclose(a, b, atol=1e-9 * np.max(np.abs(b)))


def _exchanged(R, w, i, j):
    k = np.arange(len(w))
    Rx = R[w].copy()
    Rx[k, i], Rx[k, j] = R[w, j], R[w, i]
    return Rx


@pytest.mark.parametrize("name", list(SYSTEMS))
def test_exchange_ratios(name):
    """exchange_ratios is Psi(R with r_i <-> r_j)/Psi(R) from scratch for every
    pair, whichever path (re-evaluation or a low-rank update) the
    antisymmetric part takes."""
    system, trial = SYSTEMS[name]
    R = _configs(system, trial)
    W, N = R.shape[:2]
    w, i, j = (x.ravel() for x in np.meshgrid(np.arange(W), np.arange(N), np.arange(N),
                                               indexing="ij"))
    keep = i != j
    w, i, j = w[keep], i[keep], j[keep]
    st, fresh = trial.evaluate(system, R), trial.evaluate(system, _exchanged(R, w, i, j))
    expect = np.where(fresh.valid, fresh.sign * st.sign[w] * np.exp(fresh.logpsi - st.logpsi[w]),
                      0.0)
    np.testing.assert_allclose(trial.exchange_ratios(system, R, w, i, j), expect,
                               rtol=1e-9, atol=1e-12)
    generic = Antisymmetric.exchange_ratios(trial.antisymmetric, system, st.A, R, w, i, j)
    np.testing.assert_allclose(trial.antisymmetric.exchange_ratios(system, st.A, R, w, i, j),
                               generic, rtol=1e-9, atol=1e-12)


def test_exchange_sum_observable():
    """exchange_sum is sum over close pairs of w(r) (Psi(P R)/Psi(R) - 1), by
    brute force over the pairs, and independent of the chunking."""
    system, trial = SYSTEMS["bcs"]
    R = _configs(system, trial)
    r_cut = 0.4 * system.geometry.max_radius * 2
    weight = lambda r: np.exp(-r)
    expect = np.zeros(R.shape[0])
    pi, pj = system.composition.pair_indices[(0, 1)]
    st = trial.evaluate(system, R)
    for w in range(R.shape[0]):
        r = system.pair_geometry(R[w:w + 1], (0, 1))[1][0]
        for p in np.flatnonzero(r < r_cut):
            fresh = trial.evaluate(system, _exchanged(R, [w], [pi[p]], [pj[p]]))
            ratio = fresh.sign[0] * st.sign[w] * np.exp(fresh.logpsi[0] - st.logpsi[w])
            expect[w] += weight(r[p]) * (ratio - 1.0)
    for chunk in (1, 1024):
        got = exchange_sum(system, trial, (0, 1), weight, r_cut, scale=2.0, chunk=chunk)(R)
        np.testing.assert_allclose(got, expect / 2.0, rtol=1e-9, atol=1e-12)
    assert np.all(exchange_sum(system, trial, (0, 1), weight, 1e-9)(R) == 0.0)


@pytest.mark.parametrize("name", list(SYSTEMS))
def test_log_derivatives_match_finite_differences(name):
    system, trial = SYSTEMS[name]
    R = _configs(system, trial)
    O = trial.log_derivatives(system, trial.evaluate(system, R), R)
    p = trial.params
    assert O.shape == (R.shape[0], len(p))
    for k in range(len(p)):
        h = np.zeros_like(p)
        h[k] = 1e-4 * max(1.0, abs(p[k]))
        lp = trial.with_params(p + h).evaluate(system, R).logpsi
        lm = trial.with_params(p - h).evaluate(system, R).logpsi
        np.testing.assert_allclose(O[:, k], (lp - lm) / (2 * h[k]), rtol=1e-4, atol=1e-5)


def test_shared_factor_is_one_parameter():
    """A factor object given for two channels is one parameter: with_params
    moves both channels, and its log-derivative sums over both."""
    system, trial = SYSTEMS["two_species_tied"]
    jas = trial.jastrow
    assert len(jas.params) == 2
    groups = trial.param_groups()
    assert list(groups[(0, 0)]) == list(groups[(1, 1)]) != list(groups[(0, 1)])
    p = trial.params.copy()
    p[groups[(0, 0)]] = 1.5
    new = trial.with_params(p).jastrow
    assert new.factors[(0, 0)] is new.factors[(1, 1)] and new.factors[(0, 0)].Rbar == 1.5
    # clip: Rbar into (1.05 Rs, 0.98 max_radius)
    q = trial.clip(np.array([0.1, 9.0]), system)
    assert q[0] == pytest.approx(1.05 * 0.3) and q[1] == pytest.approx(0.98 * 2.0)


def test_cutoff_past_the_box_is_refused():
    system, trial = SYSTEMS["polarized_cube"]
    with pytest.raises(ValueError):
        Trial(trial.antisymmetric, Jastrow({0: HardSphereJastrow(0.3, 2.5)})).check(system)


def test_hard_core_veto():
    """A move into a hard core has ratio 0; a trial whose Jastrow does not
    vanish inside the Hamiltonian's hard core is refused."""
    system, trial = SYSTEMS["polarized_cube"]
    R = _configs(system, trial, n=2)
    st = trial.evaluate(system, R)
    r_new = R[:, 1] + 0.1 * np.array([1.0, 0.0, 0.0])
    ratio, _ = trial.propose(system, st, R, 0, r_new)
    assert np.all(ratio == 0)
    with pytest.raises(ValueError):
        Trial(trial.antisymmetric, Jastrow({0: SoftSphereJastrow(0.3, 2.0, 1.4)})).check(system)
