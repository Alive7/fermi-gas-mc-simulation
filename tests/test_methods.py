"""The qmc engine's methods: VMC sampling and SR optimization.

VMC is checked against a problem it must solve exactly (two hard spheres in a
box, whose energy and its derivative in the Jastrow's healing length are
quadratures). SR's step is checked against its formulas, its gradient against
the exact derivative, and its bookkeeping (activity gate, blocks,
backtracking, tail average) with a scripted sampler. DMC gives the exact
energy of a nodeless two-body problem (with its bookkeeping), and the
pair-product step refuses a table that reaches past the cell. The pair
factors of its node treatments are checked against their formulas and, for
the image factor, against the propagator's own composition law.
"""
import numpy as np
import pytest
from scipy.integrate import quad

import adapter as A
from qmc.analysis import blocked_ratio_error
from qmc.methods.dmc import DMC, DriftDiffusion
from qmc.effort import DMC_PP_BLOCK_TRUST
from qmc.methods.pair_product import PP_NODE, PP_NODES, PairProduct
from qmc.methods.propagator import propagator_for
from qmc.geometry import PeriodicBox
from qmc.methods.sr import SR, sr_step
from qmc.methods.vmc import VMC
from qmc.orbitals import RealPlaneWaves
from qmc.pairfunctions import HardSphereJastrow
from qmc.potentials import HardSphere
from qmc.system import Composition, System
from qmc.wavefunctions import Jastrow, SlaterProduct, Trial
from test_engine import SYSTEMS


# ---- two hard spheres in a periodic box -----------------------------------------
#
# One up and one down particle, constant orbitals and the hard-sphere Jastrow f
# on the cross channel: |Psi|^2 = f(r)^2 for the minimum-image separation r,
# uniform over the cell. f solves -lap f = k^2 f inside (Rs, Rbar) and is 1
# beyond, so E_L = k^2 inside and 0 outside: E = k^2 P(r < Rbar), with
# P = I / (I + L^3 - 4 pi Rbar^3 / 3), I = int_Rs^Rbar f^2 4 pi r^2 dr.

L2, RS2 = 4.0, 0.5


def two_body(Rbar):
    system = System(PeriodicBox.cube(L2), Composition((1, 1)), {(0, 1): HardSphere(RS2)})
    trial = Trial(SlaterProduct([RealPlaneWaves.closed_shells(1, L2)] * 2),
                  Jastrow({(0, 1): HardSphereJastrow(RS2, Rbar)}))
    return system, trial


def two_body_energy(Rbar):
    J = HardSphereJastrow(RS2, Rbar)
    inside = quad(lambda r: np.exp(2 * J.u(np.array([r]))[0]) * 4 * np.pi * r * r,
                  RS2, Rbar, limit=200)[0]
    return J.k**2 * inside / (inside + L2**3 - 4 * np.pi / 3 * Rbar**3)


def _chain_groups(x, n_groups):
    """x (n_sweeps, W) -> per-group arrays over interleaved groups of chains."""
    return [x[:, k::n_groups] for k in range(n_groups)]


def test_vmc_two_body_energy_is_exact():
    system, trial = two_body(1.6)
    vmc = VMC(system, trial, np.random.default_rng(1), n_chains=256)
    vmc.equilibrate(30)
    E = vmc.sample(400, "E")["E"]
    err = E.mean(axis=0).std(ddof=1) / np.sqrt(E.shape[1])
    assert abs(E.mean() - two_body_energy(1.6)) < 4 * err
    assert 0.5 < vmc.acceptance.mean() < 1.0


def test_sr_gradient_is_the_energy_derivative():
    """g = 2 cov(O, E_L) is dE/dRbar of the exact energy."""
    Rbar, h = 1.6, 1e-3
    system, trial = two_body(Rbar)
    vmc = VMC(system, trial, np.random.default_rng(2), n_chains=256)
    vmc.equilibrate(30)
    d = vmc.sample(400, "E", "O")
    gs = [sr_step(O.reshape(-1, 1), E.reshape(-1), 0.5)[1][0]
          for E, O in zip(_chain_groups(d["E"], 16), _chain_groups(d["O"][..., 0], 16))]
    g_exact = (two_body_energy(Rbar + h) - two_body_energy(Rbar - h)) / (2 * h)
    assert abs(np.mean(gs) - g_exact) < 4 * np.std(gs, ddof=1) / 4


def test_sr_newton_lowers_the_two_body_energy():
    """E(Rbar) falls all the way to the box, so SR climbs towards the bound
    0.98 L/2 and never past it; the sampler ends on the tail average."""
    system, trial = two_body(1.2)
    vmc = VMC(system, trial, np.random.default_rng(3), n_chains=32)
    res = SR.newton(n_iters=8, n_samples=1280, n_equil=10).run(vmc)
    assert res.trajectory.shape == (9, 1) and not res.frozen[0]
    assert np.all(res.trajectory <= 0.98 * L2 / 2 + 1e-12)
    assert res.params[0] > 1.5
    assert vmc.trial.params[0] == pytest.approx(res.params[0])


def test_vmc_starts():
    """Starting configurations have Psi_T != 0; a BCS trial starts paired;
    chains start apart."""
    for name in ("polarized_cube", "two_species_tied", "bcs"):
        system, trial = SYSTEMS[name]
        vmc = VMC(system, trial, np.random.default_rng(4), n_chains=6)
        assert np.all(vmc.state.valid)
        assert not np.allclose(vmc.R[0], vmc.R[1])
    system, trial = SYSTEMS["bcs"]
    R = trial.start(system, np.random.default_rng(0))
    comp = system.composition
    dr = system.geometry.min_image(R[comp.slices[1]] - R[comp.slices[0]])
    spacing = (system.geometry.volume / comp.counts[0]) ** (1 / 3)
    assert np.all(np.linalg.norm(dr, axis=-1) < 0.5 * spacing)


def test_vmc_per_axis_step():
    system, trial = SYSTEMS["slab"]
    vmc = VMC(system, trial, np.random.default_rng(0), n_chains=4, step=(0.3, 0.3, 0.0))
    R0 = vmc.R.copy()
    vmc.equilibrate(3)
    np.testing.assert_allclose(vmc.R[..., 2], R0[..., 2])
    assert np.any(vmc.R[..., 0] != R0[..., 0])


# ---- the SR step ----------------------------------------------------------------

def test_sr_step_formulas():
    rng = np.random.default_rng(0)
    n = 4000
    O = rng.normal(size=(n, 3)) @ np.array([[1.0, 0.3, 0.0], [0.0, 1.0, 0.2], [0.0, 0.0, 0.5]])
    E = 2.0 + O @ np.array([0.4, -0.2, 0.1]) + rng.normal(scale=0.5, size=n)
    dO, dE = O - O.mean(0), E - E.mean()
    g, S = 2 * dO.T @ dE / n, dO.T @ dO / n
    # unregularized: dp = -rate S^-1 g; one parameter: -rate g/S
    dp, g1, S1, _ = sr_step(O, E, 0.3)
    np.testing.assert_allclose(g1, g)
    np.testing.assert_allclose(dp, -0.3 * np.linalg.solve(S, g), rtol=1e-10)
    dp1 = sr_step(O[:, :1], E, 0.3)[0]
    assert dp1[0] == pytest.approx(-0.3 * g[0] / S[0, 0])
    # trust radius in the S metric
    dp_t, _, _, norm = sr_step(O, E, 0.3, trust=0.1 * np.sqrt(dp @ S @ dp))
    assert norm == pytest.approx(np.sqrt(dp @ S @ dp))
    assert np.sqrt(dp_t @ S @ dp_t) == pytest.approx(0.1 * norm)
    # a parameter without variance does not move
    O0 = np.column_stack([O[:, 0], np.full(n, 3.0)])
    assert sr_step(O0, E, 0.3)[0][1] == 0.0
    # a gauge direction (O_1 = 2 O_0, S singular) is not inverted: with a shift
    # the step is finite and has no component along the null vector
    Og = np.column_stack([O[:, 0], 2 * O[:, 0]])
    dpg = sr_step(Og, E, 0.3, shift=1e-2, eig_cut=1e-6)[0]
    sc = np.sqrt(np.var(Og, axis=0))
    assert np.all(np.isfinite(dpg)) and dpg[0] * sc[0] == pytest.approx(dpg[1] * sc[1])


# ---- SR bookkeeping, with a scripted sampler -------------------------------------

class ScriptedVMC:
    """Pass k reads energy energies[k], and O = +-1 alternating with
    cov(O_k, E_L) = c, so every parameter's Newton step is -2 rate c and the
    blocked error of each pass is 0. inactive: O = 0 (no informative sample)."""

    def __init__(self, name, energies, c=-0.1, inactive=False):
        self.system, self.trial = SYSTEMS[name]
        self.energies, self.c, self.inactive = list(energies), c, inactive
        self.n_chains, self.passes, self.equilibrated = 1, 0, []

    def equilibrate(self, n):
        self.equilibrated.append(n)

    def set_trial(self, trial):
        self.trial = trial

    def sample(self, n, *names):
        sgn = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
        O = np.repeat(sgn[:, None, None], len(self.trial.params), axis=2)
        E = self.energies[self.passes] + self.c * sgn[:, None]
        self.passes += 1
        return {"E": E, "O": 0 * O if self.inactive else O}


def _scripted_sr(**kw):
    base = dict(n_iters=4, n_equil=3, n_samples=40, rate=0.5, anneal_after=None,
                max_step_frac=None)
    base.update(kw)
    return SR(**base)


def test_sr_backtracking_undoes_the_last_steps():
    vmc = ScriptedVMC("polarized_cube", [1.0, 0.5, 2.0, 0.4])
    res = _scripted_sr(backtrack_sigma=3.0).run(vmc)
    np.testing.assert_allclose(res.trajectory[:, 0], [1.4, 1.5, 1.6])
    np.testing.assert_allclose(res.E, [1.0, 0.5, 0.4])
    assert vmc.equilibrated == [3, 3, 3, 50, 3]
    assert res.params[0] == pytest.approx(1.55) and vmc.trial.params[0] == pytest.approx(1.55)


def test_sr_activity_gate_freezes_and_stops():
    vmc = ScriptedVMC("polarized_cube", [1.0] * 4, inactive=True)
    res = SR.newton(n_iters=4, n_samples=40).run(vmc)
    assert vmc.passes == 1 and res.frozen.tolist() == [True]
    np.testing.assert_allclose(res.trajectory[:, 0], [1.4, 1.4])
    assert res.n_active.tolist() == [0]


def test_sr_blocks_step_in_turn():
    """Blocks are stepped from passes of their own; caps and bounds apply."""
    vmc = ScriptedVMC("two_species_tied", [1.0] * 8, c=-0.5)
    groups = vmc.trial.param_groups()
    res = _scripted_sr(n_iters=2, max_step_frac=0.2).run(vmc, blocks=[groups[(0, 1)],
                                                                      groups[(0, 0)]])
    assert vmc.passes == 4
    # steps of +0.5 capped at 20%: Rbar_ss 1.3 -> 1.56 -> 1.872 (bound 1.96),
    # Rbar_ud 1.6 -> 1.92 -> 1.96 (clipped at 0.98 L/2)
    np.testing.assert_allclose(res.trajectory, [[1.3, 1.6], [1.56, 1.92], [1.872, 1.96]])


def test_sr_steps_an_uncapped_parameter_from_zero():
    """The short-range pairing amplitude starts at exactly 0 at weak coupling
    (kF a = -1) and has no cap: it takes the plain Newton step, not NaN."""
    system, trial = SYSTEMS["bcs"]
    k = trial.antisymmetric.pairing.n_shells             # the amplitude, after the shells
    assert k not in trial.param_caps()
    p0 = np.array(trial.params, dtype=float)
    p0[k] = 0.0
    vmc = ScriptedVMC("bcs", [1.0] * 2)
    vmc.trial = trial.with_params(p0)
    res = _scripted_sr(n_iters=1).run(vmc, blocks=[[k]])
    assert np.all(np.isfinite(res.trajectory))
    assert res.trajectory[1, k] == pytest.approx(0.1)    # -rate * 2 cov(O, E_L) / var(O)


def test_sr_presets():
    newton = SR.newton()
    assert (newton.rate, newton.max_step_frac, newton.min_active) == (0.5, 0.35, 30)
    assert newton.rate_at(0) == 0.5 and newton.rate_at(14) == pytest.approx(0.5 * 0.3 + 0.5 * 0.7 * 0.2)
    ng = SR.natural_gradient(EF=2.0)
    assert ng.rate == pytest.approx(0.05) and ng.trust == 0.1 and ng.backtrack_sigma == 3.0


# ---- DMC ------------------------------------------------------------------------

# Two particles with a Poschl-Teller attraction in a periodic box: the pairing
# function is positive and the LOCV f nodeless, so Psi_T has no nodes and DMC
# is exact (tests/test_exact.py has the reference).
TWO_BODY = dict(L=5.0, v0=0.95, mu=1.6)


@pytest.fixture(scope="module")
def two_body_exact():
    return A.pt_box_ground_state(**TWO_BODY, n_grid=32)


def _two_body_dmc(step_fn, tau, n_equil, n_prod, seed, **kw):
    system, trial = A.engine_for(A.two_body_pt(**TWO_BODY, seed=seed))
    vmc = VMC(system, trial, np.random.default_rng(seed), n_chains=100)
    vmc.equilibrate(200)
    dmc = DMC(system, trial, step_fn(system, tau), tau, 100, np.random.default_rng(seed + 4), **kw)
    sep = lambda pop: np.linalg.norm(system.geometry.min_image(pop["R"][:, 0] - pop["R"][:, 1]),
                                     axis=-1)
    res = dmc.run(vmc.R.copy(), float(vmc.local_energy().mean()), n_equil, n_prod,
                  observables={"r": sep})
    return res, blocked_ratio_error(res.gen_wE, res.gen_w)[1]


def test_two_body_dmc_is_exact(two_body_exact):
    res, err = _two_body_dmc(lambda s, tau: DriftDiffusion(), 0.02, 100, 800, seed=3)
    assert abs(res.E - two_body_exact) < 4 * err + 2e-3, (res.E, err, two_body_exact)
    # bookkeeping: production series, population control, tau_eff, observables
    assert len(res.gen_w) == len(res.population) == 800
    assert 80 < res.population.mean() < 120 and res.n_branch_capped == 0
    assert 0.95 < res.tau_eff_mean / 0.02 <= 1.0
    assert len(res.observables["r"]) == 160 and 0 < res.observables["r"].mean() < 2.5


def test_pair_table_must_fit_the_cell():
    """for_system refuses a tau whose pair table reaches past half the shortest
    period (a pair would meet two images of its partner in one step), and
    accepts the same system at a tau whose table fits."""
    system, _ = A.engine_for(A.two_body_pt(**TWO_BODY))
    with pytest.raises(ValueError, match="past half the shortest period"):
        PairProduct.for_system(system, 0.08)
    big = System(PeriodicBox.cube(10.0), system.composition, system.potentials)
    assert PairProduct.for_system(big, 0.08).propagators[(0, 1)].r_tab < big.geometry.max_radius


# ---- the pair-product step's node treatments -------------------------------------
#
# One same-species hard-sphere pair (a = 1) whose nodal plane is x = 0: the pair
# factors f = G/rho_0 of its relative motion from x to y, as each node treatment
# has them. The image factor must be the half-space propagator with the core.

N_X = np.array([1.0, 0.0, 0.0])


def _hs_pair_factors(tau):
    V = HardSphere(1.0)
    odd, full = propagator_for(V, tau, "odd"), propagator_for(V, tau, "all")
    step = PairProduct({(0, 0): odd}, tau, node="image", image_propagators={(0, 0): full})

    def geometry(x, y):
        r0, r1 = np.linalg.norm(x, axis=-1), np.linalg.norm(y, axis=-1)
        return r0, r1, np.sum(x * y, axis=-1) / (r0 * r1), x @ N_X, y @ N_X

    def image(x, y):
        return np.exp(step._image_log((0, 0), *geometry(x, y)))

    def planar(x, y):          # the odd-l ratio times the planar survival
        r0, r1, c, s0, s1 = geometry(x, y)
        return np.where(s0 * s1 > 0, np.exp(odd.log_ratio(r0, r1, c)) * -np.expm1(-s0 * s1 / tau),
                        0.0)
    return dict(image=image, planar=planar, full=full, tau=tau)


def test_image_factor_formula():
    """[rho(x,y) - rho(x, s y)]/rho_0(x,y), s the reflection through the plane:
    built from the all-l ratio at cos(x, s y) and the free kernels' ratio; the
    planar factor 1 - exp(-x_n y_n/tau) beyond the table; 0 across the plane."""
    tau = 0.5
    f = _hs_pair_factors(tau)
    rng = np.random.default_rng(2)
    x = rng.normal(size=(200, 3))
    y = x + rng.normal(0.0, np.sqrt(2 * tau), size=x.shape)
    x[:, 0], y[:, 0] = np.abs(x[:, 0]), np.abs(y[:, 0])
    near = (np.linalg.norm(x, axis=1) > 1.02) & (np.linalg.norm(y, axis=1) > 1.02)
    x, y = x[near], y[near]
    sy = y - 2 * (y @ N_X)[:, None] * N_X
    cos = lambda u, v: np.sum(u * v, axis=1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1)
    r0, r1 = np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1)
    rho0_ratio = np.exp(-(np.sum((x - sy) ** 2, 1) - np.sum((x - y) ** 2, 1)) / (4 * tau))
    direct = (np.exp(f["full"].log_ratio(r0, r1, cos(x, y)))
              - np.exp(f["full"].log_ratio(r0, r1, cos(x, sy))) * rho0_ratio)
    assert np.allclose(f["image"](x, y), np.maximum(direct, 0.0), rtol=1e-9, atol=1e-14)
    assert np.all(f["image"](x, y) >= 0) and np.mean(f["image"](x, y) > 0) > 0.9
    far = x * (f["full"].r_tab + 1.0) / r0[:, None], y * (f["full"].r_tab + 1.0) / r1[:, None]
    ss = (far[0] @ N_X) * (far[1] @ N_X)
    assert np.allclose(f["image"](*far), -np.expm1(-ss / tau), rtol=1e-12)
    assert np.all(f["image"](x, sy) == 0.0)


def test_image_factor_is_the_half_space_propagator():
    """The exact propagator of a pair confined to its side of the plane, core
    included, composes: f(x, y; tau) = E[f(x, z; tau/2) f(z, y; tau/2)] over
    z ~ N((x + y)/2, tau/2) on x's side (the free bridge's midpoint). The image
    factor does, to the table's accuracy, at sqrt(tau) = a; the planar factor,
    which treats the core and the node as independent, misses by up to half."""
    tau, M = 1.0, 200_000
    full, half = _hs_pair_factors(tau), _hs_pair_factors(tau / 2)
    rng = np.random.default_rng(3)
    miss = {}
    for x, y in [((0.3, 1.1, 0.0), (0.5, -0.9, 0.4)), ((0.15, 1.05, 0.0), (0.2, 0.0, 1.1)),
                 ((0.6, 1.0, 0.3), (1.2, 0.5, -0.4)), ((1.5, 0.5, 0.0), (1.2, -0.8, 0.5))]:
        x, y = np.array(x), np.array(y)
        z = rng.normal((x + y) / 2, np.sqrt(tau / 2), size=(M, 3))
        side = z @ N_X > 0
        for m in ("image", "planar"):
            g = np.where(side, half[m](np.broadcast_to(x, z.shape), z)
                         * half[m](z, np.broadcast_to(y, z.shape)), 0.0)
            f = float(full[m](x[None], y[None])[0])
            rel = (g.mean() - f) / f
            if m == "image":
                assert abs(rel) < 0.03 + 4 * g.std() / np.sqrt(M) / f, (x, y, f, g.mean())
            miss[m] = max(miss.get(m, 0.0), abs(rel))
    assert miss["planar"] > 0.3 and miss["image"] < 0.03


def test_pair_product_node_options():
    """node is checked and defaults to PP_NODE; every treatment has its own
    error-bar calibration; for_system builds all-l image propagators for the
    same-species channels only under 'image'; the walkers carry grad ln|D|
    only when a node treatment needs it."""
    assert set(DMC_PP_BLOCK_TRUST) == set(PP_NODES) and PP_NODE in PP_NODES
    system, trial = A.engine("polarized_HS")
    tau = 0.01
    with pytest.raises(ValueError, match="node must be one of"):
        PairProduct({}, tau, node="reflect")
    kill = PairProduct.for_system(system, tau, node="kill")
    assert kill.image_propagators == {}
    assert PairProduct.for_system(system, tau).node == PP_NODE
    image = PairProduct.for_system(system, tau, node="image")
    assert list(image.image_propagators) == [(0, 0)]
    assert image.image_propagators[(0, 0)].channel == "all"
    assert image.propagators[(0, 0)].channel == "odd"
    with pytest.raises(ValueError, match="not same-species"):
        PairProduct(kill.propagators, tau, node="image",
                    image_propagators={(0, 1): image.image_propagators[(0, 0)]})
    vmc = VMC(system, trial, np.random.default_rng(1), n_chains=4)
    vmc.equilibrate(20)
    assert "gA" not in kill.init(system, trial, vmc.R)
    pop = PairProduct(kill.propagators, tau, node="planar").init(system, trial, vmc.R)
    assert pop["gA"].shape == vmc.R.shape
