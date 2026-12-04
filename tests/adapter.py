"""The test suite's only contact with the engine's internals.

Test bodies ask for physics through the functions here: a trial wavefunction
as log Psi_T, local energy and drift at a configuration; a short DMC walk; a
tiny fixed-seed driver run. When the engine is reorganized, this file is
re-pointed at the new objects and the tests themselves stay unchanged.
Anything a test imports directly from the gas modules is public API (drivers,
scattering, theory, records), which the rework keeps.

Units are the engine's: hbar = m = 1, H = -sum lap/2 + V.
"""
import importlib
from functools import lru_cache

import numpy as np

import qmc.studies.balanced as st_bal
import qmc.studies.bcs as st_bcs
import qmc.studies.polarized as st_pol
import qmc.studies.slab as st_slab
import qmc.sweep as sweeps
from qmc.analysis import block_average
from qmc.gases.bcs import bcs_initial_pairing, bcs_potential, bcs_same_spin_potential
from qmc.gases.slab import choose_N_q2d, resolve_Lz, slab_step
from qmc.geometry import PeriodicBox
from qmc.methods.pair_product import PP_E_REF_WINDOW, PP_MAX_MULT, PairProduct
from qmc.methods.propagator import PairPropagator, propagator_for
from qmc.methods.vmc import VMC
from qmc.orbitals import RealPlaneWaves
from qmc.pairfunctions import (HardSphereJastrow, LOCVJastrow, PairFunction as EnginePairFunction,
                               QuinticHermiteTable, SoftSphereJastrow, _radial_u_from_f)
from qmc.pairing import BCSPairingFunction, carlson_beta_tilde, pairing_shells_cubic
from qmc.points import Pilot, _dmc_delta_at_tau, walk_hooks, dmc_hooks
from qmc.potentials import (HardSphere, PairPotential, PoschlTellerPotential, SoftSphere,
                            resolve_potential)
from qmc.records import DMC_METHODS, record_method
from qmc.system import Composition, System
from qmc.theory.polarized import kF_from_alpha
from qmc.wavefunctions import BCSDeterminant, Jastrow, SlaterProduct, Trial as EngineTrial
from qmc.wavefunctions import local_energy


# ################################################################################
# Trial wavefunctions
# ################################################################################

class Trial:
    """One trial wavefunction in a fixed box: the engine's System and Trial,
    and a one-chain VMC sampling |Psi_T|^2.

    species: particle count of each species (one entry for a polarized gas).
    box: the three periods. radii: pair distances at which Psi_T or V is not
    smooth (hard cores, potential steps, healing distances, pairing cutoffs);
    finite differences must stay clear of them. T0: the free kinetic energy of
    the determinant(s), where one exists.

    Everything below takes a configuration as a list of (N_s, 3) arrays, one
    per species. log_psi is built here from the trial's definition (orbital
    values, pairing values, u(r)), independently of the derivative code that
    local() exercises.
    """

    def __init__(self, name, kind, system, trial, radii, T0=None, notes="", seed=0, step=None):
        self.name, self.kind, self.system, self.trial = name, kind, system, trial
        self.species = system.composition.counts
        self.box = np.asarray(system.geometry.lengths, float)
        self.radii, self.T0, self.notes = tuple(r for r in radii if r), T0, notes
        self.vmc = VMC(system, trial, np.random.default_rng(seed), step=step)

    # ---- geometry ----
    def min_image(self, dr):
        return dr - self.box * np.rint(dr / self.box)

    def pair_distances(self, R_list):
        """(same-species distances per species, cross-species distances or None)."""
        same = []
        for R in R_list:
            iu = np.triu_indices(len(R), k=1)
            dr = self.min_image(R[iu[0]] - R[iu[1]])
            same.append(np.linalg.norm(dr, axis=1))
        cross = None
        if len(R_list) == 2:
            dr = self.min_image(R_list[0][:, None, :] - R_list[1][None, :, :])
            cross = np.linalg.norm(dr, axis=-1)
        return same, cross

    def clearance(self, R_list):
        """Smallest distance of any pair from any non-smooth radius."""
        same, cross = self.pair_distances(R_list)
        d = np.concatenate([x.ravel() for x in same] + ([cross.ravel()] if cross is not None else []))
        if not self.radii or d.size == 0:
            return np.inf
        return float(np.min(np.abs(d[:, None] - np.asarray(self.radii)[None, :])))

    # ---- sampling ----
    def config(self):
        return unstack(self, self.vmc.R[0].copy())

    def sweep(self, n=1):
        self.vmc.equilibrate(n)

    def configs(self, n, sweeps_between=5, burn=60, clearance=5e-3, max_tries=2000):
        """n configurations drawn from |Psi_T|^2 by the trial's own sampler,
        each at least `clearance` from every non-smooth radius."""
        self.sweep(burn)
        out, tries = [], 0
        while len(out) < n:
            self.sweep(sweeps_between)
            tries += 1
            if tries > max_tries:
                raise RuntimeError(f"{self.name}: no clear configurations")
            R = self.config()
            if self.clearance(R) > clearance:
                out.append(R)
        return out

    # ---- the trial function from its definition ----
    def log_psi(self, R_list):
        """(sign, ln|Psi_T|), -inf inside a hard core."""
        A = self.trial.antisymmetric
        same, cross = self.pair_distances(R_list)
        if self.kind == "bcs":
            p = A.pairing
            M = p.pair_values(p.features(R_list[0]), p.features(R_list[1]), cross)
            sign, logA = np.linalg.slogdet(M)
        else:
            sign, logA = 1.0, 0.0
            for R, orb in zip(R_list, A.orbitals):
                s, l = np.linalg.slogdet(orb.values(R))
                sign, logA = sign * s, logA + l
        U = 0.0
        for ch, f in self.trial.jastrow.factors.items():
            d = cross.ravel() if ch[0] != ch[1] else same[ch[0]]
            if d.size:
                u = f.u(np.asarray(d, float))
                if np.any(np.isneginf(u)):
                    return sign, -np.inf
                U += float(np.sum(u))
        return sign, logA + U

    def potential(self, R_list):
        return float(self.system.potential_energy(stack([R_list]))[0])

    # ---- the engine's local energy (the code under test) ----
    def local(self, R_list):
        """(E_L, [drift per species]) from the engine's full evaluation, the
        one VMC and DMC use."""
        R = stack([R_list])
        st = self.trial.evaluate(self.system, R)
        return float(local_energy(self.system, st, R)[0]), unstack(self, st.grad[0])

    def vmc_local_energy(self):
        """The sampler's local energy at its current configuration."""
        return float(self.vmc.local_energy()[0])

    def incremental_drift(self):
        """Largest deviation of the inverses that single-particle moves update
        (Sherman-Morrison after every accepted move, one sweep without the
        refresh) from a fresh evaluation, relative to their size."""
        v, system, trial = self.vmc, self.system, self.trial
        geo, st, R = system.geometry, v.state, v.R
        for i in range(system.N):
            r_new = geo.wrap(R[:, i] + v.rng.uniform(-1.0, 1.0, R[:, i].shape) * v.step)
            ratio, move = trial.propose(system, st, R, i, r_new)
            acc = v.rng.uniform(size=len(ratio)) < ratio * ratio
            trial.accept(st, move, acc)
            R[acc, i] = r_new[acc]
        fresh = trial.evaluate(system, R)
        dev = 0.0
        for a, b in zip(*(x.inv if isinstance(x.inv, list) else [x.inv] for x in (st.A, fresh.A))):
            if a is not None:
                dev = max(dev, float(np.max(np.abs(a - b)) / np.max(np.abs(b))))
        v.refresh()
        return dev


def stack(configs):
    """Configurations as lists of per-species arrays -> the engine's R[w, i, a]."""
    return np.stack([np.concatenate(R, axis=0) for R in configs])


def unstack(t, R):
    """One engine configuration R[i, a] -> the list of per-species arrays."""
    return np.split(R, np.cumsum(t.species)[:-1], axis=0)


def _sphere(potential, Rs):
    K0, _, _ = resolve_potential(potential, Rs)
    return (HardSphere(Rs), lambda Rbar: HardSphereJastrow(Rs, Rbar)) if K0 is None else \
        (SoftSphere(Rs, K0), lambda Rbar: SoftSphereJastrow(Rs, K0, Rbar))


def _polarized(name, potential, alpha, N, Rs=1.0, rbar_frac=0.45, seed=11):
    _, v, _ = resolve_potential(potential, Rs)
    kF = kF_from_alpha(alpha, v)
    L = (6 * np.pi**2 * N) ** (1 / 3) / kF
    Rbar = rbar_frac * L
    V, jastrow = _sphere(potential, Rs)
    orb = RealPlaneWaves.closed_shells(N, L)
    return Trial(name, "slater", System(PeriodicBox.cube(L), Composition((N,)), {0: V}),
                 EngineTrial(SlaterProduct([orb]), Jastrow({0: jastrow(Rbar)})), (Rs, Rbar),
                 T0=orb.kinetic(), notes=f"polarized {potential}, alpha={alpha}, N={N}", seed=seed)


def _slab(name, potential, alpha, gamma, Rs=1.0, rbar_frac=0.45, n_min=7, seed=12):
    Lz, gamma = resolve_Lz(alpha, potential, gamma=gamma, Rs=Rs)
    N, L = choose_N_q2d(alpha, potential, Lz, Rs=Rs, n_min_floor=n_min, aspect_min=0.0)
    Rbar = rbar_frac * min(L, Lz)
    V, jastrow = _sphere(potential, Rs)
    orb = RealPlaneWaves.slab(N, L, Lz)
    n_bands = np.unique(np.rint(orb.k[:, 2] * Lz / (2 * np.pi))).size
    return Trial(name, "slater", System(PeriodicBox((L, L, Lz)), Composition((N,)), {0: V}),
                 EngineTrial(SlaterProduct([orb]), Jastrow({0: jastrow(Rbar)})), (Rs, Rbar),
                 T0=orb.kinetic(), notes=f"slab {potential}, alpha={alpha}, gamma={gamma:.3g}, "
                                         f"N={N}, bands={n_bands}",
                 seed=seed, step=slab_step(N, L, Lz))


def _balanced(name, kFas, N_up, same_species, rbar_frac=0.45, seed=13):
    Rs = 1.0
    kF = kFas / Rs
    L = (3 * np.pi**2 * 2 * N_up) ** (1 / 3) / kF
    Rbar = rbar_frac * L
    pots, jas = {(0, 1): HardSphere(Rs)}, {(0, 1): HardSphereJastrow(Rs, Rbar)}
    if same_species:
        ss = HardSphereJastrow(Rs, 0.8 * Rbar)
        pots.update({0: HardSphere(Rs), 1: HardSphere(Rs)})
        jas.update({0: ss, 1: ss})
    orb = RealPlaneWaves.closed_shells(N_up, L)
    return Trial(name, "balanced", System(PeriodicBox.cube(L), Composition((N_up, N_up)), pots),
                 EngineTrial(SlaterProduct([orb, orb]), Jastrow(jas)),
                 (Rs, Rbar, 0.8 * Rbar if same_species else None), T0=2 * orb.kinetic(),
                 notes=f"balanced HS, kF*as={kFas}, N_up={N_up}, same species={same_species}",
                 seed=seed)


def _bcs_trial(name, N_up, L, pairing, pot, jud, pot_ss=None, jss=None, radii=(), notes="",
               seed=0):
    system = System(PeriodicBox.cube(L), Composition((N_up, N_up)),
                    {(0, 1): pot, 0: pot_ss, 1: pot_ss})
    trial = EngineTrial(BCSDeterminant(pairing), Jastrow({(0, 1): jud, 0: jss, 1: jss}))
    return Trial(name, "bcs", system, trial, radii, notes=notes, seed=seed)


def _bcs(name, kFa, N_up, model, same_species, d_frac=(0.35, 0.3), seed=14):
    """The drivers' trial function for one BCS point, with the LOCV healing
    distances set directly (fractions of L) instead of by the LOCV
    normalization, which costs a dozen LOCV solves for the same kind of f."""
    kF = 1.0
    L = (3 * np.pi**2 * 2 * N_up) ** (1 / 3) / kF
    pot = bcs_potential(kFa, model=model, kF=kF)
    pot_ss = bcs_same_spin_potential(kFa, model, pot, kF=kF) if same_species else None
    jud = LOCVJastrow(pot, d_frac[0] * L)
    jss = LOCVJastrow(pot_ss, d_frac[1] * L) if same_species else None
    pairing = bcs_initial_pairing(kFa, N_up, L, kF=kF)
    return _bcs_trial(name, N_up, L, pairing, pot, jud, pot_ss, jss,
                      (jud.d, jss.d if jss is not None else None, pairing.r_cut),
                      notes=f"Jastrow-BCS {model}, kF*a={kFa}, N_up={N_up}, "
                            f"same species={same_species}", seed=seed)


def _free(name, box, orb, seed):
    """A plane-wave determinant with a Jastrow that has healed before any pair
    can get there: Psi_T is the free determinant."""
    system = System(PeriodicBox(box), Composition((orb.n,)), {0: HardSphere(1e-9)})
    return Trial(name, "slater", system,
                 EngineTrial(SlaterProduct([orb]), Jastrow({0: HardSphereJastrow(1e-9, 2e-9)})),
                 (), T0=orb.kinetic(), seed=seed)


def free_slater(N=7, L=6.0, seed=21):
    return _free("free_slater", (L, L, L), RealPlaneWaves.closed_shells(N, L), seed)


def free_slater_slab(N=9, L=5.0, Lz=3.0, seed=22):
    """free_slater in the periodic slab, with its kz bands."""
    return _free("free_slater_slab", (L, L, Lz), RealPlaneWaves.slab(N, L, Lz), seed)


def two_body_pt(L=5.0, v0=0.95, mu=1.6, seed=1):
    """One up and one down particle with a Poschl-Teller attraction in a
    periodic box. The pairing function is positive everywhere and the LOCV f
    nodeless, so Psi_T has no nodes and DMC is exact for this problem; the
    exact energy is pt_box_ground_state."""
    P = PoschlTellerPotential(v0, mu)
    kv, sh, mult, _ = pairing_shells_cubic(L, 3)
    pair = BCSPairingFunction(kv, sh, mult, [1.0, 0.05, 0.01], 0.5, 1.0, L / 2)
    J = LOCVJastrow(P, 1.8)
    return _bcs_trial("two_body_pt", 1, L, pair, P, J, radii=(J.d, L / 2), seed=seed)


def locv_pair(potential, d, L, seed=3):
    """One up and one down particle with Psi_T = f_LOCV(r) alone (constant
    pairing function): E_L = lambda exactly while r < d."""
    kv, sh, mult, _ = pairing_shells_cubic(L, 1)
    pair = BCSPairingFunction(kv, sh, mult, [1.0], 0.0, 1.0, L / 2)
    J = LOCVJastrow(potential, d)
    return _bcs_trial("locv_pair", 1, L, pair, potential, J, radii=(J.d,), seed=seed), J


class GaussianRepulsion(PairPotential):
    """V(r) = V0 exp(-(r/b)^2): a smooth repulsive core, whose two-body problem
    has a plane-wave reference (same_spin_pair_ground_state), unlike a hard
    sphere's."""

    def __init__(self, V0, b):
        self.V0, self.b, self.range = float(V0), float(b), float(b)

    def __call__(self, r):
        return self.V0 * np.exp(-(np.asarray(r, dtype=float) / self.b) ** 2)


class PWaveLOCV(EnginePairFunction):
    """The l = 1 LOCV pair function of a potential without a hard core:
        -f'' - (4/r) f' + v f = lambda f  (r < d),  f(d) = 1, f'(d) = 0,
    lowest lambda, f = 1 beyond d. A pair whose determinant is linear in its
    separation (identical fermions near contact) then has E_L = lambda inside d."""

    def __init__(self, potential, d, n_grid=3000):
        from scipy.integrate import solve_ivp
        from scipy.optimize import brentq
        self.potential, self.d = potential, float(d)
        V0 = float(potential(0.0))

        def shoot(lam, dense=False):
            r0 = 1e-6 * self.d
            a = (V0 - lam) / 5.0
            return solve_ivp(lambda r, y: [y[1], (potential(r) - lam) * y[0] - 4.0 * y[1] / r],
                             (r0, self.d), [1.0 + 0.5 * a * r0**2, a * r0], method="DOP853",
                             rtol=1e-12, atol=1e-14, max_step=self.d / 400, dense_output=dense)
        mismatch = lambda lam: shoot(lam).y[1, -1]           # f'(d): > 0 below lambda
        lo, hi = -1.0 / self.d**2, 1.0 / self.d**2
        while mismatch(hi) > 0:
            hi *= 2.0
        self.lam = brentq(mismatch, lo, hi, xtol=1e-15, rtol=1e-14)
        r = np.linspace(0.0, self.d, n_grid + 1)
        f, fp = shoot(self.lam, dense=True).sol(np.maximum(r, 1e-6 * self.d))
        fpp = (potential(r) - self.lam) * f - 4.0 * fp / np.maximum(r, 1e-300)
        fpp[0] = (V0 - self.lam) * f[0] / 5.0
        f, fp, fpp = f / f[-1], fp / f[-1], fpp / f[-1]
        fp[-1] = 0.0
        self.table = QuinticHermiteTable(0.0, self.d / n_grid, f, fp, fpp)

    cutoff = property(lambda self: self.d)

    def u_derivs(self, r):
        r = np.asarray(r, dtype=float)
        u, up, upp = np.zeros_like(r), np.zeros_like(r), np.zeros_like(r)
        m = r < self.d
        u[m], up[m], upp[m] = _radial_u_from_f(*self.table(r[m]))
        return u, up, upp

    def u(self, r):
        return self.u_derivs(r)[0]


def same_spin_pair(L=8.0, V0=400.0, b=0.5, d=3.0, seed=0):
    """Two identical fermions with a GaussianRepulsion in a periodic box,
    orbitals 1 and cos(k x), k = 2 pi/L, and the l = 1 LOCV Jastrow healed at d. The
    determinant is 2 sin(k X) sin(k x/2) (X, x: the CM and relative x
    coordinates), whose node is exact: the CM factor solves its own problem,
    and the relative ground state in the pocket 0 < x < L vanishes exactly on
    its walls. So fixed-node DMC is exact, and the pair sits on its own node
    at contact. The exact energy is same_spin_pair_ground_state."""
    pot = GaussianRepulsion(V0, b)
    orb = RealPlaneWaves([[0, 0, 0], [2 * np.pi / L, 0, 0]], [["1"], ["c"]], ((0, 1, 2),))
    J = PWaveLOCV(pot, d)
    system = System(PeriodicBox.cube(L), Composition((2,)), {0: pot})
    return Trial("same_spin_pair", "slater", system,
                 EngineTrial(SlaterProduct([orb]), Jastrow({0: J})), (J.d,), T0=orb.kinetic(),
                 seed=seed)


# name -> builder; built lazily and cached (the LOCV Jastrows take seconds)
TRIAL_BUILDERS = {
    "polarized_HS": lambda: _polarized("polarized_HS", "HS", 0.3, 7),
    "polarized_SS12": lambda: _polarized("polarized_SS12", "SS12", 0.3, 7),
    "slab_HS_multiband": lambda: _slab("slab_HS_multiband", "HS", 0.1, 1.4),
    "slab_SS12": lambda: _slab("slab_SS12", "SS12", 0.1, 0.7, n_min=21),
    "balanced_inter": lambda: _balanced("balanced_inter", 1.0, 7, False),
    "balanced_intra": lambda: _balanced("balanced_intra", 1.0, 7, True),
    "bcs_neutron": lambda: _bcs("bcs_neutron", -5.0, 7, "neutron", False),
    "bcs_neutron_intra": lambda: _bcs("bcs_neutron_intra", -5.0, 7, "neutron", True),
    "bcs_cold_atom_bec": lambda: _bcs("bcs_cold_atom_bec", 2.0, 7, "cold-atom", False),
}
SLOW_TRIALS = {
    "bcs_av4p_av18s": lambda: _bcs("bcs_av4p_av18s", -5.0, 7, "av4p-av18s", True),
}


@lru_cache(maxsize=None)
def trial(name):
    return {**TRIAL_BUILDERS, **SLOW_TRIALS}[name]()


def engine(name):
    """(System, Trial) of the engine for trial(name)."""
    return engine_for(trial(name))


def engine_for(t):
    return t.system, t.trial


# ################################################################################
# Pair functions: r -> (f, f', f'') of each correlation factor
# ################################################################################

class PairFunction:
    """A pair correlation f(r) as the trial functions use it, vectorized over r.
    Attributes: inner (the hard-core radius or 0), heal (f = 1 beyond), V (the
    potential f was solved with, or None), E (the eigenvalue of
    -f'' - 2f'/r + V f = E f it satisfies, where it has one)."""

    def __init__(self, obj, inner, heal, V, E):
        self.obj, self.inner, self.heal, self.V, self.E = obj, inner, heal, V, E

    def __call__(self, r):
        r = np.atleast_1d(np.asarray(r, float))
        return np.array([self.obj.f_and_derivs(x) for x in r]).T

    def f_array(self, r):
        return self.obj.f_array(np.atleast_1d(np.asarray(r, float)))


def hard_sphere_f(Rs, Rbar):
    J = HardSphereJastrow(Rs, Rbar)
    return PairFunction(J, Rs, Rbar, None, J.k**2)


def soft_sphere_f(Rs, K0, Rbar):
    J = SoftSphereJastrow(Rs, K0, Rbar)
    V0 = K0**2 / Rs**2
    return PairFunction(J, 0.0, Rbar, lambda r: np.where(np.asarray(r) < Rs, V0, 0.0), J.kj**2)


def locv_f(potential, d=None, n_partner=None, d_max=None):
    """LOCV f at healing distance d, or with d from the LOCV normalization
    n_partner * int_0^d f^2 4 pi r^2 dr = 1."""
    if d is None:
        J = LOCVJastrow.from_locv_normalization(potential, n_partner, d_max)
    else:
        J = LOCVJastrow(potential, d)
    return PairFunction(J, 0.0, J.d, potential, J.lam)


def carlson_beta(b, r_cut):
    """r -> (beta_tilde, beta_tilde', beta_tilde'') of Carlson's short-range
    pairing orbital, cut off at r_cut."""
    return lambda r: carlson_beta_tilde(np.atleast_1d(np.asarray(r, float)), b, r_cut)


# ################################################################################
# Short walks on a given trial
# ################################################################################

def _pair_product(system, tau, node="kill"):
    """The pair-product step over every channel, built directly: the exact
    two-body tests' boxes are smaller than the pair table's reach, which
    PairProduct.for_system refuses (test_methods checks the refusal); there the
    potential at the cell face is negligible (tau |V(L/2)| = 5e-4, or no path
    from L/2 reaches the core)."""
    pots = system.potentials.items()
    image = ({ch: propagator_for(V, tau, "all") for ch, V in pots if ch[0] == ch[1]}
             if node == "image" else {})
    return PairProduct({ch: propagator_for(V, tau, "odd" if ch[0] == ch[1] else "all")
                        for ch, V in pots}, tau, node=node, image_propagators=image)


def dmc_energy(t, tau, n_walkers=50, n_equil=50, n_prod=200, seed=5, pair_product=False,
               node="kill"):
    """Mixed-estimate total energy (E, blocked error) of one DMC walk at a
    single time step on trial t, with the standard or pair-product step (node
    treatment node)."""
    if pair_product:
        hooks = walk_hooks(t.system, t.trial, lambda tau_: _pair_product(t.system, tau_, node),
                           max_mult=PP_MAX_MULT, e_ref_window=PP_E_REF_WINDOW)
    else:
        hooks = dmc_hooks(t.system, t.trial)
    pilot = Pilot(t.system, t.trial, np.random.default_rng(seed))
    out = _dmc_delta_at_tau(pilot, 1, 1.0, 0.0, tau, n_walkers, n_equil, n_prod, seed,
                            **hooks)
    return float(out[2]), float(out[3])


def vmc_energy(t, n_sweeps, burn=300, n_blocks=25):
    """(mean, blocked error) of the sampler's local energy over n_sweeps sweeps."""
    t.sweep(burn)
    E = t.vmc.sample(n_sweeps, "E")["E"][:, 0]
    return block_average(E, n_blocks)[:2]


# ################################################################################
# Exact reference: two particles in a periodic box
# ################################################################################

def pt_box_ground_state(L, v0, mu, n_grid=48):
    """Ground state of the relative problem H = -lap + V(|r|) on the torus of
    side L (two equal masses, hbar = m = 1, centre of mass at rest), by
    Lanczos on a plane-wave grid: the kinetic term is exact in Fourier space
    and V is sampled on the grid. Converged to ~1e-6 by n_grid = 48 for
    mu L ~ 8."""
    from scipy.sparse.linalg import LinearOperator, eigsh
    P = PoschlTellerPotential(v0, mu)
    x = np.arange(n_grid) * L / n_grid
    dr = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1)
    dr = dr - L * np.rint(dr / L)
    Vg = P(np.linalg.norm(dr, axis=-1))
    k = 2 * np.pi * np.fft.fftfreq(n_grid, d=L / n_grid)
    K2 = sum(np.meshgrid(k**2, k**2, k**2, indexing="ij"))

    def mv(v):
        v = v.reshape((n_grid,) * 3)
        return (np.fft.ifftn(K2 * np.fft.fftn(v)).real + Vg * v).ravel()

    A = LinearOperator((n_grid**3, n_grid**3), matvec=mv, dtype=float)
    return float(eigsh(A, k=1, which="SA", tol=1e-10)[0][0])


def same_spin_pair_ground_state(L=8.0, V0=400.0, b=0.5, n_grid=32):
    """Exact energy of same_spin_pair: the CM's k^2/4 plus the ground state of
    -lap + V in the pocket 0 < x < L (Dirichlet), periodic in y and z, with V
    centred on both walls, by Lanczos on a sine (x) x plane-wave (y, z) grid,
    in which the kinetic term is exact. Converged to 1e-8 by n_grid = 32 at
    the defaults."""
    from scipy.fft import dst, fftn, ifftn
    from scipy.sparse.linalg import LinearOperator, eigsh
    x = np.arange(1, n_grid) * L / n_grid
    y = np.arange(n_grid) * L / n_grid
    X, Y, Z = np.meshgrid(x, y, y, indexing="ij")
    mi = lambda u: u - L * np.rint(u / L)
    Vg = GaussianRepulsion(V0, b)(np.sqrt(mi(X) ** 2 + mi(Y) ** 2 + mi(Z) ** 2))
    kx = np.arange(1, n_grid) * np.pi / L
    ky = 2 * np.pi * np.fft.fftfreq(n_grid, d=L / n_grid)
    K2 = kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + ky[None, None, :] ** 2
    shape = Vg.shape

    def mv(v):
        v = v.reshape(shape)
        a = fftn(dst(v, type=1, axis=0, norm="ortho"), axes=(1, 2))
        return (dst(ifftn(K2 * a, axes=(1, 2)).real, type=1, axis=0, norm="ortho")
                + Vg * v).ravel()
    A = LinearOperator((Vg.size, Vg.size), matvec=mv, dtype=float)
    return (2 * np.pi / L) ** 2 / 4 + float(eigsh(A, k=1, which="SA", tol=1e-12)[0][0])


# ################################################################################
# Pair propagator
# ################################################################################

def pair_propagator(tau, channel="all", V=None, hard_core=0.0):
    """Object with log_ratio(r, r', cos theta) = ln[rho/rho_0] for one pair,
    H = -lap + V (relative motion), and primitive_log(r, r')."""
    return PairPropagator(V, tau, channel=channel, hard_core=hard_core)


# ################################################################################
# Tiny fixed-seed driver runs (the golden cases)
# ################################################################################

QUICK_VMC = dict(sr_n_iters=3, sr_n_samples=100, prod_n_equil=50, prod_n_prod=400,
                 adaptive_effort=False)
QUICK_DMC = dict(n_walkers=20, dmc_equil_gen=20, dmc_prod_gen=100, adaptive_effort=False,
                 sr_kwargs=dict(n_iters=3, n_samples_per_iter=100))
QUICK_VMC_BAL = dict(sr_n_outer=3, sr_n_samples=100, prod_n_equil=50, prod_n_prod=400,
                     adaptive_effort=False)
QUICK_DMC_BAL = dict(n_walkers=20, dmc_equil_gen=20, dmc_prod_gen=100, adaptive_effort=False,
                     vmc_n_equil=50, vmc_n_prod=400,
                     sr_kwargs=dict(n_outer=3, n_samples_per_iter=100))
QUICK_VMC_BCS = dict(sr_kwargs=dict(n_iters=3, n_samples=150), prod_n_equil=50, prod_n_prod=400,
                     adaptive_effort=False)
QUICK_DMC_BCS = dict(n_walkers=20, proj_equil_EF=0.2, proj_prod_EF=0.4, adaptive_effort=False,
                     vmc_n_equil=50, vmc_n_prod=400, sr_kwargs=dict(n_iters=3, n_samples=150))
QUICK_PP = dict(pp_proj_equil_EF=0.3, pp_proj_prod_EF=0.6)

def gas(name):
    """The module holding gas `name`'s drivers."""
    return importlib.import_module(f"qmc.gases.{name}")


# name -> (callable(seed) -> record, method, slow). One point per gas and
# method, at the smallest settings that still run every stage of the driver.
GOLDEN_CASES = {
    "polarized_vmc_SS12": (lambda sd: gas("polarized").run_vmc("SS12", 0.3, N=7, seed=sd, **QUICK_VMC),
                           "vmc", False),
    "polarized_vmc_HS": (lambda sd: gas("polarized").run_vmc("HS", 0.3, N=7, seed=sd, **QUICK_VMC),
                         "vmc", False),
    "balanced_vmc_intra": (lambda sd: gas("balanced").run_vmc_balanced(
        0.5, N_up=7, include_same_species=True, seed=sd, **QUICK_VMC_BAL), "vmc", False),
    "slab_vmc_HS": (lambda sd: gas("slab").run_vmc_q2d(0.1, "HS", 1.0, seed=sd, **QUICK_VMC),
                    "vmc", False),
    "bcs_vmc_neutron": (lambda sd: gas("bcs").run_vmc_bcs(-5.0, N_up=7, model="neutron", seed=sd,
                                                   **QUICK_VMC_BCS), "vmc", False),
    "polarized_dmc_SS12": (lambda sd: gas("polarized").run_dmc("SS12", 0.3, N=7, seed=sd, **QUICK_DMC),
                           "dmc", True),
    "polarized_dmc_pp_HS": (lambda sd: gas("polarized").run_dmc("HS", 0.1, N=7, seed=sd,
                                                    pair_propagator=True,
                                                    **dict(QUICK_DMC, **QUICK_PP)),
                            "dmc_pp", True),
    "balanced_dmc_intra": (lambda sd: gas("balanced").run_dmc_balanced(
        0.5, N_up=7, include_same_species=True, seed=sd, **QUICK_DMC_BAL), "dmc", True),
    "balanced_dmc_pp_intra": (lambda sd: gas("balanced").run_dmc_balanced(
        0.5, N_up=7, include_same_species=True, seed=sd, pair_propagator=True,
        **dict(QUICK_DMC_BAL, **QUICK_PP)), "dmc_pp", True),
    "bcs_dmc_neutron": (lambda sd: gas("bcs").run_dmc_bcs(-5.0, N_up=7, model="neutron", seed=sd,
                                                   **QUICK_DMC_BCS), "dmc", True),
    "bcs_dmc_pp_neutron": (lambda sd: gas("bcs").run_dmc_bcs(-5.0, N_up=7, model="neutron", seed=sd,
                                                      pair_propagator=True, pp_tau_EF=0.01,
                                                      **QUICK_DMC_BCS), "dmc_pp", True),
    "slab_dmc_HS": (lambda sd: gas("slab").run_dmc_q2d(0.1, "HS", 1.0, seed=sd,
                                                **dict(QUICK_DMC, n_min_floor=7)), "dmc", True),
    "slab_dmc_pp_HS": (lambda sd: gas("slab").run_dmc_q2d(0.1, "HS", 1.0, seed=sd, pair_propagator=True,
                                                   **dict(QUICK_DMC, n_min_floor=7, **QUICK_PP)),
                       "dmc_pp", True),
}

# Fields compared in 'exact' mode (those present in the reference record), and
# the estimates compared in 'stat' mode, per method.
GOLDEN_EXACT_FIELDS = ("N", "L", "kF", "EF", "delta", "err", "eps", "E_over_EFG", "Rbar_opt",
                       "Rbar_ud_opt", "Rbar_ss_opt", "pairing_params", "delta_vmc", "err_vmc",
                       "delta_dmc", "err_dmc", "delta_dmc_per_tau", "err_dmc_per_tau",
                       "tau_list")
GOLDEN_STAT_FIELDS = {"vmc": ("delta", "err"), "dmc": ("delta_dmc", "err_dmc"),
                      "dmc_pp": ("delta_dmc", "err_dmc")}
GOLDEN_STRUCTURE_FIELDS = ("N", "L", "kF", "EF")
GOLDEN_TEST_SEED = 1


def run_golden_case(name, seed=GOLDEN_TEST_SEED):
    fn, _, _ = GOLDEN_CASES[name]
    return fn(seed)


def method_of(record):
    return record_method(record)


_GOLDEN_RUNS = {}


def golden_record(name, seed=GOLDEN_TEST_SEED):
    """run_golden_case, run once per session and shared (a deep copy each time)."""
    import copy
    key = (name, seed)
    if key not in _GOLDEN_RUNS:
        _GOLDEN_RUNS[key] = run_golden_case(name, seed)
    return copy.deepcopy(_GOLDEN_RUNS[key])


# each gas's tidy-frame builder and the identity columns its records must fill
FRAMES = {
    "polarized": (st_pol.records_to_dataframe, ("potential", "alpha", "N", "Rs", "v", "R", "kF",
                                                "EF", "L", "Rbar_opt")),
    "slab": (st_slab.records_to_dataframe_q2d, ("potential", "alpha", "gamma", "Lz", "N", "L",
                                                "kF")),
    "balanced": (st_bal.records_to_dataframe_balanced, ("kFas", "include_same_species", "N_up",
                                                        "N", "L", "kF")),
    "bcs": (st_bcs.records_to_dataframe_bcs, ("kFa", "model", "include_same_species", "N_up", "N",
                                              "L", "kF")),
}


def gas_of_case(name):
    return name.split("_")[0]


# ################################################################################
# Sweep machinery: what a driver asks to run
# ################################################################################



def _plain(x):
    """JSON-ready canonical form of task arguments."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x)
    return x


def task_summary(task):
    """(function name, arguments, key) of one queued (point, method) run."""
    return dict(fn=task.fn.__name__, kwargs=_plain(task.kwargs), key=_plain(task.key))


class SweepTaskLog:
    """Context manager recording every task the sweeps queue. run=False
    queues and drops them (nothing runs, nothing is cached); run=True runs
    them as usual."""

    def __init__(self, run=False):
        self.run, self.tasks, self.batches = run, [], []

    def __enter__(self):
        self._orig = sweeps.run_sweep_tasks

        def spy(tasks, results, save, **kw):
            tasks = list(tasks)
            self.tasks.extend(tasks)
            self.batches.append(len(tasks))
            if self.run:
                return self._orig(tasks, results, save, **kw)
        sweeps.run_sweep_tasks = spy
        return self

    def __exit__(self, *exc):
        sweeps.run_sweep_tasks = self._orig
        return False

    def summaries(self):
        return [task_summary(t) for t in self.tasks]


def point_seed(seed_base, *coords):
    return sweeps.point_seed(seed_base, *coords)


def _wrapper_calls():
    """Every figure wrapper, called as its production default but cached in
    a given path and without the run. name -> (callable(path), slow); the slow
    ones spend 20-70 s on their theory curves (Argonne and cold-atom effective-
    range integrals), which run even with nothing to plot."""
    q = dict(show=False, parallel=False)
    return {
        "reproduce_bertaina_figure1": (lambda p: st_pol.reproduce_bertaina_figure1(
            save_path=p, plot=False, verbose=False, **q), False),
        "reproduce_bertaina_figure3": (lambda p: st_bal.reproduce_bertaina_figure3(
            save_path=p, plot=False, verbose=False, **q), False),
        "reproduce_gc10_figure3": (lambda p: st_bcs.reproduce_gc10_figure3(save_path=p, **q),
                                   True),
        "reproduce_gc08_cold_atoms": (lambda p: st_bcs.reproduce_gc08_cold_atoms(save_path=p,
                                                                                 **q), True),
        "reproduce_chang2004_crossover": (lambda p: st_bcs.reproduce_chang2004_crossover(
            save_path=p, **q), True),
        "reproduce_fgg12_effective_range": (lambda p: st_bcs.reproduce_fgg12_effective_range(
            save_path=p, **q), False),
        "crossover_q2d": (lambda p: st_slab.crossover_q2d(save_path=p, plot=False,
                                                          verbose=False, **q), False),
        "coupling_q2d": (lambda p: st_slab.coupling_q2d(save_path=p, plot=False, verbose=False,
                                                        **q), False),
        "clock_window_q2d": (lambda p: st_slab.clock_window_q2d(save_path=p, plot=False,
                                                                verbose=False, **q), False),
    }


WRAPPER_CALLS = _wrapper_calls()


def wrapper_tasks(name, path):
    """The task list a figure wrapper queues on an empty cache at path."""
    with SweepTaskLog(run=False) as log:
        WRAPPER_CALLS[name][0](path)
    return log.summaries()
