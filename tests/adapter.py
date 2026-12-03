"""The test suite's only contact with the engine's internals.

Test bodies ask for physics through the functions here: a trial wavefunction
as log Psi_T, local energy and drift at a configuration; a short DMC walk; a
tiny fixed-seed driver run. When the engine is reorganized, this file is
re-pointed at the new objects and the tests themselves stay unchanged.
Anything a test imports directly from the gas modules is public API (drivers,
scattering, theory, records), which the rework keeps.

Units are the engine's: hbar = m = 1, H = -sum lap/2 + V.
"""
from functools import lru_cache

import numpy as np

import qmc_balanced_fermi_gas as bal
import qmc_polarized_fermi_gas as core
import qmc_polarized_quasi2d_fermi_gas as slab


# ################################################################################
# Trial wavefunctions
# ################################################################################

class Trial:
    """One trial wavefunction in a fixed box.

    species: particle count of each species (one entry for a polarized gas).
    box: the three periods. radii: pair distances at which Psi_T or V is not
    smooth (hard cores, potential steps, healing distances, pairing cutoffs);
    finite differences must stay clear of them. T0: the free kinetic energy of
    the determinant(s), where one exists.

    Everything below takes a configuration as a list of (N_s, 3) arrays, one
    per species. log_psi and potential are built here from the trial's
    definition (orbitals, f(r), V(r)), independently of the engine's
    derivative code that local() exercises.
    """

    def __init__(self, name, kind, sampler, species, box, radii, T0=None, notes=""):
        self.name, self.kind, self.sampler = name, kind, sampler
        self.species, self.box = tuple(species), np.asarray(box, float)
        self.radii, self.T0, self.notes = tuple(r for r in radii if r), T0, notes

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
        s = self.sampler
        if self.kind == "slater":
            return [s.R.copy()]
        return [s.R_up.copy(), s.R_down.copy()]

    def sweep(self, n=1):
        for _ in range(n):
            self.sampler.sweep()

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
        s = self.sampler
        same, cross = self.pair_distances(R_list)
        if self.kind == "slater":
            sign, logdet = np.linalg.slogdet(s.basis.eval_all_particles(R_list[0]))
            return sign, logdet + self._ln_jastrow(s.jastrow, same[0], s.K0 is None)
        if self.kind == "balanced":
            su, lu = np.linalg.slogdet(s.basis_up.eval_all_particles(R_list[0]))
            sd, ld = np.linalg.slogdet(s.basis_down.eval_all_particles(R_list[1]))
            lnJ = self._ln_jastrow(s.jastrow_ud, cross.ravel(), True)
            if s.jastrow_ss is not None:
                lnJ += sum(self._ln_jastrow(s.jastrow_ss, d, True) for d in same)
            return su * sd, lu + ld + lnJ
        # Jastrow-BCS: det[phi(r_i - r_j')] times the pair Jastrows
        p = s.pairing
        Cu, Su = p.features(R_list[0])
        Cd, Sd = p.features(R_list[1])
        sign, logdet = np.linalg.slogdet(p.matrix(Cu, Su, Cd, Sd, cross))
        lnJ = self._ln_jastrow(s.jastrow_ud, cross.ravel(), False)
        if s.jastrow_ss is not None:
            lnJ += sum(self._ln_jastrow(s.jastrow_ss, d, False) for d in same)
        return sign, logdet + lnJ

    def _ln_jastrow(self, J, d, hard_core):
        if d.size == 0:
            return 0.0
        if hard_core and np.any(d <= J.Rs):
            return -np.inf
        return float(np.sum(np.log(J.f_array(np.asarray(d, float)))))

    def potential(self, R_list):
        s = self.sampler
        same, cross = self.pair_distances(R_list)
        if self.kind == "slater":
            return 0.0 if s.V0 is None else s.V0 * float(np.sum(same[0] < s.Rs))
        if self.kind == "balanced":
            return 0.0
        V = float(np.sum(s.V_ud(cross)))
        if s.V_ss is not None:
            V += sum(float(np.sum(s.V_ss(d))) for d in same if d.size)
        return V

    # ---- the engine's local energy (the code under test) ----
    def local(self, R_list):
        """(E_L, [drift per species]) from the engine's full-configuration
        kernel, the one DMC uses."""
        s = self.sampler
        if self.kind == "slater":
            if hasattr(s, "Lz"):
                out = slab.local_energy_and_drift_q2d_periodic(
                    R_list[0], s.basis, s.jastrow, s.L, s.Rs, s.Lz, V0=s.V0)
            else:
                out = core.local_energy_and_drift(R_list[0], s.basis, s.jastrow, s.L, s.Rs,
                                                  V0=s.V0)
            return out[0], [out[1]]
        if self.kind == "balanced":
            out = bal.local_energy_and_drift_balanced(
                R_list[0], R_list[1], s.basis_up, s.basis_down, s.jastrow_ud, s.jastrow_ss,
                s.L, s.Rs)
            return out[0], [out[1], out[2]]
        out = core.local_energy_and_drift_bcs(
            R_list[0], R_list[1], s.pairing, s.jastrow_ud, s.jastrow_ss, s.V_ud, s.V_ss, s.L,
            min_image_fn=s.min_image)
        return out[0], list(out[1])

    def vmc_local_energy(self):
        """The sampler's own local energy at its current configuration, from
        its incrementally updated state."""
        return float(self.sampler.local_energy())

    def incremental_drift(self):
        """Largest deviation of the sampler's incrementally updated inverse
        (Sherman-Morrison after every accepted move) from a fresh inverse at
        the same configuration, relative to the inverse's size."""
        s = self.sampler
        if self.kind == "slater":
            pairs = [(s.Phi_inv, s.basis.eval_all_particles(s.R))]
        elif self.kind == "balanced":
            pairs = [(s.Phi_up_inv, s.basis_up.eval_all_particles(s.R_up)),
                     (s.Phi_down_inv, s.basis_down.eval_all_particles(s.R_down))]
        else:
            # the BCS sampler rebuilds its inverse every sweep; check the
            # matrix it keeps, and the inverse after a partial sweep
            R = self.config()
            p = s.pairing
            d = self.pair_distances(R)[1]
            M = p.matrix(*p.features(R[0]), *p.features(R[1]), d)
            for i in range(s.N_up):
                s.try_move("up", i)
            R = self.config()
            d = self.pair_distances(R)[1]
            M2 = p.matrix(*p.features(R[0]), *p.features(R[1]), d)
            return max(float(np.max(np.abs(s.M - M2)) / np.max(np.abs(M2))),
                       float(np.max(np.abs(s.Minv @ M2 - np.eye(len(M2))))))
        return max(float(np.max(np.abs(inv @ A - np.eye(len(A))))) for inv, A in pairs)


def _slater_T0(basis):
    return 0.5 * float(np.sum(basis.ksq))


def _polarized(name, potential, alpha, N, Rs=1.0, rbar_frac=0.45, seed=11):
    K0, v, _ = core.resolve_potential(potential, Rs)
    kF = core.kF_from_alpha(alpha, v)
    L = (6 * np.pi**2 * N) ** (1 / 3) / kF
    Rbar = rbar_frac * L
    s = core.VMCSampler(N, L, Rs, Rbar, K0=K0, seed=seed)
    return Trial(name, "slater", s, (N,), (L, L, L), (Rs, Rbar), T0=_slater_T0(s.basis),
                 notes=f"polarized {potential}, alpha={alpha}, N={N}")


def _slab(name, potential, alpha, gamma, Rs=1.0, rbar_frac=0.45, n_min=7, seed=12):
    K0, v, _ = core.resolve_potential(potential, Rs)
    Lz, gamma = slab.resolve_Lz(alpha, potential, gamma=gamma, Rs=Rs)
    N, L = slab.choose_N_q2d(alpha, potential, Lz, Rs=Rs, n_min_floor=n_min, aspect_min=0.0)
    Rbar = rbar_frac * min(L, Lz)
    s = slab.VMCSamplerQ2DMultibandPeriodic(N, L, Lz, Rs, Rbar, K0=K0, seed=seed)
    return Trial(name, "slater", s, (N,), (L, L, Lz), (Rs, Rbar), T0=_slater_T0(s.basis),
                 notes=f"slab {potential}, alpha={alpha}, gamma={gamma:.3g}, N={N}, "
                       f"bands={np.unique(s.basis.nz).size}")


def _balanced(name, kFas, N_up, same_species, rbar_frac=0.45, seed=13):
    Rs = 1.0
    kF = kFas / Rs
    L = (3 * np.pi**2 * 2 * N_up) ** (1 / 3) / kF
    Rbar = rbar_frac * L
    s = bal.VMCSamplerBalanced(N_up, N_up, L, Rs, Rbar, Rbar_ss=(0.8 * Rbar if same_species
                                                                   else None), seed=seed)
    T0 = _slater_T0(s.basis_up) + _slater_T0(s.basis_down)
    return Trial(name, "balanced", s, (N_up, N_up), (L, L, L),
                 (Rs, Rbar, 0.8 * Rbar if same_species else None), T0=T0,
                 notes=f"balanced HS, kF*as={kFas}, N_up={N_up}, same species={same_species}")


def _bcs(name, kFa, N_up, model, same_species, d_frac=(0.35, 0.3), seed=14):
    """The drivers' trial function for one BCS point, with the LOCV healing
    distances set directly (fractions of L) instead of by the LOCV
    normalization, which costs a dozen LOCV solves for the same kind of f."""
    kF = 1.0
    L = (3 * np.pi**2 * 2 * N_up) ** (1 / 3) / kF
    pot = bal.bcs_potential(kFa, model=model, kF=kF)
    pot_ss = bal.bcs_same_spin_potential(kFa, model, pot, kF=kF) if same_species else None
    jud = core.LOCVJastrow(pot, d_frac[0] * L)
    jss = core.LOCVJastrow(pot_ss, d_frac[1] * L) if same_species else None
    pairing = bal.bcs_initial_pairing(kFa, N_up, L, kF=kF)
    s = core.VMCSamplerJastrowBCS(N_up, L, pairing, pot, jud, potential_ss=pot_ss,
                                  jastrow_ss=jss, seed=seed)
    return Trial(name, "bcs", s, (N_up, N_up), (L, L, L),
                 (jud.d, jss.d if jss is not None else None, pairing.r_cut),
                 notes=f"Jastrow-BCS {model}, kF*a={kFa}, N_up={N_up}, same species={same_species}")


def free_slater(N=7, L=6.0, seed=21):
    """A plane-wave Slater determinant with a Jastrow that has healed before
    any pair can get there: Psi_T is the free determinant."""
    s = core.VMCSampler(N, L, 1e-9, 2e-9, h_param=1e-10, seed=seed)
    return Trial("free_slater", "slater", s, (N,), (L, L, L), (), T0=_slater_T0(s.basis))


def free_slater_slab(N=9, L=5.0, Lz=3.0, seed=22):
    """free_slater in the periodic slab, with its kz bands."""
    s = slab.VMCSamplerQ2DMultibandPeriodic(N, L, Lz, 1e-9, 2e-9, h_param=1e-10, seed=seed)
    return Trial("free_slater_slab", "slater", s, (N,), (L, L, Lz), (), T0=_slater_T0(s.basis))


def two_body_pt(L=5.0, v0=0.95, mu=1.6, seed=1):
    """One up and one down particle with a Poschl-Teller attraction in a
    periodic box. The pairing function is positive everywhere and the LOCV f
    nodeless, so Psi_T has no nodes and DMC is exact for this problem; the
    exact energy is pt_box_ground_state."""
    P = core.PoschlTellerPotential(v0, mu)
    kv, sh, mult, _ = core.pairing_shells_cubic(L, 3)
    pair = core.BCSPairingFunction(kv, sh, mult, [1.0, 0.05, 0.01], 0.5, 1.0, L / 2)
    J = core.LOCVJastrow(P, 1.8)
    s = core.VMCSamplerJastrowBCS(1, L, pair, P, J, seed=seed)
    return Trial("two_body_pt", "bcs", s, (1, 1), (L, L, L), (J.d, L / 2))


def locv_pair(potential, d, L, seed=3):
    """One up and one down particle with Psi_T = f_LOCV(r) alone (constant
    pairing function): E_L = lambda exactly while r < d."""
    kv, sh, mult, _ = core.pairing_shells_cubic(L, 1)
    pair = core.BCSPairingFunction(kv, sh, mult, [1.0], 0.0, 1.0, L / 2)
    J = core.LOCVJastrow(potential, d)
    s = core.VMCSamplerJastrowBCS(1, L, pair, potential, J, seed=seed)
    return Trial("locv_pair", "bcs", s, (1, 1), (L, L, L), (J.d,)), J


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
    J = core.HardSphereJastrow(Rs, Rbar)
    return PairFunction(J, Rs, Rbar, None, J.k**2)


def soft_sphere_f(Rs, K0, Rbar):
    J = core.SoftSphereJastrow(Rs, K0, Rbar)
    V0 = K0**2 / Rs**2
    return PairFunction(J, 0.0, Rbar, lambda r: np.where(np.asarray(r) < Rs, V0, 0.0), J.kj**2)


def locv_f(potential, d=None, n_partner=None, d_max=None):
    """LOCV f at healing distance d, or with d from the LOCV normalization
    n_partner * int_0^d f^2 4 pi r^2 dr = 1."""
    if d is None:
        J = core.LOCVJastrow.from_locv_normalization(potential, n_partner, d_max)
    else:
        J = core.LOCVJastrow(potential, d)
    return PairFunction(J, 0.0, J.d, potential, J.lam)


def carlson_beta(b, r_cut):
    """r -> (beta_tilde, beta_tilde', beta_tilde'') of Carlson's short-range
    pairing orbital, cut off at r_cut."""
    return lambda r: core.carlson_beta_tilde(np.atleast_1d(np.asarray(r, float)), b, r_cut)


# ################################################################################
# Short DMC walks on a given trial
# ################################################################################

def _walk_hooks(t, pair_product):
    s = t.sampler
    if t.kind == "slater":
        if hasattr(s, "Lz"):
            if pair_product:
                return slab.pp_walk_hooks_q2d_periodic(s)
            return dict(
                init_walkers_fn=lambda v, n, sd: slab.init_walkers_q2d_periodic(v, n, seed=sd),
                run_population_fn=lambda w, tau, E, sd, ne, npr, nt:
                    slab.run_dmc_population_q2d_periodic(w, s.basis, s.jastrow, s.L, s.Rs, s.Lz,
                                                         tau, E, V0=s.V0, n_equil_gen=ne,
                                                         n_prod_gen=npr, n_target=nt, seed=sd))
        return core.pp_walk_hooks_polarized(s) if pair_product else {}
    if t.kind == "balanced":
        if pair_product:
            return bal.pp_walk_hooks_balanced(s)
        return dict(
            init_walkers_fn=lambda v, n, sd: bal.init_walkers_balanced(v, n, seed=sd),
            run_population_fn=lambda w, tau, E, sd, ne, npr, nt: bal.run_dmc_population_balanced(
                w, s.basis_up, s.basis_down, s.jastrow_ud, s.jastrow_ss, s.L, s.Rs, tau, E,
                n_equil_gen=ne, n_prod_gen=npr, n_target=nt, seed=sd))
    return core.pp_walk_hooks_bcs(s) if pair_product else core.bcs_walk_hooks(s)


def dmc_energy(t, tau, n_walkers=50, n_equil=50, n_prod=200, seed=5, pair_product=False):
    """Mixed-estimate total energy (E, blocked error) of one DMC walk at a
    single time step on trial t, with the standard or pair-product step."""
    out = core._dmc_delta_at_tau(t.sampler, 1, 1.0, 0.0, tau, n_walkers, n_equil, n_prod,
                                 0.5, seed, **_walk_hooks(t, pair_product))
    return float(out[2]), float(out[3])


def vmc_energy(t, n_sweeps, burn=300, n_blocks=25):
    """(mean, blocked error) of the sampler's local energy over n_sweeps sweeps."""
    t.sweep(burn)
    E = []
    for _ in range(n_sweeps):
        t.sweep()
        E.append(t.vmc_local_energy())
    return core.block_average(np.array(E), n_blocks)[:2]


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
    P = core.PoschlTellerPotential(v0, mu)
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


# ################################################################################
# Pair propagator
# ################################################################################

def pair_propagator(tau, channel="all", V=None, hard_core=0.0):
    """Object with log_ratio(r, r', cos theta) = ln[rho/rho_0] for one pair,
    H = -lap + V (relative motion), and primitive_log(r, r')."""
    return core.pair_propagator_for(tau, channel, V=V, hard_core=hard_core)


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

# name -> (callable(seed) -> record, method, slow). One point per gas and
# method, at the smallest settings that still run every stage of the driver.
GOLDEN_CASES = {
    "polarized_vmc_SS12": (lambda sd: core.run_vmc("SS12", 0.3, N=7, seed=sd, **QUICK_VMC),
                           "vmc", False),
    "polarized_vmc_HS": (lambda sd: core.run_vmc("HS", 0.3, N=7, seed=sd, **QUICK_VMC),
                         "vmc", False),
    "balanced_vmc_intra": (lambda sd: bal.run_vmc_balanced(
        0.5, N_up=7, include_same_species=True, seed=sd, **QUICK_VMC_BAL), "vmc", False),
    "slab_vmc_HS": (lambda sd: slab.run_vmc_q2d(0.1, "HS", 1.0, seed=sd, **QUICK_VMC),
                    "vmc", False),
    "bcs_vmc_neutron": (lambda sd: bal.run_vmc_bcs(-5.0, N_up=7, model="neutron", seed=sd,
                                                   **QUICK_VMC_BCS), "vmc", False),
    "polarized_dmc_SS12": (lambda sd: core.run_dmc("SS12", 0.3, N=7, seed=sd, **QUICK_DMC),
                           "dmc", True),
    "polarized_dmc_pp_HS": (lambda sd: core.run_dmc("HS", 0.1, N=7, seed=sd,
                                                    pair_propagator=True,
                                                    **dict(QUICK_DMC, **QUICK_PP)),
                            "dmc_pp", True),
    "balanced_dmc_intra": (lambda sd: bal.run_dmc_balanced(
        0.5, N_up=7, include_same_species=True, seed=sd, **QUICK_DMC_BAL), "dmc", True),
    "balanced_dmc_pp_intra": (lambda sd: bal.run_dmc_balanced(
        0.5, N_up=7, include_same_species=True, seed=sd, pair_propagator=True,
        **dict(QUICK_DMC_BAL, **QUICK_PP)), "dmc_pp", True),
    "bcs_dmc_neutron": (lambda sd: bal.run_dmc_bcs(-5.0, N_up=7, model="neutron", seed=sd,
                                                   **QUICK_DMC_BCS), "dmc", True),
    "bcs_dmc_pp_neutron": (lambda sd: bal.run_dmc_bcs(-5.0, N_up=7, model="neutron", seed=sd,
                                                      pair_propagator=True, pp_tau_EF=0.01,
                                                      **QUICK_DMC_BCS), "dmc_pp", True),
    "slab_dmc_HS": (lambda sd: slab.run_dmc_q2d(0.1, "HS", 1.0, seed=sd,
                                                **dict(QUICK_DMC, n_min_floor=7)), "dmc", True),
    "slab_dmc_pp_HS": (lambda sd: slab.run_dmc_q2d(0.1, "HS", 1.0, seed=sd, pair_propagator=True,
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
    return core.record_method(record)


_GOLDEN_RUNS = {}


def golden_record(name, seed=GOLDEN_TEST_SEED):
    """run_golden_case, run once per session and shared (a deep copy each time)."""
    import copy
    if (name, seed) not in _GOLDEN_RUNS:
        _GOLDEN_RUNS[(name, seed)] = run_golden_case(name, seed)
    return copy.deepcopy(_GOLDEN_RUNS[(name, seed)])


# each gas's tidy-frame builder and the identity columns its records must fill
FRAMES = {
    "polarized": (core.records_to_dataframe, ("potential", "alpha", "N", "Rs", "v", "R", "kF", "EF",
                                              "L", "Rbar_opt")),
    "slab": (slab.records_to_dataframe_q2d, ("potential", "alpha", "gamma", "Lz", "N", "L", "kF")),
    "balanced": (bal.records_to_dataframe_balanced, ("kFas", "include_same_species", "N_up", "N",
                                                     "L", "kF")),
    "bcs": (bal.records_to_dataframe_bcs, ("kFa", "model", "include_same_species", "N_up", "N",
                                           "L", "kF")),
}


def gas_of_case(name):
    return name.split("_")[0]


# ################################################################################
# Sweep machinery: what a driver asks to run
# ################################################################################

DMC_METHODS = core.DMC_METHODS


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
        self._orig = core.run_sweep_tasks

        def spy(tasks, results, save, **kw):
            tasks = list(tasks)
            self.tasks.extend(tasks)
            self.batches.append(len(tasks))
            if self.run:
                return self._orig(tasks, results, save, **kw)
        core.run_sweep_tasks = spy
        return self

    def __exit__(self, *exc):
        core.run_sweep_tasks = self._orig
        return False

    def summaries(self):
        return [task_summary(t) for t in self.tasks]


def point_seed(seed_base, *coords):
    return core.point_seed(seed_base, *coords)


def _wrapper_calls():
    """Every figure wrapper, called as its production default but cached in
    a given path and without the run. name -> (callable(path), slow); the slow
    ones spend 20-70 s on their theory curves (Argonne and cold-atom effective-
    range integrals), which run even with nothing to plot."""
    q = dict(show=False, parallel=False)
    return {
        "reproduce_bertaina_figure1": (lambda p: core.reproduce_bertaina_figure1(
            save_path=p, plot=False, verbose=False, **q), False),
        "reproduce_bertaina_figure3": (lambda p: bal.reproduce_bertaina_figure3(
            save_path=p, plot=False, verbose=False, **q), False),
        "reproduce_gc10_figure3": (lambda p: bal.reproduce_gc10_figure3(save_path=p, **q), True),
        "reproduce_gc08_cold_atoms": (lambda p: bal.reproduce_gc08_cold_atoms(save_path=p, **q),
                                      True),
        "reproduce_chang2004_crossover": (lambda p: bal.reproduce_chang2004_crossover(
            save_path=p, **q), True),
        "reproduce_fgg12_effective_range": (lambda p: bal.reproduce_fgg12_effective_range(
            save_path=p, **q), False),
        "crossover_q2d": (lambda p: slab.crossover_q2d(save_path=p, plot=False, verbose=False, **q),
                          False),
        "coupling_q2d": (lambda p: slab.coupling_q2d(save_path=p, plot=False, verbose=False, **q),
                         False),
        "clock_window_q2d": (lambda p: slab.clock_window_q2d(save_path=p, plot=False,
                                                             verbose=False, **q), False),
    }


WRAPPER_CALLS = _wrapper_calls()


def wrapper_tasks(name, path):
    """The task list a figure wrapper queues on an empty cache at path."""
    with SweepTaskLog(run=False) as log:
        WRAPPER_CALLS[name][0](path)
    return log.summaries()
