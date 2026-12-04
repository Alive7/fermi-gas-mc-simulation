"""The spin-polarized sphere gas in a slab L x L x Lz, periodic in every
direction: the 3D <-> quasi-2D crossover, set by gamma = kF Lz/(2 pi).

Everything but the geometry is the polarized gas's (qmc.gases.polarized): the
orbitals are the slab's bands (RealPlaneWaves.slab), the density is the one
the bands give at the threshold kF (choose_N_q2d), and VMC steps 0.3 Lz along
z. The pair-product step's table must fit inside half the shorter side, so a
pair meets one periodic image of its partner per step (pp_tau_cap_q2d).
"""

import time

import numpy as np

from qmc.gases.polarized import (DMC_N_MIN_FLOOR, choose_tau, optimize_sphere_trial,
                                 sphere_potential)
from qmc.geometry import PeriodicBox
from qmc.methods.pair_product import PP_NODE, PP_TAU_EF
from qmc.orbitals import RealPlaneWaves, find_valid_N_slab, signed_band_count
from qmc.points import Pilot, _population_check_core, _vmc_delta, dmc_hooks, dmc_point, vmc_point
from qmc.potentials import resolve_potential
from qmc.records import _flag_label
from qmc.system import Composition, System
from qmc.theory.polarized import kF_from_alpha
from qmc.theory.slab import _rho_at


def resolve_Lz(alpha, potential, Lz=None, gamma=None, Rs=1.0):
    """Exactly one of Lz or gamma = kF Lz/(2 pi) in, both out, with
    kF = (alpha/v)^(1/3). gamma is the input to use: band occupancy follows
    it, so an alpha sweep at fixed Lz would drift across the crossover. It is
    a thermodynamic-limit label; runs also report gamma_K from the finite
    system's own threshold K_fermi.
    """
    if (Lz is None) == (gamma is None):
        raise ValueError(
            "resolve_Lz: give exactly one of Lz or gamma "
            f"(got Lz={Lz!r}, gamma={gamma!r}). gamma = kF*Lz/(2*pi) is the "
            "dimensionless confinement parameter; Lz is the raw box length.")
    _, v, _ = resolve_potential(potential, Rs)
    kF = kF_from_alpha(alpha, v)
    if Lz is None:
        if not (gamma > 0):
            raise ValueError(f"resolve_Lz: gamma must be positive, got {gamma!r}")
        Lz = 2 * np.pi * gamma / kF
    else:
        if not (Lz > 0):
            raise ValueError(f"resolve_Lz: Lz must be positive, got {Lz!r}")
        gamma = kF * Lz / (2 * np.pi)
    return float(Lz), float(gamma)


def choose_N_q2d(alpha, potential, Lz, Rs=1.0, safety=2.0,
                                     n_min_floor=7, n_max_cap=800, max_offset=15,
                                     aspect_min=1.0):
    """
    N and L = sqrt(N/(rho Lz)) for the slab at given Lz, at the density the
    slab's own bands give at threshold kF, rho = _rho_at(kF, Lz).
    The bulk kF^3/(6 pi^2) would build a box whose threshold is not kF (off by
    up to a factor 2 in thin slabs, the effective coupling drifting 7x across a
    fixed-alpha sweep). With rho, the finite-N T0 matches the closed-form free
    energy to 4-5 figures.

    N is the closed shell nearest whichever demands more:
    (1) BOX SAFETY on both L and Lz (L/2, Lz/2 >= safety Rs). The Lz side
        cannot be met by growing N, so this raises at once if it fails.
    (2) ASPECT RATIO L >= aspect_min Lz, without which a large-gamma sweep
        would build a rod that never approaches bulk. Bulk-like runs need N in
        the hundreds; n_max_cap raises rather than return a worse geometry.

    Returns (N, L).
    """
    if Lz < 2 * safety * Rs:
        raise ValueError(
            f"choose_N_q2d: Lz={Lz:.4g} is below the minimum-image "
            f"safety floor 2*safety*Rs={2 * safety * Rs:.4g}. z is periodic here, so a "
            f"particle could see its own periodic z-image "
            f"within the interaction range -- this Lz is not a valid periodic box for this "
            f"Rs regardless of N. Raise Lz, lower Rs, or lower `safety` if you understand "
            f"the tradeoff.")

    K0, v, R = resolve_potential(potential, Rs)
    kF = (alpha / v) ** (1 / 3)
    n3D = _rho_at(kF, Lz)
    n_needed_safety = n3D * Lz * (2 * safety * Rs) ** 2
    n_needed_aspect = n3D * aspect_min**2 * Lz**3
    N_target = int(np.ceil(max(n_min_floor, n_needed_safety, n_needed_aspect)))

    def L_of_N(N):
        return (N / (n3D * Lz)) ** 0.5

    N, L, _ = find_valid_N_slab(N_target, L_of_N, Lz, max_offset=max_offset)
    if N > n_max_cap:
        raise ValueError(f"choose_N_q2d: needs N={N} > n_max_cap={n_max_cap} "
                          f"for alpha={alpha:.3g}, Lz={Lz:.3g}. Raise n_max_cap (large-Lz "
                          f"bulk-convergence targets are genuinely expensive) or lower "
                          f"aspect_min if you don't need the bulk-convergence geometry "
                          f"for this call.")
    return N, L


# The pair table spans the core plus 6 sqrt(tau), and its last node is then
# rounded onto the finite-difference grid, whose step is at most sqrt(tau)/30
# (PairPropagator's fd_per_feature): one step of margin covers the rounding.
PP_Q2D_TABLE_MARGIN = 6.0 + 1.0 / 30


def pp_tau_cap_q2d(L, Lz, Rs):
    """The largest tau at which the free-space pair table (core + 6 sqrt(tau),
    plus the grid rounding of its last node) reaches no further than half the
    shorter side of the L x L x Lz box, so a pair meets at most one periodic
    image of its partner within one step."""
    free = 0.5 * min(L, Lz) - Rs
    if free <= 0:
        raise ValueError(f"pp_tau_cap_q2d: half the shorter box side, {0.5 * min(L, Lz):.4g}, "
                         f"does not clear the core Rs={Rs:g}")
    return (free / PP_Q2D_TABLE_MARGIN) ** 2


# ################################################################################
# The drivers
# ################################################################################

def slab_step(N, L, Lz):
    """VMC's largest displacement per axis: 0.15 of the in-plane spacing
    L/sqrt(N) in x and y, 0.3 Lz along the confinement."""
    return np.array([0.15 * L / np.sqrt(N), 0.15 * L / np.sqrt(N), 0.3 * Lz])


def _prepare(alpha, potential, gamma, N, Rs, sr_kwargs, seed, verbose, safety, n_min_floor,
             aspect_min, n_max_cap, jastrow="s"):
    """The geometry and the SR-optimized trial (Jastrow form jastrow, as in
    qmc.gases.polarized) at one point, and the record identity. N=None auto-selects via choose_N_q2d; an explicit N builds L
    from the same confined density, so both paths give the same box."""
    Lz, gamma = resolve_Lz(alpha, potential, None, gamma, Rs)
    K0, v, _ = resolve_potential(potential, Rs)
    kF = (alpha / v) ** (1 / 3)
    if N is None:
        N, L = choose_N_q2d(alpha, potential, Lz, Rs=Rs, safety=safety, n_min_floor=n_min_floor,
                            aspect_min=aspect_min, n_max_cap=n_max_cap)
    else:
        L = (N / (_rho_at(kF, Lz) * Lz)) ** 0.5
    if min(L, Lz) / 2 * 0.98 <= Rs * 1.05:
        raise ValueError(
            f"no valid Jastrow healing length exists at Lz={Lz:.4g}, Rs={Rs:.4g}: Rbar must "
            f"satisfy Rs < Rbar < min(L,Lz)/2 = {min(L, Lz) / 2:.4g}, and that window is "
            f"empty. A pair correlated out to Rbar interacts with more than one z-image once "
            f"Rbar > Lz/2, so this needs Lz >~ 2.2 Rs; choose_N_q2d's default safety=2.0 "
            f"(Lz >= 4 Rs) guarantees it. Raise Lz or `safety`.")
    system = System(PeriodicBox((L, L, Lz)), Composition((N,)), {0: sphere_potential(Rs, K0)})
    orb = RealPlaneWaves.slab(N, L, Lz)
    step = slab_step(N, L, Lz)
    t0 = time.time()
    sr, vmc = optimize_sphere_trial(system, orb, potential, Rs, K0, kF, seed, sr_kwargs,
                                    verbose, step=step, jastrow=jastrow)
    t_sr = time.time() - t0
    EF, T0 = 0.5 * kF**2, orb.kinetic()
    nz = np.rint(orb.k[:, 2] * Lz / (2 * np.pi)).astype(int).tolist()
    Rbar_opt = float(sr.params[0])
    identity = dict(alpha=alpha, potential=potential, N=N, Rs=Rs, Lz=Lz, kF=kF, EF=EF, L=L,
                    T0=T0, eps_free=T0 / N / EF, n_bands=signed_band_count(nz),
                    n_abs_nz=len(set(nz)), K_fermi=orb.K_fermi, gamma=gamma,
                    gamma_K=orb.K_fermi * Lz / (2 * np.pi), Rbar_opt=Rbar_opt, jastrow=jastrow)
    return dict(system=system, trial=sr.trial, R0=vmc.R[:1], sr=sr, t_sr=t_sr, step=step,
                N=N, L=L, Lz=Lz, kF=kF, EF=EF, T0=T0, Rbar_opt=Rbar_opt, identity=identity)


def _label(potential, alpha, p):
    return _flag_label(potential=potential, alpha=alpha, gamma=round(p['identity']['gamma'], 4),
                       N=p['N'])


def run_vmc_q2d(alpha, potential, gamma, N=None, Rs=1.0,
                sr_n_iters=15, sr_n_samples=300, sr_n_equil=40,
                prod_n_equil=500, prod_n_prod=3000,
                seed=0, verbose=False, safety=2.0,
                aspect_min=1.0, n_max_cap=800,
                target_rel_err=0.05, n_seeds_max=16,
                adaptive_effort=True, block_trust=None, jastrow="s"):
    """
    VMC (SR-optimized Rbar) for the periodic 3D<->quasi-2D crossover gas.

    gamma sets the confinement; Lz = 2 pi gamma/kF (resolve_Lz) is recorded.
    N=None auto-selects the geometry. Seed averaging follows the shared effort
    policy (qmc.points); adaptive_effort=False or target_rel_err=None reports
    the single pilot run. jastrow is the Jastrow form, 's' or 'p'
    (qmc.gases.polarized, THE JASTROW FORM). The main record fields:

        delta     (E - T0)/(N EF), the interaction energy to plot
        err       its error (max of seed scatter and block error, or
                  VMC_BLOCK_TRUST * the block error for a single run)
        eps       E/(N EF); eps_free = T0/(N EF), this box's free baseline
        n_bands   occupied kz levels, 2 floor(gamma) + 1 in the limit
        K_fermi   the box's own threshold, gamma_K the confinement it implies
        vmc_Z, difficulty_tier, n_seeds, ...  effort-policy diagnostics
    """
    t0 = time.time()
    p = _prepare(alpha, potential, gamma, N, Rs,
                 dict(n_iters=sr_n_iters, n_samples_per_iter=sr_n_samples,
                      n_equil_per_iter=sr_n_equil),
                 seed, verbose, safety, 33, aspect_min, n_max_cap, jastrow)
    fields, n_extra = vmc_point(
        p['system'], p['trial'], p['N'], p['EF'], p['T0'], seed=seed,
        label=_label(potential, alpha, p), n_equil=prod_n_equil, n_prod=prod_n_prod,
        adaptive_effort=adaptive_effort, target_rel_err=target_rel_err,
        n_seeds_max=n_seeds_max, block_trust=block_trust, verbose=verbose, step=p['step'])
    return dict(p['identity'], Rbar_traj=p['sr'].trajectory[:, 0].tolist(),
                Rbar_per_seed=[p['Rbar_opt']] * n_extra,
                eps=p['identity']['eps_free'] + fields['delta'], t_sr=p['t_sr'],
                t_total=time.time() - t0, **fields)


def run_dmc_q2d(alpha, potential, gamma, N=None, Rs=1.0,
                taus=None, n_taus=3, fit_degree=1,
                n_walkers=100, dmc_equil_gen=100,
                dmc_prod_gen=250, kappa=0.5,
                sr_kwargs=None, seed=0, verbose=False,
                safety=2.0, tau_safety=0.1,
                tau_max_cap=0.002, vmc_n_equil=300,
                vmc_n_prod=1500, aspect_min=1.0,
                n_max_cap=800, equal_projection_time=True,
                block_trust=None, adaptive_effort=True,
                effort_overrides=None, n_min_floor=DMC_N_MIN_FLOOR,
                pair_propagator=False, pp_tau_EF=None,
                pp_proj_equil_EF=2.0, pp_proj_prod_EF=5.0, jastrow=None, pp_node=None):
    """tau -> 0 DMC for the periodic slab (the point machinery, qmc.points).
    tau_max_cap defaults tighter than in bulk (0.002): a looser step let
    walkers reach the near-core region and blew up the error bar.

    pair_propagator=True takes the pair-product step: tau_max = pp_tau_EF/EF,
    capped by pp_tau_cap_q2d, with generation counts from pp_proj_*_EF and the
    pair-product calibration (PP_EFFORT, DMC_PP_BLOCK_TRUST); the record is
    tagged method='dmc_pp' and carries tau_max and pp_tau_capped.

    block_trust: None floors the error at DMC_BLOCK_TRUST = 2.4 (most
    standard-step points here measure their own, median ~2.8, through the
    replicates) or DMC_PP_BLOCK_TRUST[pp_node] for the pair-product step.

    jastrow: the Jastrow form; None takes 'p' for the pair-product step, 's'
    otherwise.
    pp_node: the pair-product step's node treatment ('kill', 'planar', 'image';
    qmc.methods.pair_product NODE CROSSING); None takes PP_NODE. The record
    carries it.

    Returns run_vmc_q2d's geometry fields plus eps/delta/err for DMC (tau -> 0)
    and the VMC companion on the same trial function, the per-tau data and the
    effort fields.
    """
    t0 = time.time()
    if jastrow is None:
        jastrow = "p" if pair_propagator else "s"
    node = PP_NODE if pp_node is None else pp_node
    p = _prepare(alpha, potential, gamma, N, Rs, sr_kwargs, seed, verbose, safety, n_min_floor,
                 aspect_min, n_max_cap, jastrow)
    tau_max = choose_tau(p['kF'], p['Rbar_opt'], Rs, safety=tau_safety, tau_max_cap=tau_max_cap)
    pp = {}
    if pair_propagator:
        # tau set by the spacing, capped so the pair table fits inside half the
        # shorter box side
        tau_pp = (PP_TAU_EF if pp_tau_EF is None else pp_tau_EF) / p['EF']
        cap = pp_tau_cap_q2d(p['L'], p['Lz'], Rs)
        tau_max = min(tau_pp, cap)
        pp = dict(pair_propagator=True, tau_max=tau_max, pp_tau_capped=bool(cap < tau_pp),
                  pp_node=node)
        dmc_equil_gen = int(np.ceil(pp_proj_equil_EF / (p['EF'] * tau_max)))
        dmc_prod_gen = int(np.ceil(pp_proj_prod_EF / (p['EF'] * tau_max)))
    fields = dmc_point(
        p['system'], p['trial'], p['N'], p['EF'], p['T0'], tau_max, _label(potential, alpha, p),
        seed=seed, fit_seed=seed + 2, R0=p['R0'], pair_propagator=pair_propagator, kappa=kappa,
        step=p['step'], verbose=verbose, pp_node=node, taus=taus, n_taus=n_taus,
        fit_degree=fit_degree,
        n_walkers=n_walkers, dmc_equil_gen=dmc_equil_gen, dmc_prod_gen=dmc_prod_gen,
        equal_projection_time=equal_projection_time, block_trust=block_trust,
        adaptive_effort=adaptive_effort, effort_overrides=effort_overrides,
        vmc_kwargs=dict(n_equil=vmc_n_equil, n_prod=vmc_n_prod))
    ident = p['identity']
    return dict(ident, **pp, eps_vmc=ident['eps_free'] + fields['delta_vmc'],
                eps_dmc=ident['eps_free'] + fields['delta_dmc'], t_total=time.time() - t0,
                **fields)


def run_dmc_population_check_q2d(alpha, potential, gamma, N=None, Rs=1.0,
                                 tau=None, n_walkers_list=(50, 200),
                                 dmc_equil_gen=100,
                                 dmc_prod_gen=250, kappa=0.5,
                                 sr_kwargs=None, seed=0, verbose=False,
                                 safety=2.0, tau_safety=0.1,
                                 tau_max_cap=0.002, vmc_n_equil=300,
                                 vmc_n_prod=1500, aspect_min=1.0,
                                 n_max_cap=800, jastrow="s"):
    """Population-control check for the periodic slab (_population_check_core)."""
    t0 = time.time()
    p = _prepare(alpha, potential, gamma, N, Rs, sr_kwargs, seed, verbose, safety,
                 DMC_N_MIN_FLOOR, aspect_min, n_max_cap, jastrow)
    if tau is None:
        tau = choose_tau(p['kF'], p['Rbar_opt'], Rs, safety=tau_safety, tau_max_cap=tau_max_cap)
    pilot = Pilot(p['system'], p['trial'], np.random.default_rng(seed + 1000), R=p['R0'],
                  step=p['step'])
    delta_vmc, err_delta_vmc, _, _ = _vmc_delta(pilot, p['N'], p['EF'], p['T0'],
                                                n_equil=vmc_n_equil, n_prod=vmc_n_prod, n_blocks=20)
    chk = _population_check_core(pilot, p['N'], p['EF'], p['T0'], tau, list(n_walkers_list),
                                 dmc_equil_gen, dmc_prod_gen, seed + 2, verbose=verbose,
                                 **dmc_hooks(p['system'], p['trial'], kappa=kappa,
                                             vmc_step=p['step']))
    return dict(p['identity'], tau=tau, delta_vmc=delta_vmc, err_vmc=err_delta_vmc,
                t_total=time.time() - t0, method="dmc_popcheck", **chk)
