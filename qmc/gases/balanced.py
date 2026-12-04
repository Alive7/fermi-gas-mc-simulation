"""The spin-balanced two-component gas of hard spheres [Bertaina et al., Sec. II]:
the sphere acts between opposite spins always, and between equal spins in the
'with intra' model (include_same_species) or not at all ('only inter').

The trial is one determinant per species times Jastrows: opposite spins heal at
Rbar_ud, equal spins at Rbar_ss, one factor shared by up-up and down-down (N_up
= N_down). SR steps the two channels in turn (block-coordinate descent: they
act on disjoint pairs, so they couple weakly). Opposite-spin pairs are s-wave,
whose optimum grows with the spacing, so that channel starts at 2.8/kF;
equal-spin pairs are p-wave and start as the polarized gas's do (WHERE SR
STARTS, qmc.gases.polarized).
"""

import time

import numpy as np

from qmc.gases.polarized import (DMC_N_MIN_FLOOR, choose_N, choose_tau, newton_sr,
                                 sr_start_Rbar)
from qmc.geometry import PeriodicBox
from qmc.methods.pair_product import PP_NODE, PP_TAU_EF
from qmc.methods.vmc import VMC
from qmc.orbitals import RealPlaneWaves
from qmc.pairfunctions import HardSphereJastrow
from qmc.points import (SR_CHAINS, Pilot, _population_check_core, _vmc_delta, dmc_hooks,
                        dmc_point, vmc_point)
from qmc.potentials import HardSphere
from qmc.records import _flag_label
from qmc.system import Composition, System
from qmc.wavefunctions import Jastrow, SlaterProduct, Trial


def _prepare(kFas, N_up, Rs, include_same_species, sr_kwargs, seed, verbose):
    """The SR-optimized trial at one point, its energy scales and the record
    identity (include_same_species already a real bool, so cache matching works)."""
    kF = kFas / Rs
    L = (N_up / (kF**3 / (6 * np.pi**2))) ** (1 / 3)
    EF = 0.5 * kF**2
    pots = {(0, 1): HardSphere(Rs)}
    if include_same_species:
        pots.update({0: HardSphere(Rs), 1: HardSphere(Rs)})
    system = System(PeriodicBox.cube(L), Composition((N_up, N_up)), pots)
    orb = RealPlaneWaves.closed_shells(N_up, L)
    kw = dict(sr_kwargs or {})
    n_iters = kw.pop("n_outer", 15)
    Rbar_ud = kw.pop("Rbar_ud_init", None)
    Rbar_ss = kw.pop("Rbar_ss_init", None)
    if Rbar_ud is None:
        Rbar_ud = float(np.clip(2.8 / kF, Rs * 1.5, L / 2 * 0.9))
    jas = {(0, 1): HardSphereJastrow(Rs, Rbar_ud)}
    if include_same_species:
        if Rbar_ss is None:
            Rbar_ss = sr_start_Rbar(kF, 'HS', Rs, L / 2)
        ss = HardSphereJastrow(Rs, Rbar_ss)
        jas.update({0: ss, 1: ss})
    trial = Trial(SlaterProduct([orb, orb]), Jastrow(jas))
    groups = trial.param_groups()
    blocks = [groups[(0, 1)]] + ([groups[(0, 0)]] if include_same_species else [])
    vmc = VMC(system, trial, np.random.default_rng(seed), n_chains=SR_CHAINS)
    t0 = time.time()
    sr = newton_sr(n_iters=n_iters, verbose=verbose, **kw).run(vmc, blocks=blocks)
    t_sr = time.time() - t0
    i_ud = int(groups[(0, 1)][0])
    i_ss = int(groups[(0, 0)][0]) if include_same_species else None
    Rbar_ud_opt = float(sr.params[i_ud])
    Rbar_ss_opt = float(sr.params[i_ss]) if include_same_species else None
    T0 = 2 * orb.kinetic()
    identity = dict(kFas=kFas, alpha=kFas**3 / 3, N_up=N_up, N_down=N_up, N=2 * N_up, Rs=Rs,
                    include_same_species=include_same_species, kF=kF, EF=EF, L=L,
                    K_fermi=orb.K_fermi, Rbar_ud_opt=Rbar_ud_opt, Rbar_ss_opt=Rbar_ss_opt)
    traj = dict(Rbar_ud_traj=sr.trajectory[:, i_ud].tolist(),
                Rbar_ss_traj=sr.trajectory[:, i_ss].tolist() if include_same_species else [])
    return dict(system=system, trial=sr.trial, R0=vmc.R[:1], N=2 * N_up, EF=EF, T0=T0, kF=kF,
                Rbar_ud_opt=Rbar_ud_opt, Rbar_ss_opt=Rbar_ss_opt, t_sr=t_sr, traj=traj,
                identity=identity)


def _tau_max(p, Rs, tau_safety):
    """The tighter of choose_tau over the active channels."""
    tau = choose_tau(p['kF'], p['Rbar_ud_opt'], Rs, safety=tau_safety)
    if p['Rbar_ss_opt'] is not None:
        tau = min(tau, choose_tau(p['kF'], p['Rbar_ss_opt'], Rs, safety=tau_safety))
    return tau


def run_vmc_balanced(kFas, N_up=None, Rs=1.0, include_same_species=True,
                     sr_n_outer=15, sr_n_samples=300, sr_n_equil=40,
                     prod_n_equil=500, prod_n_prod=3000,
                     seed=0, verbose=False, safety=2.0, n_max_cap=400,
                     adaptive_effort=True, target_rel_err=0.05, n_seeds_max=16):
    """
    VMC (with SR-optimized Jastrow healing length(s)) for the spin-balanced
    two-component HS gas at the given kFas = kF*as (as=Rs for HS).

    include_same_species=True is the paper's full model, False the
    interspecies-only one.

    N_up : fermions per species, a closed shell; None uses choose_N with the
        HS alpha = kFas^3/3 (the same box-safety condition).

    Returns the point's parameters, the SR trajectories, delta, err,
    eps = E/(N EF) = 3/5 + delta, E, err_E, timings and method='vmc'.
    """
    include_same_species = bool(include_same_species)
    t0 = time.time()
    if N_up is None:
        N_up = choose_N(kFas**3 / 3, 'HS', Rs, safety=safety, n_min_floor=33,
                        n_max_cap=n_max_cap)
    p = _prepare(kFas, N_up, Rs, include_same_species,
                 dict(n_outer=sr_n_outer, n_samples_per_iter=sr_n_samples,
                      n_equil_per_iter=sr_n_equil), seed, verbose)
    fields, n_extra = vmc_point(
        p['system'], p['trial'], p['N'], p['EF'], p['T0'], seed=seed,
        label=_flag_label(kFas=kFas, N_up=N_up), n_equil=prod_n_equil, n_prod=prod_n_prod,
        adaptive_effort=adaptive_effort, target_rel_err=target_rel_err,
        n_seeds_max=n_seeds_max, verbose=verbose)
    return dict(p['identity'], **p['traj'],
                Rbar_per_seed=[[p['Rbar_ud_opt'], p['Rbar_ss_opt']]] * n_extra,
                eps=0.6 + fields['delta'], t_sr=p['t_sr'], t_total=time.time() - t0, **fields)


def run_dmc_balanced(kFas, N_up=None, Rs=1.0, include_same_species=True,
                     taus=None, n_taus=3, tau_safety=0.1, fit_degree=1,
                     n_walkers=100, dmc_equil_gen=100, dmc_prod_gen=250,
                     kappa=0.5, vmc_n_equil=200, vmc_n_prod=2000,
                     sr_kwargs=None, seed=0, verbose=False,
                     safety=2.0, n_max_cap=200, equal_projection_time=True,
                     block_trust=None, adaptive_effort=True,
                     effort_overrides=None, n_min_floor=DMC_N_MIN_FLOOR,
                     pair_propagator=False, pp_tau_EF=None, pp_proj_equil_EF=2.0,
                     pp_proj_prod_EF=5.0, pp_node=None):
    """tau -> 0 DMC for the balanced gas (the point machinery, qmc.points). The
    safe tau_max is the tighter of choose_tau over the active channels. N_up
    None auto-selects with n_min_floor.

    pair_propagator=True uses the pair-product step with exact hard-sphere pair
    propagators: tau_max = pp_tau_EF/EF and generation counts from the
    projection times pp_proj_*_EF, with the pair-product calibration
    (PP_EFFORT, DMC_PP_BLOCK_TRUST); the record is tagged method='dmc_pp'.
    pp_node: the pair-product step's node treatment ('kill', 'planar', 'image';
    qmc.methods.pair_product NODE CROSSING); None takes PP_NODE. The record
    carries it.

    Returns the point's parameters, delta/eps for VMC and DMC (tau -> 0), the
    per-tau data and the effort fields.
    """
    include_same_species = bool(include_same_species)
    if N_up is None:
        N_up = choose_N(kFas**3 / 3, 'HS', Rs, safety=safety, n_min_floor=n_min_floor,
                        n_max_cap=n_max_cap)
    t0 = time.time()
    node = PP_NODE if pp_node is None else pp_node
    p = _prepare(kFas, N_up, Rs, include_same_species, sr_kwargs, seed, verbose)
    tau_max = _tau_max(p, Rs, tau_safety)
    pp = {}
    if pair_propagator:
        tau_max = (PP_TAU_EF if pp_tau_EF is None else pp_tau_EF) / p['EF']
        dmc_equil_gen = int(np.ceil(pp_proj_equil_EF / (p['EF'] * tau_max)))
        dmc_prod_gen = int(np.ceil(pp_proj_prod_EF / (p['EF'] * tau_max)))
        pp = dict(pair_propagator=True, tau_max=tau_max, pp_node=node)
    fields = dmc_point(
        p['system'], p['trial'], p['N'], p['EF'], p['T0'], tau_max,
        _flag_label(kFas=kFas, N_up=N_up), seed=seed, fit_seed=seed + 2, R0=p['R0'],
        pair_propagator=pair_propagator, kappa=kappa, verbose=verbose, pp_node=node, taus=taus,
        n_taus=n_taus, fit_degree=fit_degree, n_walkers=n_walkers,
        dmc_equil_gen=dmc_equil_gen, dmc_prod_gen=dmc_prod_gen,
        equal_projection_time=equal_projection_time, block_trust=block_trust,
        adaptive_effort=adaptive_effort, effort_overrides=effort_overrides,
        vmc_kwargs=dict(n_equil=vmc_n_equil, n_prod=vmc_n_prod))
    return dict(p['identity'], **pp, eps_vmc=0.6 + fields['delta_vmc'],
                eps_dmc=0.6 + fields['delta_dmc'], t_total=time.time() - t0, **fields)


def run_dmc_population_check_balanced(kFas, N_up=None, Rs=1.0, include_same_species=True,
                                      tau=None, n_walkers_list=(50, 200), tau_safety=0.1,
                                      dmc_equil_gen=100, dmc_prod_gen=250,
                                      kappa=0.5, vmc_n_equil=200, vmc_n_prod=2000,
                                      sr_kwargs=None, seed=0, verbose=False,
                                      safety=2.0, n_max_cap=200):
    """Population-control check for the balanced gas (_population_check_core)."""
    include_same_species = bool(include_same_species)
    if N_up is None:
        N_up = choose_N(kFas**3 / 3, 'HS', Rs, safety=safety, n_min_floor=DMC_N_MIN_FLOOR,
                        n_max_cap=n_max_cap)
    t0 = time.time()
    p = _prepare(kFas, N_up, Rs, include_same_species, sr_kwargs, seed, verbose)
    tau = _tau_max(p, Rs, tau_safety) if tau is None else tau
    pilot = Pilot(p['system'], p['trial'], np.random.default_rng(seed + 1000), R=p['R0'])
    delta_vmc, err_delta_vmc, _, _ = _vmc_delta(pilot, p['N'], p['EF'], p['T0'],
                                                n_equil=vmc_n_equil, n_prod=vmc_n_prod, n_blocks=20)
    chk = _population_check_core(pilot, p['N'], p['EF'], p['T0'], tau, list(n_walkers_list),
                                 dmc_equil_gen, dmc_prod_gen, seed + 2, verbose=verbose,
                                 **dmc_hooks(p['system'], p['trial'], kappa=kappa))
    return dict(p['identity'], tau=tau, delta_vmc=delta_vmc, err_vmc=err_delta_vmc,
                t_total=time.time() - t0, method="dmc_popcheck", **chk)
