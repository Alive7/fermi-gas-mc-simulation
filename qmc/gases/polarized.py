"""The spin-polarized gas of hard or soft spheres in a periodic cube [Bertaina
et al.], with the one-species trial and its optimization shared by the slab.

SYSTEM SIZE. The healing length must satisfy Rs < Rbar < L/2: it heals to 1
inside the box, and L/2 is the minimum-image cutoff. At fixed N, L shrinks as
alpha grows, and faster for softer potentials (a larger kF reaches the same
alpha = kF^3 v), until the window is empty. So N grows with alpha: L/2 >=
safety Rs gives N >= kF^3 (2 safety Rs)^3 / (6 pi^2), N ~ alpha/v, so SS24
needs 8x the N of HS. choose_N rounds that up to a closed shell above the
floor n_min_floor.

WHERE SR STARTS. Near coincidence the determinant makes every same-spin pair
p-wave, psi ~ (r . a) f(r), and the Jastrow's energy cost for such a pair,
    (1/3) [ Int_0^Rbar r^4 f'(r)^2 dr + V0 Int_0^Rs r^4 f(r)^2 dr ],
contains no kF: at weak coupling the optimum is a fixed multiple of Rs
(HS 2.38, SS12 1.62, SS24 1.56), at 1.16, 1.09, 1.05 times the exact energy,
rising linearly past it. So SR starts at min(2.8/kF, that optimum); starting
at one spacing, it never got back down and VMC read up to ~4x the linear term.
Whether SR runs at all is its activity gate (qmc.methods.sr).

THE JASTROW FORM. jastrow='s' is the s-wave healing function above (the
paper's, and the cost model's); jastrow='p' is the p-wave one
(PWaveSphereJastrow), the pair's own l = 1 solution: its energy keeps falling as
Rbar grows toward the spacing, so SR starts it at 3/kF, already within
statistics of the weak-coupling limit. Fixed-node energies do not depend on
the form, only noise and VMC: the s-wave form puts the whole interaction
energy on the rare pairs within 2.4 Rs (a rate ~ alpha^(5/3) against a signal
~ alpha), the p-wave one spreads it over all pairs within Rbar. The drivers
default to 's' except for the pair-product step, which takes 'p'.
"""

import time
from functools import lru_cache

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

from qmc.geometry import PeriodicBox
from qmc.methods.pair_product import PP_NODE, PP_TAU_EF
from qmc.methods.sr import SR
from qmc.methods.vmc import VMC
from qmc.orbitals import RealPlaneWaves, magic_numbers
from qmc.pairfunctions import HardSphereJastrow, PWaveSphereJastrow, SoftSphereJastrow
from qmc.points import SR_CHAINS, Pilot, _population_check_core, dmc_hooks, dmc_point, vmc_point
from qmc.potentials import HardSphere, SoftSphere, resolve_potential
from qmc.records import _flag_label
from qmc.system import Composition, System
from qmc.theory.polarized import kF_from_alpha
from qmc.wavefunctions import Jastrow, SlaterProduct, Trial


# Smallest N DMC runs at (choose_N's box safety may ask for more). It matches
# the VMC floor, so both branches of a plot describe the same system; at N = 7
# intermediate couplings carried a ~3% finite-size bias.
DMC_N_MIN_FLOOR = 33


def choose_N(alpha, potential, Rs=1.0, safety=2.0, n_min_floor=1, n_max_cap=400):
    """
    Pick the smallest closed-shell N such that the simulation box stays
    safely larger than the interaction range at this (alpha, potential):
    L/2 >= safety*Rs, leaving room for Rs < Rbar < L/2 to be optimized with
    margin on both sides (safety=2.0 means L >= 4*Rs). n_min_floor bounds N
    below regardless of alpha (33 is the paper's smallest VMC system and both
    drivers' default); at small alpha the floor sets N, and N grows only once
    box safety demands more.

    Raises ValueError if no closed shell up to n_max_cap is enough: raise
    n_max_cap, or lower `safety` to trade finite-size bias for a smaller box.
    """
    K0, v, R = resolve_potential(potential, Rs)
    kF = kF_from_alpha(alpha, v)
    n_needed = (kF * 2 * safety * Rs) ** 3 / (6 * np.pi**2)
    n_min = max(n_min_floor, n_needed)
    for n in magic_numbers(n_max_cap):
        if n >= n_min:
            return n
    raise ValueError(
        f"choose_N: alpha={alpha:.3g} with potential={potential!r} needs N >~ "
        f"{n_needed:.0f} closed-shell particles to keep L/2 >= {safety}*Rs "
        f"(otherwise the box is too small for the interaction range and Rbar "
        f"cannot heal inside it) -- that exceeds n_max_cap={n_max_cap}. Raise "
        f"n_max_cap if you can afford the compute, or pass safety<{safety} to "
        f"accept more finite-size bias in exchange for a smaller box.")


@lru_cache(maxsize=None)
def _weak_coupling_Rbar_cached(K0, Rs):
    def cost(Rbar):
        if K0 is None:
            J = HardSphereJastrow(Rs, Rbar)
            return quad(lambda r: r**4 * J.f_and_derivs(r)[1]**2, Rs, Rbar, limit=200)[0]
        J = SoftSphereJastrow(Rs, K0, Rbar)
        kin = quad(lambda r: r**4 * J.f_and_derivs(r)[1]**2, 0.0, Rbar, points=[Rs], limit=200)[0]
        pot = (K0 / Rs)**2 * quad(lambda r: r**4 * J.f_and_derivs(r)[0]**2, 0.0, Rs, limit=200)[0]
        return kin + pot
    return float(minimize_scalar(cost, bounds=(1.05 * Rs, 8.0 * Rs), method="bounded",
                                 options=dict(xatol=1e-3 * Rs)).x)


def weak_coupling_Rbar(potential, Rs=1.0):
    """The weak-coupling optimum of the Jastrow healing length for same-spin
    (p-wave) pairs -- see WHERE SR STARTS above. Density independent; cached
    per potential."""
    K0, _, _ = resolve_potential(potential, Rs)
    return _weak_coupling_Rbar_cached(K0, float(Rs))


def sr_start_Rbar(kF, potential, Rs, hi, jastrow="s"):
    """Default SR starting point for a same-spin channel, clipped into
    (1.5 Rs, 0.9 hi) with hi the largest admissible Rbar. The s-wave form: the
    interparticle scale 2.8/kF at strong coupling, the weak-coupling optimum once
    that is smaller. The p-wave form: 3/kF (THE JASTROW FORM)."""
    target = 3.0 / kF if jastrow == "p" else min(2.8 / kF, weak_coupling_Rbar(potential, Rs))
    return float(np.clip(target, Rs * 1.5, hi * 0.9))


# A fixed tau safe at weak coupling is not safe at strong coupling: at HS
# alpha=3, tau=0.005 let steps land in the near-core region (local energies
# from -10 to +130) and gave delta_dmc < 0, impossible for a repulsive
# potential; tau=0.002 fixed it. choose_tau scales tau to each run's own lengths.
def choose_tau(kF, Rbar, Rs, safety=0.1, tau_max_cap=0.01):
    """
    tau <= safety^2 * min(1/kF, Rbar - Rs)^2: the diffusion length sqrt(tau)
    stays a small fraction of the spacing and of the Jastrow's buffer beyond
    the core. safety=0.1 reproduces the tested-safe steps at alpha=1 and 3.
    With the full drift, ladders at 2-4x this tau still extrapolate linearly to
    the same value, but buy little precision at a fixed generation count.
    """
    length_scale = min(1.0 / kF, Rbar - Rs)
    return min(safety**2 * length_scale**2, tau_max_cap)


# ################################################################################
# One species of spheres: the trial and its optimization (cube and slab)
# ################################################################################

def sphere_potential(Rs, K0):
    """Hard spheres (K0 None) or soft spheres of height K0^2/Rs^2."""
    return HardSphere(Rs) if K0 is None else SoftSphere(Rs, K0)


# jastrow form -> (Rs, K0 or None, Rbar) -> the sphere's healing function
SPHERE_JASTROWS = {
    "s": lambda Rs, K0, Rbar: (HardSphereJastrow(Rs, Rbar) if K0 is None
                               else SoftSphereJastrow(Rs, K0, Rbar)),
    "p": PWaveSphereJastrow,
}


def sphere_trial(orbitals, Rs, K0, Rbar, jastrow="s"):
    """One Slater determinant times the sphere's Jastrow (form jastrow, a key of
    SPHERE_JASTROWS), healing at Rbar."""
    if jastrow not in SPHERE_JASTROWS:
        raise ValueError(f"jastrow={jastrow!r}: choose one of {sorted(SPHERE_JASTROWS)}")
    return Trial(SlaterProduct([orbitals]), Jastrow({0: SPHERE_JASTROWS[jastrow](Rs, K0, Rbar)}))


def newton_sr(n_iters=15, n_samples_per_iter=300, n_equil_per_iter=40, tau=0.5,
              max_step_frac=0.35, anneal_after=10, tau_final_frac=0.3, verbose=False):
    """SR.newton() under the drivers' sr_kwargs names."""
    return SR.newton(n_iters=n_iters, n_samples=n_samples_per_iter, n_equil=n_equil_per_iter,
                     rate=tau, max_step_frac=max_step_frac, anneal_after=anneal_after,
                     final_rate_frac=tau_final_frac, verbose=verbose)


def optimize_sphere_trial(system, orbitals, potential, Rs, K0, kF, seed, sr_kwargs=None,
                          verbose=False, step=None, jastrow="s"):
    """SR on the healing length of the given Jastrow form, from sr_start_Rbar
    (WHERE SR STARTS) unless sr_kwargs gives Rbar_init. Returns (SRResult, the
    SR sampler)."""
    kw = dict(sr_kwargs or {})
    Rbar0 = kw.pop("Rbar_init", None)
    if Rbar0 is None:
        Rbar0 = sr_start_Rbar(kF, potential, Rs, system.geometry.max_radius, jastrow)
    vmc = VMC(system, sphere_trial(orbitals, Rs, K0, Rbar0, jastrow), np.random.default_rng(seed),
              n_chains=SR_CHAINS, step=step)
    return newton_sr(verbose=verbose, **kw).run(vmc), vmc


# ################################################################################
# The drivers (periodic cube)
# ################################################################################

def _prepare(potential, alpha, N, Rs, seed, verbose, sr_kwargs, jastrow="s"):
    """The SR-optimized trial (Jastrow form jastrow) at one point and its
    energy scales."""
    K0, v, R = resolve_potential(potential, Rs)
    kF = kF_from_alpha(alpha, v)
    L = (N / (kF**3 / (6 * np.pi**2))) ** (1 / 3)
    system = System(PeriodicBox.cube(L), Composition((N,)), {0: sphere_potential(Rs, K0)})
    orb = RealPlaneWaves.closed_shells(N, L)
    t0 = time.time()
    sr, vmc = optimize_sphere_trial(system, orb, potential, Rs, K0, kF, seed, sr_kwargs, verbose,
                                    jastrow=jastrow)
    return dict(system=system, trial=sr.trial, R0=vmc.R[:1], sr=sr, t_sr=time.time() - t0,
                Rbar_opt=float(sr.params[0]), K0=K0, v=v, R=R, kF=kF, EF=0.5 * kF**2, L=L,
                T0=orb.kinetic(), K_fermi=orb.K_fermi, jastrow=jastrow)


def _identity(potential, alpha, N, Rs, p):
    return dict(potential=potential if isinstance(potential, str) else "custom", alpha=alpha,
                N=N, Rs=Rs, K0=p['K0'], v=p['v'], R=p['R'], kF=p['kF'], EF=p['EF'], L=p['L'],
                K_fermi=p['K_fermi'], Rbar_opt=p['Rbar_opt'], jastrow=p['jastrow'])


def run_vmc(potential, alpha, N=None, Rs=1.0,
            sr_n_iters=15, sr_n_samples=300, sr_n_equil=40,
            prod_n_equil=500, prod_n_prod=3000,
            seed=0, verbose=False, safety=2.0, n_max_cap=400,
            adaptive_effort=True, target_rel_err=0.05, n_seeds_max=16, jastrow="s"):
    """
    VMC with the SR-optimized healing length, for the given potential at
    alpha = kF^3 v.

    potential : 'HS', 'SS12', 'SS24', a bare K0 float, or a dict {'K0':...}
    alpha     : k_F^3 * v (dimensionless interaction strength)
    N         : a closed shell (1,7,19,27,33,57,81,...); None picks the
                smallest one >= 33 that keeps the box safely larger than Rs
                (choose_N, with safety and n_max_cap).
    Rs        : sphere diameter, the unit of length.
    jastrow   : the Jastrow form, 's' (the paper's) or 'p' (THE JASTROW FORM).

    Returns a dict with the point's parameters (kF, EF, L, K_fermi, Rbar_opt,
    jastrow, Rbar_traj, ...), delta, err, E, err_E and timings.
    """
    t0 = time.time()
    if N is None:
        N = choose_N(alpha, potential, Rs, safety=safety, n_min_floor=33, n_max_cap=n_max_cap)
    p = _prepare(potential, alpha, N, Rs, seed, verbose,
                 dict(n_iters=sr_n_iters, n_samples_per_iter=sr_n_samples,
                      n_equil_per_iter=sr_n_equil), jastrow)
    fields, n_extra = vmc_point(
        p['system'], p['trial'], N, p['EF'], p['T0'], seed=seed,
        label=_flag_label(potential=potential, alpha=alpha, N=N), n_equil=prod_n_equil,
        n_prod=prod_n_prod, adaptive_effort=adaptive_effort, target_rel_err=target_rel_err,
        n_seeds_max=n_seeds_max, verbose=verbose)
    return dict(_identity(potential, alpha, N, Rs, p),
                Rbar_traj=p['sr'].trajectory[:, 0].tolist(),
                Rbar_per_seed=[p['Rbar_opt']] * n_extra, t_sr=p['t_sr'],
                t_total=time.time() - t0, **fields)


def run_dmc(potential, alpha, N=None, Rs=1.0, taus=None, n_taus=3,
            tau_safety=0.1, fit_degree=1, n_walkers=100,
            dmc_equil_gen=100, dmc_prod_gen=250, kappa=0.5,
            sr_kwargs=None, seed=0, verbose=False, safety=2.0, n_max_cap=200,
            equal_projection_time=True, block_trust=None,
            adaptive_effort=True, effort_overrides=None,
            n_min_floor=DMC_N_MIN_FLOOR,
            pair_propagator=False, pp_tau_EF=None, pp_proj_equil_EF=2.0, pp_proj_prod_EF=5.0,
            jastrow=None, pp_node=None):
    """
    tau -> 0 fixed-node DMC: the SR-optimized trial at several tau,
    extrapolated by the point machinery (qmc.points).

    N : a closed shell; None picks the smallest one >= n_min_floor
        (DMC_N_MIN_FLOOR) that keeps the box larger than Rs (choose_N).
    taus : explicit schedule; None halves down from choose_tau's ceiling.
    fit_degree : 1 (the error is linear in tau); 2 only with >= 4 taus.
    block_trust : floor for the block-error understatement (default
        DMC_BLOCK_TRUST, or DMC_PP_BLOCK_TRUST[pp_node] for the pair-product
        step); a larger measured value is used where replicates ran.

    pair_propagator=True uses the pair-product step: tau_max = pp_tau_EF/EF
    (default PP_TAU_EF) and generation counts from the projection times
    pp_proj_equil_EF, pp_proj_prod_EF (units of 1/EF), with its own effort and
    error-bar calibration (PP_EFFORT, DMC_PP_BLOCK_TRUST). The record is then
    tagged method='dmc_pp'.

    jastrow : the Jastrow form; None takes 'p' for the pair-product step and
        's' otherwise (THE JASTROW FORM).
    pp_node : the pair-product step's node treatment ('kill', 'planar', 'image';
        qmc.methods.pair_product NODE CROSSING); None takes PP_NODE. The record
        carries it.

    Returns the point's parameters, delta_vmc/err_vmc, delta_dmc/err_dmc, the
    per-tau data and fit diagnostics, and the effort fields.
    """
    if N is None:
        N = choose_N(alpha, potential, Rs, safety=safety, n_min_floor=n_min_floor,
                     n_max_cap=n_max_cap)
    t0 = time.time()
    if jastrow is None:
        jastrow = "p" if pair_propagator else "s"
    node = PP_NODE if pp_node is None else pp_node
    p = _prepare(potential, alpha, N, Rs, seed, verbose, sr_kwargs, jastrow)
    tau_max = choose_tau(p['kF'], p['Rbar_opt'], Rs, safety=tau_safety)
    pp = {}
    if pair_propagator:
        tau_max = (PP_TAU_EF if pp_tau_EF is None else pp_tau_EF) / p['EF']
        dmc_equil_gen = int(np.ceil(pp_proj_equil_EF / (p['EF'] * tau_max)))
        dmc_prod_gen = int(np.ceil(pp_proj_prod_EF / (p['EF'] * tau_max)))
        pp = dict(pair_propagator=True, tau_max=tau_max, pp_node=node)
    fields = dmc_point(
        p['system'], p['trial'], N, p['EF'], p['T0'], tau_max,
        _flag_label(potential=potential, alpha=alpha, N=N), seed=seed, fit_seed=seed,
        R0=p['R0'], pair_propagator=pair_propagator, kappa=kappa, verbose=verbose, pp_node=node,
        taus=taus, n_taus=n_taus, fit_degree=fit_degree, n_walkers=n_walkers,
        dmc_equil_gen=dmc_equil_gen, dmc_prod_gen=dmc_prod_gen,
        equal_projection_time=equal_projection_time, block_trust=block_trust,
        adaptive_effort=adaptive_effort, effort_overrides=effort_overrides)
    return dict(_identity(potential, alpha, N, Rs, p), **pp, t_total=time.time() - t0, **fields)


def run_dmc_population_check(potential, alpha, N=None, Rs=1.0, tau=None,
                             n_walkers_list=(50, 150), tau_safety=0.1,
                             dmc_equil_gen=100, dmc_prod_gen=250, kappa=0.5,
                             sr_kwargs=None, seed=0, verbose=False, safety=2.0, n_max_cap=200,
                             jastrow="s"):
    """Population-control check at one point: the same trial wavefunction and
    tau at each population in n_walkers_list (_population_check_core)."""
    if N is None:
        N = choose_N(alpha, potential, Rs, safety=safety, n_min_floor=DMC_N_MIN_FLOOR,
                     n_max_cap=n_max_cap)
    p = _prepare(potential, alpha, N, Rs, seed, verbose, sr_kwargs, jastrow)
    if tau is None:
        tau = choose_tau(p['kF'], p['Rbar_opt'], Rs, safety=tau_safety)
    pilot = Pilot(p['system'], p['trial'], np.random.default_rng(seed + 1000), R=p['R0'])
    chk = _population_check_core(pilot, N, p['EF'], p['T0'], tau, n_walkers_list,
                                 dmc_equil_gen, dmc_prod_gen, seed, verbose=verbose,
                                 **dmc_hooks(p['system'], p['trial'], kappa=kappa))
    return dict(potential=potential if isinstance(potential, str) else "custom",
                alpha=alpha, N=N, tau=tau, Rbar_opt=p['Rbar_opt'], jastrow=jastrow, **chk)


def run_dmc_finite_size_check(potential, alpha, N=None, N2=None, Rs=1.0,
                              safety=2.0, n_max_cap=200, **dmc_kwargs):
    """Residual finite-size check: run_dmc at N and at N2 (default the next
    closed shell). The T0 subtraction removes the leading effect; what remains,
    |delta(N) - delta(N2)|, is added in quadrature to err_dmc. Returns the
    N-run's record plus N2, delta_dmc_N2, err_dmc_N2, finite_size_residual and
    both raw results."""
    if N is None:
        N = choose_N(alpha, potential, Rs, safety=safety, n_min_floor=DMC_N_MIN_FLOOR,
                     n_max_cap=n_max_cap)
    if N2 is None:
        bigger = [n for n in magic_numbers(n_max_cap) if n > N]
        if not bigger:
            raise ValueError(f"No closed shell above N={N} within n_max_cap={n_max_cap}; "
                             f"raise n_max_cap or pass N2 explicitly.")
        N2 = bigger[0]
    result_N = run_dmc(potential, alpha, N=N, Rs=Rs, **dmc_kwargs)
    result_N2 = run_dmc(potential, alpha, N=N2, Rs=Rs, **dmc_kwargs)
    residual = abs(result_N['delta_dmc'] - result_N2['delta_dmc'])
    out = dict(result_N)
    out.update(N2=N2, delta_dmc_N2=result_N2['delta_dmc'], err_dmc_N2=result_N2['err_dmc'],
               finite_size_residual=residual,
               err_dmc=float(np.sqrt(result_N['err_dmc']**2 + residual**2)),
               result_N=result_N, result_N2=result_N2)
    return out
