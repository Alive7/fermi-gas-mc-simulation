"""Quantum Monte Carlo for the spin-balanced two-component Fermi gas.

HARD SPHERES: Sec. V of Bertaina, Tarallo & Pilati, PRA 107, 053305 (2023).
N_up = N_down; a hard sphere between opposite spins always, and between equal
spins either not at all (include_same_species=False) or the same sphere. The
up-down sphere acts in every partial wave, so the interspecies-only gas keeps
the p-wave of the M_S = 0 triplet, a third of the full model's p-wave term;
the difference between the two is the equal-spin two thirds. Benchmarked
against Wellenhofer, Drischler & Schwenk's fourth-order expansion, by channel
(eps_dilute_ere, hs_ere_parameters). Two Slater determinants times a Jastrow
with an opposite-spin and an optional same-spin channel.

ATTRACTIVE WELLS (SECTIONS 8-9): kF a < 0 through unitarity with Carlson's
Jastrow-BCS trial function (qmc_polarized_fermi_gas SECTION 11): the
Poschl-Teller families and [GC10]'s Argonne Hamiltonians with its odd-wave
correction, and drivers for the published figures.

QUICK START
    r = run_dmc_balanced(0.5, N_up=19)
    sweep_and_plot_balanced({True: [0.5, 0.75], False: [0.25, 0.5]})
    r = run_dmc_bcs(-10.0, model='neutron')
    sweep_and_plot_bcs([-1, -2.5, -5], models=('av18-1s0', 'av4p-av18s'))

UNITS: hbar = m = 1. kF from the total density, (3 pi^2 n)^(1/3);
eps = E/(N E_F), 3/5 for the free gas.
"""

import numpy as np
import pandas as pd
import json
import os
import time
from functools import lru_cache

from qmc_polarized_fermi_gas import (
    _population_check_core, DMC_N_MIN_FLOOR, _flag_label, _vmc_delta_with_effort,
    _vmc_record_fields, _dmc_point, VMC_SR_SEED_OFFSET, OrbitalBasis, HardSphereJastrow,
    min_image, choose_N, choose_tau, _anneal_tau, _sr_newton_step, sr_start_Rbar, SR_MIN_ACTIVE,
    init_walkers, run_dmc_population, _filter_values, _dmc_step_core, estimate_N,
    _sweep_points, _cross_jastrow_terms, _same_species_jastrow_terms, _has_overlap_balanced,
    _same_species_pair_geometry, _o_param_from_distances, _build_shifted_jastrow_pair,
    _kinetic_energy_species, _slater_log_derivatives, _slater_log_derivative_arrays,
    _distances_from, _log_jastrow_from_dists, _metropolis_accept_move, _vmc_delta,
    _cubic_lattice_base, _records_to_frame, OWN_METHODS, _resolve_methods, _plot_own_methods,
    own_method_legend_handles, _concat_results, _data_axis_bound,
    PoschlTellerPotential, LOCVJastrow, BCSPairingFunction, VMCSamplerJastrowBCS,
    pairing_shells_cubic, bcs_initial_alphas, sr_optimize_params, choose_tau_bcs,
    bcs_walk_hooks, sr_tail_trend, bcs_gap_finite_range, ArgonnePotential,
    odd_wave_correction_bcs, _load_json_cache, block_average, _same_value,
    pp_walk_hooks, pp_walk_hooks_bcs, pair_propagator_for, PP_TAU_EF,
    record_method, DMC_METHODS, OWN_METHOD_FILL, OWN_METHOD_LABEL, _method_plan,
    _rows_requested,
)

DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(DIR, "data")    # published reference data (the papers' .dat files)


# ################################################################################
# SECTION 2: VMC sampler for the two-component (spin-balanced) gas
# ################################################################################

class VMCSamplerBalanced:
    """
    VMC for N_up + N_down = N HS-interacting fermions (N_up = N_down, the
    paper's balanced case), PBC cubic box. Two independent Slater
    determinants D_up(R_up), D_down(R_down) combined with a Jastrow factor of
    up to three HS channels: always opposite-spin (jastrow_ud); optionally same-spin
    (jastrow_ss, shared between up-up and down-down by symmetry) if
    Rbar_ss is given.

    Since only the HS potential is used (matching the paper's Sec. V), the
    interaction is entirely encoded via the Jastrow's effect on the kinetic
    energy -- Psi_T=0 whenever any active channel's pair distance is <= Rs,
    so there is no explicit potential-energy term.
    """

    def __init__(self, N_up, N_down, L, Rs, Rbar_ud, Rbar_ss=None,
                 h_param=1e-4, step_size=None, seed=0):
        assert N_up == N_down, "the paper's Sec. V only considers the balanced case N_up=N_down"
        self.N_up, self.N_down, self.L, self.Rs = N_up, N_down, L, Rs
        self.h_param = h_param
        self.basis_up = OrbitalBasis(N_up, L)
        self.basis_down = OrbitalBasis(N_down, L)
        self.include_same_species = Rbar_ss is not None
        self.jastrow_ud = HardSphereJastrow(Rs, Rbar_ud)
        self.jastrow_ss = HardSphereJastrow(Rs, Rbar_ss) if self.include_same_species else None
        self.rng = np.random.default_rng(seed)
        self.step_size = step_size if step_size is not None else \
            0.15 * L / (N_up + N_down) ** (1 / 3)
        self.R_up, self.R_down = self._init_config()
        self.Phi_up = self.basis_up.eval_all_particles(self.R_up)
        self.Phi_down = self.basis_down.eval_all_particles(self.R_down)
        self.Phi_up_inv = np.linalg.inv(self.Phi_up)
        self.Phi_down_inv = np.linalg.inv(self.Phi_down)
        self._rebuild_shifted_jastrows()

    def _init_config(self):
        """Up particles on a cubic lattice; down particles on the SAME
        lattice offset by half a cell, so the two species start well
        separated (>> Rs at any density this code targets) before jitter,
        verified by an explicit overlap check with a bounded number of retries."""
        base, spacing = _cubic_lattice_base(self.N_up, self.L, dim=3)
        for _attempt in range(50):
            R_up = (base + self.rng.uniform(-0.1, 0.1, size=base.shape) * spacing) % self.L
            R_down = (base + spacing / 2 +
                      self.rng.uniform(-0.1, 0.1, size=base.shape) * spacing) % self.L
            if not _has_overlap_balanced(R_up, R_down, self.L, self.Rs, self.include_same_species):
                return R_up, R_down
        raise RuntimeError(
            "VMCSamplerBalanced: could not find an overlap-free initial configuration "
            "after 50 attempts -- Rs is likely too large for this N_up/density/box.")

    # ---- SR support ----
    def set_Rbar(self, Rbar_ud=None, Rbar_ss=None):
        if Rbar_ud is not None:
            self.jastrow_ud = HardSphereJastrow(self.Rs, Rbar_ud)
        if Rbar_ss is not None:
            assert self.include_same_species
            self.jastrow_ss = HardSphereJastrow(self.Rs, Rbar_ss)
        self._rebuild_shifted_jastrows()

    def _rebuild_shifted_jastrows(self):
        h = self.h_param
        self.jastrow_ud_plus, self.jastrow_ud_minus = _build_shifted_jastrow_pair(
            self.Rs, self.jastrow_ud.Rbar, h)
        if self.include_same_species:
            self.jastrow_ss_plus, self.jastrow_ss_minus = _build_shifted_jastrow_pair(
                self.Rs, self.jastrow_ss.Rbar, h)

    def O_param_ud(self):
        """O(R) = d ln Psi_T / d Rbar_ud, summed over all opposite-spin pairs."""
        dr = min_image(self.R_up[:, None, :] - self.R_down[None, :, :], self.L)
        d = np.linalg.norm(dr, axis=-1)
        return _o_param_from_distances(d, self.jastrow_ud_plus, self.jastrow_ud_minus,
                                        self.Rs, self.h_param)

    def O_param_ss(self):
        """O(R) = d ln Psi_T / d Rbar_ss, summed over BOTH the up-up and
        down-down pairs (shared parameter, by N_up=N_down symmetry)."""
        return sum(_o_param_from_distances(_same_species_pair_geometry(R, min_image, self.L)[2],
                                           self.jastrow_ss_plus, self.jastrow_ss_minus,
                                           self.Rs, self.h_param)
                   for R in (self.R_up, self.R_down))

    # ---- Metropolis sampling ----
    def _distances_to_set(self, r_i, R_target):
        return _distances_from(r_i, R_target, min_image, self.L)[0]

    def _log_jastrow_for_move(self, r_i, others_same, R_other):
        """Total log-Jastrow contribution of particle i (at trial position
        r_i) with every other particle it interacts with: all of the other
        species (opposite-spin channel, always) and, if active, the other
        particles of its own species (same-spin channel). Either channel
        alone vetoes the move on a hard-core overlap."""
        d_cross = self._distances_to_set(r_i, R_other)
        logJ = _log_jastrow_from_dists(d_cross, self.jastrow_ud, self.Rs)
        if logJ == -np.inf:
            return -np.inf
        if self.include_same_species and len(others_same) > 0:
            d_same = self._distances_to_set(r_i, others_same)
            logJ_same = _log_jastrow_from_dists(d_same, self.jastrow_ss, self.Rs)
            if logJ_same == -np.inf:
                return -np.inf
            logJ = logJ + logJ_same
        return logJ

    def try_move(self, species, i):
        if species == 'up':
            R_self, Phi_self, Phi_inv_self, basis_self = (
                self.R_up, self.Phi_up, self.Phi_up_inv, self.basis_up)
            R_other = self.R_down
        else:
            R_self, Phi_self, Phi_inv_self, basis_self = (
                self.R_down, self.Phi_down, self.Phi_down_inv, self.basis_down)
            R_other = self.R_up

        r_old = R_self[i].copy()
        r_new = (r_old + self.rng.uniform(-1, 1, 3) * self.step_size) % self.L
        others_same = np.concatenate((R_self[:i], R_self[i + 1:]))

        logJ_old = self._log_jastrow_for_move(r_old, others_same, R_other)
        logJ_new = self._log_jastrow_for_move(r_new, others_same, R_other)
        if logJ_new == -np.inf:
            return False

        accepted, new_inv = _metropolis_accept_move(
            self.rng, basis_self, R_self, Phi_self, Phi_inv_self, i, r_new, logJ_old, logJ_new)
        if species == 'up':
            self.Phi_up_inv = new_inv
        else:
            self.Phi_down_inv = new_inv
        return accepted

    def sweep(self):
        moves = [('up', i) for i in range(self.N_up)] + [('down', i) for i in range(self.N_down)]
        self.rng.shuffle(moves)
        return np.mean([self.try_move(s, i) for s, i in moves])

    def local_energy(self):
        """Pure kinetic total local energy (no explicit potential term --
        see class docstring), from the incrementally maintained inverses."""
        _, gPhi_u, lPhi_u = self.basis_up.eval_all_particles_full(self.R_up)
        _, gPhi_d, lPhi_d = self.basis_down.eval_all_particles_full(self.R_down)
        gradD_over_D_u, lapD_over_D_u = _slater_log_derivative_arrays(gPhi_u, lPhi_u, self.Phi_up_inv)
        gradD_over_D_d, lapD_over_D_d = _slater_log_derivative_arrays(gPhi_d, lPhi_d, self.Phi_down_inv)

        gradU_u, lapU_u, gradU_d, lapU_d, _, _ = _cross_jastrow_terms(
            self.R_up, self.R_down, self.jastrow_ud, self.Rs, self.L)
        if self.include_same_species:
            gU, lU, _, _ = _same_species_jastrow_terms(self.R_up, self.jastrow_ss, self.Rs, self.L)
            gradU_u = gradU_u + gU
            lapU_u = lapU_u + lU
            gU, lU, _, _ = _same_species_jastrow_terms(self.R_down, self.jastrow_ss, self.Rs, self.L)
            gradU_d = gradU_d + gU
            lapU_d = lapU_d + lU

        E_u = _kinetic_energy_species(gradD_over_D_u, lapD_over_D_u, gradU_u, lapU_u)
        E_d = _kinetic_energy_species(gradD_over_D_d, lapD_over_D_d, gradU_d, lapU_d)
        return E_u + E_d


# ################################################################################
# SECTION 3: Stochastic reconfiguration for (Rbar_ud, Rbar_ss)
# ################################################################################

def sr_optimize_balanced(kFas, N_up, Rs=1.0, include_same_species=True,
                          Rbar_ud_init=None, Rbar_ss_init=None,
                          n_outer=15, tau=0.5, max_step_frac=0.35,
                          n_equil_per_iter=40, n_samples_per_iter=300,
                          anneal_after=10, tau_final_frac=0.3,
                          seed=0, verbose=False):
    """
    SR-optimizes the Jastrow healing length(s) for the balanced two-component
    gas: always Rbar_ud (opposite-spin channel); also Rbar_ss (same-spin
    channel, shared between up-up and down-down by N_up=N_down symmetry) if
    include_same_species.

    Alternates a damped single-parameter SR step on each channel per outer
    iteration (block-coordinate descent): the channels act on disjoint pair
    sets, so their coupling is weak.

    Returns: (traj_ud, traj_ss, Rbar_ud_opt, Rbar_ss_opt, final VMCSamplerBalanced).
    traj_ss and Rbar_ss_opt are [] / None if include_same_species is False.
    """
    kF = kFas / Rs
    n_dens = kF ** 3 / (6 * np.pi ** 2)
    L = (N_up / n_dens) ** (1 / 3)

    # Opposite-spin pairs are s-wave, whose optimum really does grow with the
    # spacing, so that channel keeps the 2.8/kF start. Same-spin pairs are
    # p-wave, as in the polarized gas, and start as that module's do.
    if Rbar_ud_init is None:
        Rbar_ud_init = np.clip(2.8 / kF, Rs * 1.5, L / 2 * 0.9)
    Rbar_ss_init_val = None
    if include_same_species:
        Rbar_ss_init_val = Rbar_ss_init if Rbar_ss_init is not None else \
            sr_start_Rbar(kF, 'HS', Rs, L / 2)

    vmc = VMCSamplerBalanced(N_up, N_up, L, Rs, Rbar_ud_init, Rbar_ss_init_val, seed=seed)
    traj_ud = [vmc.jastrow_ud.Rbar]
    traj_ss = [vmc.jastrow_ss.Rbar] if include_same_species else []

    # A channel whose first gradient has fewer than SR_MIN_ACTIVE informative
    # samples keeps its start (qmc_polarized_fermi_gas, WHEN SR RUNS AT ALL).
    run_ud = run_ss = True
    for it in range(n_outer):
        tau_it = _anneal_tau(it, n_outer, tau, anneal_after, tau_final_frac)
        min_active = SR_MIN_ACTIVE if it == 0 else 0

        new_Rbar_ud = vmc.jastrow_ud.Rbar
        if run_ud:
            stats = {}
            new_Rbar_ud, g_ud, S_ud = _sr_newton_step(
                vmc, vmc.O_param_ud, vmc.jastrow_ud.Rbar, Rs, L, tau_it, max_step_frac,
                n_equil_per_iter, n_samples_per_iter, min_active=min_active, stats=stats)
            vmc.set_Rbar(Rbar_ud=new_Rbar_ud)
            run_ud = stats['n_active'] >= min_active
        traj_ud.append(new_Rbar_ud)

        if include_same_species:
            new_Rbar_ss = vmc.jastrow_ss.Rbar
            if run_ss:
                stats = {}
                new_Rbar_ss, g_ss, S_ss = _sr_newton_step(
                    vmc, vmc.O_param_ss, vmc.jastrow_ss.Rbar, Rs, L, tau_it, max_step_frac,
                    n_equil_per_iter, n_samples_per_iter, min_active=min_active, stats=stats)
                vmc.set_Rbar(Rbar_ss=new_Rbar_ss)
                run_ss = stats['n_active'] >= min_active
            traj_ss.append(new_Rbar_ss)

        if verbose:
            msg = f"  outer {it:2d} (tau={tau_it:.2f}): Rbar_ud -> {traj_ud[-1]:.4f}"
            if include_same_species:
                msg += f", Rbar_ss -> {traj_ss[-1]:.4f}"
            print(msg)

    traj_ud = np.array(traj_ud)
    Rbar_ud_opt = traj_ud[len(traj_ud) // 2:].mean()
    if include_same_species:
        traj_ss = np.array(traj_ss)
        Rbar_ss_opt = traj_ss[len(traj_ss) // 2:].mean()
    else:
        Rbar_ss_opt = None

    return traj_ud, traj_ss, Rbar_ud_opt, Rbar_ss_opt, vmc


# ################################################################################
# SECTION 4: Fixed-node DMC for the two-component gas
# ################################################################################

def local_energy_and_drift_balanced(R_up, R_down, basis_up, basis_down,
                                     jastrow_ud, jastrow_ss, L, Rs, return_phi=False):
    """Full-configuration local energy + drift (both species) + the sign/
    logdet of EACH Slater determinant + total log-Jastrow: the two-species
    local_energy_and_drift. The two determinants' kinetic energies add. Node
    crossing is tracked via the PRODUCT sign_up*sign_down (Psi_T = D_up *
    D_down * J, with J >= 0 everywhere). return_phi=True appends the per-species
    determinant (grad D/D, lap D/D) and Jastrow (grad U, lap U) pieces the
    pair-product step recombines (core SECTION 13)."""
    sign_u, logdet_u, Phi_u_inv, gradD_over_D_u, lapD_over_D_u = _slater_log_derivatives(R_up, basis_up)
    sign_d, logdet_d, Phi_d_inv, gradD_over_D_d, lapD_over_D_d = _slater_log_derivatives(R_down, basis_down)

    gradU_u, lapU_u, gradU_d, lapU_d, lnJ, _ = _cross_jastrow_terms(
        R_up, R_down, jastrow_ud, Rs, L)
    if jastrow_ss is not None:
        gU, lU, lnJ_u, _ = _same_species_jastrow_terms(R_up, jastrow_ss, Rs, L)
        gradU_u = gradU_u + gU
        lapU_u = lapU_u + lU
        gU, lU, lnJ_d, _ = _same_species_jastrow_terms(R_down, jastrow_ss, Rs, L)
        gradU_d = gradU_d + gU
        lapU_d = lapU_d + lU
        lnJ = lnJ + lnJ_u + lnJ_d

    drift_u = gradD_over_D_u + gradU_u
    drift_d = gradD_over_D_d + gradU_d
    E_L = (_kinetic_energy_species(gradD_over_D_u, lapD_over_D_u, gradU_u, lapU_u)
           + _kinetic_energy_species(gradD_over_D_d, lapD_over_D_d, gradU_d, lapU_d))
    if return_phi:
        return (E_L, drift_u, drift_d, sign_u, sign_d, logdet_u, logdet_d, lnJ,
                [gradD_over_D_u, gradD_over_D_d], [lapD_over_D_u, lapD_over_D_d],
                [gradU_u, gradU_d], [lapU_u, lapU_d])
    return E_L, drift_u, drift_d, sign_u, sign_d, logdet_u, logdet_d, lnJ


def dmc_step_balanced(R_up, R_down, basis_up, basis_down, jastrow_ud, jastrow_ss,
                       L, Rs, tau, E_T, rng,
                       E_L_old=None, drift_up_old=None, drift_down_old=None,
                       sign_up_old=None, sign_down_old=None,
                       logdet_up_old=None, logdet_down_old=None, lnJ_old=None):
    """One fixed-node DMC move for both species simultaneously, as a wrapper
    around _dmc_step_core: both species drift-diffuse in the same plain 3D PBC
    box, with the two-species local energy and overlap test."""
    same_active = jastrow_ss is not None

    def local_energy_fn(R_list):
        R_up_, R_down_ = R_list
        (E_L, drift_u, drift_d, sign_u, sign_d, logdet_u, logdet_d, lnJ) = \
            local_energy_and_drift_balanced(R_up_, R_down_, basis_up, basis_down,
                                             jastrow_ud, jastrow_ss, L, Rs)
        return E_L, [drift_u, drift_d], [sign_u, sign_d], [logdet_u, logdet_d], lnJ

    def propose_fn(R_list, drift_disp_list, chi_list):
        return [(r + dd + c) % L for r, dd, c in zip(R_list, drift_disp_list, chi_list)]

    def overlap_fn(R_prop_list):
        return _has_overlap_balanced(R_prop_list[0], R_prop_list[1], L, Rs, same_active)

    def displacement_fn(R_a, R_b):
        return min_image(R_a - R_b, L)

    cached = None
    if E_L_old is not None:
        cached = (E_L_old, [drift_up_old, drift_down_old], [sign_up_old, sign_down_old],
                  [logdet_up_old, logdet_down_old], lnJ_old)

    out = _dmc_step_core([R_up, R_down], local_energy_fn, propose_fn, overlap_fn,
                          tau, E_T, rng, displacement_fn, cached=cached)
    return dict(R_up=out['R'][0], R_down=out['R'][1], E_L=out['E_L'],
                drift_up=out['drift'][0], drift_down=out['drift'][1],
                sign_up=out['sign'][0], sign_down=out['sign'][1],
                logdet_up=out['logdet'][0], logdet_down=out['logdet'][1], lnJ=out['lnJ'],
                weight=out['weight'], E_mixed=out['E_mixed'],
                accepted=out['accepted'], node_crossed=out['node_crossed'],
                p_acc=out['p_acc'], tau_eff=out['tau_eff'])


class WalkerBalanced:
    __slots__ = ["R_up", "R_down", "E_L", "drift_up", "drift_down",
                 "sign_up", "sign_down", "logdet_up", "logdet_down", "lnJ"]

    def __init__(self, R_up, R_down, E_L, drift_up, drift_down,
                 sign_up, sign_down, logdet_up, logdet_down, lnJ):
        (self.R_up, self.R_down, self.E_L, self.drift_up, self.drift_down,
         self.sign_up, self.sign_down, self.logdet_up, self.logdet_down, self.lnJ) = (
            R_up, R_down, E_L, drift_up, drift_down,
            sign_up, sign_down, logdet_up, logdet_down, lnJ)


def init_walkers_balanced(vmc, n_walkers, n_decorrelate=None, seed=None):
    """init_walkers with a WalkerBalanced snapshot."""
    def snapshot_fn(vmc):
        R_up, R_down = vmc.R_up.copy(), vmc.R_down.copy()
        (E_L, drift_up, drift_down, sign_up, sign_down, logdet_up, logdet_down, lnJ) = \
            local_energy_and_drift_balanced(R_up, R_down, vmc.basis_up, vmc.basis_down,
                                             vmc.jastrow_ud, vmc.jastrow_ss, vmc.L, vmc.Rs)
        return WalkerBalanced(R_up, R_down, E_L, drift_up, drift_down,
                               sign_up, sign_down, logdet_up, logdet_down, lnJ)
    return init_walkers(vmc, n_walkers, n_decorrelate=n_decorrelate, seed=seed,
                         snapshot_fn=snapshot_fn)


def pp_walk_hooks_balanced(vmc, kappa=0.5, verbose=False):
    """Pair-product walk hooks (core SECTION 13) for the balanced HS gas:
    opposite spins through the hard sphere in every partial wave, equal spins
    (when jastrow_ss is set, i.e. include_same_species) in the odd ones."""
    L, Rs = vmc.L, vmc.Rs

    def ext_fn(R_list):
        (E_L, du, dd, su, sd, lu, ld, lnJ, gD, lD, gU, lU) = local_energy_and_drift_balanced(
            R_list[0], R_list[1], vmc.basis_up, vmc.basis_down, vmc.jastrow_ud, vmc.jastrow_ss,
            L, Rs, return_phi=True)
        return E_L, [du, dd], [su, sd], [lu, ld], lnJ, gD, lD, gU, lU

    def channels_fn(tau):
        ch = [("cross", pair_propagator_for(tau, "all", hard_core=Rs), vmc.jastrow_ud, Rs)]
        if vmc.jastrow_ss is not None:
            prop = pair_propagator_for(tau, "odd", hard_core=Rs)
            ch += [(0, prop, vmc.jastrow_ss, Rs), (1, prop, vmc.jastrow_ss, Rs)]
        return ch

    def logphi_fn(R_list):
        return float(np.linalg.slogdet(vmc.basis_up.eval_all_particles(R_list[0]))[1]
                     + np.linalg.slogdet(vmc.basis_down.eval_all_particles(R_list[1]))[1])

    return pp_walk_hooks(vmc, lambda v: [v.R_up, v.R_down], ext_fn, lambda R: R % L,
                         channels_fn, kappa=kappa, verbose=verbose, logphi_fn=logphi_fn)


def run_dmc_population_balanced(walkers, basis_up, basis_down, jastrow_ud, jastrow_ss,
                                 L, Rs, tau, E_T_init, n_equil_gen=100, n_prod_gen=250,
                                 n_target=100, kappa=0.5, max_mult=3, seed=0,
                                 verbose=False, verbose_every=50):
    """run_dmc_population with the two-species step (dmc_step_balanced) and
    walker (WalkerBalanced)."""
    def step_fn(w, E_T, rng):
        return dmc_step_balanced(
            w.R_up, w.R_down, basis_up, basis_down, jastrow_ud, jastrow_ss,
            L, Rs, tau, E_T, rng,
            E_L_old=w.E_L, drift_up_old=w.drift_up, drift_down_old=w.drift_down,
            sign_up_old=w.sign_up, sign_down_old=w.sign_down,
            logdet_up_old=w.logdet_up, logdet_down_old=w.logdet_down, lnJ_old=w.lnJ)

    def make_walker_fn(out, copy=False):
        if copy:
            return WalkerBalanced(
                out['R_up'].copy(), out['R_down'].copy(), out['E_L'],
                out['drift_up'].copy(), out['drift_down'].copy(),
                out['sign_up'], out['sign_down'], out['logdet_up'], out['logdet_down'], out['lnJ'])
        return WalkerBalanced(
            out['R_up'], out['R_down'], out['E_L'], out['drift_up'], out['drift_down'],
            out['sign_up'], out['sign_down'], out['logdet_up'], out['logdet_down'], out['lnJ'])

    return run_dmc_population(walkers, None, None, L, Rs, tau, E_T_init, V0=None,
                               n_equil_gen=n_equil_gen, n_prod_gen=n_prod_gen,
                               n_target=n_target, kappa=kappa, max_mult=max_mult, seed=seed,
                               verbose=verbose, verbose_every=verbose_every,
                               step_fn=step_fn, make_walker_fn=make_walker_fn)


# ################################################################################
# SECTION 5: Perturbative benchmark (paper's Eq. 8, Wellenhofer et al.)
# ################################################################################

_WELLENHOFER_COEFFS = (1.0, 0.354, 0.186, 0.384, 0.001)  # C0..C4, paper's Eq. (8)


def eps_wellenhofer(kFas, jmax=4):
    """E/(N*EF) from the paper's Eq. (8) (Wellenhofer, Drischler & Schwenk,
    Phys. Rev. C 104, 014003 (2021), specialized to the HS model):
        E/N = (3/5) EF * sum_{j=0}^{jmax} C_j (kF as)^j
    Returns E/(N EF), the paper's Fig. 3 y-axis (delta_wellenhofer gives
    Delta)."""
    if not (0 <= jmax <= 4):
        raise ValueError("jmax must be between 0 and 4 (only C0..C4 are available)")
    C = _WELLENHOFER_COEFFS[:jmax + 1]
    kFas = np.asarray(kFas, dtype=float)
    poly = sum(c * kFas ** j for j, c in enumerate(C))
    return 0.6 * poly


def delta_wellenhofer(kFas, jmax=4):
    """Delta = E/(N*EF) - 3/5, the polarized module's convention."""
    return eps_wellenhofer(kFas, jmax) - 0.6


# ################################################################################
# SECTION 6: High-level driver functions
# ################################################################################

def _balanced_identity(kFas, alpha, N_up, Rs, include_same_species, kF, EF, L, vmc,
                       Rbar_ud_opt, Rbar_ss_opt):
    """The identity and geometry fields every balanced record carries
    (include_same_species already a real bool, so cache matching works)."""
    return dict(kFas=kFas, alpha=alpha, N_up=N_up, N_down=N_up, N=2 * N_up, Rs=Rs,
                include_same_species=include_same_species, kF=kF, EF=EF, L=L,
                K_fermi=vmc.basis_up.K_fermi, Rbar_ud_opt=Rbar_ud_opt, Rbar_ss_opt=Rbar_ss_opt)


def _prepare_balanced_point(kFas, N_up, Rs, include_same_species, sr_kwargs, seed, verbose,
                            tau_safety, kappa, pair_propagator=False, pp_tau_EF=None):
    """SR-optimize both healing lengths and build what a balanced DMC run needs:
    the sampler, the energy scales, the safe time step (the tighter of the
    active channels' choose_tau), the walker hooks, and the record identity."""
    alpha = kFas ** 3 / 3
    _, _, Rbar_ud_opt, Rbar_ss_opt, vmc = sr_optimize_balanced(
        kFas, N_up, Rs=Rs, include_same_species=include_same_species, seed=seed,
        verbose=verbose, **(sr_kwargs or {}))
    # guide DMC with the recorded healing lengths, not SR's last iterates
    vmc.set_Rbar(Rbar_ud=Rbar_ud_opt, Rbar_ss=Rbar_ss_opt if include_same_species else None)
    kF = kFas / Rs
    L = (N_up / (kF ** 3 / (6 * np.pi ** 2))) ** (1 / 3)
    EF = 0.5 * kF ** 2
    T0 = 0.5 * np.sum(vmc.basis_up.ksq) + 0.5 * np.sum(vmc.basis_down.ksq)
    tau_max = choose_tau(kF, Rbar_ud_opt, Rs, safety=tau_safety)
    if include_same_species:
        tau_max = min(tau_max, choose_tau(kF, Rbar_ss_opt, Rs, safety=tau_safety))

    def init_fn(vmc_, n_walkers, seed_):
        return init_walkers_balanced(vmc_, n_walkers=n_walkers, seed=seed_)

    def pop_fn(walkers, tau, E_T_init, seed_, n_eq, n_pr, n_tgt):
        return run_dmc_population_balanced(
            walkers, vmc.basis_up, vmc.basis_down, vmc.jastrow_ud, vmc.jastrow_ss, vmc.L, vmc.Rs,
            tau=tau, E_T_init=E_T_init, n_equil_gen=n_eq, n_prod_gen=n_pr, n_target=n_tgt,
            kappa=kappa, seed=seed_, verbose=verbose)

    walk = dict(init_walkers_fn=init_fn, run_population_fn=pop_fn)
    if pair_propagator:
        # core SECTION 13: tau set by the spacing instead of the core
        tau_max = (PP_TAU_EF if pp_tau_EF is None else pp_tau_EF) / EF
        walk = pp_walk_hooks_balanced(vmc, kappa=kappa, verbose=verbose)
    return dict(vmc=vmc, N=2 * N_up, EF=EF, T0=T0, tau_max=tau_max, walk=walk,
                identity=_balanced_identity(kFas, alpha, N_up, Rs, include_same_species, kF, EF,
                                            L, vmc, Rbar_ud_opt, Rbar_ss_opt))


def run_vmc_balanced(kFas, N_up=None, Rs=1.0, include_same_species=True,
                      sr_n_outer=15, sr_n_samples=300, sr_n_equil=40,
                      prod_n_equil=500, prod_n_prod=3000,
                      seed=0, verbose=False, safety=2.0, n_max_cap=400,
                      adaptive_effort=True, target_rel_err=0.05, n_seeds_max=16,
                      sr_per_seed=False):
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
    include_same_species = bool(include_same_species)   # see _balanced_identity
    t0 = time.time()
    alpha = kFas ** 3 / 3
    if N_up is None:
        N_up = choose_N(alpha, 'HS', Rs, safety=safety, n_min_floor=33, n_max_cap=n_max_cap)
    sr = dict(n_outer=sr_n_outer, n_samples_per_iter=sr_n_samples, n_equil_per_iter=sr_n_equil)
    traj_ud, traj_ss, Rbar_ud_opt, Rbar_ss_opt, _ = sr_optimize_balanced(
        kFas, N_up, Rs=Rs, include_same_species=include_same_species, seed=seed,
        verbose=verbose, **sr)
    t_sr = time.time() - t0

    kF = kFas / Rs
    L = (N_up / (kF ** 3 / (6 * np.pi ** 2))) ** (1 / 3)
    EF = 0.5 * kF ** 2
    vmc = VMCSamplerBalanced(N_up, N_up, L, Rs, Rbar_ud_opt, Rbar_ss_opt, seed=seed + 1000)
    N_total = 2 * N_up
    T0 = 0.5 * np.sum(vmc.basis_up.ksq) + 0.5 * np.sum(vmc.basis_down.ksq)

    # Extra seeds reseed the chain with both healing lengths fixed; sr_per_seed=True
    # re-optimizes them too (measured unnecessary, see VMC_SR_SEED_OFFSET).
    Rbar_per_seed = []

    def _resample(sd):
        rud, rss = Rbar_ud_opt, Rbar_ss_opt
        if sr_per_seed:
            _, _, rud, rss, _ = sr_optimize_balanced(
                kFas, N_up, Rs=Rs, include_same_species=include_same_species,
                seed=sd + VMC_SR_SEED_OFFSET, verbose=False, **sr)
        Rbar_per_seed.append([float(rud), None if rss is None else float(rss)])
        return VMCSamplerBalanced(N_up, N_up, L, Rs, rud, rss, seed=sd)

    vinfo = _vmc_delta_with_effort(
        vmc, N_total, EF, T0, resample_fn=_resample, adaptive_effort=adaptive_effort,
        n_equil=prod_n_equil, n_prod=prod_n_prod, n_blocks=25, seed_base=seed + 2000,
        target_rel_err=target_rel_err, n_seeds_max=n_seeds_max, verbose=verbose,
        label=_flag_label(kFas=kFas, N_up=N_up))
    fields = _vmc_record_fields(vinfo)
    return dict(_balanced_identity(kFas, alpha, N_up, Rs, include_same_species, kF, EF, L,
                                   vmc, Rbar_ud_opt, Rbar_ss_opt),
                Rbar_ud_traj=np.asarray(traj_ud).tolist(),
                Rbar_ss_traj=(np.asarray(traj_ss).tolist() if include_same_species else []),
                Rbar_per_seed=Rbar_per_seed, eps=0.6 + fields['delta'],
                t_sr=t_sr, t_total=time.time() - t0, **fields)


def run_dmc_balanced(kFas, N_up=None, Rs=1.0, include_same_species=True,
                     taus=None, n_taus=3, tau_safety=0.1, fit_degree=1,
                     n_walkers=100, dmc_equil_gen=100, dmc_prod_gen=250,
                     kappa=0.5, vmc_n_equil=200, vmc_n_prod=2000,
                     sr_kwargs=None, seed=0, verbose=False,
                     safety=2.0, n_max_cap=200, equal_projection_time=True,
                     block_trust=None, adaptive_effort=True,
                     effort_overrides=None, n_min_floor=DMC_N_MIN_FLOOR,
                     pair_propagator=False, pp_tau_EF=None, pp_proj_equil_EF=2.0,
                     pp_proj_prod_EF=5.0):
    """tau -> 0 DMC for the balanced gas, this module's only DMC driver
    (the shared _dmc_point). The safe tau_max is the tighter of choose_tau over
    the active channels. N_up None auto-selects with n_min_floor.

    pair_propagator=True uses the pair-product step (core SECTION 13) with
    exact hard-sphere pair propagators: tau_max = pp_tau_EF/EF and generation
    counts from the projection times pp_proj_*_EF, with the core's pair-product
    calibration (PP_EFFORT, DMC_PP_BLOCK_TRUST); the record is tagged
    method='dmc_pp'.

    Returns the point's parameters, delta/eps for VMC and DMC (tau -> 0), the
    per-tau data and the effort fields.
    """
    include_same_species = bool(include_same_species)   # see _balanced_identity
    if N_up is None:
        N_up = choose_N(kFas ** 3 / 3, 'HS', Rs, safety=safety, n_min_floor=n_min_floor,
                        n_max_cap=n_max_cap)
    t0 = time.time()
    p = _prepare_balanced_point(kFas, N_up, Rs, include_same_species, sr_kwargs, seed, verbose,
                                tau_safety, kappa, pair_propagator=pair_propagator,
                                pp_tau_EF=pp_tau_EF)
    pp = {}
    if pair_propagator:
        dmc_equil_gen = int(np.ceil(pp_proj_equil_EF / (p['EF'] * p['tau_max'])))
        dmc_prod_gen = int(np.ceil(pp_proj_prod_EF / (p['EF'] * p['tau_max'])))
        pp = dict(pair_propagator=True, tau_max=p['tau_max'])
    fields = _dmc_point(
        p['vmc'], p['N'], p['EF'], p['T0'], p['tau_max'], _flag_label(kFas=kFas, N_up=N_up),
        seed=seed, fit_seed=seed + 2, taus=taus, n_taus=n_taus, fit_degree=fit_degree,
        n_walkers=n_walkers, dmc_equil_gen=dmc_equil_gen, dmc_prod_gen=dmc_prod_gen,
        kappa=kappa, equal_projection_time=equal_projection_time, block_trust=block_trust,
        adaptive_effort=adaptive_effort, effort_overrides=effort_overrides, verbose=verbose,
        vmc_kwargs=dict(n_equil=vmc_n_equil, n_prod=vmc_n_prod), pair_propagator=pair_propagator,
        **p['walk'])
    return dict(p['identity'], **pp, eps_vmc=0.6 + fields['delta_vmc'],
                eps_dmc=0.6 + fields['delta_dmc'], t_total=time.time() - t0, **fields)


def run_dmc_population_check_balanced(kFas, N_up=None, Rs=1.0, include_same_species=True,
                                       tau=None, n_walkers_list=(50, 200), tau_safety=0.1,
                                       dmc_equil_gen=100, dmc_prod_gen=250,
                                       kappa=0.5, vmc_n_equil=200, vmc_n_prod=2000,
                                       sr_kwargs=None, seed=0, verbose=False,
                                       safety=2.0, n_max_cap=200):
    """Population-control check for the balanced gas (_population_check_core)."""
    include_same_species = bool(include_same_species)   # see _balanced_identity
    if N_up is None:
        N_up = choose_N(kFas ** 3 / 3, 'HS', Rs, safety=safety, n_min_floor=DMC_N_MIN_FLOOR,
                        n_max_cap=n_max_cap)
    t0 = time.time()
    p = _prepare_balanced_point(kFas, N_up, Rs, include_same_species, sr_kwargs, seed, verbose,
                                tau_safety, kappa)
    tau = p['tau_max'] if tau is None else tau
    delta_vmc, err_delta_vmc, _, _ = _vmc_delta(p['vmc'], p['N'], p['EF'], p['T0'],
                                                n_equil=vmc_n_equil, n_prod=vmc_n_prod, n_blocks=20)
    chk = _population_check_core(p['vmc'], p['N'], p['EF'], p['T0'], tau, list(n_walkers_list),
                                 dmc_equil_gen, dmc_prod_gen, kappa, seed + 2, verbose=verbose,
                                 **p['walk'])
    return dict(p['identity'], tau=tau, delta_vmc=delta_vmc, err_vmc=err_delta_vmc,
                t_total=time.time() - t0, method="dmc_popcheck", **chk)


# ################################################################################
# SECTION 7: Tidy-format results, sweep, and Figure 3 reproduction
# ################################################################################

def records_to_dataframe_balanced(records):
    """Tidy frame of balanced records. K_fermi is the run's closed-shell Fermi
    wave vector (identical for both species), a diagnostic distinct from the
    density-defined kF used for EF/eps/delta."""
    # include_same_species is coerced so a record holding 1 or "True" still
    # matches the boolean the plots filter on.
    return _records_to_frame(records, ("kFas", "alpha", "include_same_species", "N_up", "N", "Rs",
                                       "kF", "EF", "L", "K_fermi", "Rbar_ud_opt", "Rbar_ss_opt"),
                             has_eps=True, coerce={"include_same_species": bool})


def load_results_balanced(save_path=os.path.join(DIR, "qmc_balanced_sweep_results.json")):
    with open(save_path) as f:
        records = json.load(f)
    return records_to_dataframe_balanced(records)


def sweep_balanced(kFas_list, include_same_species_options=(True, False), methods=("vmc",),
                    N_vmc=None, N_dmc=None,
                    save_path=os.path.join(DIR, "qmc_balanced_sweep_results.json"),
                    vmc_kwargs=None, dmc_kwargs=None,
                    seed_base=0, verbose=True, return_only=None, skip_on_error=True,
                    parallel=True, threads_per_worker=1, dmc_pp_kwargs=None):
    """
    Sweep kFas (and, by default, both include_same_species options) for each
    method, cached in save_path and resumed on rerun, as sweep_and_compare
    does (methods 'vmc', 'dmc', 'dmc_pp'; return_only, skip_on_error and
    parallel as there). Seeds come from point_seed(seed_base, kFas,
    include_same_species). Returns the tidy frame of the cache.
    """
    df = _sweep_points(
        [dict(kFas=k, include_same_species=bool(s))
         for s in include_same_species_options for k in kFas_list],
        _balanced_runners(N_vmc, N_dmc, vmc_kwargs, dmc_kwargs, dmc_pp_kwargs), methods, save_path,
        seed_base=seed_base, parallel=parallel, threads_per_worker=threads_per_worker,
        skip_on_error=skip_on_error, verbose=verbose, **_BALANCED_SWEEP_SPEC)
    return _filter_values(df, "kFas", return_only)


def _balanced_runners(N_vmc, N_dmc, vmc_kwargs, dmc_kwargs, dmc_pp_kwargs):
    """The method -> (driver, kwargs, N_up) table of the hard-sphere sweeps."""
    return {"vmc": (run_vmc_balanced, vmc_kwargs or {}, N_vmc),
            "dmc": (run_dmc_balanced, dmc_kwargs or {}, N_dmc),
            "dmc_pp": (run_dmc_balanced,
                       dict(dmc_kwargs or {}, **(dmc_pp_kwargs or {}), pair_propagator=True), N_dmc)}


def _balanced_particles(p, kw, N_up):
    if N_up is None:
        N_up = estimate_N(choose_N, p["kFas"] ** 3 / 3, 'HS',
                          n_min_floor=kw.get("n_min_floor", DMC_N_MIN_FLOOR))
    return None if N_up is None else 2 * N_up


_BALANCED_SWEEP_SPEC = dict(
    n_arg="N_up", particles=_balanced_particles,
    describe=lambda p: (f"kFas={p['kFas']:.4g} "
                        f"({'full' if p['include_same_species'] else 'interspecies-only'})"),
    quantity="eps", label_fields=("kFas", "N_up", "include_same_species"),
    to_dataframe=records_to_dataframe_balanced)


def sweep_balanced_tasks(tasks, N_vmc=None, N_dmc=None,
                         save_path=os.path.join(DIR, "qmc_balanced_sweep_results.json"),
                         vmc_kwargs=None, dmc_kwargs=None, dmc_pp_kwargs=None, seed_base=0,
                         verbose=True, skip_on_error=True, parallel=True, threads_per_worker=1):
    """sweep_balanced for an explicit task list, run as ONE sweep on one worker
    pool: (kFas, include_same_species, methods) tuples, methods a tag or a tuple
    of tags, so the two configurations can sit on different grids (as in the
    paper's Fig. 3) or take different methods. A point listed twice runs the
    union of its methods. Points, seeds and records are those sweep_balanced
    gives (kFas is used as passed, so a numpy grid seeds as it does there).
    Returns the frame of every cached record."""
    by_point = {}
    for kFas, same, meths in tasks:
        by_point.setdefault((kFas, bool(same)), (dict(kFas=kFas, include_same_species=bool(same)), []))[1].extend(
            (meths,) if isinstance(meths, str) else meths)
    return _sweep_points(
        [p for p, _ in by_point.values()],
        _balanced_runners(N_vmc, N_dmc, vmc_kwargs, dmc_kwargs, dmc_pp_kwargs), (), save_path,
        point_methods=[ms for _, ms in by_point.values()], seed_base=seed_base, parallel=parallel,
        threads_per_worker=threads_per_worker, skip_on_error=skip_on_error, verbose=verbose,
        **_BALANCED_SWEEP_SPEC)


# ################################################################################
# The paper's own published data for Fig. 3
# ################################################################################

PAPER_FIG3_DATA = "eosP0_hs_intra-inter.dat"

# EFG/N = (3/10m)(hbar kF)^2 = (3/5) EF is the ideal-gas energy per particle the
# .dat normalizes by; this module's eps is E/(N*EF). One factor of 3/5 converts.
_EFG_PER_EF = 0.6


def load_paper_figure3_data(path=None):
    """The published data behind the paper's Fig. 3
    (eosP0_hs_intra-inter.dat), both fixed-node DMC: the paper's full model
    (include_same_species=True, blue circles) and the interspecies-only data it
    takes from earlier work (False, black crosses; `source` says which). The
    file's E/N is in units of (3/5)EF, so eps = 0.6 * value; err is the total
    error (statistical and finite-size in quadrature where both are given).

    Returns include_same_species, kFas, eps, err, eps_EFG, source.
    """
    path = path or os.path.join(DATA_DIR, PAPER_FIG3_DATA)
    same_species = None
    source = None
    rows = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            s = line.strip()
            if s.startswith("#"):
                low = s.lower()
                if "no intraspecies" in low:
                    same_species, source = False, "literature (see docstring)"
                elif "up-up" in low and "up-down" in low:
                    same_species, source = True, "Bertaina, Tarallo & Pilati (2023)"
                continue
            if not s:
                continue
            if same_species is None:
                raise ValueError(f"{path}:{lineno}: data row before any block header.")
            parts = s.split()
            if len(parts) == 4:        # kFa, E/N, stat err, size err
                kfa, e, err = float(parts[0]), float(parts[1]), float(np.hypot(float(parts[2]), float(parts[3])))
            elif len(parts) == 3:      # kFa, E/N, single error bar
                kfa, e, err = float(parts[0]), float(parts[1]), float(parts[2])
            else:
                raise ValueError(f"{path}:{lineno}: expected 3 or 4 columns, got {len(parts)}.")
            rows.append(dict(include_same_species=same_species, kFas=kfa,
                              eps=_EFG_PER_EF * e, err=_EFG_PER_EF * err,
                              eps_EFG=e, source=source))

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"{path}: no data rows parsed.")
    got = set(df["include_same_species"])
    if got != {True, False}:
        raise ValueError(f"{path}: expected both interaction blocks, parsed {got}.")
    return df


# Fig. 3: shape is the channel (circle with intra, cross only inter) in both
# layers, which are told apart by lightness and size (published large and
# pale). This code's cross is the filled "X", since the stroke "x" has no face
# to carry the method fill.
PAPER_FIG3_MARKER = {True: "o", False: "x"}
OWN_FIG3_MARKER = {True: "o", False: "X"}
FIG3_PALE_COLOR = {True: "#a3b8f2", False: "#9a9a9a"}
PAPER_FIG3_MS, OWN_FIG3_MS = 11.0, 6.5
PAPER_FIG3_FACE_ALPHA = 0.4
# stroke markers, coloured on the edge
_FIG3_UNFILLED_MARKERS = ("x", "+", "1", "2", "3", "4", "|", "_")
FIG3_CASE_COLOR = {True: "#1f4fd8", False: "#000000"}
FIG3_CASE_LABEL = {True: "with intra", False: "only inter"}


def _concat_results_balanced(results):
    """_concat_results keyed on (kFas, include_same_species, method, N_up);
    include_same_species keeps the interspecies-only and full sweeps apart."""
    return _concat_results(results, records_to_dataframe_balanced,
                            dedupe_on=("kFas", "include_same_species", "method", "N_up"))


def plot_figure3(results, save_path=None,
                  kFas_max=None, show=True, select_kFas=None, jmax_list=(2, 3, 4),
                  methods=OWN_METHODS, show_paper_data=True, inter_only_curves="auto",
                  title="auto", xlim=None, ylim=None):
    """
    The paper's Fig. 3: the balanced hard-sphere equation of state against
    kF*as, in units of (3/5)EF as published (top axis: alpha = (kF as)^3/3).
    Colour and shape are the channel (blue circle with intra, black cross
    only inter); the published layer is large and pale, this code's small and
    saturated with fill marking the method.

    Theory: the paper's Eq. (8) for the full model, and for the
    interspecies-only gas its own expansion from third order on (it keeps the
    M_S = 0 p wave, C3 = 0.172 against 0.384; orders 1-2 are shared), each
    drawn when the plot holds that configuration's points
    (inter_only_curves='auto'; True/False forces it).

    results may be one result set or a list of several (concatenated), so
    the two configurations' different grids can share a panel. methods selects
    this code's points (OWN_METHODS); show_paper_data toggles the published
    layer. The axis is [0, kFas_max]; xlim = (lo, hi) overrides it, ylim the
    default (1, auto); jmax_list=() drops the theory. title='auto' names the
    paper when its data are drawn.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba

    methods = _resolve_methods(methods, "plot_figure3(methods=...)")

    df = _concat_results_balanced(results)
    df = _filter_values(df, "kFas", select_kFas)

    if xlim is not None:
        kFas_min, kFas_max = xlim
    else:
        kFas_min = 0
        if kFas_max is None:
            kFas_max = _data_axis_bound(df, "kFas", methods,
                                         ref_bound=1.2 if show_paper_data else None,
                                         pad=1.04, fallback=2.2)
    kFas_fine = np.linspace(max(1e-3, kFas_min), kFas_max, 400)

    fig, ax = plt.subplots(figsize=(7.4, 5.8))

    order_style = {1: ('#7f7f7f', (0, (1, 1)), '1st order'),
                   2: ('#17becf', '-',  '2nd order'),
                   3: ('#2ca02c', '--', '3rd order'),
                   4: ('#d62790', '-.', '4th order')}
    # theory for the configurations on the plot; the paper's own points bring both
    configs = set(bool(v) for v in df["include_same_species"]) if not df.empty else set()
    if show_paper_data:
        configs = {True, False}
    draw_inter = (False in configs) if inter_only_curves == "auto" else bool(inter_only_curves)
    draw_full = (True in configs) or not draw_inter
    for jmax in jmax_list:
        color, ls, lbl = order_style.get(jmax, ('#333333', '-', f'jmax={jmax}'))
        split = draw_inter and jmax >= 3
        if draw_full or jmax < 3:
            ax.plot(kFas_fine, eps_wellenhofer(kFas_fine, jmax=jmax) / _EFG_PER_EF,
                    ls=ls, color=color, lw=1.5, label=lbl + (', with intra' if split else ''),
                    zorder=2)
        if split:
            ax.plot(kFas_fine, eps_dilute_ere(**hs_ere_parameters(kFas_fine, False), jmax=jmax)
                    / _EFG_PER_EF, ls=ls, color=FIG3_CASE_COLOR[False], lw=1.2,
                    label=f'{lbl}, only inter', zorder=2)

    if show_paper_data:
        try:
            paper = load_paper_figure3_data()
        except (OSError, ValueError) as e:
            print(f"plot_figure3: paper data not overlaid ({e})")
        else:
            paper = paper[(paper["kFas"] >= kFas_min) & (paper["kFas"] <= kFas_max)]
            for case in (True, False):
                pts = paper[paper["include_same_species"] == case]
                if pts.empty:
                    continue
                mk = PAPER_FIG3_MARKER[case]
                filled = mk not in _FIG3_UNFILLED_MARKERS
                pale = FIG3_PALE_COLOR[case]
                ax.errorbar(pts["kFas"], pts["eps_EFG"], yerr=pts["err"] / _EFG_PER_EF,
                             fmt=mk, ms=PAPER_FIG3_MS, linestyle='none',
                             mfc=(to_rgba(pale, PAPER_FIG3_FACE_ALPHA) if filled else 'none'),
                             mec=pale, mew=1.8,
                             ecolor=pale, elinewidth=1.1, capsize=3,
                             zorder=3, label=f'QMC: {FIG3_CASE_LABEL[case]} (paper)')

    if methods and not df.empty:
        # Clipped to the panel like the published overlay is: a point drawn
        # beyond kFas_max is invisible but still drags the y autoscale.
        df = df[(df["kFas"] >= kFas_min) & (df["kFas"] <= kFas_max)]
        df = df.assign(eps_EFG=df["eps"] / _EFG_PER_EF,
                        err=df["err"] / _EFG_PER_EF)
        for case in (True, False):
            _plot_own_methods(ax, df, df["include_same_species"] == case,
                               "kFas", "eps_EFG", FIG3_CASE_COLOR[case],
                               OWN_FIG3_MARKER[case], methods, ms=OWN_FIG3_MS, zorder=6)

    ax.set_xlim(kFas_min, kFas_max)
    ax.set_ylim(*(ylim if ylim is not None else (1.0, None)))
    ax.set_xlabel(r'$k_F a_s$', fontsize=12)
    ax.set_ylabel(r'$E/N$   (units of $3E_F/5$)', fontsize=12)

    secax = ax.secondary_xaxis('top', functions=(lambda x: x**3 / 3.0,
                                                  lambda a: np.cbrt(3.0 * a)))
    secax.set_xlabel(r'$\alpha = k_F^3 v$', fontsize=11)
    secax.set_xticks([t for t in (0.0, 0.021, 0.171, 0.576) if t <= kFas_max**3 / 3.0])

    if title == "auto":
        title = ('Spin-balanced Fermi gas equation of state\n'
                 '(reproduction of Bertaina, Tarallo, Pilati, PRA 107, 053305 (2023), Fig. 3)'
                 if show_paper_data else 'Spin-balanced hard-sphere Fermi gas equation of state')
    if title:
        ax.set_title(title, fontsize=10.5, pad=32)

    handles, labels = ax.get_legend_handles_labels()
    drawn = set(df["method"]) if not df.empty else set()     # only the methods drawn
    for h in own_method_legend_handles([m for m in methods if m in drawn], marker='o'):
        handles.append(h)
        labels.append(h.get_label())
    ax.legend(handles, labels, fontsize=8.5, loc='upper left')
    ax.grid(alpha=0.2)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    return fig



def sweep_and_plot_balanced(kFas, include_same_species_options=(True, False), methods=("vmc", "dmc"),
                            save_path=os.path.join(DIR, "MC_balanced.json"), N_vmc=None,
                            N_dmc=None, vmc_kwargs=None, dmc_kwargs=None, dmc_pp_kwargs=None,
                            parallel=True, seed_base=0, verbose=True, plot=True, plot_path=None,
                            show=True, title="auto", xlim=None, ylim=None, theory=True,
                            show_paper_data=False, jmax_list=(2, 3, 4), **sweep_kwargs):
    """The general driver of the hard-sphere balanced gas (see THE GENERAL
    DRIVERS in qmc_polarized_fermi_gas): sweep any kF*as, configurations and
    methods as ONE sweep, then plot them against each configuration's own
    dilute expansion at the orders in jmax_list (plot_figure3).

    kFas: a list, run for every option in include_same_species_options, or a
    dict {include_same_species: list} for configurations on different grids.
    A methods plan {method: kFas} applies to both configurations.
    Cached in save_path (default MC_balanced.json beside this module, so points
    already there are reused). show_paper_data overlays Bertaina et al.'s
    points; plot_path=None shows without saving. sweep_kwargs go to
    sweep_balanced_tasks (threads_per_worker, skip_on_error). Returns the frame
    of the requested points."""
    all_methods, methods_at = _method_plan(methods, "sweep_and_plot_balanced(methods=...)")
    grids = ({bool(k): list(v) for k, v in kFas.items()} if isinstance(kFas, dict)
             else {bool(o): list(kFas) for o in include_same_species_options})
    tasks = [(k, flag, methods_at(k)) for flag, ks in grids.items() for k in ks]
    tasks = [t for t in tasks if t[-1]]
    df = sweep_balanced_tasks(tasks, N_vmc=N_vmc, N_dmc=N_dmc, save_path=save_path,
                              vmc_kwargs=vmc_kwargs, dmc_kwargs=dmc_kwargs,
                              dmc_pp_kwargs=dmc_pp_kwargs, seed_base=seed_base, verbose=verbose,
                              parallel=parallel, **sweep_kwargs)
    df = _rows_requested(df, tasks, ("kFas", "include_same_species"))
    if plot:
        plot_figure3([df], methods=all_methods, show_paper_data=show_paper_data, xlim=xlim,
                     ylim=ylim, jmax_list=jmax_list if theory else (), title=title,
                     save_path=plot_path, show=show)
    return df

# ################################################################################
# SECTION 8: Attractive interactions, kF*a < 0 -- the Jastrow-BCS gas
# ################################################################################
#
# The two-component gas with an ATTRACTIVE opposite-spin interaction, after
# Gezerlis & Carlson [GC08, GC10]. The engine (potentials, LOCV Jastrow,
# pairing function, sampler, DMC step, SR) is qmc_polarized_fermi_gas SECTION
# 11; this section sets up points and runs them through the shared
# _vmc_delta_with_effort / _dmc_point, as the hard-sphere drivers do.
#
# UNITS. kF = (3 pi^2 n)^(1/3) = 1 with n the total density, EF = 1/2,
# N = 2 N_up. kF*a is signed (negative on the BCS side; np.inf is unitarity).
#
# TWO ENERGY CONVENTIONS, both recorded:
#   E_over_EFG = E / (N 3/5 EF), the ratio to the thermodynamic free gas that
#                [C03, C04, GC08, GC10, FGG12] quote; compare with them in this.
#   eps        = 3/5 + (E - T0)/(N EF), shell-corrected. The two differ by
#                T0/(N 3/5 EF) - 1 (-0.005 at N_up = 33). The shell correction
#                suits a normal Fermi liquid and over-corrects a paired gas.
#
# THE MODELS (bcs_potential):
#   'neutron'   Poschl-Teller with a = -18.5 fm, r_e = 2.7 fm [GC10]: matches
#               a and r_e only, not [GC10]'s neutron Hamiltonian (AV18, with a
#               core and no 1S0 force in odd L).
#   'cold-atom' range fixed against the spacing, mu r0 = 24 [GC08] (12 in [C03, C04]).
#   kF_re=...   any fixed kF*r_e ('fixed-re').
#   'av18-1s0'  [GC10]'s s-wave series: AV18 1S0 nn between opposite spins, its
#               odd-L part removed to first order, no same-spin interaction.
#   'av4p-av18s' [GC10]'s AV4 series: the same AV18 1S0 between opposite spins,
#               and AV4''s triplet v_P between equal spins (in the propagator)
#               and in the odd-L part of opposite-spin pairs (to first order).
# The Argonne models are labelled by kF*a with a = -18.5 fm, as [GC10] does
# (AV18's 1S0 has -18.487 fm). The standard step must resolve the potential
# range (the 0.5 fm core for Argonne), so the low-density points are where the
# pair-product step ('dmc_pp') pays.
#
# WHAT [GC10] LEAVES OPEN. Which potential acts where is clear from its text;
# how its first-order correction was evaluated is not (it does not say which
# estimate -- mixed, variational or extrapolated -- it used; this code uses the
# extrapolated one). The s-wave series reproduces [GC10] with this correction,
# but at kF a = -10 [GC10]'s AV4 - s-wave shift (+0.040) is 2.5-3 times ours
# (+0.013 to +0.016 across the three estimates) and the leading-order p-wave
# estimate (+0.013, pwave_energy_leading_order), and the whole AV4 series lies
# 0.005-0.016 below [GC10]. So its AV4 treatment differs from this one in a way
# the paper does not state.

GC10_NEUTRON_A_FM = -18.5   # n-n 1S0 scattering length [GC10]
GC10_NEUTRON_RE_FM = 2.7    # and effective range


def _r0_over_kF_inverse():
    """r0 * kF for the balanced convention: 4 pi r0^3 n / 3 = 1, n = kF^3/(3 pi^2)."""
    return (9 * np.pi / 4) ** (1 / 3)


def bcs_potential(kFa, model="neutron", mu_r0=24.0, kF_re=None, kF=1.0):
    """The Poschl-Teller potential for one point, in units of kF (see SECTION 8).
    kF_re, if given, overrides `model` (the 'fixed-re' family)."""
    a = kFa / kF
    if model == "fixed-re" and kF_re is None:
        raise ValueError("bcs_potential: model 'fixed-re' needs kF_re")
    if kF_re is not None:
        if np.isinf(a):
            # unitarity: v0 = 1 and r_e = 2/mu exactly
            return PoschlTellerPotential.unitary(2.0 / (kF_re / kF))
        return PoschlTellerPotential.from_a_and_re(a, kF_re / kF)
    if model == "neutron":
        if not kFa < 0 or np.isinf(kFa):
            raise ValueError("bcs_potential: the neutron model needs a finite kF*a < 0")
        P_fm = PoschlTellerPotential.from_a_and_re(GC10_NEUTRON_A_FM, GC10_NEUTRON_RE_FM)
        kF_fm = kFa / GC10_NEUTRON_A_FM          # kF in fm^-1 at this density
        return PoschlTellerPotential(P_fm.v0, P_fm.mu / kF_fm * kF)
    if model == "cold-atom":
        mu = mu_r0 / (_r0_over_kF_inverse() / kF)
        return PoschlTellerPotential.from_scattering_length(a, mu)
    if model in ARGONNE_MODELS:
        return ArgonnePotential(ARGONNE_MODELS[model][0], length_fm=_argonne_length_fm(kFa, kF))
    raise ValueError(f"bcs_potential: unknown model {model!r} (use 'neutron', 'cold-atom', "
                     f"'av18-1s0', 'av4p-av18s' or kF_re=)")


# model -> (opposite-spin channel, same-spin channel or None)
ARGONNE_MODELS = {"av18-1s0": ("av18_1s0", None), "av4p-av18s": ("av18_1s0", "av4_triplet")}
ODD_WAVE_R_CUT_FM = 6.0     # pairs farther apart carry no correction worth computing


def _argonne_length_fm(kFa, kF=1.0):
    """The code's unit of length in fm for an Argonne point: 1/kF, with kF from
    the [GC10] label kF*a and a = -18.5 fm."""
    if not kFa < 0 or np.isinf(kFa):
        raise ValueError("Argonne models need a finite kF*a < 0 (the label uses a = -18.5 fm)")
    return kF / (kFa / GC10_NEUTRON_A_FM)


def bcs_same_spin_potential(kFa, model, pot_ud, kF=1.0):
    """The same-spin potential of a model: AV4''s triplet for 'av4p-av18s',
    none for 'av18-1s0', and otherwise the opposite-spin well itself (the
    'with intra' configuration)."""
    if model in ARGONNE_MODELS:
        ch = ARGONNE_MODELS[model][1]
        return None if ch is None else ArgonnePotential(ch, length_fm=_argonne_length_fm(kFa, kF))
    return pot_ud


def bcs_odd_wave_weight(model, pot_ud, pot_ss):
    """w(r) of the first-order correction sum_ij' w(r_ij') (P^M - 1) for the
    Argonne models (SECTION 12 of qmc_polarized_fermi_gas), None otherwise:
        'av18-1s0':   w = v_S/2          (the 1S0 potential removed from odd L),
        'av4p-av18s': w = (v_S - v_P)/2  (odd L gets the triplet instead),
    with v_S AV18's 1S0 and v_P AV4''s triplet."""
    if model == "av18-1s0":
        return lambda r: 0.5 * pot_ud(r)
    if model == "av4p-av18s":
        return lambda r: 0.5 * (pot_ud(r) - pot_ss(r))
    return None


def bcs_opposite_spin_odd_potential(model, pot_ud, pot_ss):
    """The potential the odd-L (S = 1, M_S = 0) part of an opposite-spin pair
    feels, as bcs_odd_wave_weight leaves it: none for 'av18-1s0' (removed from
    odd L), the AV4' triplet pot_ss for 'av4p-av18s', and the up-down
    potential itself for the Poschl-Teller models, which act in every partial
    wave. Its p-wave volume is the dilute expansion's v_opp."""
    if model == "av18-1s0":
        return None
    if model == "av4p-av18s":
        return pot_ss
    return pot_ud


def _check_bcs_channels(model, include_same_species):
    """The equal-spin settings the Argonne models are defined with."""
    if model == "av4p-av18s" and not include_same_species:
        raise ValueError(f"model {model!r} acts between equal spins: pass include_same_species=True")
    if model == "av18-1s0" and include_same_species:
        raise ValueError("model 'av18-1s0' has no same-spin interaction ([GC08]): "
                         "include_same_species must be False")


def pwave_energy_leading_order(kFa, model="av4p-av18s", n_q=20):
    """Leading-order p-wave energy of an Argonne model's triplet in the balanced
    gas, E/E_FG: the on-shell T-matrix averaged over the Fermi sea, with the
    channel's actual phase shift. Per species (kF = 1, hbar = m = 1)
        E_int/N = -(2/pi) int_0^1 P(q) tan(delta_1(q)) / q dq,
        P(q) = 24 q^2 (1 - 3q/2 + q^3/2),   q = |k1 - k2|/2,
    which is (2/pi) kF^3 v for tan delta_1 = -v q^3, the 2 v_same of
    eps_dilute_ere; 'ms0' is the M_S = 0 third (v_opp). For the AV4' triplet
    the volume form overstates it ~2.5x at kF a = -10, where its core and
    attraction nearly cancel."""
    pot = bcs_potential(kFa, model=model)
    pot_ss = bcs_same_spin_potential(kFa, model, pot)
    if pot_ss is None or not hasattr(pot_ss, "pwave_phase_shift"):
        raise ValueError(f"model {model!r} has no Argonne same-spin channel")
    x, wq = np.polynomial.legendre.leggauss(n_q)
    q, wq = 0.5 * (x + 1.0), 0.5 * wq
    t = np.array([np.tan(pot_ss.pwave_phase_shift(qi)) for qi in q])
    P = 24 * q**2 * (1 - 1.5 * q + 0.5 * q**3)
    same = -(2 / np.pi) * np.sum(wq * P * t / q) / 0.3
    v = pot_ss.pwave_scattering_volume()
    return dict(kFa=kFa, model=model, kF3_vp=v, same_spin=float(same), ms0=0.5 * float(same),
                total=1.5 * float(same), same_spin_volume=2 * v / np.pi, ms0_volume=v / np.pi)


def _n_filled_shells(N_up, L):
    """How many distinct |n|^2 shells a closed-shell N_up fills."""
    basis = OrbitalBasis(N_up, L)
    return len(np.unique(np.round(np.sum(basis.ivecs**2, axis=1)).astype(int)))


def bcs_initial_pairing(kFa, N_up, L, n_shells_above=5, kF=1.0, beta_amp=None, b=None):
    """Starting BCSPairingFunction for SR.

    alpha_I: continuum BCS-Leggett v/u at each shell (bcs_initial_alphas), the
    BCS pairing function of [GC10] Eq. 26 truncated to the shells kept --
    n_filled + n_shells_above of them, ten at N_up = 33 as in [FGG12].
    beta_amp, b: [C04] Table I has beta_tilde dominant at strong coupling (alphas
    ~0.1-0.3 against beta(0) = 1) with b ~ 0.44/r0, and no beta at kF*a = -1.
    Defaults follow that: beta_amp = 0 for -1 <= kF*a < 0, 1 otherwise, b = 0.44/r0
    (on the BEC side at least 1/a, the molecule's inverse size).
    """
    n_shells = _n_filled_shells(N_up, L) + n_shells_above
    kv, sh, mult, I = pairing_shells_cubic(L, n_shells)
    inv = 0.0 if np.isinf(kFa) else 1.0 / kFa
    alphas = bcs_initial_alphas(2 * np.pi / L * np.sqrt(I), kF, inv)
    if beta_amp is None:
        # weak coupling is -1 <= kF*a < 0 only: on the BEC side a small
        # positive kF*a is the STRONGLY bound end
        beta_amp = 0.0 if -1.0 <= kFa < 0 else 1.0
    if b is None:
        b = 0.44 / (_r0_over_kF_inverse() / kF)
        if 0 < kFa < np.inf:
            # BEC side: the pair is a molecule of size ~a, so start beta's
            # decay there rather than at the unitary 0.44/r0
            b = max(b, kF / kFa)
    return BCSPairingFunction(kv, sh, mult, alphas, beta_amp, b, L / 2)


def _bcs_identity(kFa, model, N_up, include_same_species, kF, EF, L, pot, jud, vmc, T0,
                  mu_r0=None, kF_re=None, pot_ss=None):
    """Identity and geometry fields every BCS record carries, including the
    family's defining parameter (mu_r0, or the requested kF_re) so one cache
    can hold several families, and pairing_params (canonical gauge) to rebuild
    the trial function. kF_re_computed is always the potential's own."""
    pr = vmc.pairing
    kF_re_computed = kF * pot.effective_range()
    return dict(kFa=float(kFa), model=model, N_up=N_up, N_down=N_up, N=2 * N_up,
                include_same_species=bool(include_same_species), kF=kF, EF=EF, L=L,
                K_fermi=OrbitalBasis(N_up, L).K_fermi,
                mu_r0=(float(mu_r0) if model == "cold-atom" else None),
                kF_re=(float(kF_re) if kF_re is not None else kF_re_computed),
                kF_re_computed=kF_re_computed, pt_v0=getattr(pot, "v0", None),
                pt_mu=getattr(pot, "mu", None),
                # the p-wave volume of the potential equal spins actually feel
                # (the opposite-spin well's own when none is set)
                kF3_vp=kF**3 * (pot_ss if pot_ss is not None else pot).pwave_scattering_volume(),
                locv_d=jud.d, locv_xi=1.0 + jud.locv_energy_shift() / (0.6 * EF),
                T0_over_NEFG=T0 / (2 * N_up * 0.6 * EF),
                pairing_n_shells=int(pr.n_shells),
                pairing_params=[float(x) for x in pr.params])


def _prepare_bcs_point(kFa, N_up, model, mu_r0, kF_re, include_same_species, sr_kwargs, seed,
                       verbose, n_shells_above=5, init_params=None, n_burn=300):
    """Build and SR-optimize the Jastrow-BCS trial function for one point.

    The opposite-spin Jastrow is LOCV with the LOCV healing distance [C04]; with
    include_same_species the SAME potential also acts between equal spins (the
    paper's 'with intra' configuration; for this potential the p-wave volume is
    negative) and gets its own LOCV f_P [GC10 Eq. 25]. init_params replaces the
    BCS starting point (e.g. a neighbouring point's optimum)."""
    kF, EF = 1.0, 0.5
    L = (3 * np.pi**2 * 2 * N_up) ** (1 / 3) / kF
    _check_bcs_channels(model, include_same_species)
    pot = bcs_potential(kFa, model=model, mu_r0=mu_r0, kF_re=kF_re, kF=kF)
    pot_ss = bcs_same_spin_potential(kFa, model, pot, kF=kF) if include_same_species else None
    jud = LOCVJastrow.from_locv_normalization(pot, N_up / L**3, 0.49 * L)
    jss = (LOCVJastrow.from_locv_normalization(pot_ss, (N_up - 1) / L**3, 0.49 * L)
           if include_same_species else None)
    pairing = bcs_initial_pairing(kFa, N_up, L, n_shells_above=n_shells_above, kF=kF)
    if init_params is not None:
        pairing = pairing.with_params(init_params)
    vmc = VMCSamplerJastrowBCS(N_up, L, pairing, pot, jud, potential_ss=pot_ss,
                               jastrow_ss=jss, seed=seed)
    for _ in range(n_burn):
        vmc.sweep()
    t0 = time.time()
    # 40 iterations at trust 0.2: at N = 66, 20 at 0.1 were still descending
    sr = dict(n_iters=40, n_samples=1500, trust=0.2)
    sr.update(sr_kwargs or {})
    p_opt, traj, E_tr, E_err = sr_optimize_params(vmc, EF, verbose=verbose, **sr)
    t_sr = time.time() - t0
    T0 = float(np.sum(OrbitalBasis(N_up, L).ksq))       # both species: 2 * (1/2) sum k^2
    # Still descending where the parameters were averaged? (sr_tail_trend)
    drop, drop_err, z = sr_tail_trend(E_tr, E_err, tail_frac=sr.get('tail_frac', 0.5))
    e_fg = 2 * N_up * 0.6 * EF
    sr_diag = dict(sr_tail_change=drop / e_fg, sr_tail_change_err=drop_err / e_fg, sr_tail_z=z)
    if np.isfinite(z) and z < -3:
        print(f"  ATTENTION [{_flag_label(kFa=kFa, N_up=N_up)}]: SR was still going downhill over "
              f"its averaging tail (E/E_FG changed {drop / e_fg:+.4f} +/- {drop_err / e_fg:.4f}, "
              f"{z:.1f} sigma). The nodes are not converged; raise sr_kwargs n_iters or trust.")
    w_odd = bcs_odd_wave_weight(model, pot, pot_ss)
    r_cut_odd = (min(ODD_WAVE_R_CUT_FM / pot.length_fm, 0.5 * L) if w_odd is not None else None)
    return dict(vmc=vmc, pot=pot, pot_ss=pot_ss, jud=jud, kF=kF, EF=EF, L=L, N=2 * N_up, T0=T0,
                t_sr=t_sr, w_odd=w_odd, r_cut_odd=r_cut_odd,
                sr_traj=traj, sr_E=E_tr, sr_E_err=E_err, sr_diag=sr_diag,
                identity=_bcs_identity(kFa, model, N_up, include_same_species, kF, EF, L, pot,
                                       jud, vmc, T0, mu_r0=mu_r0, kF_re=kF_re, pot_ss=pot_ss))


def _odd_wave_local_fn(p):
    """Local value of the first-order odd-wave correction, in E/E_FG per
    particle, for a configuration (R_up, R_down) of point p."""
    vmc, e_fg = p['vmc'], p['N'] * 0.6 * p['EF']

    def local(R_up, R_down):
        return odd_wave_correction_bcs(R_up, R_down, vmc.pairing, vmc.jastrow_ud, vmc.jastrow_ss,
                                       vmc.L, p['w_odd'], p['r_cut_odd'],
                                       min_image_fn=vmc.min_image) / e_fg
    return local


def _odd_wave_vmc(p, n_samples=4000, every=3):
    """VMC estimate (over |Psi_T|^2) of the odd-wave correction, E/E_FG units,
    with a blocked error. It enters 2*mixed - VMC undivided, so it gets many
    samples (4000: ~4 min at N = 66)."""
    local, vmc = _odd_wave_local_fn(p), p['vmc']
    vals = []
    for _ in range(n_samples):
        for _ in range(every):
            vmc.sweep()
        vals.append(local(vmc.R_up, vmc.R_down))
    m, e = block_average(np.array(vals), n_blocks=20)
    return float(m), float(e)


def _odd_wave_dmc_fields(m_mix, err_mix_unscaled, block_trust, m_vmc, err_vmc,
                         E_dmc, err_E_dmc):
    """The DMC record's odd-wave fields: the extrapolated correction 2*mixed -
    VMC of [GC10] Eq. 24 and the corrected energy E_dmc + extrap.

    The mixed estimate's error is a block error over the same DMC generations
    as the energy's, so it is optimistic by the same factor: it is reported
    as block_trust (the point's dmc_block_trust) times the block error, which
    is kept as err_odd_wave_mixed_unscaled."""
    err_mix = float(block_trust * err_mix_unscaled)
    m_ext, e_ext = 2 * m_mix - m_vmc, float(np.hypot(2 * err_mix, err_vmc))
    return dict(odd_wave_mixed=m_mix, err_odd_wave_mixed=err_mix,
                err_odd_wave_mixed_unscaled=float(err_mix_unscaled),
                odd_wave_block_trust=float(block_trust), odd_wave_vmc=m_vmc,
                err_odd_wave_vmc=err_vmc, odd_wave_extrap=m_ext, err_odd_wave_extrap=e_ext,
                E_over_EFG_dmc_corrected=E_dmc + m_ext,
                err_E_over_EFG_dmc_corrected=float(np.hypot(err_E_dmc, e_ext)))


def rescale_odd_wave_errors(records):
    """Bring older DMC records, whose mixed odd-wave error was the bare block
    error, onto _odd_wave_dmc_fields' convention. Only errors change. Records
    already tagged odd_wave_block_trust, or without a mixed estimate, pass
    unchanged, so it is idempotent. Returns new dicts. To update a cache:
        recs = json.load(open(path))
        json.dump(rescale_odd_wave_errors(recs), open(path, "w"), indent=2)"""
    out = []
    for r in records:
        if "odd_wave_mixed" in r and "odd_wave_block_trust" not in r:
            r = dict(r, **_odd_wave_dmc_fields(
                r["odd_wave_mixed"], r["err_odd_wave_mixed"], r["dmc_block_trust"],
                r["odd_wave_vmc"], r["err_odd_wave_vmc"], r["E_over_EFG_dmc"],
                r["err_E_over_EFG_dmc"]))
        out.append(r)
    return out


def _bcs_energy_fields(delta, err, T0, N, EF, suffix=""):
    """eps and E_over_EFG (see SECTION 8) from a delta and its error."""
    e_over = (delta + T0 / (N * EF)) / 0.6
    return {f"eps{suffix}": 0.6 + delta, f"E_over_EFG{suffix}": e_over,
            f"err_E_over_EFG{suffix}": err / 0.6}


def run_vmc_bcs(kFa, N_up=33, model="neutron", mu_r0=24.0, kF_re=None,
                include_same_species=False, sr_kwargs=None, prod_n_equil=300, prod_n_prod=2000,
                seed=0, verbose=False, adaptive_effort=True, target_rel_err=0.05,
                n_seeds_max=16, n_shells_above=5, init_params=None):
    """VMC for the attractive two-component gas with the SR-optimized
    Jastrow-BCS trial function (SECTION 8; qmc_polarized_fermi_gas SECTION 11).

    kFa : signed kF*a (np.inf for unitarity); model / mu_r0 / kF_re choose the
        potential (bcs_potential). N_up : per species, a closed shell; [GC10]
        used N = 66-68, i.e. N_up = 33.

    Returns the identity fields of _bcs_identity plus delta, err, eps,
    E_over_EFG, err_E_over_EFG, the SR trajectory, and the shared VMC record
    fields (seed averaging, Z, tier)."""
    t0 = time.time()
    p = _prepare_bcs_point(kFa, N_up, model, mu_r0, kF_re, include_same_species, sr_kwargs,
                           seed, verbose, n_shells_above=n_shells_above, init_params=init_params)
    vmc, N, EF, T0 = p['vmc'], p['N'], p['EF'], p['T0']
    params = vmc.params.copy()

    def _resample(sd):
        v = VMCSamplerJastrowBCS(N_up, p['L'], vmc.pairing.with_params(params), vmc.V_ud,
                                 vmc.jastrow_ud, potential_ss=vmc.V_ss,
                                 jastrow_ss=vmc.jastrow_ss, seed=sd)
        return v

    vinfo = _vmc_delta_with_effort(
        vmc, N, EF, T0, resample_fn=_resample, adaptive_effort=adaptive_effort,
        n_equil=prod_n_equil, n_prod=prod_n_prod, n_blocks=25, seed_base=seed + 2000,
        target_rel_err=target_rel_err, n_seeds_max=n_seeds_max, verbose=verbose,
        label=_flag_label(kFa=kFa, N_up=N_up))
    fields = _vmc_record_fields(vinfo)
    energy = _bcs_energy_fields(fields['delta'], fields['err'], T0, N, EF)
    odd = {}
    if p['w_odd'] is not None:
        # [GC10]'s first-order correction for the odd-L part of opposite-spin
        # pairs, here its VMC estimate (see run_dmc_bcs for the extrapolated one)
        m, e = _odd_wave_vmc(p)
        odd = dict(odd_wave_vmc=m, err_odd_wave_vmc=e,
                   E_over_EFG_corrected=energy['E_over_EFG'] + m,
                   err_E_over_EFG_corrected=float(np.hypot(energy['err_E_over_EFG'], e)))
    return dict(p['identity'], **energy, **odd,
                sr_E=p['sr_E'].tolist(), sr_E_err=p['sr_E_err'].tolist(),
                sr_traj=p['sr_traj'].tolist(), t_sr=p['t_sr'], t_total=time.time() - t0,
                **p['sr_diag'], **fields)


def run_dmc_bcs(kFa, N_up=33, model="neutron", mu_r0=24.0, kF_re=None,
                include_same_species=False, taus=None, n_taus=3, tau_safety=0.3, fit_degree=1,
                n_walkers=100, proj_equil_EF=2.0, proj_prod_EF=5.0, dmc_equil_gen=None,
                dmc_prod_gen=None, kappa=0.5, vmc_n_equil=200, vmc_n_prod=2000, sr_kwargs=None,
                seed=0, verbose=False, equal_projection_time=True, block_trust=None,
                adaptive_effort=True, effort_overrides=None, n_shells_above=5,
                init_params=None, observable_every=5, pair_propagator=False, pp_tau_EF=None):
    """tau -> 0 fixed-node DMC for the attractive gas with the Jastrow-BCS nodes,
    through the same _dmc_point every module's DMC driver uses.

    For the Argonne models the record also carries the first-order odd-wave
    correction of [GC08, GC10] -- odd_wave_mixed (DMC walkers, every
    observable_every generations), odd_wave_vmc, odd_wave_extrap = 2 mixed - VMC
    -- and E_over_EFG_dmc_corrected = E_over_EFG_dmc + odd_wave_extrap, which is
    the quantity [GC10] Fig. 3 plots.

    The projection is set in imaginary time rather than generations:
    proj_equil_EF and proj_prod_EF are the equilibration and production times
    at tau_max in units of 1/EF ([C04] projected ~10/EF), converted to
    generation counts unless dmc_equil_gen / dmc_prod_gen are given. Smaller
    tau rungs get proportionally more generations (equal_projection_time).
    tau_max = choose_tau_bcs(kF, potential, tau_safety).

    pair_propagator=True uses the pair-product step (qmc_polarized_fermi_gas
    SECTION 13): exact two-body propagators for V_ud (every l) and V_ss (odd
    l), and tau_max = pp_tau_EF/EF, set by the spacing rather than the core,
    which is what makes kF a = -1 affordable; effort and error bar follow the
    core's pair-product calibration (PP_EFFORT, DMC_PP_BLOCK_TRUST). The record
    is tagged method='dmc_pp'.

    Returns the identity fields, delta/err/eps/E_over_EFG for both VMC (_vmc)
    and DMC (_dmc, tau -> 0), the per-tau data and the effort-policy fields."""
    t0 = time.time()
    p = _prepare_bcs_point(kFa, N_up, model, mu_r0, kF_re, include_same_species, sr_kwargs,
                           seed, verbose, n_shells_above=n_shells_above, init_params=init_params)
    vmc, N, EF, T0 = p['vmc'], p['N'], p['EF'], p['T0']
    tau_max = choose_tau_bcs(p['kF'], p['pot'], safety=tau_safety)
    if pair_propagator:
        tau_max = (PP_TAU_EF if pp_tau_EF is None else pp_tau_EF) / EF
    if dmc_equil_gen is None:
        dmc_equil_gen = int(np.ceil(proj_equil_EF / (EF * tau_max)))
    if dmc_prod_gen is None:
        dmc_prod_gen = int(np.ceil(proj_prod_EF / (EF * tau_max)))
    obs_fn = None
    if p['w_odd'] is not None:
        local = _odd_wave_local_fn(p)
        obs_fn = lambda w: local(w.R_up, w.R_down)
    fields = _dmc_point(
        vmc, N, EF, T0, tau_max, _flag_label(kFa=kFa, N_up=N_up),
        seed=seed, fit_seed=seed + 2, taus=taus, n_taus=n_taus, fit_degree=fit_degree,
        n_walkers=n_walkers, dmc_equil_gen=dmc_equil_gen, dmc_prod_gen=dmc_prod_gen,
        kappa=kappa, equal_projection_time=equal_projection_time, block_trust=block_trust,
        adaptive_effort=adaptive_effort, effort_overrides=effort_overrides, verbose=verbose,
        vmc_kwargs=dict(n_equil=vmc_n_equil, n_prod=vmc_n_prod), pair_propagator=pair_propagator,
        **(pp_walk_hooks_bcs if pair_propagator else bcs_walk_hooks)(
            vmc, kappa=kappa, verbose=verbose, observable_fn=obs_fn,
            observable_every=observable_every))
    odd = {}
    if obs_fn is not None:
        # First-order odd-wave correction ([GC08, GC10]): mixed estimate from the
        # DMC walkers (each rung's population average, combined by inverse
        # variance -- its tau dependence is not resolved at these steps), VMC
        # estimate from the trial function, and the extrapolated estimate
        # 2*mixed - VMC of [GC10] Eq. 24, which is what is added to E_DMC. The
        # per-rung errors are block errors, scaled by the point's block_trust
        # as the energy's are (_odd_wave_dmc_fields).
        mixed = np.array(fields.get('observable_mixed_per_tau', []))
        mixed_err = np.array(fields.get('observable_mixed_err_per_tau', []))
        wts = 1.0 / np.maximum(mixed_err, 1e-12) ** 2
        m_mix = float(np.sum(wts * mixed) / np.sum(wts))
        e_mix = float(1.0 / np.sqrt(np.sum(wts)))
        m_vmc, e_vmc = _odd_wave_vmc(p)
        e_dmc = _bcs_energy_fields(fields['delta_dmc'], fields['err_dmc'], T0, N, EF, "_dmc")
        odd = _odd_wave_dmc_fields(m_mix, e_mix, fields['dmc_block_trust'], m_vmc, e_vmc,
                                   e_dmc['E_over_EFG_dmc'], e_dmc['err_E_over_EFG_dmc'])
    return dict(p['identity'], **odd, **({'pair_propagator': True} if pair_propagator else {}),
                **_bcs_energy_fields(fields['delta_vmc'], fields['err_vmc'], T0, N, EF, "_vmc"),
                **_bcs_energy_fields(fields['delta_dmc'], fields['err_dmc'], T0, N, EF, "_dmc"),
                tau_max=tau_max, dmc_equil_gen=dmc_equil_gen, dmc_prod_gen=dmc_prod_gen,
                sr_E=p['sr_E'].tolist(), sr_E_err=p['sr_E_err'].tolist(), t_sr=p['t_sr'],
                t_total=time.time() - t0, **p['sr_diag'], **fields)


# ---- Reference values to compare against --------------------------------------
#
# THE DILUTE EXPANSION BY CHANNEL. Through O(kF^4) the normal-state energy
# depends on the Hamiltonian only through the effective-range parameters of
# the channels it has, with whatever signs its potentials give them:
#   s wave, opposite spins (singlet)        a, r_e
#   p wave, equal spins (M_S = +-1)         v_same: the equal-spin potential's own
#                                           volume, 0 if equal spins do not interact
#   p wave, opposite spins (M_S = 0)        v_opp: the odd-L volume of the up-down
#                                           pair -- the up-down potential's own when it
#                                           acts in every partial wave (hard sphere,
#                                           Poschl-Teller), 0 only where it is removed
#                                           from odd L (AV18 1S0, [GC10])
# Each triplet component carries a third of the (g + 1) p-wave term of Hammer
# & Furnstahl, NPA 678, 277 (2000), so a_p^3 = 2 v_same + v_opp (3v when one
# potential acts everywhere). The 'only inter' gas thus keeps a_p^3 = v, not
# zero: its up-down sphere still scatters the M_S = 0 triplet.
# hs_ere_parameters and bcs_ere_parameters give each model's values, integrated
# from its own potentials, never borrowed from the hard sphere or the other
# sign (a weak attractive well has v < 0, and r_e, R of either sign).

def eps_dilute_ere(kF_a, kF_re=0.0, kF3_v_same=0.0, kF3_v_opp=0.0, jmax=4):
    """E/(N EF) of the normal (unpaired) balanced gas through O(kF^4) from each
    channel's effective-range parameters in units of kF (THE DILUTE EXPANSION BY
    CHANNEL, above; any signs; arrays broadcast):
        E/N = (3/5) EF [1 + C1 x + C2 x^2
                        + 0.0303 x^3 + kF r_e x^2/(6 pi) + kF^3 (2 v_same + v_opp)/pi
                        - 0.0708 x^4 + 0.1075 kF r_e x^3],        x = kF a,
    C1 = 10/(9 pi), C2 = 4(11 - 2 ln 2)/(21 pi^2) (Lee & Yang), third and fourth
    order from Wellenhofer, Drischler & Schwenk, PRC 104, 014003 (2021). jmax
    counts powers of kF: the r_e and p-wave terms enter at 3. Valid for kF|a|,
    kF|r_e|, kF^3|v| << 1 on either side; on the BCS side it omits the pairing
    energy, which is exponentially small there."""
    x = np.asarray(kF_a, dtype=float)
    re = np.asarray(kF_re, dtype=float)
    pw = 2 * np.asarray(kF3_v_same, dtype=float) + np.asarray(kF3_v_opp, dtype=float)
    terms = [1.0 + 0 * x,
             10 / (9 * np.pi) * x,
             4 * (11 - 2 * np.log(2)) / (21 * np.pi**2) * x**2,
             0.0303 * x**3 + re * x**2 / (6 * np.pi) + pw / np.pi,
             -0.0708 * x**4 + 0.1075 * re * x**3]
    return 0.6 * sum(terms[:jmax + 1])


def eps_dilute_expansion(kFa, re_over_a=0.0, ap3_over_a3=0.0, jmax=4):
    """eps_dilute_ere in ratios to a: r_e/a and the TOTAL p-wave
    a_p^3/a^3 = (2 v_same + v_opp)/a^3 -- 1 for the full hard-sphere model, 1/3
    for its 'only inter' version, (2 v_same + v_opp)/a^3 in general. For the
    hard sphere this reproduces eps_wellenhofer's (1, 0.354, 0.186, 0.384, 0.001):
        C3 = 0.0303 + (r_e/a)/(6 pi) + (a_p/a)^3/pi,   C4 = -0.0708 + 0.1075 r_e/a."""
    x = np.asarray(kFa, dtype=float)
    third = np.asarray(ap3_over_a3, dtype=float) * x**3 / 3
    return eps_dilute_ere(x, re_over_a * x, third, third, jmax)


def hs_ere_parameters(kFas, include_same_species=True):
    """Each channel's parameters (units of kF) for this module's hard-sphere gas:
    a = Rs, r_e = 2 Rs/3 and v = Rs^3/3 wherever the sphere acts. The up-down
    sphere acts in every partial wave in both configurations, so
    kF3_v_opp = (kF Rs)^3/3 always; kF3_v_same is the same with the
    intraspecies interaction and 0 without."""
    x = np.asarray(kFas, dtype=float)
    v = x**3 / 3
    return dict(kF_a=x, kF_re=2 * x / 3, kF3_v_same=v if include_same_species else 0 * v,
                kF3_v_opp=v)


@lru_cache(maxsize=None)
def _bcs_ere_point(model, include_same_species, mu_r0, kF_re, kFa):
    """(kF a, kF r_e, kF^3 v_same, kF^3 v_opp) of one model point, from its
    potentials exactly as _prepare_bcs_point builds them (cached)."""
    pot = bcs_potential(kFa, model=model, mu_r0=mu_r0, kF_re=kF_re)
    pot_ss = bcs_same_spin_potential(kFa, model, pot)
    odd = bcs_opposite_spin_odd_potential(model, pot, pot_ss)
    return (pot.scattering_length(), pot.effective_range(),
            pot_ss.pwave_scattering_volume() if include_same_species else 0.0,
            odd.pwave_scattering_volume() if odd is not None else 0.0)


def bcs_ere_parameters(kFa, model="neutron", include_same_species=False, mu_r0=24.0,
                       kF_re=None):
    """Each channel's effective-range parameters (units of kF, as eps_dilute_ere
    takes them) of a BCS model at the label kF*a, integrated from the model's
    own potentials: the opposite-spin s wave, the equal-spin p wave (with
    include_same_species), and the odd-L p wave of opposite-spin pairs
    (bcs_opposite_spin_odd_potential).

    kF_a is the potential's own, not the label: the Argonne models are labelled
    with a = -18.5 fm as [GC10] does, and AV18's 1S0 has -18.487 fm.
    'neutron' and the Argonne models are fixed in fm, so their values scale
    with the label (kF^3 v as its cube) and are integrated once; 'cold-atom'
    (range tied to the spacing) and kF_re= change shape with kF a and are
    integrated at every point.

    Scalar kFa gives floats, an array gives arrays."""
    _check_bcs_channels(model, include_same_species)
    k = np.atleast_1d(np.asarray(kFa, dtype=float))
    if kF_re is None and model != "cold-atom":
        unit = np.array(_bcs_ere_point(model, bool(include_same_species), float(mu_r0), None, -1.0))
        rows = unit[None, :] * np.column_stack([-k, -k, -k**3, -k**3])
    else:
        rows = np.array([_bcs_ere_point(model, bool(include_same_species), float(mu_r0),
                                        kF_re, float(x)) for x in k])
    out = dict(zip(("kF_a", "kF_re", "kF3_v_same", "kF3_v_opp"), rows.T))
    return out if np.ndim(kFa) else {key: float(val[0]) for key, val in out.items()}


# Gezerlis & Carlson, s-wave interaction, N = 66-68, fixed-node GFMC with
# optimized Jastrow-BCS nodes. DIGITIZED FROM THE FIGURES -- the papers give no
# table -- so the values carry ~+/-0.005 of reading error on top of their own
# (smaller-than-symbol) statistical bars. E/E_FG against kF*a.
#   neutron:   [GC10] Fig. 3 (red circles), also the review arXiv:1109.4946 Fig. 2.
#              AV18 1S0 with an odd-wave correction, not this code's
#              'neutron' Poschl-Teller model -- see THE MODELS above.
#   cold-atom: [GC08] via arXiv:1109.4946 Fig. 2 (squares), mu r0 = 24.
#   neutron_av4: [GC10] Fig. 3 (squares; the kF a = -1 and -2.5 values, hidden
#              behind the circles there, read from its Fig. 4), the s-wave
#              Hamiltonian plus AV4''s triplet ('av4p-av18s').
GC_REFERENCE = {
    "neutron":     {-1.0: 0.80, -2.5: 0.667, -5.0: 0.594, -7.5: 0.563, -10.0: 0.548},
    "neutron_av4": {-1.0: 0.80, -2.5: 0.665, -5.0: 0.604, -7.5: 0.589, -10.0: 0.588},
    "cold-atom":   {-2.5: 0.652, -5.0: 0.560, -10.0: 0.482},
}
GC_REFERENCE_READING_ERR = 0.005

# Astrakharchik, Boronat, Casulleras & Giorgini, PRL 93, 200404 (2004),
# fixed-node DMC, N = 66, square well with n R0^3 = 1e-6 (zero range), BCS side
# of their table: E/E_FG against kF*a. Above -1/(kF a) = 0.4 their Jastrow-Slater
# (normal-state) trial function gave the lower energy, so those points carry
# Slater nodes.
ABCG04_REFERENCE = {-1 / 0.2: (0.62, 0.03), -1 / 0.4: (0.72, 0.03), -1.0: (0.79, 0.02),
                    -0.5: (0.87, 0.01), -0.25: (0.92, 0.01), -1 / 6: (0.94, 0.01)}

# Unitarity at N = 66 with optimized Jastrow-BCS nodes, Forbes, Gandolfi &
# Gezerlis, PRA 86, 053603 (2012), Poschl-Teller fit: xi_66 = 0.3898(4) +
# zeta kF r_e, zeta(66) ~ 0.12-0.14 (thermodynamic limit: 0.3897(4) + 0.127(4) kF r_e).
def xi_unitary_fgg12(kF_re, zeta=0.127):
    return 0.3898 + zeta * np.asarray(kF_re, dtype=float)


# ---- Sweep and tidy results ----------------------------------------------------

def records_to_dataframe_bcs(records):
    """Tidy frame of BCS records, with E_over_EFG (raw) beside eps. Both come
    from the reported delta (seed-averaged for VMC, tau -> 0 for DMC), not from
    the E column, which for VMC is the tier pilot's."""
    df = _records_to_frame(records, ("kFa", "model", "mu_r0", "include_same_species", "N_up",
                                      "N", "kF", "EF", "L", "K_fermi", "kF_re", "pt_v0", "pt_mu",
                                      "T0_over_NEFG"),
                           has_eps=True, coerce={"include_same_species": bool})
    if isinstance(records, pd.DataFrame):
        return df
    return df.assign(E_over_EFG=pd.to_numeric(df["delta"]) / 0.6 + pd.to_numeric(df["T0_over_NEFG"]),
                     err_E_over_EFG=pd.to_numeric(df["err"]) / 0.6)


def sweep_bcs(kFa_list, model="neutron", include_same_species_options=(False,),
              methods=("vmc",), N_up=33, save_path=os.path.join(DIR, "qmc_bcs_sweep_results.json"),
              vmc_kwargs=None, dmc_kwargs=None, seed_base=0, verbose=True, return_only=None,
              skip_on_error=True, parallel=True, threads_per_worker=1, mu_r0=24.0,
              kF_re_list=None, dmc_pp_kwargs=None):
    """Sweep the attractive gas over kF*a, cached and resumable exactly as
    sweep_balanced is (one task per (point, method), seeds from point_seed,
    parallel by default). Methods 'vmc', 'dmc' and 'dmc_pp' (run_dmc_bcs with
    pair_propagator=True, dmc_kwargs updated by dmc_pp_kwargs).

    The potential family is part of every point's identity, so one cache can
    hold several: model='neutron'; model='cold-atom' with its mu_r0; or
    model='fixed-re', which sweeps kF_re_list at each kFa in kFa_list (the
    effective-range scans of [FGG12] use kFa = np.inf)."""
    if model == "fixed-re":
        if not kF_re_list:
            raise ValueError("sweep_bcs: model='fixed-re' needs kF_re_list")
        extra = [dict(kF_re=float(r)) for r in kF_re_list]
    elif model == "cold-atom":
        extra = [dict(mu_r0=float(mu_r0))]
    else:
        extra = [{}]

    df = _sweep_points(
        [dict(kFa=float(k), model=model, include_same_species=bool(s), **e)
         for s in include_same_species_options for k in kFa_list for e in extra],
        _bcs_runners(N_up, vmc_kwargs, dmc_kwargs, dmc_pp_kwargs), methods, save_path,
        seed_base=seed_base, parallel=parallel, threads_per_worker=threads_per_worker,
        skip_on_error=skip_on_error, verbose=verbose, **_bcs_sweep_spec(N_up))
    return _filter_values(df, "kFa", return_only)


def _bcs_runners(N_up, vmc_kwargs, dmc_kwargs, dmc_pp_kwargs):
    """The method -> (driver, kwargs, N_up) table of the attractive sweeps."""
    return {"vmc": (run_vmc_bcs, vmc_kwargs or {}, N_up),
            "dmc": (run_dmc_bcs, dmc_kwargs or {}, N_up),
            "dmc_pp": (run_dmc_bcs,
                       dict(dmc_kwargs or {}, **(dmc_pp_kwargs or {}), pair_propagator=True), N_up)}


def _bcs_sweep_spec(N_up):
    """The _sweep_points arguments every attractive sweep shares."""
    def particles(p, kw, n_up):
        return 2 * (n_up or N_up)

    def describe(p):
        fam = (f", mu_r0={p['mu_r0']:g}" if "mu_r0" in p else "") + \
              (f", kF_re={p['kF_re']:g}" if "kF_re" in p else "")
        same = ", with same-spin" if p["include_same_species"] else ""
        return f"kFa={p['kFa']:.4g} ({p['model']}{fam}{same})"

    return dict(n_arg="N_up", particles=particles, describe=describe, quantity="eps",
                label_fields=("kFa", "model", "N_up", "include_same_species"),
                to_dataframe=records_to_dataframe_bcs)


def sweep_bcs_tasks(tasks, N_up=33, save_path=os.path.join(DIR, "qmc_bcs_sweep_results.json"),
                    vmc_kwargs=None,
                    dmc_kwargs=None, dmc_pp_kwargs=None, mu_r0=24.0, seed_base=0, verbose=True,
                    skip_on_error=True, parallel=True, threads_per_worker=1):
    """sweep_bcs for an explicit task list, run as one sweep on one worker pool.

    tasks: (kFa, model, include_same_species, methods) tuples, methods a tag or
    a tuple of tags; a 'fixed-re' task adds its kF*r_e as a fifth element.
    Points may mix models and methods, and a point listed twice runs the union
    of its methods. mu_r0 applies to every 'cold-atom' point. Points, seeds and
    records are exactly those sweep_bcs gives, so one cache serves both and
    resumes either. Returns the frame of every cached record."""
    by_point = {}
    for task in tasks:
        kFa, model, same, meths = task[:4]
        kF_re = task[4] if len(task) > 4 else None
        if model == "fixed-re" and kF_re is None:
            raise ValueError("sweep_bcs_tasks: a 'fixed-re' task carries kF*r_e as a fifth element")
        point = dict(kFa=float(kFa), model=model, include_same_species=bool(same),
                     **({"mu_r0": float(mu_r0)} if model == "cold-atom" else {}),
                     **({"kF_re": float(kF_re)} if model == "fixed-re" else {}))
        key = tuple(point.items())
        by_point.setdefault(key, (point, []))[1].extend(
            (meths,) if isinstance(meths, str) else meths)
    points = [p for p, _ in by_point.values()]
    return _sweep_points(
        points, _bcs_runners(N_up, vmc_kwargs, dmc_kwargs, dmc_pp_kwargs), (), save_path,
        point_methods=[ms for _, ms in by_point.values()], seed_base=seed_base,
        parallel=parallel, threads_per_worker=threads_per_worker, skip_on_error=skip_on_error,
        verbose=verbose, **_bcs_sweep_spec(N_up))


BCS_MODEL_STYLE = {          # colour, marker, label of each attractive model
    "av18-1s0": ("#d62728", "o", "s-wave, AV18 1S0"),
    "av4p-av18s": ("#1f4fd8", "s", "AV4: AV18 1S0 + AV4' triplet"),
    "neutron": ("#000000", "o", "neutron Poschl-Teller"),
    "cold-atom": ("#7b3fb5", "^", "cold atoms"),
    "fixed-re": ("#e07b00", "v", "fixed kF r_e"),
}
BCS_EXPANSION_KFA_MAX = 1.2    # the dilute expansion is drawn for |kF a| up to this


def _draw_bcs_expansion(ax, model, settings, mu_r0=24.0, kF_re=None, x_max=BCS_EXPANSION_KFA_MAX,
                        colors=("#555555", "#555555"), tag="", axis="-kFa"):
    """The dilute expansion of a BCS model at orders 2 and 4, from its own
    channels (bcs_ere_parameters), for each equal-spin setting in `settings`,
    over |kF a| <= x_max -- where the series means something -- against -kF*a
    (axis='-kFa') or 1/(kF a) (axis='1/kFa'). Order 2 has no p wave, so it is
    drawn once."""
    per_point = model in ("cold-atom", "fixed-re") or kF_re is not None
    k = np.linspace(0.02 if axis == "-kFa" else 0.15, x_max, 40 if per_point else 200)
    xs = k if axis == "-kFa" else -1.0 / k
    for i, same in enumerate(settings):
        p = bcs_ere_parameters(-k, model, same, mu_r0=mu_r0, kF_re=kF_re)
        suffix = " (with same-spin)" if same and len(settings) > 1 else ""
        for jmax, ls in ((2, ":"), (4, "-" if i == 0 else "--")):
            if jmax == 2 and i > 0:
                continue
            ax.plot(xs, eps_dilute_ere(**p, jmax=jmax) / 0.6, ls, color=colors[i % len(colors)],
                    lw=1.2, label=f"dilute expansion{tag}, order {jmax}" + ("" if jmax == 2 else suffix))


def _bcs_points(results, energy="corrected"):
    """Tidy frame of attractive-gas points for plotting. results: raw records, a
    cache path, or a frame from records_to_dataframe_bcs (or from here).

    E_raw, err_raw are E/E_FG from the reported delta, as in
    records_to_dataframe_bcs; E_corrected, err_corrected and odd_wave are
    [GC10]'s first-order odd-wave correction where a record carries one (the
    Argonne models); E, err are the corrected value where one exists, unless
    energy='raw', and `corrected` says which."""
    if isinstance(results, str):
        results = _load_json_cache(results)
    if isinstance(results, pd.DataFrame):
        df = results.copy()
        for c in ("E_corrected", "err_corrected", "odd_wave"):
            if c not in df:
                df[c] = np.nan
    else:
        recs = rescale_odd_wave_errors(results)    # older records' odd-wave errors
        df = records_to_dataframe_bcs(recs)
        corr = []
        for r in recs:
            s = "_dmc" if record_method(r) in DMC_METHODS else ""
            corr.append((r.get(f"E_over_EFG{s}_corrected", np.nan),
                         r.get(f"err_E_over_EFG{s}_corrected", np.nan),
                         r.get("odd_wave_extrap" if s else "odd_wave_vmc", np.nan)))
        corr = np.array(corr, dtype=float).reshape(-1, 3)
        df = df.assign(E_corrected=corr[:, 0], err_corrected=corr[:, 1], odd_wave=corr[:, 2])
    df = df.assign(E_raw=pd.to_numeric(df["E_over_EFG"]), err_raw=pd.to_numeric(df["err_E_over_EFG"]))
    use = (pd.to_numeric(df["E_corrected"]).notna() & (energy != "raw")).to_numpy(dtype=bool)
    return df.assign(E=np.where(use, df["E_corrected"], df["E_raw"]).astype(float),
                     err=np.where(use, df["err_corrected"], df["err_raw"]).astype(float),
                     corrected=use)


_BCS_REFERENCE_NAMES = ("gc10_swave", "gc10_av4", "gc08", "abcg04", "chang04", "abcg04_crossover",
                        "fgg12")


def _draw_bcs_references(ax, names, x, kF_re_max=0.35):
    """Published values on the current axis: [GC10] Fig. 3's s-wave and AV4
    series, [GC08]'s cold atoms, Astrakharchik et al.'s zero-range points (BCS
    side, and their crossover), [C04] Table III, and [FGG12]'s xi(kF r_e) band.
    A set is drawn only where it has points on this axis."""
    to_x = (lambda k: -np.asarray(k)) if x == "-kFa" else (lambda k: 1.0 / np.asarray(k))
    gc = {"gc10_swave": ("neutron", "#d62728", "o", "Gezerlis & Carlson 2010, QMC s-wave (digitized)"),
          "gc10_av4": ("neutron_av4", "#1f4fd8", "s", "Gezerlis & Carlson 2010, QMC AV4 (digitized)"),
          "gc08": ("cold-atom", "#7b3fb5", "^", "Gezerlis & Carlson 2008, QMC cold atoms (digitized)")}
    for name in names:
        if name in gc and x != "kF_re":
            key, col, mk, lab = gc[name]
            k = np.array(sorted(GC_REFERENCE[key]))
            ax.errorbar(to_x(k), [GC_REFERENCE[key][v] for v in k], yerr=GC_REFERENCE_READING_ERR,
                        fmt=mk, ms=10, mfc="none", mec=col, ecolor=col, capsize=2, label=lab)
        elif name == "abcg04" and x != "kF_re":
            k = np.array(sorted(ABCG04_REFERENCE))
            ax.errorbar(to_x(k), [ABCG04_REFERENCE[v][0] for v in k],
                        yerr=[ABCG04_REFERENCE[v][1] for v in k], fmt="D", ms=6, mfc="none",
                        mec="#2a9d5c", ecolor="#2a9d5c", capsize=2,
                        label="Astrakharchik et al. 2004 (zero range)")
        elif name in ("chang04", "abcg04_crossover") and x != "kF_re":
            table = CHANG04_TABLE3 if name == "chang04" else ABCG04_CROSSOVER
            inv = np.array(sorted(table))
            if x == "-kFa":
                inv = inv[inv < 0]          # the BCS side, where E_mol = 0
            xs = inv if x == "1/kFa" else -1.0 / inv
            style = (dict(fmt="s", ms=8, mfc="#a3b8f2", mec="#1f4fd8", ecolor="#1f4fd8",
                          label="Chang et al. 2004 (A=14-20)") if name == "chang04" else
                     dict(fmt="D", ms=5, mfc="none", mec="#2a9d5c", ecolor="#2a9d5c",
                          label="Astrakharchik et al. 2004 (zero range)"))
            ax.errorbar(xs, [table[v][0] - table[v][2] for v in inv], yerr=[table[v][1] for v in inv],
                        capsize=2, **style)
        elif name == "fgg12" and x == "kF_re":
            xr = np.linspace(0, kF_re_max, 50)
            ax.fill_between(xr, xi_unitary_fgg12(xr, 0.12), xi_unitary_fgg12(xr, 0.14),
                            color="#f4a6a3", alpha=0.6,
                            label=r"FGG12: $0.3898+\zeta k_F r_e$, $\zeta=0.12$-$0.14$")


def _shade(color, j):
    """A lighter shade of `color` for the j-th extra series of one model."""
    from matplotlib.colors import to_rgb
    f = min(0.6, 0.3 * j)
    return tuple(c + (1 - c) * f for c in to_rgb(color))


def plot_bcs(results, models=None, methods=OWN_METHODS, energy="corrected", x="auto", theory=True,
             references="auto", subtract_binding=True, xlim=None, ylim=None, title="auto",
             save_path=None, show=True):
    """The general plot of the attractive gas: any models, equal-spin
    settings, methods and points, each family against its own theory curves on
    the domain where they apply, with the published values that fit the axis.

    results    raw records, a cache path, or a records_to_dataframe_bcs frame;
               models (None: all present) and methods narrow it.
    energy     'corrected' uses [GC10]'s odd-wave-corrected E/E_FG where a
               record has it (the Argonne models), 'raw' never.
    x          '-kFa' (the BCS side), '1/kFa' (through unitarity to the BEC
               side, where with subtract_binding the molecules' E_mol/2 per
               particle is taken off, as in [C04]), 'kF_re' (unitarity scans
               of the 'fixed-re' family), or 'auto': kF_re for a fixed-re
               unitarity scan, 1/kFa when any point is at or past unitarity,
               -kFa otherwise.
    theory     each family's dilute expansion at orders 2 and 4 from its own
               a, r_e and p-wave volumes (bcs_ere_parameters), for
               |kF a| <= BCS_EXPANSION_KFA_MAX; at unitarity the [FGG12] band.
    references 'auto' (the sets matching the models and axis), None, or names
               from _BCS_REFERENCE_NAMES ('gc10' = both GC10 series).

    A family is one (model, include_same_species, mu_r0 for cold atoms, kF_re
    for fixed-re off the kF_re axis): colour and marker by model
    (BCS_MODEL_STYLE), fill by method -- open VMC, half DMC, filled pair-
    product DMC -- with the methods of a family offset slightly in x. Returns
    the figure."""
    import matplotlib.pyplot as plt
    methods = _resolve_methods(methods, "plot_bcs(methods=...)")
    df = _bcs_points(results, energy)
    if not df.empty:
        df = df[df["method"].isin(methods) & (df["model"].isin(models) if models is not None else True)]
    kfa = pd.to_numeric(df["kFa"]).to_numpy(dtype=float) if not df.empty else np.array([])
    if x == "auto":
        if len(kfa) and (df["model"] == "fixed-re").all() and np.isinf(kfa).all():
            x = "kF_re"
        elif np.any(np.isinf(kfa) | (kfa > 0)):
            x = "1/kFa"
        else:
            x = "-kFa"
    model_list = list(models) if models is not None else list(dict.fromkeys(df["model"]))

    def series_key(row):
        mu = float(row["mu_r0"]) if row["model"] == "cold-atom" and row["mu_r0"] is not None else np.nan
        re = float(row["kF_re"]) if row["model"] == "fixed-re" and x != "kF_re" else np.nan
        return (row["model"], bool(row["include_same_species"]), mu, re)
    if not df.empty:
        skeys = [series_key(r) for _, r in df.iterrows()]
        keys = list(dict.fromkeys(skeys))
        sid = {k: i for i, k in enumerate(keys)}
        df = df.assign(_sid=[sid[k] for k in skeys])
    else:
        keys = [(m, m == "av4p-av18s", 24.0 if m == "cold-atom" else np.nan, np.nan)
                for m in model_list]
    if not df.empty:
        if x == "-kFa":
            df = df.assign(_x=-kfa)
        elif x == "1/kFa":
            df = df.assign(_x=np.where(np.isinf(kfa), 0.0, 1.0 / kfa))
        else:
            df = df.assign(_x=pd.to_numeric(df["kF_re"]).to_numpy(dtype=float))
        y = df["E"].to_numpy(dtype=float).copy()
        if x == "1/kFa" and subtract_binding:
            for i, (_, r) in enumerate(df.iterrows()):
                if np.isfinite(kfa[i]) and kfa[i] > 0:
                    pot = bcs_potential(kfa[i], model=r["model"],
                                        mu_r0=(r["mu_r0"] if r["mu_r0"] is not None else 24.0),
                                        kF_re=(r["kF_re"] if r["model"] == "fixed-re" else None))
                    if hasattr(pot, "bound_state_energy"):
                        y[i] -= pot.bound_state_energy() / 2 / 0.3
        df = df.assign(_y=y)

    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    per_model = {}
    style = {}
    for key in keys:
        model, same, mu, re = key
        col, mk, lab = BCS_MODEL_STYLE.get(model, ("#555555", "o", model))
        j = per_model.get(model, 0)
        per_model[model] = j + 1
        if model in ("neutron", "cold-atom", "fixed-re") and same:
            mk = "s"
        if model == "cold-atom":
            lab = rf"cold atoms, $\mu r_0$={mu:g}"
        if model == "fixed-re" and np.isfinite(re):
            lab = rf"$k_F r_e$={re:g}"
        if same and model in ("neutron", "cold-atom", "fixed-re"):
            lab += " with same-spin"
        style[key] = (col if j == 0 else _shade(col, j), mk, lab)

    if theory and x in ("-kFa", "1/kFa"):
        for key in keys:
            model, same, mu, re = key
            if model == "fixed-re" and not np.isfinite(re):
                continue
            _draw_bcs_expansion(ax, model, [same], mu_r0=(mu if np.isfinite(mu) else 24.0),
                                kF_re=(re if np.isfinite(re) else None), colors=(style[key][0],),
                                tag=(f" ({style[key][2]})" if len(keys) > 1 else ""), axis=x)
    if references == "auto":
        ms = set(model_list)
        refs = []
        if x in ("-kFa", "1/kFa"):
            if ms & {"av18-1s0", "neutron"}:
                refs.append("gc10_swave")
            if ms & {"av4p-av18s", "neutron"}:
                refs.append("gc10_av4")
            if "cold-atom" in ms:
                refs += ["gc08", "abcg04"] if x == "-kFa" else ["chang04", "abcg04_crossover"]
        elif x == "kF_re" and theory:
            refs.append("fgg12")
    else:
        refs = []
        for n in (references or ()):
            refs += ["gc10_swave", "gc10_av4"] if n == "gc10" else [n]
        unknown = [n for n in refs if n not in _BCS_REFERENCE_NAMES]
        if unknown:
            raise ValueError(f"plot_bcs: unknown reference(s) {unknown}; use {_BCS_REFERENCE_NAMES}")
    kre = (pd.to_numeric(df["kF_re"]).max() if not df.empty and x == "kF_re" else 0.0)
    _draw_bcs_references(ax, refs, x, kF_re_max=max(0.35, 1.05 * float(kre or 0.0)))

    if not df.empty:
        if xlim is not None:
            span = xlim[1] - xlim[0]
        else:
            span = (df["_x"].max() - df["_x"].min()) or 1.0
        step = 0.018 * span
        for i_key, key in enumerate(keys):
            d = df[df["_sid"] == i_key]
            col, mk, lab = style[key]
            present = [m for m in methods if m in set(d["method"])]
            for i, method in enumerate(present):
                dm = d[d["method"] == method]
                ax.errorbar(dm["_x"] + (i - (len(present) - 1) / 2) * step, dm["_y"], yerr=dm["err"],
                            fmt=mk, ms=5, mfc=col, fillstyle=OWN_METHOD_FILL[method], mec=col,
                            ecolor=col, capsize=2, zorder=6,
                            label=f"this code, {lab}, {OWN_METHOD_LABEL[method]}")
    ax.set_xlabel({"-kFa": r"$-k_F a$", "1/kFa": r"$1/(k_F a)$", "kF_re": r"$k_F r_e$"}[x])
    ax.set_ylabel(r"$(E/N - E_{mol}/2)\,/\,E_{FG}$" if x == "1/kFa" and subtract_binding
                  else r"$E/E_{FG}$" + (" at unitarity" if x == "kF_re" else ""))
    if xlim is not None:
        ax.set_xlim(*xlim)
    elif x in ("-kFa", "kF_re"):
        ax.set_xlim(0, None)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(alpha=0.2)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7)
    if title == "auto":
        names = ", ".join(style[k][2] for k in keys)
        title = "Attractive two-component gas" + (f": {names}" if len(names) <= 55 else "")
    if title:
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    return fig


def plot_eos_bcs(results, model="neutron", save_path=None, show=True, methods=OWN_METHODS,
                 mu_r0=None, kF_re=None):
    """plot_bcs for one model against -kF*a (the layout of [GC10] Fig. 3): this
    code's VMC (open), DMC (half-filled) and pair-propagator DMC (filled)
    points, the published values for that model, and its dilute expansion
    from its own a, r_e and p-wave volumes, for each equal-spin setting the
    results hold. mu_r0 ('cold-atom') and kF_re ('fixed-re') keep only that
    family's points when the results hold several. Returns the figure."""
    df = _bcs_points(results)
    if not df.empty:
        df = df[df["model"] == model]
        if mu_r0 is not None and model == "cold-atom":
            df = df[np.isclose(pd.to_numeric(df["mu_r0"]), float(mu_r0))]
        if kF_re is not None and model == "fixed-re":
            df = df[np.isclose(pd.to_numeric(df["kF_re"]), float(kF_re))]
    return plot_bcs(df, models=(model,), methods=methods, x="-kFa",
                    title=f"Attractive two-component gas, {model} potential", save_path=save_path,
                    show=show)


def _bcs_settings(model, include_same_species):
    """The equal-spin settings to run for a model: its own (the Argonne AV4
    model with the triplet, the rest without) for None, else the requested
    ones the model allows."""
    if include_same_species is None:
        return [model == "av4p-av18s"]
    opts = include_same_species if isinstance(include_same_species, (tuple, list)) else (include_same_species,)
    allowed = [bool(o) for o in opts
               if not (model == "av4p-av18s" and not o) and not (model == "av18-1s0" and o)]
    if not allowed:
        print(f"  sweep_and_plot_bcs: model {model!r} cannot take include_same_species="
              f"{include_same_species!r}; skipped")
    return allowed


def sweep_and_plot_bcs(kFa_list, models=("neutron",), include_same_species=None,
                       methods=("vmc", "dmc"), N_up=33, mu_r0=24.0, kF_re_list=None,
                       save_path=os.path.join(DIR, "MC_bcs.json"), vmc_kwargs=None, dmc_kwargs=None,
                       dmc_pp_kwargs=None, parallel=True, plot=True, plot_path=None, show=True,
                       energy="corrected", x="auto", references="auto", theory=True, xlim=None,
                       ylim=None, title="auto", seed_base=0, verbose=True, **sweep_kwargs):
    """The general driver of the attractive gas (see THE GENERAL DRIVERS in
    qmc_polarized_fermi_gas; one N_up serves every method): sweep any kF*a,
    models, equal-spin settings and methods as ONE sweep (sweep_bcs_tasks, one
    worker pool), then plot them against each family's theory with plot_bcs.

    kFa_list   kF*a values (np.inf for unitarity, > 0 for the BEC side).
    models     any of 'neutron', 'cold-atom' (mu_r0), 'fixed-re' (kF_re_list),
               'av18-1s0', 'av4p-av18s'.
    include_same_species  None runs each model's own setting (the AV4 model
               with their triplet, the rest without); a bool or a tuple of
               bools runs those, where the model allows them.
    methods    tags for every point, or a plan {method: kFa sublist} -- e.g.
               the pair-product step only at low density.
    Cached in save_path (default MC_bcs.json beside this module). plot_path=None
    shows without saving; the plot arguments go to plot_bcs, sweep_kwargs to
    sweep_bcs_tasks (threads_per_worker, skip_on_error). Returns the tidy
    frame of the requested points (_bcs_points columns: E/err as plotted,
    E_raw, E_corrected, odd_wave, ...)."""
    kFa_list = [float(k) for k in kFa_list]
    all_methods, methods_at = _method_plan(methods, "sweep_and_plot_bcs(methods=...)")
    tasks = []
    for model in models:
        if model == "fixed-re" and not kF_re_list:
            raise ValueError("sweep_and_plot_bcs: model 'fixed-re' needs kF_re_list")
        for same in _bcs_settings(model, include_same_species):
            for k in kFa_list:
                ms = methods_at(k)
                for re in (kF_re_list if model == "fixed-re" else [None]):
                    if ms:
                        tasks.append((k, model, same, ms) + ((float(re),) if re is not None else ()))
    sweep_bcs_tasks(tasks, N_up=N_up, save_path=save_path, vmc_kwargs=vmc_kwargs,
                    dmc_kwargs=dmc_kwargs, dmc_pp_kwargs=dmc_pp_kwargs, mu_r0=mu_r0,
                    seed_base=seed_base, verbose=verbose, parallel=parallel, **sweep_kwargs)

    def requested(r):
        if r.get("N_up") != N_up:
            return False
        for t in tasks:
            k, model, same, ms = t[:4]
            if (r.get("model") == model and bool(r.get("include_same_species")) == same
                    and _same_value(r.get("kFa"), k) and record_method(r) in ms
                    and (model != "cold-atom" or _same_value(r.get("mu_r0"), float(mu_r0)))
                    and (model != "fixed-re" or _same_value(r.get("kF_re"), t[4]))):
                return True
        return False
    recs = [r for r in _load_json_cache(save_path) if requested(r)]
    if x == "auto":                       # from the requested points, so it holds before any exist
        ks = np.array([t[0] for t in tasks], dtype=float)
        x = ("kF_re" if len(ks) and all(t[1] == "fixed-re" for t in tasks) and np.isinf(ks).all()
             else "1/kFa" if np.any(np.isinf(ks) | (ks > 0)) else "-kFa")
    if plot:
        plot_bcs(recs, models=models, methods=all_methods, energy=energy, x=x, theory=theory,
                 references=references, xlim=xlim, ylim=ylim, title=title, save_path=plot_path,
                 show=show)
    return _bcs_points(recs, energy)


# ################################################################################
# SECTION 9: Drivers that reproduce published figures (attractive side)
# ################################################################################
#
# One function per published result (PAPER_FIGURE_DRIVERS). Each gas has a
# sweep (sweep_balanced / sweep_bcs, and the one-pool task-list forms), a plot
# that draws any points against each family's own theory (plot_figure3 /
# plot_bcs), and a general driver that does both (sweep_and_plot_balanced /
# sweep_and_plot_bcs); the figure drivers here are thin wrappers that pass a
# paper's grid, references and axes. Caches and figures default to files
# beside this module and resume like every sweep.

def bcs_pairing_from_record(r):
    """The BCSPairingFunction a BCS record was run with, rebuilt from its
    pairing_params (canonical gauge) and geometry."""
    N_up, L = int(r["N_up"]), float(r["L"])
    n_shells = int(r.get("pairing_n_shells", len(r["pairing_params"]) - 2))
    above = n_shells - _n_filled_shells(N_up, L)
    return bcs_initial_pairing(float(r["kFa"]), N_up, L, n_shells_above=above,
                               kF=float(r.get("kF", 1.0))).with_params(r["pairing_params"])


# [GC10] Fig. 1, the modified Poschl-Teller (continuum) curve, Delta/EF against
# kF in fm^-1. DIGITIZED FROM THE FIGURE (reading error ~+/-0.01). The AV18
# curve lies on top of it ("virtually indistinguishable", [GC10]).
GC10_FIG1_PT_DIGITIZED = {0.05: 0.17, 0.10: 0.32, 0.20: 0.425, 0.25: 0.435, 0.30: 0.43,
                          0.40: 0.40, 0.50: 0.36, 0.60: 0.32, 0.67: 0.30}


def reproduce_gc10_figure1(kF_fm=None, cold_atom_mu_r0=24.0,
                           save_path=None,
                           show=True):
    """[GC10] Fig. 1: the mean-field BCS gap Delta/EF of the neutron-matter
    Poschl-Teller well (a = -18.5 fm, r_e = 2.7 fm) against kF, from the
    continuum gap equation (bcs_gap_finite_range, [GC10] Eqs. 8-10), with the
    digitized published curve. Also the cold-atom BCS curve (range fixed at
    mu r0 = cold_atom_mu_r0) on the same -kF*a axis, which is the 'atoms' line of
    the review arXiv:1109.4946 Fig. 1 and tends to Leggett's 0.686 at unitarity.

    Not reproduced: the AV18 curve and the N = 66 box curve ([GC10] Eqs. 5
    and 7). Within 0.015 of the digitized points everywhere.

    Returns a DataFrame (kF_fm, kFa, Delta_over_EF_neutron, Delta_over_EF_cold_atom)."""
    import matplotlib.pyplot as plt
    kF_fm = np.linspace(0.05, 0.67, 32) if kF_fm is None else np.asarray(kF_fm, float)
    P_n = PoschlTellerPotential.from_a_and_re(GC10_NEUTRON_A_FM, GC10_NEUTRON_RE_FM)
    rows = []
    g_n = None
    for k in kF_fm:
        kFa = k * GC10_NEUTRON_A_FM
        g_n = bcs_gap_finite_range(P_n, k, x0=g_n)        # continuation along kF
        P_c = bcs_potential(kFa, model="cold-atom", mu_r0=cold_atom_mu_r0)
        g_c = bcs_gap_finite_range(P_c, 1.0)
        rows.append(dict(kF_fm=k, kFa=kFa, Delta_over_EF_neutron=g_n["Delta_F"] / g_n["EF"],
                         Delta_over_EF_cold_atom=g_c["Delta_F"] / g_c["EF"]))
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.plot(-df["kFa"], df["Delta_over_EF_neutron"], "--", color="#d62728",
            label="neutron Poschl-Teller, this code")
    ax.plot(-df["kFa"], df["Delta_over_EF_cold_atom"], "-", color="#000000",
            label=fr"cold atoms ($\mu r_0={cold_atom_mu_r0:g}$), this code")
    kd = np.array(sorted(GC10_FIG1_PT_DIGITIZED))
    ax.errorbar(-kd * GC10_NEUTRON_A_FM, [GC10_FIG1_PT_DIGITIZED[x] for x in kd], yerr=0.01,
                fmt="o", ms=6, mfc="none", mec="#d62728", ecolor="#d62728", capsize=2,
                label="Gezerlis & Carlson 2010 Fig. 1 (digitized)")
    ax.axhline(0.6864, color="#888888", lw=0.8, ls=":", label="BCS-Leggett at unitarity")
    ax.set_xlabel(r"$-k_F a$")
    ax.set_ylabel(r"$\Delta/E_F$")
    ax.set_xlim(0, None)
    sec = ax.secondary_xaxis("top", functions=(lambda x: -x / GC10_NEUTRON_A_FM,
                                               lambda k: -k * GC10_NEUTRON_A_FM))
    sec.set_xlabel(r"neutron $k_F$ [fm$^{-1}$]")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    return df


def plot_pairing_function(records, directions=((0, 0, 1), (0, 1, 1), (1, 1, 1)),
                          save_path=None, show=True):
    """[GC10] Fig. 2: the optimized pairing function phi(r)/phi(0) along lattice
    directions, against kF r out to the edge of the box, for one or more BCS
    records (e.g. kF*a = -10 and -1). The paper's curves are for its own AV4
    optimization, so the comparison is of shape: phi(r) dips negative near
    kF r ~ 6 and the directions separate at long range, more so at weak
    coupling where the plane-wave part dominates."""
    import matplotlib.pyplot as plt
    if isinstance(records, dict):
        records = [records]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    styles = ["-", ":", "--", "-."]
    for ri, r in enumerate(records):
        pr = bcs_pairing_from_record(r)
        L, kF = float(r["L"]), float(r.get("kF", 1.0))
        zero = np.zeros((1, 3))
        C0, S0 = pr.features(zero)
        phi0 = pr.matrix(C0, S0, C0, S0, np.zeros((1, 1)))[0, 0]
        for di, dvec in enumerate(directions):
            u = np.asarray(dvec, float) / np.linalg.norm(dvec)
            r_max = 0.5 * L * np.sqrt(np.count_nonzero(dvec))
            t = np.linspace(0.0, r_max, 300)
            pts = t[:, None] * u
            Cp, Sp = pr.features(pts)
            dist = np.linalg.norm(min_image(pts, L), axis=1)
            phi = pr.matrix(C0, S0, Cp, Sp, dist[None, :])[0]
            ax.plot(kF * t, phi / phi0, styles[ri % 4], color=("#000000", "#d62728", "#1f4fd8")[di],
                    label=f"kFa={r['kFa']:g} ({''.join(map(str, dvec))})")
    ax.axhline(0, color="#888888", lw=0.6)
    ax.set_xlabel(r"$k_F r$")
    ax.set_ylabel(r"$\phi(r)/\phi(0)$")
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("Optimized pairing function (cf. Gezerlis & Carlson 2010 Fig. 2)", fontsize=10)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    return fig


# [C04] Table III: GFMC E/(A E_FG) and E_mol/(2 E_FG) through the crossover,
# A = 10-20 (closed shell 14 used here), mu r0 = 12. Their potential is the one
# bcs_potential(model='cold-atom', mu_r0=12) builds: its closed-form E_mol/2
# matches their column to the quoted digits (-2.325 vs -2.31(1), -12.854 vs
# -12.86(3), ...).
CHANG04_TABLE3 = {0.0: (0.44, 0.01, 0.0), 0.1: (0.34, 0.01, -0.01), 1 / 3: (0.02, 0.01, -0.20),
                  0.5: (-0.33, 0.01, -0.49), 1.0: (-2.23, 0.01, -2.31),
                  4 / 3: (-4.58, 0.02, -4.63), 2.0: (-12.84, 0.03, -12.86)}
# Astrakharchik et al. 2004 (square well, n R0^3 = 1e-6, N = 66), whole crossover:
# 1/(kF a) -> (E/E_FG, err, their eps_b/2 in E_FG units).
ABCG04_CROSSOVER = {-6: (0.94, 0.01, 0.0), -4: (0.92, 0.01, 0.0), -2: (0.87, 0.01, 0.0),
                    -1: (0.79, 0.02, 0.0), -0.4: (0.72, 0.03, 0.0), -0.2: (0.62, 0.03, 0.0),
                    0.0: (0.42, 0.01, 0.0), 0.2: (0.223, 0.001, -0.0671),
                    0.4: (-0.087, 0.006, -0.2700), 1.0: (-1.649, 0.003, -1.7196),
                    2.0: (-7.071, 0.002, -7.1018), 4.0: (-30.336, 0.002, -30.3486),
                    6.0: (-73.170, 0.002, -73.1804)}


def reproduce_chang2004_crossover(inv_kFa=(-1.0, -0.5, 0.0), N_up=7, mu_r0=12.0,
                                  methods=("dmc",),
                                  save_path=os.path.join(DIR, "chang2004_crossover.json"),
                                  dmc_kwargs=None, parallel=True,
                                  plot_path=None, show=True):
    """[C04]'s crossover at A = 2 N_up = 14 with its own potential (mu r0 = 12)
    and trial-function form. Unitarity is like-for-like with Table III's
    0.44(1) (this driver: 0.428(11)); BCS-side points are compared with
    Astrakharchik et al.'s zero-range values, which differ by the effective
    range.

    THE BEC SIDE IS NOT VALIDATED: the default trial function does not hold
    molecules together (the VMC energy drifts positive as pairs dissociate or
    the all-pairs Jastrow builds clusters). Those points run with a warning.

    A wrapper of sweep_and_plot_bcs (x = 1/(kF a), E_mol/2 taken off on the
    BEC side) that also prints the table side by side. ~20 core-minutes per
    point. Returns the tidy frame of the requested points."""
    import matplotlib.pyplot as plt
    if any(x > 0 for x in inv_kFa):
        print("  WARNING reproduce_chang2004_crossover: BEC-side points (1/(kF a) > 0) are not "
              "validated -- the default trial function does not bind molecules (see docstring).")
    kFa_list = [np.inf if x == 0 else 1.0 / x for x in inv_kFa]
    df = sweep_and_plot_bcs(kFa_list, models=("cold-atom",), mu_r0=mu_r0, N_up=N_up, methods=methods,
                            save_path=save_path, dmc_kwargs=dmc_kwargs, parallel=parallel,
                            x="1/kFa", xlim=(-1.2, 2.2),
                            title=rf"BCS-BEC crossover, $\mu r_0={mu_r0:g}$, N={2 * N_up}",
                            plot_path=plot_path, show=False)
    print(f"{'1/(kF a)':>9} {'method':>6} {'E/E_FG this code':>18} {'[C04]':>12} "
          f"{'E_mol/2 here':>12} {'[C04]':>8}")
    for x in sorted(inv_kFa):
        kFa = np.inf if x == 0 else 1.0 / x
        E_mol = bcs_potential(kFa, model="cold-atom", mu_r0=mu_r0).bound_state_energy() / 2 / 0.3
        ref = CHANG04_TABLE3.get(x)
        for _, r in df[np.isclose(1.0 / df["kFa"].astype(float), x)].iterrows():
            print(f"{x:9.3f} {r['method']:>6} {r['E']:12.4f} +/- {r['err']:.4f} "
                  + (f"{ref[0]:7.2f}({ref[1]:.2f})" if ref else " " * 12)
                  + f" {E_mol:12.3f}" + (f" {ref[2]:8.2f}" if ref else ""))
    if show:
        plt.show()
    return df


def reproduce_fgg12_effective_range(kF_re_list=(0.15, 0.3, 0.45, 0.6), N_up=33,
                                    methods=("dmc",),
                                    save_path=os.path.join(DIR, "fgg12_effective_range.json"),
                                    dmc_kwargs=None, parallel=True,
                                    plot_path=None,
                                    show=True):
    """[FGG12]: the unitary-gas energy at N = 66 against the effective range of
    the Poschl-Teller well, xi_66(kF r_e), with their N = 66 fit
    0.3898 + zeta kF r_e, zeta ~ 0.12-0.14 (their data extend to kF r_e ~ 0.3 and
    need a quadratic term there; the band is only the linear part). Same
    potential, particle number and optimization (SR) as the paper. At
    kF r_e = 0.3 DMC sits 2 sigma below the linear fit; points below 0.2 are
    the sharpest test and the most expensive (tau scales as r_e^2).

    A wrapper of sweep_and_plot_bcs ('fixed-re' at unitarity, x = kF r_e).
    Returns the tidy frame of the requested points."""
    return sweep_and_plot_bcs([np.inf], models=("fixed-re",), kF_re_list=kF_re_list, N_up=N_up,
                              methods=methods, save_path=save_path, dmc_kwargs=dmc_kwargs,
                              parallel=parallel, x="kF_re",
                              title=f"Unitary gas, N={2 * N_up}: effective-range dependence",
                              plot_path=plot_path, show=show)


def reproduce_gc08_cold_atoms(kFa_list=(-2.5, -5.0, -10.0), N_up=33, mu_r0=24.0,
                              methods=("vmc", "dmc"),
                              save_path=os.path.join(DIR, "gc08_cold_atoms.json"),
                              dmc_kwargs=None, vmc_kwargs=None, parallel=True,
                              plot_path=None, show=True):
    """[GC08] cold-atom equation of state at N = 66, mu r0 = 24 (r_e = r0/12):
    like-for-like with the squares of arXiv:1109.4946 Fig. 2 (0.652, 0.560,
    0.482 at kF a = -2.5, -5, -10, digitized). The narrow well (mu = 12.5 kF)
    forces tau ~ 1e-3/kF^2, so each DMC point is several core-hours; the
    kF a = -1 point the paper also shows costs more again. mu_r0 = 12 halves
    the cost per point for a check at larger range.

    A wrapper of sweep_and_plot_bcs; returns the tidy frame of the requested
    points."""
    return sweep_and_plot_bcs(kFa_list, models=("cold-atom",), mu_r0=mu_r0, N_up=N_up,
                              methods=methods, save_path=save_path, dmc_kwargs=dmc_kwargs,
                              vmc_kwargs=vmc_kwargs, parallel=parallel, x="-kFa",
                              title=rf"Cold atoms, $\mu r_0={mu_r0:g}$ (Gezerlis & Carlson 2008)",
                              plot_path=plot_path, show=show)


GC10_FIG3_KFA = (-1.0, -2.5, -5.0, -7.5, -10.0)
GC10_FIG3_PP_KFA_MIN = -2.5      # 'auto': the pair propagator at kF a >= this


def reproduce_gc10_figure3(kFa_list=GC10_FIG3_KFA, series=("av18-1s0", "av4p-av18s"), N_up=33,
                           save_path=os.path.join(DIR, "gc10_figure3.json"), pair_propagator="auto",
                           dmc_kwargs=None, dmc_pp_kwargs=None, parallel=True,
                           plot_path=None, show=True):
    """[GC10] Fig. 3, like-for-like: the neutron-matter equation of state at
    N = 66 with the s-wave ('av18-1s0') and AV4 ('av4p-av18s') Hamiltonians,
    the same odd-wave corrections, trial-function form and particle number
    (what [GC10] leaves open: SECTION 8, THE MODELS). Plotted is
    E_over_EFG_dmc_corrected (tau -> 0 DMC plus 2 mixed - VMC), against each
    Hamiltonian's own dilute expansion.

    pair_propagator chooses the step per point: 'auto' uses 'dmc_pp' where
    kF a >= GC10_FIG3_PP_KFA_MIN, as [GC10] did "for the lowest densities
    considered", and 'dmc' below (resolving the 0.5 fm core at kF a = -1 would
    take days); True / False force one; 'both' runs both. dmc_pp_kwargs default
    to pp_tau_EF = 0.005, where kF a = -1 matches the core-resolving standard
    step.

    Returns the plotted points (model, kFa, method, E_over_EFG, err,
    E_uncorrected, odd_wave)."""
    kFa_list = [float(k) for k in kFa_list]
    if pair_propagator == "auto":
        plan = {"dmc": [k for k in kFa_list if k < GC10_FIG3_PP_KFA_MIN],
                "dmc_pp": [k for k in kFa_list if k >= GC10_FIG3_PP_KFA_MIN]}
    elif pair_propagator == "both":
        plan = {"dmc": list(kFa_list), "dmc_pp": list(kFa_list)}
    elif pair_propagator:
        plan = {"dmc_pp": list(kFa_list)}
    else:
        plan = {"dmc": list(kFa_list)}
    pts = sweep_and_plot_bcs(kFa_list, models=series, methods=plan, N_up=N_up, save_path=save_path,
                             dmc_kwargs=dmc_kwargs,
                             dmc_pp_kwargs=dict({"pp_tau_EF": 0.005}, **(dmc_pp_kwargs or {})),
                             parallel=parallel, energy="corrected", x="-kFa", xlim=(0, 11),
                             ylim=(0.5, 1.0), title="Neutron matter (Gezerlis & Carlson 2010, Fig. 3)",
                             plot_path=plot_path, show=show)
    if pts.empty:
        return pd.DataFrame()
    return pd.DataFrame(dict(model=pts["model"], kFa=pts["kFa"], method=pts["method"],
                             E_over_EFG=pts["E"], err=pts["err"], E_uncorrected=pts["E_raw"],
                             odd_wave=pts["odd_wave"])).sort_values(["model", "kFa", "method"])


# Every published result this code reproduces or compares against, and the
# function that makes it. 'like-for-like' means same Hamiltonian, particle
# number and trial-function form as the paper.
PAPER_FIGURE_DRIVERS = {
    "Bertaina2023_Fig1": ("qmc_polarized_fermi_gas.reproduce_bertaina_figure1", "like-for-like; "
                          "methods vmc / dmc / dmc_pp"),
    "Bertaina2023_Fig3": ("reproduce_bertaina_figure3", "like-for-like; methods vmc / dmc / dmc_pp"),
    "Bertaina2023_Fig4": ("qmc_polarized_fermi_gas.plot_figure4", "exact (no MC)"),
    "GC10_Fig1": ("reproduce_gc10_figure1", "PT curve exact (mean field); AV18 and box curves not"),
    "GC10_Fig2": ("plot_pairing_function", "shape comparison (their nodes were optimized for AV4)"),
    "GC10_Fig3": ("reproduce_gc10_figure3", "like-for-like (AV18 1S0, and AV18 1S0 + AV4' triplet), "
                                            "kF a = -1 ... -10; "
                                            "pair propagator at kF a >= -2.5"),
    "GC08_cold_atoms": ("reproduce_gc08_cold_atoms", "like-for-like, expensive"),
    "C04_unitarity_and_BCS_side": ("reproduce_chang2004_crossover",
                                   "unitarity like-for-like; BCS side vs zero range; BEC side open"),
    "C03_xi_N38": ("run_dmc_bcs(np.inf, N_up=19, model='cold-atom', mu_r0=12)", "like-for-like"),
    "FGG12_xi_vs_re": ("reproduce_fgg12_effective_range", "like-for-like"),
}


def reproduce_bertaina_figure3(methods=("vmc", "dmc", "dmc_pp"), kFas_full=None,
                               kFas_inter=None, save_path=None, vmc_kwargs=None,
                               dmc_kwargs=None, dmc_pp_kwargs=None, parallel=True,
                               plot_path=None, show=True,
                               **sweep_kwargs):
    """Bertaina, Tarallo & Pilati Fig. 3 (the spin-balanced hard-sphere gas,
    E/N against kF*as, with and without the same-spin channel) with any of this
    code's methods -- 'vmc', 'dmc' (standard step) and 'dmc_pp' (pair-product
    step) -- swept on the paper's own two grids (None) and plotted over the
    published points and the Wellenhofer expansion. A wrapper of
    sweep_and_plot_balanced: both grids run as one sweep on one worker pool.
    Cached in save_path (default this module's MC_balanced.json, which already
    holds the VMC and DMC sweep), so only what is missing runs. sweep_kwargs go
    to sweep_and_plot_balanced (N_vmc, N_dmc, seed_base, threads_per_worker,
    ...). Returns (df_inter, df_full)."""
    paper = load_paper_figure3_data()
    full = paper["include_same_species"].to_numpy(dtype=bool)
    if kFas_full is None:
        kFas_full = np.unique(paper["kFas"].to_numpy()[full])
    if kFas_inter is None:
        kFas_inter = np.unique(paper["kFas"].to_numpy()[~full])
    df = sweep_and_plot_balanced({True: kFas_full, False: kFas_inter}, methods=methods,
                                 save_path=save_path or os.path.join(DIR, "MC_balanced.json"),
                                 show_paper_data=True, title="auto", plot_path=plot_path, show=show,
                                 vmc_kwargs=vmc_kwargs, dmc_kwargs=dmc_kwargs,
                                 dmc_pp_kwargs=dmc_pp_kwargs, parallel=parallel, **sweep_kwargs)
    same = df["include_same_species"].to_numpy(dtype=bool)
    return df[~same], df[same]


def main():
    data_path = os.path.join(DIR, "MC_balanced.json")
    # Modest demo range (DMC cost here is roughly 2x the polarized module's
    # at matched N_up, from the two separate NxN determinants, plus the
    # N_up*N_down cross-Jastrow pairs) -- widen kFas_list for a fuller
    # reproduction; see the module docstring.
    kFas_list = np.linspace(0.5, 1.3, 5)
    # The paper's own kF*as grids, straight out of its published Fig. 3 data.
    # The two blocks sit on DIFFERENT grids and describe different physics, so
    # they are kept apart rather than merged into one array: _full is the
    # paper's own DMC with the intraspecies channel ON (up-up, down-down and
    # up-down), _inter the interspecies-only literature data it compares
    # against. Pair each with the matching include_same_species option when
    # sweeping on them; plot_figure3 draws both published sets regardless.
    _paper_fig3 = load_paper_figure3_data()
    _is_full = _paper_fig3["include_same_species"].to_numpy(dtype=bool)
    paper_kFas_full = np.unique(_paper_fig3["kFas"].to_numpy()[_is_full])
    paper_kFas_inter = np.unique(_paper_fig3["kFas"].to_numpy()[~_is_full])
    # 'dmc_pp' adds the pair-product step (core SECTION 13) beside the standard
    # 'dmc'; each is cached under its own tag in data_path.
    df_inter, df_full = reproduce_bertaina_figure3(
        methods=('vmc', 'dmc', 'dmc_pp'), kFas_full=paper_kFas_full,
        kFas_inter=paper_kFas_inter, save_path=data_path)
    print(df_full)
    return


if __name__ == "__main__":
    #main()
    reproduce_gc10_figure3()