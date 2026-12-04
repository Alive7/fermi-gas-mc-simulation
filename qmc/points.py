"""One point: VMC or tau -> 0 DMC on a prepared trial wavefunction under the
effort policy (qmc.effort), returned as record fields.

The machinery sees the trial only through a one-chain sampler `vmc` with
sweep(), local_energy() -> float and optionally interaction_sign (+1 repulsive,
-1 attractive: the direction Delta is measured in), and the energy scales N,
E_F and T0. DMC enters through two walker hooks, which own the step, kappa and
the geometry:
    init_walkers_fn(vmc, n_walkers, seed) -> walkers
    run_population_fn(walkers, tau, E_T_init, seed, n_equil_gen, n_prod_gen,
                      n_target) -> (E, walkers, pop_history, gen_wE, gen_w, diag)
diag carries tau_eff_mean and n_branch_capped, and observable_mean/_err when
the walk measures a mixed-estimate observable.

Over the engine (qmc.methods) the sampler is a Pilot and the hooks come from
walk_hooks or dmc_hooks; vmc_point and dmc_point run a point from a System and
an optimized Trial, which is all a gas's driver adds to its own preparation.
"""

import numpy as np

from qmc.analysis import (_inflate_tau_fit_error, autocorr_ratio_error, block_average,
                          blocked_ratio_error)
from qmc.effort import (DIFFICULTY_EDGE_EXTEND, DIFFICULTY_REF_SAMPLES, DMC_BLOCK_TRUST,
                        DMC_MIN_GENS_PER_BLOCK, DMC_N_INDEP_TRIGGER, DMC_PP_BLOCK_TRUST,
                        EFFORT_TIERS, VMC_BLOCK_TRUST, _near_tier_edge, difficulty_tier,
                        effort_cost_factor, harmonic_taus, resolve_effort)
from qmc.methods.dmc import DMC, DriftDiffusion
from qmc.methods.pair_product import PP_E_REF_WINDOW, PP_MAX_MULT, PP_NODE, PairProduct
from qmc.methods.vmc import VMC


def _interaction_sign(vmc):
    """The physical sign of Delta for this sampler's Hamiltonian: +1 for
    repulsion, -1 for attraction (an `interaction_sign` attribute).
    Z and the wrong-sign flags measure Delta in that direction; otherwise an
    attractive point would read Z < 0 and go to tier 2 however clean."""
    return float(getattr(vmc, "interaction_sign", 1.0))


def _vmc_sample(vmc, n_sweeps):
    """Local energies of n_sweeps successive sweeps of an equilibrated sampler."""
    out = []
    for _ in range(n_sweeps):
        vmc.sweep()
        out.append(vmc.local_energy())
    return np.array(out)


def _vmc_stats(arr, N, EF, T0, n_blocks, sign=1.0):
    """The statistics _vmc_delta_full reports, from a local-energy series.
    sign is _interaction_sign of the sampler: Z measures the significance of
    the signal in its physical direction."""
    n_prod = len(arr)
    E_vmc, err_vmc = block_average(arr, n_blocks=n_blocks)
    sigma_EL = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    signal = float(E_vmc - T0)
    # A run that never sampled the interaction (err == 0) is maximally hard.
    Z = sign * signal / err_vmc if err_vmc > 0 else 0.0
    Z_ref = Z * np.sqrt(DIFFICULTY_REF_SAMPLES / max(n_prod, 1))
    return dict(delta=signal / N / EF, err_delta=err_vmc / N / EF,
                E=float(E_vmc), err_E=float(err_vmc), sigma_EL=sigma_EL,
                signal=signal, Z=float(Z), Z_ref=float(Z_ref),
                n_prod=int(n_prod), tier=difficulty_tier(Z_ref))


def _difficulty_pilot(vmc, N, EF, T0, n_equil=300, n_prod=1500, n_blocks=20, extend=True):
    """_vmc_delta_full, extended near a tier boundary (DIFFICULTY_EDGE_RATIO).
    Adds Z_ref_first, the first stage's value; n_prod is the total. Only for
    the run that SETS the tier and is not reported, since its length depends
    on its Z."""
    sign = _interaction_sign(vmc)
    for _ in range(n_equil):
        vmc.sweep()
    arr = _vmc_sample(vmc, n_prod)
    info = _vmc_stats(arr, N, EF, T0, n_blocks, sign=sign)
    first = info['Z_ref']
    if extend and np.isfinite(first) and _near_tier_edge(first):
        more = _vmc_sample(vmc, (DIFFICULTY_EDGE_EXTEND - 1) * n_prod)
        info = _vmc_stats(np.concatenate([arr, more]), N, EF, T0,
                          n_blocks * DIFFICULTY_EDGE_EXTEND, sign=sign)
    info['Z_ref_first'] = first
    return info


def _vmc_delta_full(vmc, N, EF, T0, n_equil=300, n_prod=1500, n_blocks=20):
    """VMC production stage plus the difficulty diagnostics, as a dict with
    keys delta, err_delta, E, err_E, sigma_EL, Z, Z_ref, n_prod, tier.
    _vmc_delta is its 4-tuple wrapper."""
    for _ in range(n_equil):
        vmc.sweep()
    return _vmc_stats(_vmc_sample(vmc, n_prod), N, EF, T0, n_blocks,
                      sign=_interaction_sign(vmc))


def _vmc_delta(vmc, N, EF, T0, n_equil=300, n_prod=1500, n_blocks=20):
    """(delta, err_delta, mean_E, err_E) for an SR-optimized sampler of any
    geometry; a 4-tuple wrapper over _vmc_delta_full."""
    d = _vmc_delta_full(vmc, N, EF, T0, n_equil=n_equil, n_prod=n_prod,
                        n_blocks=n_blocks)
    return d['delta'], d['err_delta'], d['E'], d['err_E']


# HOW MANY SEEDS, decided before any of them runs: from the pilot that set the
# tier (then discarded), enough that a block_trust-inflated pilot error would
# meet target_rel_err, between 4 and n_seeds_max (n_seeds_max if the pilot
# Delta is not positive). An adaptive stop conditions on the values averaged,
# and with the skewed weak-coupling estimator (a run that misses the rare
# contact events reads high AND looks precise) agreeing seeds are the high ones:
# one point stopped at 1.85x the linear term where eight runs give 1.20x.


def _pilot_seed_count(delta, err_block, target_rel_err, block_trust, n_max, n_min=4):
    """Seed count for the average, from one independent pilot run's Delta and
    block error -- see HOW MANY SEEDS."""
    if not delta > 0:
        return int(n_max)
    need = (block_trust * err_block / (target_rel_err * delta)) ** 2
    return int(np.clip(np.ceil(need), n_min, n_max))


def _vmc_delta_with_effort(vmc, N, EF, T0, resample_fn=None, adaptive_effort=True,
                            n_equil=300, n_prod=1500, n_blocks=20, seed_base=0,
                            target_rel_err=0.05, n_seeds_max=16, block_trust=None,
                            verbose=False, label=None):
    """VMC with the effort policy. A pilot run measures Z and the tier and is
    set aside: the reported value is the mean of fresh seeds (HOW MANY SEEDS),
    with error max(seed scatter, block error of the mean).
    adaptive_effort=False, or no resample_fn, reports the pilot alone, its
    error block_trust * its block error.

    A negative Delta never triggers more seeds: escalating because a value
    came out low pulls low draws up and leaves high ones alone, biasing weak
    coupling. It is flagged (negative_sample, negative_reported) instead.

    Returns the _vmc_delta_full dict with the averaged delta/err_delta, plus
    n_seeds, err_block, err_scatter, seed_target_met and the flags.
    """
    block_trust = VMC_BLOCK_TRUST if block_trust is None else float(block_trust)
    sign = _interaction_sign(vmc)
    # extend the pilot near a tier edge only if it is never the reported value
    sets_pilot_aside = bool(adaptive_effort and resample_fn is not None)
    info = _difficulty_pilot(vmc, N, EF, T0, n_equil=n_equil, n_prod=n_prod,
                             n_blocks=n_blocks, extend=sets_pilot_aside)
    eff = resolve_effort(info['tier'], enabled=adaptive_effort)
    err_block = info['err_delta']
    out = dict(info)
    out.update(n_seeds=1, err_block=err_block, err_scatter=None,
               seed_target_met=None, negative_sample=bool(sign * info['delta'] < 0),
               negative_reported=bool(sign * info['delta'] < 0), per_seed_delta=[],
               vmc_block_trust=block_trust, effort_applied=bool(eff['applied']))
    if not eff['applied'] or resample_fn is None:
        out['err_delta'] = err_block * block_trust
        _check_vmc_sampled_interaction(out, N, EF, vmc)
        _warn_negative_sample(out, label, sign=sign)
        return out

    def _sample(sd):
        v = resample_fn(sd)
        d = _vmc_delta_full(v, N, EF, T0, n_equil=n_equil, n_prod=n_prod,
                            n_blocks=n_blocks)
        return d['delta'], d['err_delta']

    # an extended pilot's error, rescaled to one seed run of n_prod sweeps
    err_per_run = err_block * np.sqrt(info['n_prod'] / n_prod)
    n_seeds = _pilot_seed_count(info['delta'], err_per_run, target_rel_err, block_trust,
                                n_seeds_max)
    seed_info = _seed_average(_sample, n_seeds, target_rel_err=target_rel_err,
                              block_trust=block_trust, seed_base=seed_base, verbose=verbose)
    out['delta'] = seed_info['delta']
    # One-sided: the seed scatter, on n_seeds - 1 dof, can fluctuate low, and
    # both estimate the error of the same mean.
    out['err_delta'] = max(seed_info['err'], seed_info['err_block'])
    out.update(n_seeds=seed_info['n_seeds'], err_block=seed_info['err_block'],
               err_scatter=seed_info['err_scatter'],
               seed_target_met=seed_info['target_met'],
               negative_sample=(bool(seed_info['negative_sample']) if sign > 0 else
                                bool(any(sign * d < 0 for d in seed_info['per_seed_delta']))),
               negative_reported=bool(sign * seed_info['delta'] < 0),
               per_seed_delta=list(seed_info['per_seed_delta']))
    if verbose:
        print(f'  VMC tier {eff["tier"]}: {seed_info["n_seeds"]} seed(s), '
              f'err {err_block:.3g} (block) -> {out["err_delta"]:.3g}'
              + ('  [seed scatter]' if seed_info['err_scatter'] else '  [floored]'))
    _check_vmc_sampled_interaction(out, N, EF, vmc)
    _warn_negative_sample(out, label, sign=sign)
    return out


def _warn_negative_sample(out, label=None, sign=1.0):
    """Warn, whatever the verbosity, when a run produced Delta of the wrong
    sign (< 0 for repulsion, > 0 for attraction, per _interaction_sign).
    A wrong-sign reported mean means the point is unusable, and the message
    gives its distance from zero in sigma; a wrong-sign individual seed under
    a right-sign mean only means the estimator is noise-dominated there.
    """
    delta = out.get('delta')
    err = out.get('err_delta') or 0.0
    per_seed = out.get('per_seed_delta') or []
    n_neg = sum(1 for d in per_seed if sign * d < 0)
    reported_neg = delta is not None and sign * delta < 0
    if not (reported_neg or out.get('negative_sample')):
        return
    tag = f'[{label}] ' if label else ''
    if sign < 0:
        if reported_neg:
            sig = (abs(delta) / err) if err > 0 else float('inf')
            print(f'  ATTENTION {tag}reported delta = {delta:.3g} is POSITIVE '
                  f'({sig:.1f} sigma above zero), which an attractive interaction '
                  f'cannot produce. Treat this point as unusable.')
        else:
            print(f'  ATTENTION {tag}{n_neg} of {len(per_seed)} seeds returned '
                  f'delta > 0 although the mean {delta:.3g} is negative -- the '
                  f'estimator is noise-dominated here.')
        return
    if reported_neg:
        sig = (abs(delta) / err) if err > 0 else float('inf')
        print(f'  ATTENTION {tag}reported delta = {delta:.3g} is NEGATIVE '
              f'({sig:.1f} sigma below zero), which is impossible for a purely '
              f'repulsive potential. Treat this point as unusable rather than '
              f'merely imprecise.')
    else:
        print(f'  ATTENTION {tag}{n_neg} of {len(per_seed)} seeds returned '
              f'delta < 0 although the mean {delta:.3g} is positive -- the '
              f'estimator is noise-dominated here, so the central value is '
              f'weakly determined even though it is physical.')


# The VMC counterpart of the zero-variance DMC guard below: a reported error
# far below machine-relative precision means no sample held a pair in the
# Jastrow's range, so E = T0 exactly (seen at HS alpha=1e-4, N=33). Only the
# reported value is tested; a zero-variance pilot is just scored maximally
# hard. Raising is the sweeps' skip signal.
def _geometry_detail(pilot, N, tau=None, n_gen=None):
    """The spacing and the Jastrows' active ranges (hard core to cutoff) of a
    Pilot's system, and the walkers' rms travel when tau is given, for the
    zero-variance messages; empty for any other sampler."""
    vmc = getattr(pilot, "vmc", None)
    if vmc is None:
        return ""
    geo = vmc.system.geometry
    spacing = (geo.volume / N) ** (1 / geo.dim)
    ranges = ", ".join(f"{f.hard_core:.3g} to {f.cutoff:.3g}"
                       for f in dict.fromkeys(vmc.trial.jastrow.factors.values()))
    out = f" Geometry: mean spacing {spacing:.3g}, Jastrow active range(s) {ranges or 'none'}."
    if tau is not None:
        travel = np.sqrt(tau * max(n_gen, 1))
        out += (f" rms walker travel over the run sqrt(tau*n_gen)={travel:.3g}, "
                f"{travel / spacing:.2f} spacings.")
    return out


def _check_vmc_sampled_interaction(out, N, EF, vmc):
    """Raise if the reported VMC value never sampled the interaction -- see
    the comment above. Same ten-orders margin as DMC_ZERO_VARIANCE_RTOL, so it
    cannot fire on a merely precise point."""
    err_E = out['err_delta'] * N * EF
    if err_E > DMC_ZERO_VARIANCE_RTOL * max(abs(out['E']), 1.0):
        return
    detail = _geometry_detail(vmc, N)
    raise ValueError(
        f"VMC returned a zero-variance energy (Delta={out['delta']:.3g} +/- "
        f"{out['err_delta']:.3g} from {out['n_seeds']} seed(s)): no sample held a "
        f"pair inside the Jastrow's active range, so E is the noninteracting T0 and "
        f"Delta is 0 to roundoff.{detail} Pairs that close are too rare at this "
        f"density for this run length -- raise the production length or the seed "
        f"count, or accept that alpha is too small for VMC to resolve Delta at this N.")


def _vmc_record_fields(vinfo):
    """A VMC estimate and its effort and seed-averaging diagnostics, from
    _vmc_delta_with_effort, as the record fields every module's VMC driver
    shares."""
    return dict(delta=vinfo['delta'], err=vinfo['err_delta'], E=vinfo['E'], err_E=vinfo['err_E'],
                vmc_Z=vinfo['Z'], vmc_Z_ref=vinfo['Z_ref'], vmc_sigma_EL=vinfo['sigma_EL'],
                vmc_Z_ref_first=vinfo['Z_ref_first'], vmc_pilot_n_prod=vinfo['n_prod'],
                difficulty_tier=vinfo['tier'], effort_applied=vinfo['effort_applied'],
                n_seeds=vinfo['n_seeds'], err_block=vinfo['err_block'],
                err_scatter=vinfo['err_scatter'], seed_target_met=vinfo['seed_target_met'],
                negative_sample=vinfo['negative_sample'],
                negative_reported=vinfo['negative_reported'],
                vmc_block_trust=vinfo['vmc_block_trust'], method="vmc")


def _seed_average(sample_fn, n_seeds, target_rel_err=0.05, block_trust=1.5, seed_base=0,
                  verbose=False):
    """Average one prepared calculation over n_seeds independent seeds (HOW
    MANY SEEDS fixes the count before any runs, so the stop never conditions
    on the values). sample_fn(seed) -> (delta, err) runs the production stage
    at a fixed trial wavefunction.

    Returns delta, err (seed scatter when more than one seed ran, else
    block_trust * the block error), err_block, err_scatter, n_seeds,
    per_seed_delta, per_seed_err, target_met, negative_sample.
    """
    deltas, errs = [], []
    for k in range(int(n_seeds)):
        d, e = sample_fn(seed_base + k)
        deltas.append(float(d)); errs.append(float(e))
        if verbose:
            print(f'    seed {seed_base + k}: delta={d:.6g} +/- {e:.2g}')
    n = len(deltas)
    mean = float(np.mean(deltas))
    scatter = float(np.std(deltas, ddof=1) / np.sqrt(n)) if n > 1 else None
    block = float(np.sqrt(np.sum(np.array(errs) ** 2)) / n)
    met = bool(abs(mean) > 0 and max(scatter or 0.0, block) / abs(mean) <= target_rel_err)
    return dict(delta=mean, err=(scatter if scatter is not None else block * block_trust),
                err_block=block, err_scatter=scatter, n_seeds=n, per_seed_delta=list(deltas),
                per_seed_err=list(errs), target_met=met,
                negative_sample=bool(any(d < 0 for d in deltas)))


# A stochastic estimator cannot have zero variance: an error far below
# machine-relative precision means no walker's pair ever entered the Jastrow's
# range, so E = T0 exactly. The 1/err-weighted tau fit would then pin itself to
# that spurious zero with a ~1e-17 error bar, so this raises instead.
DMC_ZERO_VARIANCE_RTOL = 1e-12


def _check_dmc_sampled_interaction(E_dmc, err_E, pop_mean, n_target, tau, n_gen, vmc, N):
    """Raise if a DMC run never sampled the interaction -- see
    DMC_ZERO_VARIANCE_RTOL. No-op for any run with genuine statistics; the
    margin is about ten orders of magnitude, so it cannot fire on a merely
    well-converged point."""
    if err_E > DMC_ZERO_VARIANCE_RTOL * max(abs(E_dmc), 1.0):
        return
    detail = _geometry_detail(vmc, N, tau, n_gen)
    branch = (" No branching occurred at all (pop_mean is exactly the target), "
              "confirming every walker shared one local energy."
              if pop_mean is not None and abs(pop_mean - n_target) < 1e-12 else "")
    raise ValueError(
        f"DMC at tau={tau:.4g} returned a zero-variance energy "
        f"(E={E_dmc:.6g}, err={err_E:.3g}): the interaction was never sampled, so "
        f"E is the noninteracting T0 and Delta is 0 to roundoff.{branch}{detail} "
        f"The walkers cannot reach each other -- raise n_walkers or the "
        f"generation counts, raise tau (its cap freezes the travel distance "
        f"while the box grows as alpha^(-1/3)), or accept that alpha is too "
        f"small for DMC to resolve Delta at this N. Decorrelating the "
        f"initial walkers longer only fixes the STARTING ensemble, not a run "
        f"that cannot mix.")


def _dmc_delta_at_tau(vmc, N, EF, T0, tau, n_walkers, dmc_equil_gen, dmc_prod_gen,
                       seed, *, init_walkers_fn, run_population_fn, verbose=False):
    """One fixed-node DMC run at a single tau, on top of the given (already
    SR-optimized) trial wavefunction, through the walker hooks (module
    docstring). Returns (delta_dmc, err_delta_dmc, E_dmc, err_E_dmc, pop_mean,
    diag)."""
    walkers = init_walkers_fn(vmc, n_walkers, seed)
    E_T_init = float(np.mean(walkers["E"]))
    E_dmc, _, pop_hist, gen_wE, gen_w, diag = run_population_fn(
        walkers, tau, E_T_init, seed + 1, dmc_equil_gen, dmc_prod_gen, n_walkers)
    _, err_dmc_E = blocked_ratio_error(gen_wE, gen_w, n_blocks=20)
    # diagnostic only: it still falls short of replicate scatter (autocorr_ratio_error)
    _, err_auto_E, tau_int_gen, _ = autocorr_ratio_error(gen_wE, gen_w)
    diag = dict(diag, err_E_autocorr=err_auto_E, tau_int_gen=tau_int_gen,
                autocorr_over_block=(err_auto_E / err_dmc_E if err_dmc_E else np.nan))
    pop_mean = float(pop_hist.mean())
    _check_dmc_sampled_interaction(E_dmc, err_dmc_E, pop_mean, n_walkers, tau,
                                    dmc_equil_gen + dmc_prod_gen, vmc, N)
    return ((E_dmc - T0) / N / EF, err_dmc_E / N / EF, E_dmc, err_dmc_E,
             pop_mean, diag)


def _tau_extrap_core(vmc, N, EF, T0, taus, n_walkers, dmc_equil_gen, dmc_prod_gen,
                      seed, fit_degree=1, equal_projection_time=True,
                      *, init_walkers_fn, run_population_fn, verbose=False,
                      block_trust=None):
    """DMC at each tau of the schedule on one trial wavefunction, and a
    weighted linear fit of delta_dmc(tau_eff) to tau = 0. Geometry enters only
    through `vmc` and the two walker hooks of _dmc_delta_at_tau.

    block_trust (default DMC_BLOCK_TRUST) floors the error bar; it never moves
    delta_dmc. Returns the extrapolation fields (per-tau data, fit slope and
    chi2, delta_dmc, err_dmc, and err_dmc_unscaled with dmc_block_trust so a
    record says why its bar is the size it is), plus the autocorrelation
    diagnostics and any mixed-estimate observable per rung.
    """
    block_trust = DMC_BLOCK_TRUST if block_trust is None else float(block_trust)
    taus = sorted(taus)
    tau_list, delta_list, err_list, pop_means = [], [], [], []
    tau_eff_list, capped_total, gen_counts = [], 0, []
    tau_int_list, err_auto_list = [], []
    obs_list = []   # mixed-estimator observable per rung, if the walk hooks supply one
    tau_ref = max(taus)
    for i, tau in enumerate(taus):
        # Equal projected time n_gen * tau per rung: with a fixed n_gen the
        # smallest tau, which constrains the intercept most, projects least
        # and sits closest to VMC.
        if equal_projection_time:
            scale = tau_ref / tau
            eq_gen = int(round(dmc_equil_gen * scale))
            pr_gen = int(round(dmc_prod_gen * scale))
        else:
            eq_gen, pr_gen = dmc_equil_gen, dmc_prod_gen
        d, e, _, _, pop_mean, dmc_diag = _dmc_delta_at_tau(
            vmc, N, EF, T0, tau, n_walkers,
            eq_gen, pr_gen, seed + 10 * (i + 1),
            init_walkers_fn=init_walkers_fn, run_population_fn=run_population_fn,
            verbose=verbose)
        gen_counts.append((eq_gen, pr_gen))
        tau_list.append(tau); delta_list.append(d); err_list.append(e); pop_means.append(pop_mean)
        tau_eff_list.append(dmc_diag['tau_eff_mean']); capped_total += dmc_diag['n_branch_capped']
        tau_int_list.append(dmc_diag.get('tau_int_gen'))
        err_auto_list.append(dmc_diag.get('err_E_autocorr', np.nan) / N / EF)
        if 'observable_mean' in dmc_diag:
            obs_list.append((dmc_diag['observable_mean'], dmc_diag['observable_err']))
        if verbose:
            print(f'  tau={tau:.5f}  delta_dmc={d:.4f} +/- {e:.4f}')

    taus_arr, deltas_arr, errs_arr = np.array(tau_list), np.array(delta_list), np.array(err_list)
    tau_effs_arr = np.array(tau_eff_list)

    # Fit against the measured tau_eff = p tau (p the acceptance; the branching
    # reweights over tau_eff [Reynolds et al.; UNR93]): p depends on tau, so
    # tau_eff is nonlinear in tau. The fit is linear because the accept/reject
    # leaves the reweighting error O(tau) (Umrigar et al.).
    x_arr = tau_effs_arr

    if len(taus_arr) < 2:
        # can't extrapolate a single point -- fall back to using it as-is.
        delta_extrap, err_prop, slope, deg, chi2_red = deltas_arr[0], errs_arr[0], 0.0, 0, None
    elif len(taus_arr) == 2:
        # Two points leave no residual dof: only the block_trust floor
        # protects this branch. Not a supported mode (n_taus >= 3).
        deg = 1
        (x1, x2), (y1, y2), (s1, s2) = x_arr, deltas_arr, errs_arr
        slope = (y2 - y1) / (x2 - x1)
        delta_extrap = (y1 * x2 - y2 * x1) / (x2 - x1)
        err_prop = np.sqrt((x2 / (x2 - x1))**2 * s1**2 + (x1 / (x2 - x1))**2 * s2**2)
        chi2_red = None  # no residual d.o.f. to assess fit quality
    else:
        # cov='unscaled': the covariance propagated from the per-tau errors.
        # cov=True rescales it by chi2/dof in BOTH directions, shrinking the
        # error on near-collinear points (by up to 130x on real data). The
        # inflation is applied one-sided, with the block_trust floor, below.
        deg = min(fit_degree, len(x_arr) - 2)
        coeffs, cov = np.polyfit(x_arr, deltas_arr, deg=deg, w=1.0 / errs_arr,
                                  cov='unscaled')
        delta_extrap, err_prop = coeffs[-1], np.sqrt(cov[-1, -1])
        slope = coeffs[-2] if deg >= 1 else 0.0
        dof = len(x_arr) - (deg + 1)
        fitted = np.polyval(coeffs, x_arr)
        chi2_red = np.sum(((deltas_arr - fitted) / errs_arr) ** 2) / dof

    err_extrap, chi2_red_cal = _inflate_tau_fit_error(err_prop, chi2_red, block_trust)
    if chi2_red_cal is not None and chi2_red_cal > 3 and verbose:
        print(f'  WARNING: tau-extrapolation calibrated reduced chi2='
              f'{chi2_red_cal:.1f} is large (raw {chi2_red:.1f}) -- one tau '
              f'point may be an outlier; check delta_dmc_per_tau.')

    return dict(tau_list=taus_arr.tolist(), tau_eff_list=tau_effs_arr.tolist(),
                delta_dmc_per_tau=deltas_arr.tolist(),
                err_dmc_per_tau=errs_arr.tolist(), gen_counts=gen_counts,
                tau_fit_slope=float(slope), tau_fit_degree=deg,
                tau_fit_abscissa=('tau_eff' if x_arr is tau_effs_arr else 'tau'),
                tau_fit_chi2_reduced=chi2_red,
                tau_fit_chi2_reduced_calibrated=chi2_red_cal,
                n_branch_capped=capped_total,
                delta_dmc=float(delta_extrap), err_dmc=float(err_extrap),
                err_dmc_unscaled=float(err_prop), dmc_block_trust=float(block_trust),
                pop_mean=float(np.mean(pop_means)),
                # Diagnostics. n_indep_min = prod_gen / (2 tau_int) in the
                # least-sampled rung; below ~5 an error bar is itself uncertain
                # by tens of percent. It triggers the block-trust replicates.
                tau_int_gen_per_tau=[None if t is None else float(t) for t in tau_int_list],
                err_dmc_autocorr_per_tau=[float(e) for e in err_auto_list],
                n_indep_min=float(min(g[1] / (2 * t) for g, t in zip(gen_counts, tau_int_list)
                                      if t and t == t)) if any(t and t == t for t in tau_int_list)
                            else None,
                **({} if not obs_list else dict(
                    observable_mixed_per_tau=[float(m) for m, _ in obs_list],
                    observable_mixed_err_per_tau=[float(e) for _, e in obs_list])))


def _dmc_point(vmc, N, EF, T0, tau_max, label, *, seed, fit_seed, taus=None, n_taus=3,
               fit_degree=1, n_walkers=100, dmc_equil_gen=100, dmc_prod_gen=250,
               equal_projection_time=True, block_trust=None, adaptive_effort=True,
               effort_overrides=None, verbose=False, vmc_kwargs=None,
               init_walkers_fn, run_population_fn, pair_propagator=False, pp_node=PP_NODE):
    """Everything a DMC point does once its trial wavefunction exists, shared by
    every gas's DMC driver. The driver supplies the sampler, the energy
    scales, the safe time step tau_max, a label for warnings and the two
    walker hooks (module docstring).

    1. Measure Z on the trial wavefunction and resolve the tier, BEFORE any DMC
       runs, so the effort cannot depend on the answer it tunes.
    2. Build the tau schedule (the tier may raise n_taus, never lower it).
    3. At tier 2, measure block_trust from replicates at tau_max, the cheapest
       rung: their scatter over their block error. It only ever raises the
       floor (a low scatter on M-1 dof is a fluctuation).
    4. Fit tau -> 0. Where no replicates ran, if n_indep_min <
       DMC_N_INDEP_TRIGGER, measure block_trust as in 3 and re-apply it to the
       error bar.
    5. At tier >= 1, run the two-population check; a significant result is
       printed whatever the verbosity.

    pair_propagator=True (the driver's hooks take the pair-product step, with
    node treatment pp_node) skips 3 and 5 (PP_EFFORT), floors block_trust at
    DMC_PP_BLOCK_TRUST[pp_node] and tags the record method='dmc_pp'.

    Returns the record fields every module's DMC record shares; the driver adds
    its identity and geometry fields."""
    walk = dict(init_walkers_fn=init_walkers_fn, run_population_fn=run_population_fn)
    vmc_diag = _difficulty_pilot(vmc, N, EF, T0, extend=adaptive_effort, **(vmc_kwargs or {}))
    eff = resolve_effort(vmc_diag['tier'], enabled=adaptive_effort, overrides=effort_overrides,
                         pair_propagator=pair_propagator)
    if pair_propagator and block_trust is None:
        block_trust = DMC_PP_BLOCK_TRUST[pp_node]
    n_walkers_used = int(round(n_walkers * eff['walker_factor']))
    # longer rungs where block errors are least reliable (prod_gen_factor)
    dmc_prod_gen = int(round(dmc_prod_gen * eff.get('prod_gen_factor', 1)))
    if verbose:
        # With the policy disabled eff['name'] is tier 0's, however hard the
        # point measured, so the two are printed separately.
        print(f'  difficulty: Z={vmc_diag["Z_ref"]:.1f} -> tier {eff["tier"]}'
              + (f' ({eff["name"]}), ~{effort_cost_factor(eff):.1f}x base cost'
                 if eff['applied'] else
                 f', but policy disabled -- running tier 0 ({eff["name"]}) settings'))

    if taus is None:
        n_taus_used = max(n_taus, eff['n_taus'])
        taus = (harmonic_taus(tau_max, n_taus_used) if eff['tau_schedule'] == 'harmonic'
                else [tau_max / 2 ** i for i in range(n_taus_used)])
    taus = sorted(taus)

    block_trust_used, block_trust_measured, n_rep = block_trust, None, 0
    block_trust_reliable = dmc_prod_gen >= DMC_MIN_GENS_PER_BLOCK * 20

    def measure_block_trust(n_replicates, why):
        nonlocal block_trust_used, block_trust_measured, n_rep
        if not block_trust_reliable:
            if verbose:
                print(f'  skipping per-point block_trust: dmc_prod_gen={dmc_prod_gen} gives fewer '
                      f'than {DMC_MIN_GENS_PER_BLOCK} generations per block (see DMC_MIN_GENS_PER_BLOCK).')
            return
        tau_rep = taus[-1]
        rep = np.array([_dmc_delta_at_tau(vmc, N, EF, T0, tau_rep, n_walkers_used, dmc_equil_gen,
                                          dmc_prod_gen, seed + 5000 + 17 * m,
                                          verbose=False, **walk)[:2]
                        for m in range(n_replicates)])
        n_rep = len(rep)
        if rep[:, 1].mean() > 0:
            block_trust_measured = float(rep[:, 0].std(ddof=1) / rep[:, 1].mean())
            block_trust_used = max(block_trust or DMC_BLOCK_TRUST, block_trust_measured)
            if verbose:
                print(f'  block_trust measured here ({why}) from {n_rep} replicates at '
                      f'tau={tau_rep:.4g}: {block_trust_measured:.2f} (using {block_trust_used:.2f})')

    if eff['n_replicates'] >= 2:
        measure_block_trust(eff['n_replicates'], f'tier {eff["tier"]}')

    fit = _tau_extrap_core(vmc, N, EF, T0, taus, n_walkers_used, dmc_equil_gen, dmc_prod_gen,
                           fit_seed, fit_degree=fit_degree,
                           equal_projection_time=equal_projection_time, verbose=verbose,
                           block_trust=block_trust_used, **walk)

    # The n_indep_min trigger (None, tau_int not estimable, counts as below).
    # Only err_dmc and the calibrated chi2 change, never delta_dmc.
    block_trust_triggered = False
    n_indep = fit.get('n_indep_min')
    if (n_rep == 0 and adaptive_effort and block_trust_reliable
            and (n_indep is None or n_indep < DMC_N_INDEP_TRIGGER)):
        block_trust_triggered = True
        measure_block_trust(EFFORT_TIERS[2]['n_replicates'],
                            f'n_indep_min={n_indep if n_indep is None else round(n_indep, 1)}')
        if block_trust_measured is not None:
            fit['err_dmc'], fit['tau_fit_chi2_reduced_calibrated'] = _inflate_tau_fit_error(
                fit['err_dmc_unscaled'], fit['tau_fit_chi2_reduced'], block_trust_used)
            fit['dmc_block_trust'] = float(block_trust_used)

    pop_check = None
    if eff['population_check']:
        # compared through block errors, so with the point's own block_trust
        pop_check = _population_check_core(
            vmc, N, EF, T0, taus[-1], [n_walkers_used, 2 * n_walkers_used],
            dmc_equil_gen, dmc_prod_gen, seed + 9000, verbose=verbose,
            block_trust=block_trust_used, **walk)
        if pop_check['population_bias_significant']:
            print(f'  ATTENTION [{label}]: population-control bias is statistically significant '
                  f'between n_walkers={n_walkers_used} and {2 * n_walkers_used} -- delta_dmc is '
                  f'biased and no error bar here reflects that. Re-run this point at a higher '
                  f'tier or a larger n_walkers.')

    return dict(tau=0.0, delta_vmc=vmc_diag['delta'], err_vmc=vmc_diag['err_delta'],
                vmc_Z=vmc_diag['Z'], vmc_Z_ref=vmc_diag['Z_ref'], vmc_sigma_EL=vmc_diag['sigma_EL'],
                vmc_Z_ref_first=vmc_diag['Z_ref_first'], vmc_pilot_n_prod=vmc_diag['n_prod'],
                difficulty_tier=eff['tier'], effort=dict(eff), effort_applied=bool(eff['applied']),
                effort_cost_factor=effort_cost_factor(eff), n_walkers_used=n_walkers_used,
                block_trust_measured=block_trust_measured,
                block_trust_reliable=block_trust_reliable, n_block_trust_replicates=n_rep,
                block_trust_triggered=block_trust_triggered,
                population_check=pop_check,
                population_bias_significant=(None if pop_check is None
                                             else bool(pop_check['population_bias_significant'])),
                negative_reported=bool(_interaction_sign(vmc) * fit['delta_dmc'] < 0),
                negative_sample=bool(any(_interaction_sign(vmc) * d < 0
                                         for d in fit['delta_dmc_per_tau'])),
                method="dmc_pp" if pair_propagator else "dmc", **fit)


def _population_check_core(vmc, N, EF, T0, tau, n_walkers_list, dmc_equil_gen,
                            dmc_prod_gen, seed, *, init_walkers_fn,
                            run_population_fn, verbose=False, block_trust=None):
    """The population-control check: the same trial wavefunction and tau at
    two or more populations. The bias is invisible to block errors, and in
    Delta it is amplified by 1/(N EF), so at weak coupling a small population
    can read many times too high with a small error bar.

    Returns per_population and population_bias_significant (first and last
    differ by more than 2 combined sigma, errors scaled by block_trust).
    """
    results = []
    for i, n_walkers in enumerate(n_walkers_list):
        d, e, _, _, pop_mean, _ = _dmc_delta_at_tau(
            vmc, N, EF, T0, tau, n_walkers, dmc_equil_gen, dmc_prod_gen,
            seed + 20 * (i + 1), init_walkers_fn=init_walkers_fn,
            run_population_fn=run_population_fn, verbose=verbose)
        results.append(dict(n_walkers=n_walkers, delta_dmc=d, err_dmc=e, pop_mean=pop_mean))
        if verbose:
            print(f'  n_walkers={n_walkers:4d}  delta_dmc={d:.4f} +/- {e:.4f}')

    d1, e1 = results[0]['delta_dmc'], results[0]['err_dmc']
    d2, e2 = results[-1]['delta_dmc'], results[-1]['err_dmc']
    # e1, e2 are raw block errors: unscaled, a nominal 2-sigma test is ~0.75
    # sigma and fires on noise. Even scaled, a single check stays noisy.
    bt = DMC_BLOCK_TRUST if block_trust is None else float(block_trust)
    shift = abs(d1 - d2)
    sigma = bt * np.sqrt(e1**2 + e2**2)
    significant = shift > 2 * sigma
    return dict(per_population=results,
                population_bias_significant=bool(significant),
                population_shift=float(d1 - d2),
                population_shift_sigma=float(shift / sigma) if sigma > 0 else None,
                population_block_trust=float(bt))


# ################################################################################
# The engine's sampler and walker hooks
# ################################################################################

# Sweeps each walker's VMC chain runs from its start before DMC takes it; the
# local energy decorrelates in 1-2 sweeps, so this washes out the start.
WALKER_BURN_SWEEPS = 450

# Chains SR samples over (its n_samples are spread across them).
SR_CHAINS = 10


class Pilot:
    """The sampler the effort policy reads (module docstring), over the engine's
    VMC: one chain, because the calibration of Z counts one chain's sweeps.
    R (1, N, d) starts it from a configuration (an SR chain's, say)."""

    def __init__(self, system, trial, rng, interaction_sign=1.0, R=None, step=None):
        self.vmc = VMC(system, trial, rng, n_chains=1, step=step, R=R)
        self.interaction_sign = float(interaction_sign)

    def sweep(self):
        self.vmc.sweep()

    def local_energy(self):
        return float(self.vmc.local_energy()[0])


def walk_hooks(system, trial, step_for, kappa=0.5, max_mult=3, e_ref_window=None,
               observable_fn=None, observable_every=5, burn=WALKER_BURN_SWEEPS, vmc_step=None):
    """The walker hooks (module docstring) over the engine's DMC.

    step_for(tau) -> a DMC step (qmc.methods.dmc), built once per tau. The
    walkers are independent VMC chains after `burn` sweeps. observable_fn (an
    observable, qmc.observables: R -> (W,) local values) adds its mixed
    estimate to diag as observable_mean/_err/_series."""
    steps = {}

    def init_fn(pilot, n_walkers, seed):
        vmc = VMC(system, trial, np.random.default_rng(seed), n_chains=n_walkers, step=vmc_step)
        vmc.equilibrate(burn)
        return dict(R=vmc.R.copy(), E=vmc.local_energy())

    def pop_fn(walkers, tau, E_T_init, seed, n_eq, n_pr, n_tgt):
        if tau not in steps:
            steps[tau] = step_for(tau)
        dmc = DMC(system, trial, steps[tau], tau, n_tgt, np.random.default_rng(seed),
                  kappa=kappa, max_mult=max_mult, e_ref_window=e_ref_window)
        res = dmc.run(walkers["R"], E_T_init, n_eq, n_pr,
                      observables=(None if observable_fn is None
                                   else {"o": lambda pop: observable_fn(pop["R"])}),
                      observable_every=observable_every)
        diag = dict(tau_eff_mean=res.tau_eff_mean, tau_eff_ratio=res.tau_eff_mean / tau,
                    n_branch_capped=res.n_branch_capped, n_steps=res.n_steps)
        if observable_fn is not None and len(res.observables["o"]):
            o = res.observables["o"]
            nb = max(2, min(20, len(o) // 2))
            n = len(o) - len(o) % nb
            blocks = o[:n].reshape(nb, -1).mean(axis=1)
            diag.update(observable_mean=float(o.mean()),
                        observable_err=float(blocks.std(ddof=1) / np.sqrt(nb)),
                        observable_series=o.tolist())
        return res.E, res.walkers, res.population, res.gen_wE, res.gen_w, diag

    return dict(init_walkers_fn=init_fn, run_population_fn=pop_fn)


def dmc_hooks(system, trial, pair_propagator=False, kappa=0.5, pp_node=PP_NODE, **kw):
    """walk_hooks with the standard step, or with the pair-product step (node
    treatment pp_node) and its branching settings (qmc.methods.pair_product)."""
    if pair_propagator:
        return walk_hooks(system, trial,
                          lambda tau: PairProduct.for_system(system, tau, node=pp_node),
                          kappa=kappa, max_mult=PP_MAX_MULT, e_ref_window=PP_E_REF_WINDOW, **kw)
    step = DriftDiffusion()
    return walk_hooks(system, trial, lambda tau: step, kappa=kappa, **kw)


def vmc_point(system, trial, N, EF, T0, *, seed, label=None, interaction_sign=1.0,
              n_equil=500, n_prod=3000, adaptive_effort=True, target_rel_err=0.05,
              n_seeds_max=16, block_trust=None, verbose=False, step=None):
    """VMC on a prepared trial under the effort policy (_vmc_delta_with_effort),
    the pilot and every extra seed a fresh one-chain Pilot. target_rel_err=None
    reports the pilot alone. Returns (record fields, number of extra seeds)."""
    def pilot(sd):
        return Pilot(system, trial, np.random.default_rng(sd), interaction_sign, step=step)

    extra = []

    def resample(sd):
        extra.append(sd)
        return pilot(sd)

    vinfo = _vmc_delta_with_effort(
        pilot(seed + 1000), N, EF, T0,
        resample_fn=resample if target_rel_err is not None else None,
        adaptive_effort=adaptive_effort, n_equil=n_equil, n_prod=n_prod, n_blocks=25,
        seed_base=seed + 2000, target_rel_err=0.05 if target_rel_err is None else target_rel_err,
        n_seeds_max=n_seeds_max, block_trust=block_trust, verbose=verbose, label=label)
    return _vmc_record_fields(vinfo), len(extra)


def dmc_point(system, trial, N, EF, T0, tau_max, label, *, seed, fit_seed, R0=None,
              interaction_sign=1.0, pair_propagator=False, kappa=0.5, step=None,
              observable_fn=None, observable_every=5, verbose=False, pp_node=PP_NODE,
              **point_kw):
    """_dmc_point on a prepared trial: the pilot a one-chain Pilot (from R0,
    e.g. an SR chain's configuration), the walks dmc_hooks. point_kw are
    _dmc_point's schedule and effort settings."""
    pilot = Pilot(system, trial, np.random.default_rng(seed + 1000), interaction_sign, R=R0,
                  step=step)
    hooks = dmc_hooks(system, trial, pair_propagator, kappa=kappa, pp_node=pp_node, vmc_step=step,
                      observable_fn=observable_fn, observable_every=observable_every)
    return _dmc_point(pilot, N, EF, T0, tau_max, label, seed=seed, fit_seed=fit_seed,
                      verbose=verbose, pair_propagator=pair_propagator, pp_node=pp_node,
                      **point_kw, **hooks)
