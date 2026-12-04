"""The effort policy: how hard a point is, and what each difficulty tier spends.

WHY NOT alpha. Every pathology the policy controls is a collapse of the
signal-to-noise of Delta, and small alpha is only one way to reach it: tight
confinement gets there at fixed alpha, the balanced gas has no alpha, and the
difficulty is not even monotonic along a sweep axis. So the gate is one
measured quantity, the significance of the interaction signal in a one-chain
VMC pilot,
    Z = (E - T0) / err_block(E),
rather than the per-sample S = (E - T0) / sigma(E_L), which carries ~80% error
at weak coupling and can come out negative. Z degrades gracefully (-> 0 when
the interaction is invisible), and Z < 8 / Z >= 20 separated the points where
DMC failed at weak coupling from those where it worked. (Counting pairs in the
Jastrow's range instead is not even monotonic in alpha.)

The block-trust constants calibrate how far block errors understate the honest
ones, per method; the pair-product step ('dmc_pp') is tuned only through
PP_EFFORT and DMC_PP_BLOCK_TRUST.
"""

import numpy as np


# Z is renormalized to this sample count, so the boundaries do not move with n_prod.
DIFFICULTY_REF_SAMPLES = 1500


# Tier boundaries in Z_ref, coarse (a factor 2.5 apart) so effort cannot wobble
# with the noise in Z. Checked at N >= 33 by running points on both sides of
# each boundary at both tiers: the lower tier was unbiased and its errors
# honest, so both boundaries are conservative.
DIFFICULTY_Z_EASY = 20.0     # >= this: tier 0, base settings
DIFFICULTY_Z_HARD = 8.0      # <  this: tier 2, everything on


# A pilot within this factor of a boundary (~2 sigma of one pilot's ln Z) runs
# DIFFICULTY_EDGE_EXTEND times longer before the tier is read, at the same
# block length so the block-error estimate in Z's denominator sharpens too.
# Away from the edges nothing changes.
DIFFICULTY_EDGE_RATIO = 1.5
DIFFICULTY_EDGE_EXTEND = 4


def _near_tier_edge(Z_ref):
    return any(t / DIFFICULTY_EDGE_RATIO <= Z_ref <= t * DIFFICULTY_EDGE_RATIO
               for t in (DIFFICULTY_Z_HARD, DIFFICULTY_Z_EASY))


def difficulty_tier(Z_ref):
    """0 = easy (base settings), 1 = marginal, 2 = hard; a function of Z_ref
    alone, so it means the same in every geometry."""
    if Z_ref is None or not np.isfinite(Z_ref):
        return 2
    if Z_ref >= DIFFICULTY_Z_EASY:
        return 0
    if Z_ref >= DIFFICULTY_Z_HARD:
        return 1
    return 2


def harmonic_taus(tau_max, n_taus):
    """tau_max * [1/n, ..., 1/2, 1]. Under equal projection time a schedule
    costs sum(tau_max/tau_i): 10 for four harmonic rungs against 15 for four
    geometric ones, at the same cost-times-variance as three geometric rungs.
    A fourth rung gives the fit a second residual degree of freedom, which is
    what separates curvature from understated errors. (The tiers use the
    geometric span instead: the lever arm, not the rung count, sets the
    intercept's precision.)"""
    return [tau_max / k for k in range(n_taus, 0, -1)]


# Effort per difficulty tier. The settings multiply, so each is modest, and
# tier 0 is exactly the base cost: strong coupling is most of every bill.
#   - Tiers 1-2 run four geometric rungs, tau_max/{1,2,4,8}: the intercept's
#     precision is set by the lever arm, not the rung count.
#   - Tier 1 runs the two-population check but does not act on it: a per-point
#     verdict fires on noise about as often as on bias. effort_overrides can
#     raise walkers per tier ({1: {'walker_factor': 4}}).
#   - n_replicates measures the point's own block_trust from repeats of the
#     cheapest rung, tau_max; 8 gives the ratio a ~19% spread (32% at 4).
#   - prod_gen_factor doubles production at tier 2 so a block spans ~25
#     generations, where the replicates read block errors.
# Not here: raising N (finite size is a different problem; DMC_N_MIN_FLOOR) and
# seed-averaging the whole schedule (the replicates buy its error bar for ~1/10).
EFFORT_TIERS = {
    0: dict(name="easy", n_taus=3, tau_schedule="geometric", walker_factor=1,
            n_replicates=0, population_check=False, prod_gen_factor=1),
    1: dict(name="marginal", n_taus=4, tau_schedule="geometric", walker_factor=1,
            n_replicates=0, population_check=True, prod_gen_factor=1),
    2: dict(name="hard", n_taus=4, tau_schedule="geometric", walker_factor=4,
            n_replicates=8, population_check=True, prod_gen_factor=2),
}


# The pair-product step ('dmc_pp') keeps each tier's walkers, production and
# rungs but drops the replicates and the population check. Its block errors
# understate by a steady factor, so a fixed floor serves (DMC_PP_BLOCK_TRUST),
# and doubling the population moves nothing: with 'image', 20 checks (100
# against 200 walkers) average -0.20 +- 0.24 sigma with rms 1.05; with 'kill',
# 41 checks all stayed below 0.9 sigma.
# The tier itself still comes from the VMC pilot, and DMC_N_INDEP_TRIGGER
# still measures k wherever the series is correlated, at any tier.
PP_EFFORT = dict(n_replicates=0, population_check=False)


def resolve_effort(tier, enabled=True, overrides=None, pair_propagator=False):
    """Settings for a difficulty tier. enabled=False pins every point to tier
    0 while still reporting the tier that would have applied.

    overrides is a flat dict, applied to whatever tier resolved (tier 0 too),
    or a tier-keyed one, {1: {...}, 2: {...}}, applied only to those tiers --
    the right shape for "escalate harder", since it leaves easy points alone.
    pair_propagator=True applies PP_EFFORT first, so an override still wins.
    """
    eff = dict(EFFORT_TIERS[0 if not enabled else tier])
    if pair_propagator:
        eff.update(PP_EFFORT)
    eff["tier"] = int(tier)
    eff["applied"] = bool(enabled)
    if overrides:
        if all(isinstance(k, int) for k in overrides):
            eff.update(overrides.get(eff["tier"] if enabled else 0, {}))
        else:
            eff.update(overrides)
    return eff


def effort_cost_factor(eff):
    """Rough wall-clock cost of an effort setting relative to tier 0, in units
    of the default three-tau schedule. Reported so a sweep can say what it is
    about to spend rather than discovering it afterwards. Excludes replicates
    fired by DMC_N_INDEP_TRIGGER, which are only known after the fit."""
    base = 7.0                                   # 3 geometric: 1+2+4
    n = eff.get("n_taus", 3)
    sched = (sum(range(1, n + 1)) if eff.get("tau_schedule") == "harmonic"
             else sum(2 ** i for i in range(n)))
    f = (sched / base) * eff.get("walker_factor", 1)
    # replicates run at tau_max only: 1 cost unit each against the schedule's
    f += eff.get("n_replicates", 0) * eff.get("walker_factor", 1) / base
    if eff.get("population_check"):
        f += 2.0 * eff.get("walker_factor", 1) / base   # one rung at 2x walkers
    return float(f * eff.get("prod_gen_factor", 1))     # every rung runs longer


# How much a VMC block error understates the honest one. VMC's only correlation
# is Metropolis autocorrelation (1-2 sweeps), which ~60-sweep blocks capture:
# blocking curves are flat and seed scatter over block error is ~1.1-1.3. 1.5 is
# a conservative round number, unlike DMC_BLOCK_TRUST.
VMC_BLOCK_TRUST = 1.5


# How much a DMC block error understates the honest one. The estimator
# decorrelates in 20-60 generations against ~12.5-generation blocks, so blocks
# understate by ~sqrt(2 tau_int / b). Measured three ways: seed scatter (2.1-2.8),
# replicate pairs at one tau (1.9-2.3, immune to the tau model) and tau-fit
# residuals (2.3-2.5: understated errors inflate chi2_red by k^2, and rescaled
# by k the residuals are chi2_1). The tau fit's error is
# err_prop * max(k, sqrt(chi2_red)), which covers at the nominal rate on
# synthetic data where sqrt(chi2_red) alone covers 49% at 1 sigma. This is the
# fallback; a point's own measured k is used when larger (n_replicates,
# DMC_N_INDEP_TRIGGER).
DMC_BLOCK_TRUST = 2.4


# The same fallback for the pair-product step, per node treatment (PP_NODES):
# its blocks span more correlation times, so they understate less. Measured
# the same ways at ten production points (polarized HS and SS12, slab,
# balanced with and without equal spins; two seeds, eight replicates each):
# replicate scatter pools to 1.33 [1.22, 1.43] with 'kill' and 1.84 [1.72,
# 1.96] with 'image', tau-fit residuals to 1.27 and 1.73. The node weight
# correlates the walk more, though its block errors stay smaller. 'planar'
# takes image's value: the two differ only for near equal-spin pairs (< 0.01%
# of walker-steps in the gas). A larger measured k still wins.
DMC_PP_BLOCK_TRUST = dict(kill=1.5, planar=2.0, image=2.0)


# Replicate-measured block trust needs blocks long enough to see the
# autocorrelation; with one generation per block the block error collapses and
# k inflates (22 where production counts gave 3.1). Below this, the default.
DMC_MIN_GENS_PER_BLOCK = 10


# Below this n_indep_min (independent samples in the least-sampled rung) a
# point measures its own block_trust from replicates whatever its tier. k
# follows n_indep_min (rank correlation -0.70), not Z (-0.16): 0.9-2.6 at
# n_indep_min >= 12, 2.4-8.6 below 8. The trigger reads the series'
# correlation, not its mean, and moves only the error bar.
DMC_N_INDEP_TRIGGER = 10.0
