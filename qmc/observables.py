"""Observables beyond the energy: local values O(R) = (O Psi_T)(R)/Psi_T(R) per
configuration.

An observable is a function R (W, N, d) -> (W,) local values. Averaged over
|Psi_T|^2 (vmc_estimate) it is the variational estimate; over the DMC walkers
(qmc.points.walk_hooks' observable_fn) the mixed one; 2 mixed - VMC is the
extrapolated estimate, correct to first order in Psi_T - Phi_0.
"""

import numpy as np

from qmc.analysis import block_average
from qmc.system import channel_key


def exchange_sum(system, trial, channel, weight, r_cut, scale=1.0, chunk=1024):
    """sum over the channel's pairs (i, j) closer than r_cut of
    weight(r_ij) (P_ij - 1), divided by scale, with P_ij exchanging the two
    positions: its local value is Psi_T(R with r_i <-> r_j)/Psi_T(R) - 1
    (Trial.exchange_ratios), evaluated chunk pairs at a time."""
    ch = channel_key(channel)
    pi, pj = system.composition.pair_indices[ch]

    def local(R):
        R = np.asarray(R, dtype=float)
        out = np.zeros(R.shape[0])
        _, r = system.pair_geometry(R, ch)
        w, p = np.nonzero(r < r_cut)
        if not len(w):
            return out
        state = trial.evaluate(system, R)
        ratios = np.concatenate([
            trial.exchange_ratios(system, R, w[s], pi[p[s]], pj[p[s]], state=state)
            for s in (slice(a, a + chunk) for a in range(0, len(w), chunk))])
        np.add.at(out, w, weight(r[w, p]) * (ratios - 1.0))
        return out / scale

    return local


def vmc_estimate(vmc, fn, n_samples, every=3, n_blocks=20):
    """(mean, blocked error) of fn over |Psi_T|^2: n_samples local values in
    all, measured over vmc's chains every `every` sweeps; the blocks are of the
    chain-averaged series."""
    n = max(n_blocks, int(np.ceil(n_samples / vmc.n_chains)))
    series = []
    for _ in range(n):
        vmc.equilibrate(every)
        series.append(float(np.mean(fn(vmc.R))))
    m, e = block_average(np.array(series), n_blocks=n_blocks)
    return float(m), float(e)
