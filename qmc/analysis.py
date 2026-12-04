"""Error analysis of Monte Carlo series: block averages, the DMC ratio
estimator's blocked and autocorrelation errors, the tau-fit error inflation and
the SR convergence trend.
"""

import numpy as np


def _resolve_n_blocks(n_samples, n_blocks, what):
    """Clamp the block count to the data actually available.

    With fewer samples than blocks the block reshape would be empty and the
    error bar a silent NaN, which the 1/err-weighted tau fit then turns into an
    opaque SVD failure. Clamping keeps short runs usable, and too little data
    raises an error naming the parameter to raise."""
    if n_samples < 2:
        raise ValueError(
            f"{what}: need at least 2 samples to estimate an error bar, got "
            f"{n_samples}. Raise the number of production generations/sweeps.")
    return max(2, min(int(n_blocks), int(n_samples)))


def block_average(samples, n_blocks=25):
    samples = np.asarray(samples)
    n_blocks = _resolve_n_blocks(len(samples), n_blocks, "block_average")
    n = len(samples) - (len(samples) % n_blocks)
    blocks = samples[:n].reshape(n_blocks, -1).mean(axis=1)
    return blocks.mean(), blocks.std(ddof=1) / np.sqrt(n_blocks)


def blocked_ratio_error(gen_wE, gen_w, n_blocks=20):
    n_blocks = _resolve_n_blocks(len(gen_wE), n_blocks, "blocked_ratio_error")
    n = len(gen_wE) - (len(gen_wE) % n_blocks)
    wE_blocks = gen_wE[:n].reshape(n_blocks, -1).sum(axis=1)
    w_blocks = gen_w[:n].reshape(n_blocks, -1).sum(axis=1)
    ratios = wE_blocks / w_blocks
    return ratios.mean(), ratios.std(ddof=1) / np.sqrt(n_blocks)


def autocorr_ratio_error(gen_wE, gen_w, c_window=5.0):
    """Error of the DMC ratio estimator sum(wE)/sum(w) from the MEASURED
    autocorrelation of its own per-generation series.

    Var(mean) = sigma^2 * 2 tau_int / M with tau_int = 1/2 + sum_k rho_k in
    generations. Blocking agrees only when a block is long against tau_int;
    DMC blocks span ~12.5 generations against tau_int of 20-60, so they
    understate by ~sqrt(2 tau_int / b) = 2-3 (what DMC_BLOCK_TRUST repairs).

    The series is the delta-method linearization of the ratio estimator,
    r_g = (wE_g - R w_g) / mean(w). tau_int is summed under Sokal's
    self-consistent window (first lag k >= c_window * tau_int(k)), which biases
    it low, and it needs M >> tau_int; it is recorded as a diagnostic, while
    the replicate-measured block trust sets the error bar.

    Returns (ratio, err, tau_int, window)."""
    wE, w = np.asarray(gen_wE, float), np.asarray(gen_w, float)
    M = len(wE)
    if M < 8 or w.sum() <= 0:
        return float(wE.sum() / w.sum()) if w.sum() else np.nan, np.nan, np.nan, 0
    R = wE.sum() / w.sum()
    r = (wE - R * w) / w.mean()
    r = r - r.mean()
    var = float(np.mean(r * r))
    if var <= 0:
        return float(R), 0.0, 0.5, 0
    tau, window = 0.5, M // 4
    for k in range(1, M // 4):
        tau += float(np.mean(r[:-k] * r[k:])) / var
        if k >= c_window * tau:
            window = k
            break
    tau = max(tau, 0.5)
    return float(R), float(np.sqrt(var * 2 * tau / M)), float(tau), int(window)


def _inflate_tau_fit_error(err_prop, chi2_red, block_trust):
    """(err_dmc, calibrated chi2_red): err_prop * max(block_trust,
    sqrt(chi2_red)), one-sided, and chi2_red / block_trust^2. The raw chi2_red
    comes from understated block errors, so its expectation is block_trust^2;
    judge fit quality on the calibrated one. Separate from the fit so a
    block_trust measured afterwards can be applied without rerunning."""
    err = err_prop * max(block_trust, np.sqrt(chi2_red if chi2_red else 0.0))
    return err, (None if chi2_red is None else chi2_red / block_trust**2)


def sr_tail_trend(E_mean, E_err, tail_frac=0.5):
    """Is SR still going downhill where its parameters are averaged? Weighted
    linear fit of the per-iteration energies over the last tail_frac of the
    trajectory; returns (change across the tail, its error, z = change/error).
    z well below zero means the tail average was taken mid-descent."""
    E = np.asarray(E_mean, dtype=float)
    err = np.asarray(E_err, dtype=float)
    n0 = int(round(len(E) * (1.0 - tail_frac)))
    E, err = E[n0:], err[n0:]
    if len(E) < 3 or np.any(err <= 0):
        return np.nan, np.nan, np.nan
    x = np.arange(len(E), dtype=float)
    coeffs, cov = np.polyfit(x, E, 1, w=1.0 / err, cov="unscaled")
    span = x[-1] - x[0]
    change, change_err = coeffs[0] * span, np.sqrt(cov[0, 0]) * span
    return float(change), float(change_err), float(change / change_err)
