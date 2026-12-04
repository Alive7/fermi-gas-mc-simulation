"""The polarized p-wave gas in bulk: alpha = kF^3 v and Bertaina et al.'s
Eq. (6), the linear term plus the beyond-mean-field series in alpha.
"""

import numpy as np

from qmc.potentials import resolve_potential


def kF_from_alpha(alpha, v):
    """kF from alpha = kF^3 v. alpha carries the sign of v: the hard and soft
    spheres repel (v > 0), so they exist only at alpha > 0, and an attractive
    channel (v < 0) only at alpha < 0. A mismatch is refused here rather than
    surfacing later as a complex kF."""
    if alpha * v < 0:
        raise ValueError(f"alpha = kF^3 v = {alpha:.6g} has the wrong sign for this potential "
                         f"(v = {v:.6g}; the hard and soft spheres are repulsive, alpha > 0)")
    return (alpha / v) ** (1 / 3)


def delta_linear(alpha):
    """Effective-range-INDEPENDENT linear term of Eq. (6): Delta = 6*alpha/(5*pi)."""
    return 6 * alpha / (5 * np.pi)


def _signed_cbrt_power(x, p):
    """x^(p/3) on the real branch, sign(x)|x|^(p/3) for odd p; bit-identical to
    x ** (p/3) for x >= 0."""
    x = np.asarray(x, dtype=float) if np.ndim(x) else x
    return np.sign(x) * np.abs(x) ** (p / 3) if np.any(np.less(x, 0)) else x ** (p / 3)


def pwave_parameters(potential, Rs=1.0):
    """(v, R) of a same-spin channel: a preset name, K0 or dict as in
    resolve_potential, or any potential object with pwave_scattering_volume()
    and pwave_effective_range() (PoschlTellerPotential, ArgonnePotential), in
    that object's own length unit. Either sign; nothing is assumed from HS."""
    if hasattr(potential, "pwave_scattering_volume"):
        return potential.pwave_scattering_volume(), potential.pwave_effective_range()
    return resolve_potential(potential, Rs)[1:]


def delta_bmf(alpha, potential, Rs=1.0):
    """Beyond-mean-field prediction of the paper's Eq. (6) (Ding & Zhang):
        Delta = 6a/5pi - [9/(35 pi zeta) - (2066-312log2)/(1155 pi^2)] a^2,
    zeta = kF R. `potential` is anything pwave_parameters takes, so (v, R) are
    the channel's own, of either sign (alpha = kF^3 v < 0 for v < 0).

    The range term is evaluated as 9 v^(1/3) alpha^(5/3) / (35 pi R), equal to
    the literal alpha^2/zeta but finite at alpha = 0, with both roots on the
    real branch so that it is kF^5 v^2 / R for either sign of v."""
    v, R = pwave_parameters(potential, Rs)
    if np.any(np.asarray(alpha) * v < 0):
        raise ValueError(f"delta_bmf: alpha = kF^3 v must have the sign of v = {v:.6g}")
    coeff2 = (2066 - 312 * np.log(2)) / (1155 * np.pi**2)
    range_term = (9 * _signed_cbrt_power(v, 1) * _signed_cbrt_power(alpha, 5)
                  / (35 * np.pi * R))
    return 6 * alpha / (5 * np.pi) - range_term + coeff2 * alpha**2
