"""The polarized gas in a periodic slab of height Lz: the mean-field and
effective-range correction and the second-order beyond-mean-field term, at any
number of kz bands, and the density of the filled bands.
"""

import numpy as np

from qmc.theory.polarized import pwave_parameters


def eps_mf_range_q2d(kF, Lz, potential, Rs=1.0):
    """
    Mean-field plus effective-range interaction correction (the confined
    counterpart of delta_bmf, compared directly with Delta), at any band
    count. Only the linear term is complete: the alpha^2 coefficient is the
    range piece alone (the rest is known only for n0 = 0, eps_bmf2_q2d,
    and is positive).

    With gamma=kF*Lz/(2*pi), n0=floor(gamma), alpha=kF^3*v, zeta=kF*R (v,R
    the p-wave scattering volume/effective range of `potential` at this Rs):

        P = 1 - n0/(15*gamma^4) * (n0+1)(3n0^2+3n0-1)
        Q = 1 - n0/(3*gamma^2) * (n0+1)
        Csum = 1 - n0/(21*gamma^6) * (n0+1)(3n0^4+6n0^3-3n0+1)
        Wfac = 1 - (3n0^2+3n0-1)/(5*gamma^2)
        X = P^2/8 + Q*Csum/6 + (2Q-P)^2/8 + n0^2(n0+1)^2/(9*gamma^4) * Wfac^2

        eps_mf_range = (g+1) * (2n0+1)/gamma * 3/(8*pi) * [P*alpha - X/(2*zeta*Q)*alpha^2]

    with g=1 (spin multiplicity for this polarized gas), so (g+1)=2. P, Q and
    Csum are the band sums of fourth, second and sixth powers (Q is the
    bracket of _rho_at).
    """
    c = theory_coefficients_q2d(kF, Lz, potential, Rs)
    return c['c1'] * c['alpha'] + c['c2_range'] * c['alpha']**2


ZETA3 = 1.2020569031595943  # Apery's constant, zeta(3)


def eps_bmf2_q2d(kF, Lz, potential, Rs=1.0):
    """
    Full second-order interaction correction for the periodic slab, derived
    for alpha << gamma < 1 (a single kz band). With gamma = kF*Lz/(2*pi),
    alpha = kF^3*v, zeta = kF*R:

        eps = 2*[ 3/(8*pi) * alpha/gamma
                  - 9*zeta(3)/(2*(2*pi)^4) * alpha^2/gamma^4
                  + 1/(2*pi)^2 * ( (187 - 120*ln2 + 120*ln(2*pi*gamma))/128
                                   - 5*pi/16 * gamma/zeta ) * alpha^2/gamma^2 ]

    At n0 = 0, eps_mf_range_q2d reduces exactly to the first and last terms
    (X = 5/12), which pins the transcription; the zeta(3) and log terms are the
    genuinely new second-order pieces. Validity is deliberately not enforced:
    where the curve peels away past gamma ~ 1 shows how far the single-band
    expansion carries.
    """
    c = theory_coefficients_q2d(kF, Lz, potential, Rs)
    return (c['c1_single_band'] * c['alpha']
            + (c['c2_range_single_band'] + c['c2_apery'] + c['c2_log']) * c['alpha']**2)


def theory_coefficients_q2d(kF, Lz, potential, Rs=1.0):
    """Coefficients of the interaction correction GATHERED BY POWERS OF alpha,

        Delta = c1*alpha + c2*alpha^2 + O(alpha^3),

    the one implementation of both closed-form curves. alpha counts
    interaction vertices; the range stays INSIDE the coefficients, so c2
    carries 1/zeta and is not of order one (c2/c1 ~ -2 for gamma >~ 0.3, -23
    at gamma = 0.11 where the 1/gamma^4 term takes over).

    c1 and c2_range carry general n0; c2_apery and c2_log are the n0 = 0
    expressions only, so above gamma = 1 `c2` is a single-band continuation
    (theory_bands_q2d accounts for that). (v, R) come from
    pwave_parameters, so any potential object works.
    """
    v, R = pwave_parameters(potential, Rs)
    alpha = kF**3 * v
    zeta = kF * R
    gamma = kF * Lz / (2 * np.pi)
    n0 = int(np.floor(gamma))

    def _band_pieces(n):
        P = 1 - (n/(15*gamma**4))*(n+1)*(3*n**2+3*n-1)
        Q = 1 - (n/(3*gamma**2))*(n+1)
        C = 1 - (n/(21*gamma**6))*(n+1)*(3*n**4+6*n**3-3*n+1)
        W = 1 - (3*n**2+3*n-1)/(5*gamma**2)
        X = P**2/8 + Q*C/6 + (2*Q-P)**2/8 + (n**2*(n+1)**2/(9*gamma**4))*W**2
        pre = 2 * (2*n+1)/gamma * 3/(8*np.pi)
        return pre * P, -pre * X/(2*zeta*Q)

    c1, c2_range = _band_pieces(n0)
    c1_sb, c2_range_sb = _band_pieces(0)
    c2_apery = -2 * 9*ZETA3/(2*(2*np.pi)**4) / gamma**4
    c2_log = (2/(2*np.pi)**2
              * ((187 - 120*np.log(2) + 120*np.log(2*np.pi*gamma))/128) / gamma**2)
    return dict(alpha=alpha, gamma=gamma, zeta=zeta, n0=n0,
                c1=c1, c2_range=c2_range, c2_apery=c2_apery, c2_log=c2_log,
                c2=c2_range + c2_apery + c2_log,
                c1_single_band=c1_sb, c2_range_single_band=c2_range_sb)


def theory_bands_q2d(kF, Lz, potential, Rs=1.0):
    """EFT truncation uncertainties for the slab's two theory curves, in the
    gathered-alpha counting of theory_coefficients_q2d.

    eps_bmf2_q2d, complete through alpha^2: the first omitted order,
    sigma = alpha^3 max(|c1|, |c2|) (Furnstahl, Klco, Phillips & Wesolowski,
    PRC 92, 024005 (2015)).

    eps_mf_range_q2d is NOT order-complete, so its error is the rest of c2:
    below gamma = 1 that is known exactly (the Apery and log terms, the gap to
    eps_bmf2); above, the curve is taken as complete at O(alpha),
    sigma = alpha^2 |c1|.

    `domain` is separate: above gamma = 1 the single-band derivation does not
    apply at all, estimated by how far the band structure moves the part known
    at general n0. A broken assumption, not a truncation, so it is drawn as its
    own hatched band, never added to sigma_bmf2.
    """
    c = theory_coefficients_q2d(kF, Lz, potential, Rs)
    a, g = c['alpha'], c['gamma']

    mf_range = c['c1']*a + c['c2_range']*a**2
    bmf2 = (c['c1_single_band']*a
            + (c['c2_range_single_band'] + c['c2_apery'] + c['c2_log'])*a**2)

    sigma_bmf2 = a**3 * max(abs(c['c1']), abs(c['c2']))
    sigma_mf_range = (a**2 * abs(c['c2_apery'] + c['c2_log']) if g < 1.0
                      else a**2 * abs(c['c1']))
    domain = (0.0 if g < 1.0 else
              abs(mf_range - (c['c1_single_band']*a
                              + c['c2_range_single_band']*a**2)))
    return dict(mf_range=mf_range, sigma_mf_range=sigma_mf_range,
                bmf2=bmf2, sigma_bmf2=sigma_bmf2, domain=domain,
                c1=c['c1'], c2=c['c2'], gamma=g, alpha=a)


def _rho_at(K, Lz):
    """3D density from filling the periodic-z bands (kz = 2 pi n/Lz) up to
    threshold K: the density choose_N_q2d builds the box at (DENSITY in the
    qmc_polarized_quasi2d_fermi_gas docstring). The bulk kF^3/(6 pi^2) is its
    Lz -> infinity limit.
    """
    n0 = int(np.floor(K * Lz / (2 * np.pi)))
    return (K**2 / (4 * np.pi * Lz)) * (2 * n0 + 1) * (
        1 - (2 * np.pi / (K * Lz)) ** 2 * (n0 / 3) * (n0 + 1))
