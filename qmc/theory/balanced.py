"""The balanced spin-1/2 gas: Wellenhofer et al.'s hard-sphere series, the
dilute expansion by channel from each channel's effective-range parameters,
and the unitary energy at finite range.
"""

import numpy as np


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
    """Each channel's parameters (units of kF) for the balanced hard-sphere gas:
    a = Rs, r_e = 2 Rs/3 and v = Rs^3/3 wherever the sphere acts. The up-down
    sphere acts in every partial wave in both configurations, so
    kF3_v_opp = (kF Rs)^3/3 always; kF3_v_same is the same with the
    intraspecies interaction and 0 without."""
    x = np.asarray(kFas, dtype=float)
    v = x**3 / 3
    return dict(kF_a=x, kF_re=2 * x / 3, kF3_v_same=v if include_same_species else 0 * v,
                kF3_v_opp=v)


# Unitarity at N = 66 with optimized Jastrow-BCS nodes, Forbes, Gandolfi &
# Gezerlis, PRA 86, 053603 (2012), Poschl-Teller fit: xi_66 = 0.3898(4) +
# zeta kF r_e, zeta(66) ~ 0.12-0.14 (thermodynamic limit: 0.3897(4) + 0.127(4) kF r_e).
def xi_unitary_fgg12(kF_re, zeta=0.127):
    return 0.3898 + zeta * np.asarray(kF_re, dtype=float)
