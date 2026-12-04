"""Low-energy two-body scattering: closed forms for the soft sphere and
numerical integration for any short-range potential (hbar = m = 1, relative
motion -u'' + V u = k^2 u).

The p-wave conventions follow Bertaina et al.: k^3 cot(delta_1) = -1/v - k^2/(2R),
with v the scattering volume and R the effective range.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import ive


# ---- The soft sphere: closed forms ---------------------------------------------
#
# V(r) = V0 for r<Rs, 0 otherwise.  K0^2 = m*V0*Rs^2/hbar^2 (paper's Appendix).
#
# v(K0) and R(K0) are derived here by exact p-wave phase-shift matching, not
# read off the paper's Eqs. A3-A4, and validated against its stated limits:
#   K0->infinity (HS):  v/Rs^3 -> 1/3,        R/Rs -> 5/18
#   K0->0 (weak):        v/Rs^3 -> K0^2/45,    R/Rs -> 7*K0^2/90
#
# CONVENTION: the effective-range term in the paper's Eq. (A2) is -1/(2R), not
# -(R/2). Using -(R/2) converges exactly to the reciprocal of the correct
# answer (18/5 instead of 5/18), consistent with the paper's warning that "some
# authors define the p-wave effective range as the inverse of R".


def _j1(x): return np.sin(x) / x**2 - np.cos(x) / x
def _n1(x): return -np.cos(x) / x**2 - np.sin(x) / x
def _j1_deriv(x): return np.cos(x) / x**2 - 2 * np.sin(x) / x**3 + np.sin(x) / x + np.cos(x) / x**2
def _n1_deriv(x): return np.sin(x) / x**2 + 2 * np.cos(x) / x**3 - np.cos(x) / x + np.sin(x) / x**2


def tan_delta1(k, K0, RS):
    """Exact p-wave phase shift (tangent) for the soft-sphere potential, via
    log-derivative matching at r=RS. Validated against independent ODE
    shooting to 6-8 significant figures at moderate k."""
    kappa = np.sqrt(K0**2 / RS**2 - k**2)
    x = kappa * RS
    N_RS = x * np.cosh(x) - np.sinh(x)
    u_in = N_RS / (kappa**2 * RS)
    Np_RS = kappa**2 * RS * np.sinh(x)
    u_in_prime = (Np_RS * RS - N_RS) / (kappa**2 * RS**2)
    beta = u_in_prime / u_in

    kr = k * RS
    A, B = RS * _j1(kr), RS * _n1(kr)
    Ap = _j1(kr) + RS * _j1_deriv(kr) * k
    Bp = _n1(kr) + RS * _n1_deriv(kr) * k
    return (Ap - beta * A) / (Bp - beta * B)


def v_exact(K0, RS=1.0):
    """Exact p-wave scattering volume: v/RS^3 = 1/3 - coth(K0)/K0 + 1/K0^2.

    The terms are O(1/K0^2) and cancel to v ~ K0^2/45, so precision drains as
    K0 -> 0 (~1e-6 relative at K0 = 0.01). The cancellation-free form, with
    x = K0 and rho_1 = i_2(x)/i_1(x) as in R_via_residual, is
    v/RS^3 = x rho_1 / (3 (3 + x rho_1)). It is not used because
    find_K0_for_v brackets from K0 = 1e-3, so any change here could move the
    presets' K0."""
    C0 = 1.0 / np.tanh(K0)
    return RS**3 * (1.0/3 - C0/K0 + 1.0/K0**2)


def R_via_residual(K0, RS=1.0, k_probe_frac=0.05, richardson=True):
    """p-wave effective range R of the soft sphere, accurate at every K0 > 0.

    K0 >= 1, where the presets SS12 and SS24 lie: the residual
    (k^3 cot delta_1 + 1/v)/k^2, with the exact v subtracted analytically
    (a direct fit loses R to cancellation), at k_probe = k_probe_frac/RS and
    k_probe/2, Richardson-extrapolated to k = 0. Within 3e-8 of the closed
    form below.

    K0 < 1: the probe must stay below K0/RS to keep kappa real, and the k^2
    term, a fraction k^2/7 of 1/v at weak coupling, shrinks with it until the
    residual is noise (3% off at K0 = 0.1). Here R is the order-k^2 matching
    in closed form. With x = K0 and rho_l = i_{l+1}(x)/i_l(x) (modified
    spherical Bessel functions),
        R/RS = 5 x^2 rho_1 / (18 [x + x^2 rho_1 - (5 rho_1 - 3 rho_2)/2]).
    Written in coth K0 the same R is a ratio of O(K0^8) and O(K0^6) built
    from O(1) terms. The ratios (rho_l = x/(2l+3 + x rho_{l+1}), from
    i_{l-1} - i_{l+1} = (2l+1) i_l/x) carry no such cancellation, so the
    formula holds to 1e-15 at any K0 and tends to 7 K0^2/90 (Born) and 5/18
    (HS)."""
    if K0 < 1.0:
        x = K0
        # i_l(x) is proportional to I_{l+1/2}(x); ive's common e^-x cancels in the ratios
        rho1, rho2 = ive(2.5, x) / ive(1.5, x), ive(3.5, x) / ive(2.5, x)
        return RS * 5 * x**2 * rho1 / (18 * (x + x**2 * rho1 - (5 * rho1 - 3 * rho2) / 2))
    v = v_exact(K0, RS)
    k_probe = k_probe_frac * min(1.0 / RS, K0 / RS)

    def residual_over_k2(k):
        y = k**3 / tan_delta1(k, K0, RS)
        return (y + 1.0 / v) / k**2

    r1 = residual_over_k2(k_probe)
    if not richardson:
        return -1.0 / (2 * r1)
    r2 = residual_over_k2(k_probe / 2)
    r_extrap = (4 * r2 - r1) / 3
    return -1.0 / (2 * r_extrap)


def find_K0_for_v(v_target, RS=1.0):
    """Invert v(K0)=v_target (e.g. for the paper's SS12, SS24 potentials)."""
    f = lambda K0: v_exact(K0, RS) - v_target
    return brentq(f, 1e-3, 1e4)


def soft_sphere_s_wave(K0, RS=1.0):
    """s-wave scattering length and effective range of the soft sphere, the
    paper's Eqs. (A5)-(A6) with C0 = coth K0:
        a_s = RS (1 - 1/(C0 K0)),
        r_s = RS [1 - 1/(3 (1 - 1/(C0 K0))^2) + 1/(K0^2 (1 - 1/(C0 K0)))].
    Checked against direct integration of the zero-energy equation
    (s_wave_scattering, below) at K0 = 0.5-4 to 1e-8. HS limit: a_s = RS,
    r_s = 2 RS/3; r_s changes sign near K0 = 1.5 (SS24) and diverges to -inf as
    K0 -> 0. These are what the balanced gas sees between opposite spins."""
    K0 = np.asarray(K0, dtype=float)
    x = 1.0 - np.tanh(K0) / K0
    return RS * x, RS * (1.0 - 1.0 / (3.0 * x**2) + 1.0 / (K0**2 * x))


# ---- Any short-range potential: numerical integration --------------------------

def s_wave_scattering(V, r_max, r_scale):
    """(a, r_e) of a short-range potential V(r) (hbar = m = 1), from the
    zero-energy l = 0 solution u'' = V u with u(0) = 0, u'(0) = 1.

    Beyond the range u = C (r - a), so a = r - u/u' at r_max. The effective range
    is the zero-energy integral r_e = 2 int_0^inf [(1 - r/a)^2 - ubar^2] dr with
    ubar the solution normalized to 1 - r/a outside, which is exact and needs no
    small-k fit. Both stay finite through unitarity, where C -> 0: everything is
    written through A0 = u - r u' = -C a. r_max must lie well outside the range
    (V(r_max) negligible); r_scale (the range) sets the step.
    """
    def f0(r, y):
        return [y[1], V(r) * y[0]]
    s = solve_ivp(f0, (0.0, r_max), [0.0, 1.0], method="DOP853", rtol=1e-12, atol=1e-14,
                  max_step=0.05 * r_scale)
    u, up = s.y[0, -1], s.y[1, -1]
    A0 = u - up * r_max
    a = np.inf if up == 0 else -A0 / up

    def f1(r, y):
        ub, lin = y[0] / A0, 1.0 + r * up / A0
        return [y[1], V(r) * y[0], lin * lin - ub * ub]
    s2 = solve_ivp(f1, (0.0, r_max), [0.0, 1.0, 0.0], method="DOP853", rtol=1e-12,
                   atol=1e-14, max_step=0.05 * r_scale)
    return float(a), float(2.0 * s2.y[2, -1])


def p_wave_scattering_volume(V, r_max, r_scale):
    """p-wave scattering volume v of V(r), in this module's convention: the
    zero-energy pair function heals as f = 1 - 3v/r^3 (v > 0 for the
    repulsive spheres). From u'' = (V + 2/r^2) u, u ~ r^2 at the origin and
    u = A r^2 + B/r outside, so v = -B/(3A). This is what a same-spin channel
    sees if the same potential acts there."""
    r0 = 1e-6 * r_scale
    s = solve_ivp(lambda r, y: [y[1], (V(r) + 2.0 / r**2) * y[0]], (r0, r_max),
                  [r0**2, 2 * r0], method="DOP853", rtol=1e-12, atol=1e-16,
                  max_step=0.05 * r_scale)
    u, up = s.y[0, -1], s.y[1, -1]
    A = (u + r_max * up) / (3 * r_max**2)
    B = r_max * (u - A * r_max**2)
    return float(-B / (3 * A))


def p_wave_phase_shift(V, q, r_max, r_scale):
    """p-wave phase shift delta_1 of V(r) at relative wavevector q (energy q^2,
    hbar = m = 1), in the convention where tan delta_1 -> -v q^3 as q -> 0 with
    p_wave_scattering_volume's v. u'/u at r_max (past the range of V) is matched
    to the free Riccati-Bessel pair x j1(x) = sin x/x - cos x,
    x y1(x) = -cos x/x - sin x."""
    r0 = 1e-6 * r_scale
    s = solve_ivp(lambda r, y: [y[1], (V(r) + 2.0 / r**2 - q * q) * y[0]], (r0, r_max),
                  [r0**2, 2 * r0], method="DOP853", rtol=1e-11, atol=1e-14,
                  max_step=0.05 * r_scale)
    lr = s.y[1, -1] / s.y[0, -1]
    x = q * r_max
    F, G = np.sin(x) / x - np.cos(x), -np.cos(x) / x - np.sin(x)
    Fp = q * (np.cos(x) / x - np.sin(x) / x**2 + np.sin(x))
    Gp = q * (np.sin(x) / x + np.cos(x) / x**2 - np.cos(x))
    return float(np.arctan((Fp - lr * F) / (Gp - lr * G)))


def p_wave_effective_range(V, r_max, r_scale):
    """(v, R) of V(r), the p-wave scattering volume and effective range in the
    convention above and of delta_bmf,
        k^3 cot delta_1 = -1/v - k^2/(2R) + O(k^4)      (HS: v = Rs^3/3, R = 5Rs/18),
    for either sign of the interaction (a weak attractive well has v < 0 and
    R < 0).

    Exact rather than fitted: the regular solution at energy k^2 is expanded as
    u = u0 + k^2 u1, with u0'' = (V + 2/r^2) u0 and u1'' = (V + 2/r^2) u1 - u0,
    and matched at r_max (past the range of V) to the free solution's expansion,
        N [r^2 + T0/r + k^2 (-r^4/10 + T0 r/2 + T1/r)] + k^2 N1 (r^2 + T0/r),
    which gives T0 = -3v and T1 = 3v^2/(2R). (A finite-k fit of tan delta_1
    loses digits for weak potentials, where 1/v dwarfs the k^2 term.) Checked
    against the square step and well to 1e-10. Returns R = inf where T1 = 0."""
    r0 = 1e-6 * r_scale

    def f(r, y):
        w = V(r) + 2.0 / r**2
        return [y[1], w * y[0], y[3], w * y[2] - y[0]]
    s = solve_ivp(f, (r0, r_max), [r0**2, 2 * r0, 0.0, 0.0], method="DOP853", rtol=1e-12,
                  atol=1e-16, max_step=0.05 * r_scale)
    u0, u0p, u1, u1p = s.y[:, -1]
    r = r_max
    A = (u0 + r * u0p) / (3 * r**2)
    T0 = r * (u0 - A * r**2) / A
    # u1/A = -r^4/10 + T0 r/2 + T1/r + (N1/N)(r^2 + T0/r), and its derivative
    rhs = [u1 / A - (-r**4 / 10 + T0 * r / 2), u1p / A - (-2 * r**3 / 5 + T0 / 2)]
    T1 = np.linalg.solve([[1 / r, r**2 + T0 / r], [-1 / r**2, 2 * r - T0 / r**2]], rhs)[0]
    v = -T0 / 3
    return float(v), (float(3 * v**2 / (2 * T1)) if T1 != 0 else np.inf)
