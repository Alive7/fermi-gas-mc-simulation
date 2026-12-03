"""Quantum Monte Carlo for the polarized p-wave Fermi gas, and the shared engine.

Reproduces Bertaina, Tarallo & Pilati, Phys. Rev. A 107, 053305 (2023): a
Slater-Jastrow trial function, VMC, stochastic-reconfiguration optimization of
the Jastrow healing length, and fixed-node DMC extrapolated to tau -> 0, for
hard and soft spheres (HS / SS12 / SS24 / any K0) at any alpha = kF^3 v.

The balanced and quasi-2D modules are built on the machinery here: the DMC
point with its error-bar and effort policy (SECTION 9), the parallel sweep
runner (SECTION 10), the Jastrow-BCS engine for attractive interactions
(SECTION 11), the Argonne potentials (SECTION 12) and the pair-product
propagator (SECTION 13). docs/qmc_pwave_summary.tex explains the methods.

UNITS: hbar = m = 1. Delta = (E - T0(N)) / (N E_F), T0 the free kinetic energy
of the occupied orbitals.

QUICK START
    from qmc_polarized_fermi_gas import run_vmc, run_dmc, sweep_and_compare, plot_figure1

    result = run_vmc('HS', alpha=0.3)     # VMC; SR-optimizes Rbar
    result = run_dmc('SS12', alpha=0.3)   # VMC + fixed-node DMC, tau -> 0

    df = sweep_and_compare(alphas=[0.1, 0.5, 1.0, 2.0, 4.0],
                            potentials=['HS', 'SS12', 'SS24'],
                            methods=['vmc'])     # add 'dmc'
    plot_figure1(df, save_path='figure1.png')
    df = load_results('qmc_sweep_results.json')  # reload without recomputing

N is auto-selected per (alpha, potential) by choose_N, growing only as needed
to keep the box larger than the interaction range. run_dmc_population_check and
run_dmc_finite_size_check compare two populations or two system sizes.

LIMITATIONS
- DMC moves all particles at once (required for branching), so the
  determinant is rebuilt every step: O(N^3) per walker step.
- No twist averaging, released-node correction or effective-mass calculation.
"""

import numpy as np
import pandas as pd
import json
import os
import sys
import time
from functools import lru_cache
from itertools import product, islice
from scipy.optimize import brentq, minimize_scalar, fsolve, root
from scipy.integrate import quad, solve_ivp
from scipy.special import digamma, ive
from scipy.linalg import eigh_tridiagonal

DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(DIR, "data")    # published reference data (the papers' .dat files)

# ################################################################################
# SECTION 1: Orbital basis (real plane waves filling closed PBC shells)
# ################################################################################

def closed_shell_kvectors(N_target, n_max_range=6):
    """Integer wavevector triplets (nx,ny,nz) filling closed shells up to N_target.
    Valid N_target (the paper's 'magic numbers'): 1,7,19,27,33,57,81,93,123,171,..."""
    rng = range(-n_max_range, n_max_range + 1)
    vecs = [(nx, ny, nz) for nx, ny, nz in product(rng, rng, rng)]
    vecs.sort(key=lambda v: v[0]**2 + v[1]**2 + v[2]**2)

    shells = {}
    for v in vecs:
        m2 = v[0]**2 + v[1]**2 + v[2]**2
        shells.setdefault(m2, []).append(v)
    shells = sorted(shells.items())

    chosen, cum = [], 0
    for m2, vs in shells:
        cum += len(vs)
        chosen.extend(vs)
        if cum == N_target:
            return chosen
    raise ValueError(f"N={N_target} is not a closed shell (try one of the magic "
                      f"numbers 1,7,19,27,33,57,81,93,123,171,...)")


def real_orbital_set(N_target):
    """N_target real orbitals: k=0 -> constant; each +/-k pair -> cos(k.r), sin(k.r)."""
    ivecs = closed_shell_kvectors(N_target)
    seen = set()
    orbitals = []
    for v in ivecs:
        if v == (0, 0, 0):
            orbitals.append((np.array(v, dtype=float), '1'))
            continue
        if v in seen or tuple(-c for c in v) in seen:
            continue
        seen.add(v)
        orbitals.append((np.array(v, dtype=float), 'c'))
        orbitals.append((np.array(v, dtype=float), 's'))
    assert len(orbitals) == N_target
    return orbitals


class OrbitalBasis:
    """The N real plane-wave orbitals, with gradients and Laplacians.

    K_fermi = sqrt(max ksq) is this shell's own Fermi wave vector (the paper's
    k_F^N), a diagnostic only: normalization uses the density-defined kF, since
    K_fermi jumps by a few percent from shell to shell and would put
    shell-counting noise into E/(N E_F).

    kvecs lists each +/-k pair twice (cos and sin partners), so sum(kvecs) != 0;
    anything summing momenta needs closed_shell_kvectors' labels.
    """

    def __init__(self, N, L):
        self.N, self.L = N, L
        orb = real_orbital_set(N)
        self.ivecs = np.array([o[0] for o in orb])
        self.kinds = [o[1] for o in orb]
        self.kvecs = 2 * np.pi / L * self.ivecs
        self.ksq = np.sum(self.kvecs**2, axis=1)
        self.K_fermi = np.sqrt(np.max(self.ksq))
        self._is_c = np.array([k == 'c' for k in self.kinds])
        self._is_s = np.array([k == 's' for k in self.kinds])
        self._is_1 = np.array([k == '1' for k in self.kinds])

    def eval(self, r):
        """phi (N,), grad phi (N,3), lap phi (N,) at a single-particle position r."""
        kdotr = self.kvecs @ r
        c, s = np.cos(kdotr), np.sin(kdotr)
        phi = np.empty(self.N)
        gphi = np.empty((self.N, 3))
        phi[self._is_c] = c[self._is_c]
        phi[self._is_s] = s[self._is_s]
        phi[self._is_1] = 1.0
        gphi[self._is_c] = (-s[self._is_c])[:, None] * self.kvecs[self._is_c]
        gphi[self._is_s] = (c[self._is_s])[:, None] * self.kvecs[self._is_s]
        gphi[self._is_1] = 0.0
        lphi = -self.ksq * phi
        return phi, gphi, lphi

    def eval_all_particles_full(self, R):
        """Batched (Phi, gradPhi, lapPhi) for particle positions R (shape (Np,3)):
        Phi[p,j], gradPhi[p,j,:], lapPhi[p,j] equal eval(R[p]) for orbital j,
        computed with one (Np, N_orbitals) matmul instead of Np small ones."""
        Np = R.shape[0]
        KdotR = R @ self.kvecs.T  # (Np, N) -- single BLAS matmul
        C, S = np.cos(KdotR), np.sin(KdotR)

        Phi = np.empty((Np, self.N))
        Phi[:, self._is_c] = C[:, self._is_c]
        Phi[:, self._is_s] = S[:, self._is_s]
        Phi[:, self._is_1] = 1.0

        gPhi = np.empty((Np, self.N, 3))
        gPhi[:, self._is_c, :] = -S[:, self._is_c, None] * self.kvecs[self._is_c]
        gPhi[:, self._is_s, :] = C[:, self._is_s, None] * self.kvecs[self._is_s]
        gPhi[:, self._is_1, :] = 0.0

        lPhi = -self.ksq[None, :] * Phi
        return Phi, gPhi, lPhi

    def eval_all_particles(self, R):
        Phi, _, _ = self.eval_all_particles_full(R)
        return Phi


def min_image(dr, L):
    return dr - L * np.rint(dr / L)


def update_inverse(Phi_inv, phi_new, i, ratio):
    """O(N^2) rank-1 update of the Slater inverse after accepting a single-particle
    move (VMC only -- DMC moves all particles at once, so this doesn't apply there)."""
    tmp = phi_new @ Phi_inv
    Phi_inv_new = Phi_inv - np.outer(Phi_inv[:, i], tmp) / ratio
    Phi_inv_new[:, i] = Phi_inv[:, i] / ratio
    return Phi_inv_new


# ################################################################################
# SECTION 2: Hard-sphere Jastrow (f=0 for r<Rs, exact since Psi_T=0 there)
# ################################################################################

class HardSphereJastrow:
    """
    f(r) = 0                       r <= Rs
    f(r) = (b/r) sin[k(r - Rs)]    Rs < r < Rbar
    f(r) = 1                       r >= Rbar
    k solved from tan[k(Rbar-Rs)] = k*Rbar (from f(Rbar)=1, f'(Rbar)=0).
    """

    def __init__(self, Rs, Rbar):
        assert Rbar > Rs
        self.Rs, self.Rbar = Rs, Rbar
        d = Rbar - Rs
        g = lambda k: np.tan(k * d) - k * Rbar
        kmax = 0.5 * np.pi / d
        self.k = brentq(g, 1e-8 * kmax, kmax * (1 - 1e-8))
        self.b = Rbar / np.sin(self.k * d)

    def f_and_derivs(self, r):
        Rs, Rbar, k, b = self.Rs, self.Rbar, self.k, self.b
        if r <= Rs:
            return 0.0, 0.0, 0.0
        if r >= Rbar:
            return 1.0, 0.0, 0.0
        x = k * (r - Rs)
        s, c = np.sin(x), np.cos(x)
        f = b * s / r
        fp = b * (k * c / r - s / r**2)
        fpp = b * (-k**2 * s / r - 2 * k * c / r**2 + 2 * s / r**3)
        return f, fp, fpp

    def u_and_derivs(self, r):
        f, fp, fpp = self.f_and_derivs(r)
        up = fp / f
        upp = fpp / f - up**2
        return np.log(f), up, upp

    def f_array(self, r):
        """Vectorized f(r) for an array of distances (needed for SR's O(R))."""
        Rs, Rbar, k, b = self.Rs, self.Rbar, self.k, self.b
        f = np.ones_like(r)
        inside = (r > Rs) & (r < Rbar)
        x = k * (r[inside] - Rs)
        f[inside] = b * np.sin(x) / r[inside]
        f[r <= Rs] = 1e-300  # never actually sampled (hard core), guard only
        return f


# ################################################################################
# SECTION 3: p-wave scattering theory for the soft-sphere potential
# ################################################################################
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
    (s_wave_scattering, SECTION 11) at K0 = 0.5-4 to 1e-8. HS limit: a_s = RS,
    r_s = 2 RS/3; r_s changes sign near K0 = 1.5 (SS24) and diverges to -inf as
    K0 -> 0. These are what the balanced gas sees between opposite spins."""
    K0 = np.asarray(K0, dtype=float)
    x = 1.0 - np.tanh(K0) / K0
    return RS * x, RS * (1.0 - 1.0 / (3.0 * x**2) + 1.0 / (K0**2 * x))


def _build_potential_presets(RS=1.0):
    presets = {
        "HS":   dict(K0=None, v=RS**3 / 3, R=5 * RS / 18),
    }
    for name, v_frac in [("SS12", RS**3 / 12), ("SS24", RS**3 / 24)]:
        K0 = find_K0_for_v(v_frac, RS)
        presets[name] = dict(K0=K0, v=v_frac, R=R_via_residual(K0, RS))
    return presets


POTENTIAL_PRESETS = _build_potential_presets(RS=1.0)  # HS, SS12, SS24 at Rs=1


@lru_cache(maxsize=None)
def _soft_sphere_by_name(name, Rs):
    """'SS<n>', the paper's naming of SS12 and SS24 for any n > 3: the soft
    sphere with v = Rs^3/n. Returns (K0, v, R)."""
    import re
    m = re.fullmatch(r"SS(\d+(?:\.\d+)?)", name)
    if not m or float(m.group(1)) <= 3:
        raise ValueError(f"resolve_potential: unknown potential {name!r}; use 'HS', 'SS<n>' "
                         f"(the soft sphere with v = Rs^3/n, n > 3), a dict with 'K0', or a bare K0")
    v = Rs**3 / float(m.group(1))
    K0 = find_K0_for_v(v, Rs)
    return K0, v, R_via_residual(K0, Rs)


def resolve_potential(potential, Rs=1.0):
    """Accepts a preset name ('HS','SS12','SS24'), any 'SS<n>' (v = Rs^3/n),
    a dict {'K0':...,'v':...}, or a bare K0 value (float) -- returns (K0, v, R)."""
    if isinstance(potential, str):
        presets = POTENTIAL_PRESETS if Rs == 1.0 else _build_potential_presets(Rs)
        if potential not in presets:
            return _soft_sphere_by_name(potential, float(Rs))
        p = presets[potential]
        return p["K0"], p["v"], p["R"]
    elif isinstance(potential, dict):
        K0 = potential["K0"]
        v = potential.get("v", v_exact(K0, Rs) if K0 is not None else Rs**3/3)
        R = potential.get("R", R_via_residual(K0, Rs) if K0 is not None else 5*Rs/18)
        return K0, v, R
    elif potential is None or isinstance(potential, (int, float, np.floating, np.integer)):
        # A bare K0: the soft-sphere strength, with v and R derived exactly
        # from it. None means the hard-sphere limit K0 -> infinity, matching
        # the dict branch's K0=None convention and the presets' HS entry.
        if potential is None:
            return None, Rs**3 / 3, 5 * Rs / 18
        K0 = float(potential)
        if K0 <= 0:
            raise ValueError(f"resolve_potential: bare K0 must be positive, got {K0}")
        return K0, v_exact(K0, Rs), R_via_residual(K0, Rs)
    raise TypeError(
        f"resolve_potential: expected a preset name ({', '.join(POTENTIAL_PRESETS)}), "
        f"a dict with a 'K0' key, a bare K0 float, or None for the hard-sphere "
        f"limit -- got {type(potential).__name__}: {potential!r}")


def kF_from_alpha(alpha, v):
    """kF from alpha = kF^3 v. alpha carries the sign of v: the hard and soft
    spheres repel (v > 0), so they exist only at alpha > 0, and an attractive
    channel (v < 0) only at alpha < 0. A mismatch is refused here rather than
    surfacing later as a complex kF."""
    if alpha * v < 0:
        raise ValueError(f"alpha = kF^3 v = {alpha:.6g} has the wrong sign for this potential "
                         f"(v = {v:.6g}; the hard and soft spheres are repulsive, alpha > 0)")
    return (alpha / v) ** (1 / 3)


# ################################################################################
# SECTION 3B: Dynamic system-size selection (box-safety-based N)
# ################################################################################
#
# Rbar (the Jastrow healing length) must satisfy Rs < Rbar < L/2: it has to heal
# to 1 strictly inside the box, and L/2 is the minimum-image cutoff. At fixed N,
# L shrinks as alpha grows, and shrinks further for softer potentials, which
# need a larger kF than HS to reach the same alpha = kF^3*v. Past some alpha the
# clip window in sr_optimize_Rbar inverts and Rbar <= Rs, failing the Jastrow
# constructors' `assert Rbar > Rs`.
#
# So N must grow with alpha. L/2 = 0.5*(6*pi^2*N/kF^3)^(1/3), so requiring
# L/2 >= safety*Rs gives N >= kF^3 * (2*safety*Rs)^3 / (6*pi^2) with
# kF^3 = alpha/v -- i.e. N ~ alpha/v, so SS24 (v = Rs^3/24) needs 8x the N that
# HS does at the same alpha. choose_N computes this minimum and rounds up to the
# nearest valid closed shell; at small alpha the floor n_min_floor sets N.

def _shell_cumulative_counts(n_max_range):
    """Cumulative particle count after each successively-filled closed shell,
    for orbitals (nx,ny,nz) with each |component| <= n_max_range."""
    rng = range(-n_max_range, n_max_range + 1)
    shells = {}
    for nx in rng:
        for ny in rng:
            for nz in rng:
                m2 = nx*nx + ny*ny + nz*nz
                shells[m2] = shells.get(m2, 0) + 1
    cum, cums = 0, []
    for m2 in sorted(shells):
        cum += shells[m2]
        cums.append(cum)
    return cums


def magic_numbers(n_max, r0=6, step=3):
    """All valid closed-shell particle numbers (the 'magic numbers') up to
    n_max: 1, 7, 19, 27, 33, 57, 81, 93, 123, 147, 171, 179, ... The search range
    is widened until a further widening changes nothing, so no shell below
    n_max can be missed."""
    r = max(r0, int(np.ceil(n_max ** (1 / 3))) + 2)
    prev = None
    while True:
        valid = [c for c in _shell_cumulative_counts(r) if c <= n_max]
        if valid == prev:
            return valid
        prev = valid
        r += step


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


class SoftSphereJastrow:
    """
    s-wave two-body correlation function for the soft-sphere potential:
        f_in(r)  = C * sinh(kappa_j * r) / r,     0 < r < RS
        f_out(r) = D * sin(k_j * r + phi) / r,    RS < r < Rbar
        f(r) = 1,                                  r >= Rbar
    where k_j emerges from the healing/boundary-value problem (regularity at
    r=0, continuity of f & f' at RS, f(Rbar)=1, f'(Rbar)=0) -- NOT from any
    physical scattering energy. Validated: all 4 boundary conditions hold to
    machine precision, and this reduces EXACTLY to HardSphereJastrow's k as
    K0 -> infinity.
    """

    def __init__(self, RS, K0, Rbar):
        assert Rbar > RS
        self.RS, self.K0, self.Rbar = RS, K0, Rbar
        self.kj = self._solve_kj()
        self.kappa_j = np.sqrt((K0 / RS)**2 - self.kj**2)
        self.phi = np.arctan(self.kj * Rbar) - self.kj * Rbar
        self.D = Rbar / np.sin(self.kj * Rbar + self.phi)
        f_out_RS = self.D * np.sin(self.kj * RS + self.phi) / RS
        self.C = f_out_RS * RS / np.sinh(self.kappa_j * RS)

    def _solve_kj(self):
        RS, K0, Rbar = self.RS, self.K0, self.Rbar

        def g(kj):
            kappa_j = np.sqrt((K0 / RS)**2 - kj**2)
            coth_val = 1.0 / np.tanh(kappa_j * RS)
            arccot_arg = (kappa_j / kj) * coth_val
            lhs = np.pi/2 - np.arctan(arccot_arg)  # arccot(x) = pi/2 - arctan(x)
            rhs = np.arctan(kj * Rbar) - kj * (Rbar - RS)
            return lhs - rhs

        kj_max = (K0 / RS) * 0.999999
        kjs = np.linspace(1e-6, kj_max, 2000)
        vals = [g(kj) for kj in kjs]
        for i in range(len(kjs) - 1):
            if np.sign(vals[i]) != np.sign(vals[i+1]) and np.isfinite(vals[i]) and np.isfinite(vals[i+1]):
                return brentq(g, kjs[i], kjs[i+1])
        raise RuntimeError(f"no root found for RS={RS}, K0={K0}, Rbar={Rbar}")

    def f_and_derivs(self, r):
        RS, Rbar = self.RS, self.Rbar
        if r <= 0:
            return 0.0, 0.0, 0.0
        if r < RS:
            kap, C = self.kappa_j, self.C
            s, c = np.sinh(kap * r), np.cosh(kap * r)
            f = C * s / r
            fp = C * (kap * c / r - s / r**2)
            fpp = C * (kap**2 * s / r - 2 * kap * c / r**2 + 2 * s / r**3)
            return f, fp, fpp
        elif r < Rbar:
            k, phi, D = self.kj, self.phi, self.D
            s, c = np.sin(k * r + phi), np.cos(k * r + phi)
            f = D * s / r
            fp = D * (k * c / r - s / r**2)
            fpp = D * (-k**2 * s / r - 2 * k * c / r**2 + 2 * s / r**3)
            return f, fp, fpp
        else:
            return 1.0, 0.0, 0.0

    def u_and_derivs(self, r):
        f, fp, fpp = self.f_and_derivs(r)
        up = fp / f
        upp = fpp / f - up**2
        return np.log(f), up, upp

    def f_array(self, r):
        """Vectorized f(r) for an array of distances (needed for SR's O(R))."""
        RS, Rbar = self.RS, self.Rbar
        f = np.ones_like(r)
        inner = r < RS
        middle = (r >= RS) & (r < Rbar)
        f[inner] = self.C * np.sinh(self.kappa_j * r[inner]) / r[inner]
        f[middle] = self.D * np.sin(self.kj * r[middle] + self.phi) / r[middle]
        return f


def _jastrow_f_array(J, r, Rs):
    return J.f_array(r)


def _jastrow_deriv_arrays(J, r, Rs, f):
    """Vectorized u'(r), u''(r), dispatching on Jastrow type. Used by DMC's
    full-configuration local energy (VMC computes these one-distance-at-a-time
    via u_and_derivs instead, which is simpler and fine at VMC's cost scale).
    A Jastrow that carries its own deriv_arrays (the tabulated LOCVJastrow of
    SECTION 11) supplies them itself."""
    if hasattr(J, "deriv_arrays"):
        return J.deriv_arrays(r, f)
    up = np.zeros_like(r)
    upp = np.zeros_like(r)
    if isinstance(J, HardSphereJastrow):
        inside = (r > Rs) & (r < J.Rbar)
        ri = r[inside]
        x = J.k * (ri - Rs)
        s, c = np.sin(x), np.cos(x)
        fp = J.b * (J.k * c / ri - s / ri**2)
        fpp = J.b * (-J.k**2 * s / ri - 2 * J.k * c / ri**2 + 2 * s / ri**3)
        up[inside] = fp / f[inside]
        upp[inside] = fpp / f[inside] - up[inside]**2
    else:
        inner = r < J.RS
        middle = (r >= J.RS) & (r < J.Rbar)
        kap, C = J.kappa_j, J.C
        ri = r[inner]
        s, c = np.sinh(kap * ri), np.cosh(kap * ri)
        fp_i = C * (kap * c / ri - s / ri**2)
        fpp_i = C * (kap**2 * s / ri - 2 * kap * c / ri**2 + 2 * s / ri**3)
        up[inner] = fp_i / f[inner]
        upp[inner] = fpp_i / f[inner] - up[inner]**2

        kj, phi, D = J.kj, J.phi, J.D
        rm = r[middle]
        sm, cm = np.sin(kj * rm + phi), np.cos(kj * rm + phi)
        fp_m = D * (kj * cm / rm - sm / rm**2)
        fpp_m = D * (-kj**2 * sm / rm - 2 * kj * cm / rm**2 + 2 * sm / rm**3)
        up[middle] = fp_m / f[middle]
        upp[middle] = fpp_m / f[middle] - up[middle]**2
    return up, upp


def _build_shifted_jastrow_pair(Rs, Rbar, h, K0=None):
    """The two finite-difference-shifted Jastrows (Rbar+h, Rbar-h) that an
    O(R) = d ln Psi_T / d Rbar estimator needs, one pair per Jastrow channel."""
    if K0 is None:
        return HardSphereJastrow(Rs, Rbar + h), HardSphereJastrow(Rs, Rbar - h)
    return SoftSphereJastrow(Rs, K0, Rbar + h), SoftSphereJastrow(Rs, K0, Rbar - h)


@lru_cache(maxsize=None)
def _pair_indices(N):
    """np.triu_indices(N, k=1), built once per N: every unique pair i < j."""
    return np.triu_indices(N, k=1)


def pairs_overlap(R, min_image_fn, L, Rs):
    """True if any pair of R lies within the hard-core diameter Rs, under the
    given minimum-image convention. One vectorized pass over all N(N-1)/2
    pairs; squared distances avoid the square root."""
    iu = _pair_indices(len(R))
    dr = min_image_fn(R[iu[0]] - R[iu[1]], L)
    return bool(np.any(np.einsum("ij,ij->i", dr, dr) <= Rs * Rs))


def _same_species_pair_geometry(R, min_image_fn, L):
    """All N*(N-1)/2 unique pair separations within one particle set: (iu, dr, d)
    with iu the pair indices, dr each pair's minimum-image displacement, and
    d = |dr|."""
    N = len(R)
    if N < 2:
        return (np.array([], dtype=int), np.array([], dtype=int)), np.zeros((0, 3)), np.array([])
    iu = _pair_indices(N)
    dr = min_image_fn(R[iu[0]] - R[iu[1]], L)
    d = np.sqrt(np.einsum("ij,ij->i", dr, dr))
    return iu, dr, d


def _o_param_from_distances(r, jastrow_plus, jastrow_minus, Rs, h):
    """O(R) = d ln Psi_T / d Rbar for one Jastrow channel, given the set of
    pair distances that channel acts on and its two finite-difference-shifted
    Jastrows (Rbar+h, Rbar-h)."""
    f_plus = _jastrow_f_array(jastrow_plus, r, Rs)
    f_minus = _jastrow_f_array(jastrow_minus, r, Rs)
    return np.sum(np.log(f_plus) - np.log(f_minus)) / (2 * h)


def _distances_from(r_i, target_set, min_image_fn, L):
    """Distances and minimum-image displacements from position r_i to every
    position in target_set."""
    dr = min_image_fn(r_i - target_set, L)
    return np.linalg.norm(dr, axis=1), dr


def _log_jastrow_from_dists(dists, jastrow, Rs, hard_core=True):
    """log(prod_j f(dists[j])) for one Jastrow channel, or -inf if hard_core and
    any distance is <= Rs (Psi_T = 0 there, so the move must be rejected)."""
    if len(dists) == 0:
        return 0.0
    if hard_core and np.any(dists <= Rs):
        return -np.inf
    f = _jastrow_f_array(jastrow, dists, Rs)
    return np.sum(np.log(f))


def _metropolis_accept_move(rng, basis, R, Phi, Phi_inv, i, r_new, logJ_old, logJ_new):
    """The VMC single-particle Metropolis test and, on acceptance, the in-place
    O(N^2) Sherman-Morrison update of R, Phi and Phi_inv. The caller supplies the
    proposal and the log-Jastrow of both positions, which is all that differs
    between samplers.

    Returns (accepted, Phi_inv); when rejected Phi_inv is the object passed in,
    so callers can reassign it unconditionally."""
    phi_new, _, _ = basis.eval(r_new)
    ratio_D = phi_new @ Phi_inv[:, i]
    acc_prob = (ratio_D * np.exp(logJ_new - logJ_old)) ** 2
    if rng.uniform() < acc_prob:
        new_inv = update_inverse(Phi_inv, phi_new, i, ratio_D)
        Phi[i, :] = phi_new
        R[i] = r_new
        return True, new_inv
    return False, Phi_inv


def _cross_jastrow_terms(R_up, R_down, jastrow_ud, Rs, L):
    """Opposite-spin Jastrow gradient and Laplacian for every particle of both
    species, plus this channel's total log-Jastrow, vectorized over the
    (N_up, N_down) pair matrix; each cross pair is visited exactly once."""
    dr = min_image(R_up[:, None, :] - R_down[None, :, :], L)   # (Nu,Nd,3)
    d = np.linalg.norm(dr, axis=-1)                            # (Nu,Nd)
    return _cross_jastrow_terms_from_geometry(dr, d, jastrow_ud, Rs)


def _cross_jastrow_terms_from_geometry(dr, d, jastrow_ud, Rs):
    """_cross_jastrow_terms for an already-computed (N_up, N_down) displacement
    array dr = r_i - r_j' and its norms d, under whatever minimum-image
    convention produced them."""
    f = _jastrow_f_array(jastrow_ud, d, Rs)
    up_, upp_ = _jastrow_deriv_arrays(jastrow_ud, d, Rs, f)
    rhat = dr / d[..., None]

    gradU_u = np.einsum('ij,ijd->id', up_, rhat)
    lapU_u = np.sum(upp_ + 2.0 * up_ / d, axis=1)
    # for the down particle, r_ji = -r_ij -> flip rhat; the radial second
    # derivative / 1/r term is symmetric in r_ij, no sign flip needed there.
    gradU_d = -np.einsum('ij,ijd->jd', up_, rhat)
    lapU_d = np.sum(upp_ + 2.0 * up_ / d, axis=0)
    lnJ = np.sum(np.log(f))
    return gradU_u, lapU_u, gradU_d, lapU_d, lnJ, d


def _same_species_jastrow_terms(R, jastrow_ss, Rs, L, min_image_fn=None):
    """Same-spin Jastrow gradient and Laplacian for one particle set, plus this
    channel's log-Jastrow and the pair distances. Vectorized over unique pairs:
    each pair's contribution is scattered to both endpoints, with the
    antisymmetric sign of the gradient handled explicitly. min_image_fn defaults
    to the isotropic box."""
    if min_image_fn is None:
        min_image_fn = min_image
    N = len(R)
    gradU = np.zeros((N, 3))
    lapU = np.zeros(N)
    if N < 2:
        return gradU, lapU, 0.0, np.array([])
    iu, dr, d = _same_species_pair_geometry(R, min_image_fn, L)
    f = _jastrow_f_array(jastrow_ss, d, Rs)
    up_, upp_ = _jastrow_deriv_arrays(jastrow_ss, d, Rs, f)
    rhat = dr / d[:, None]
    np.add.at(gradU, iu[0], up_[:, None] * rhat)
    np.add.at(gradU, iu[1], -up_[:, None] * rhat)
    np.add.at(lapU, iu[0], upp_ + 2.0 * up_ / d)
    np.add.at(lapU, iu[1], upp_ + 2.0 * up_ / d)
    return gradU, lapU, np.sum(np.log(f)), d


def _has_overlap_balanced(R_up, R_down, L, Rs, same_species_active):
    """True if any pair in an active channel is at distance <= Rs (Psi_T = 0
    there). Cross-species pairs are always checked; same-species pairs only when
    that channel is active."""
    dr = min_image(R_up[:, None, :] - R_down[None, :, :], L)
    if np.any(np.linalg.norm(dr, axis=-1) <= Rs):
        return True
    if same_species_active:
        for R in (R_up, R_down):
            _, _, d = _same_species_pair_geometry(R, min_image, L)
            if np.any(d <= Rs):
                return True
    return False


# ################################################################################
# SECTION 5: VMC sampler (handles HS [K0=None] or SS [K0=finite] uniformly)
# ################################################################################

def _cubic_lattice_base(N, L, dim=3):
    """The first N points of a simple cubic lattice in `dim` dimensions inside a
    box of side L, each at its cell's center (last axis fastest), plus the
    lattice spacing. Callers jitter the points: on the exact lattice, symmetric
    points make the Slater determinant singular."""
    n_side = int(np.ceil(N ** (1 / dim)))
    spacing = L / n_side
    pts = np.array(list(islice(product(range(n_side), repeat=dim), N)), dtype=float)
    return (pts + 0.5) * spacing, spacing


class VMCSamplerBase:
    """Shared VMC sampler mechanics, geometry-independent.

    Every method here is identical between plain 3D PBC and the quasi-2D
    geometries once the minimum-image convention is an attribute (self.min_image)
    rather than a hardcoded call: confinement enters only through the orbital
    basis and through the two methods each subclass defines itself, _init_config
    (initial placement) and try_move (proposal shape and wrapping).

    A subclass __init__ must set N, L, Rs, K0, h_param, min_image, basis, R, Phi,
    Phi_inv, and V0 (if K0 is not None), then call
    self._rebuild_shifted_jastrows() last -- see VMCSampler.__init__.
    """

    # ---- SR support ----
    def set_Rbar(self, Rbar):
        if self.K0 is None:
            self.jastrow = HardSphereJastrow(self.Rs, Rbar)
        else:
            self.jastrow = SoftSphereJastrow(self.Rs, self.K0, Rbar)
        self._rebuild_shifted_jastrows()

    def _rebuild_shifted_jastrows(self):
        self.jastrow_plus, self.jastrow_minus = _build_shifted_jastrow_pair(
            self.Rs, self.jastrow.Rbar, self.h_param, self.K0)

    def all_pair_distances(self):
        _, _, d = _same_species_pair_geometry(self.R, self.min_image, self.L)
        return d

    def O_param(self):
        """O(R) = d ln Psi_T / d Rbar, needed for SR (see sr_optimize_Rbar)."""
        r = self.all_pair_distances()
        return _o_param_from_distances(r, self.jastrow_plus, self.jastrow_minus,
                                        self.Rs, self.h_param)

    # ---- Metropolis sampling ----
    def pair_distances_from(self, i, r_i, R, others=None):
        if others is None:
            # np.concatenate is ~3x faster than np.delete here
            others = np.concatenate((R[:i], R[i + 1:]))
        return _distances_from(r_i, others, self.min_image, self.L)

    def log_jastrow_sum_for_particle(self, i, r_i, R, others=None):
        dists, _ = self.pair_distances_from(i, r_i, R, others=others)
        return _log_jastrow_from_dists(dists, self.jastrow, self.Rs, hard_core=(self.K0 is None))

    def sweep(self):
        return np.mean([self.try_move(i) for i in range(self.N)])

    def local_energy(self):
        """Kinetic part (Slater and Jastrow curvature) plus, for SS, the explicit
        potential V0 for each pair with r_ij < Rs. Same kernels as
        local_energy_and_drift."""
        _, gPhi_all, lPhi_all = self.basis.eval_all_particles_full(self.R)
        gradD_over_D, lapD_over_D = _slater_log_derivative_arrays(gPhi_all, lPhi_all, self.Phi_inv)

        gradU, lapU, _, dists_all = _same_species_jastrow_terms(
            self.R, self.jastrow, self.Rs, self.L, min_image_fn=self.min_image)

        potential = 0.0
        if self.V0 is not None:
            potential = self.V0 * np.sum(dists_all < self.Rs)

        return _kinetic_energy_species(gradD_over_D, lapD_over_D, gradU, lapU) + potential


class VMCSampler(VMCSamplerBase):
    """
    VMC for N polarized fermions with hard-sphere (K0=None) or soft-sphere
    (K0=finite) interactions, PBC cubic box.

    For SS, the local energy includes the EXPLICIT potential-energy term V0
    for pairs with r_ij < Rs (unlike HS, where Psi_T=0 there so it's never
    sampled and the interaction shows up purely via the Jastrow's effect on
    the kinetic energy).

    Only construction, initial placement and the single-particle proposal are
    specific to plain 3D PBC; sampling, the local energy and the SR machinery
    (O_param, set_Rbar; see sr_optimize_Rbar) live on VMCSamplerBase.
    """

    def __init__(self, N, L, Rs, Rbar, K0=None, h_param=1e-4, step_size=None, seed=0):
        self.N, self.L, self.Rs, self.K0 = N, L, Rs, K0
        self.h_param = h_param
        self.min_image = min_image
        self.basis = OrbitalBasis(N, L)
        if K0 is None:
            self.jastrow = HardSphereJastrow(Rs, Rbar)
            self.V0 = None
        else:
            self.jastrow = SoftSphereJastrow(Rs, K0, Rbar)
            self.V0 = K0**2 / Rs**2  # hbar=m=1
        self.rng = np.random.default_rng(seed)
        self.step_size = step_size if step_size is not None else 0.15 * L / N**(1/3)
        self.R = self._init_config()
        self.Phi = self.basis.eval_all_particles(self.R)
        self.Phi_inv = np.linalg.inv(self.Phi)
        self._rebuild_shifted_jastrows()

    def _init_config(self):
        base, spacing = _cubic_lattice_base(self.N, self.L, dim=3)
        # jitter off exact lattice points (which make the Slater matrix singular)
        R = base + self.rng.uniform(-0.1, 0.1, size=base.shape) * spacing
        return R % self.L

    def try_move(self, i):
        r_old = self.R[i].copy()
        r_new = (r_old + self.rng.uniform(-1, 1, 3) * self.step_size) % self.L
        others = np.concatenate((self.R[:i], self.R[i + 1:]))
        logJ_old = self.log_jastrow_sum_for_particle(i, r_old, self.R, others=others)
        logJ_new = self.log_jastrow_sum_for_particle(i, r_new, self.R, others=others)
        if logJ_new == -np.inf:
            return False
        accepted, self.Phi_inv = _metropolis_accept_move(
            self.rng, self.basis, self.R, self.Phi, self.Phi_inv, i, r_new, logJ_old, logJ_new)
        return accepted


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


# ################################################################################
# SECTION 6: Stochastic reconfiguration (SR) optimization of Rbar
# ################################################################################
#
# O(R) = d ln Psi_T / d Rbar = sum_{i<j} d ln f(r_ij) / d Rbar  (pairwise sum,
# computed by VMCSampler.O_param via central finite difference in Rbar).
# SR / natural-gradient update:
#     g = 2[<O E_L> - <O><E_L>]     (energy gradient dE/dRbar)
#     S = Var(O)                     (single scalar since there's 1 parameter)
#     Rbar <- Rbar - tau * g/S        (damped, trust-region clamped)
#
# WHERE SR STARTS. Near coincidence the determinant makes every same-spin pair
# p-wave, psi ~ (r . a) f(r), and the Jastrow's energy cost for such a pair,
#     (1/3) [ Int_0^Rbar r^4 f'(r)^2 dr + V0 Int_0^Rs r^4 f(r)^2 dr ],
# contains no kF: at weak coupling the optimum is a fixed multiple of Rs
# (HS 2.38, SS12 1.62, SS24 1.56), at 1.16, 1.09, 1.05 times the exact energy,
# rising linearly past it. So SR starts at min(2.8/kF, that optimum); starting
# at one spacing, it never got back down and VMC read up to ~4x the linear term.
#
# WHEN SR RUNS AT ALL. At weak coupling ~1% of samples hold a pair in
# (Rs, Rbar), and their local energy is heavy-tailed (E_L ~ -2/(Rs (r - Rs)) at
# contact), so a 300-sample gradient walks on noise. SR therefore keeps its
# start unless the FIRST gradient has at least SR_MIN_ACTIVE samples with a pair
# in range. The test counts samples, never looks at g, and is made once
# (applied every step, one noisy step froze Rbar below its range). Gating each
# step on |g| > 2 sigma_g fails for the same skew: it passes the frequent small
# upward pushes and filters the rare large downward ones.
SR_MIN_ACTIVE = 30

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


def sr_start_Rbar(kF, potential, Rs, hi):
    """Default SR starting point for a same-spin channel: the interparticle
    scale 2.8/kF at strong coupling, the weak-coupling optimum once that is
    smaller, clipped into (1.5 Rs, 0.9 hi) with hi the largest admissible Rbar."""
    return float(np.clip(min(2.8 / kF, weak_coupling_Rbar(potential, Rs)), Rs * 1.5, hi * 0.9))


def sr_gradient(vmc, o_param_fn=None, n_equil=40, n_samples=300, return_active=False):
    """g, S for a single SR parameter. o_param_fn defaults to vmc.O_param; pass
    e.g. vmc.O_param_ud to drive one channel of a multi-parameter sampler.

    return_active=True also returns how many samples had O != 0, i.e. at least
    one pair inside the Jastrow's active range -- the only samples that carry
    any information about Rbar."""
    o_param_fn = o_param_fn if o_param_fn is not None else vmc.O_param
    for _ in range(n_equil):
        vmc.sweep()
    Os, ELs = [], []
    for _ in range(n_samples):
        vmc.sweep()
        Os.append(o_param_fn())
        ELs.append(vmc.local_energy())
    Os, ELs = np.array(Os), np.array(ELs)
    meanO, meanEL = Os.mean(), ELs.mean()
    g = 2 * (np.mean(Os * ELs) - meanO * meanEL)
    S = np.mean(Os**2) - meanO**2
    if not return_active:
        return g, S
    return g, S, int(np.count_nonzero(Os))


def _anneal_tau(it, n_iters, tau, anneal_after, tau_final_frac):
    """SR step-size schedule: full `tau` for the first `anneal_after` iterations,
    then relaxed linearly to `tau * tau_final_frac` by the last iteration."""
    if it < anneal_after:
        return tau
    return tau * (tau_final_frac + (1 - tau_final_frac) *
                  max(0, 1 - (it - anneal_after) / max(1, n_iters - anneal_after)))


def _sr_newton_step(vmc, o_param_fn, Rbar_current, Rs, L, tau_it, max_step_frac,
                     n_equil, n_samples, min_active=0, stats=None):
    """One damped, trust-region-clamped SR Newton step for a single Rbar
    parameter: Rbar <- clip(Rbar - tau_it*g/S, Rs*1.05, L/2*0.98), with the
    step itself additionally capped at +/- max_step_frac*Rbar_current.

    S vanishes (with g) when almost no sampled pair falls in the Jastrow's active
    range (Rs, Rbar), e.g. at very dilute effective density or tight
    confinement. That is treated as no update rather than a 0/0 NaN, which would
    crash the Jastrow boundary-value solver downstream. min_active generalizes
    it: no update unless at least that many samples had a pair in the active
    range. The SR loops apply it to their first step only -- see WHEN SR RUNS.
    A dict passed as `stats` receives that count as stats['n_active'].

    Returns (new_Rbar, g, S).
    """
    g, S, n_active = sr_gradient(vmc, o_param_fn, n_equil=n_equil, n_samples=n_samples,
                                 return_active=True)
    if stats is not None:
        stats['n_active'] = n_active
    if S <= 1e-12 or n_active < min_active:
        step = 0.0
    else:
        raw_step = -tau_it * g / S
        cap = max_step_frac * Rbar_current
        step = np.clip(raw_step, -cap, cap)
    new_Rbar = np.clip(Rbar_current + step, Rs * 1.05, L / 2 * 0.98)
    return new_Rbar, g, S


def sr_optimize_Rbar(alpha, potential, N=33, Rs=1.0, Rbar_init=None,
                      n_iters=15, tau=0.5, max_step_frac=0.35,
                      n_equil_per_iter=40, n_samples_per_iter=300,
                      anneal_after=10, tau_final_frac=0.3,
                      seed=0, verbose=False):
    """
    SR-optimize the Jastrow healing length Rbar for the given potential at the
    given alpha = kF^3 * v. Uses damped, trust-region-clamped Newton steps
    with step-size annealing and tail-averaging (Polyak-Ruppert) to cancel
    residual MC noise -- raw -g/S Newton steps from noisy S can overshoot badly.

    Returns: (trajectory array, Rbar_final (tail-averaged), final VMCSampler)
    """
    K0, v, R = resolve_potential(potential, Rs)
    kF = kF_from_alpha(alpha, v)
    n_dens = kF**3 / (6 * np.pi**2)
    L = (N / n_dens) ** (1 / 3)
    if Rbar_init is None:
        Rbar_init = sr_start_Rbar(kF, potential, Rs, L / 2)  # see WHERE SR STARTS

    vmc = VMCSampler(N, L, Rs, Rbar_init, K0=K0, seed=seed)
    traj = [vmc.jastrow.Rbar]

    for it in range(n_iters):
        tau_it = _anneal_tau(it, n_iters, tau, anneal_after, tau_final_frac)
        stats = {}
        new_Rbar, g, S = _sr_newton_step(vmc, vmc.O_param, vmc.jastrow.Rbar, Rs, L,
                                          tau_it, max_step_frac,
                                          n_equil_per_iter, n_samples_per_iter,
                                          min_active=SR_MIN_ACTIVE if it == 0 else 0, stats=stats)
        vmc.set_Rbar(new_Rbar)
        traj.append(new_Rbar)
        if verbose:
            print(f"  iter {it:2d} (tau={tau_it:.2f}): Rbar={traj[-2]:.4f} -> {new_Rbar:.4f}  "
                  f"(g={g:+.4f}, S={S:.4f}, {stats['n_active']} informative samples)")
        if it == 0 and stats['n_active'] < SR_MIN_ACTIVE:
            break   # uninformative at the start: keep it -- see WHEN SR RUNS AT ALL

    traj = np.array(traj)
    Rbar_final = traj[len(traj) // 2:].mean()
    return traj, Rbar_final, vmc


# ################################################################################
# ################################################################################
# SECTION 6B: Dynamic time-step selection (box-safety-style, for tau)
# ################################################################################
#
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
# SECTION 7: Fixed-node DMC
# ################################################################################

D_CONST = 0.5          # hbar^2/(2m), hbar=m=1
DMC_DRIFT_CAP_A = 1.0  # UNR drift-cap parameter a for the standard step (see _unr_drift)
MAX_DRIFT_STEP = 1.0   # per-component backstop on the drift displacement; the UNR cap acts first

# Check, every DMC step, that the minimum-image displacement really is the
# drift+diffusion step that was taken -- i.e. that no single step exceeded
# L/2 and picked up the wrong periodic image. See _dmc_step_core.
DMC_CHECK_DISPLACEMENT = True

# Apply the branching reweight over the effective time step tau_eff = p*tau
# (p = Metropolis acceptance probability) rather than the nominal tau, per
# Reynolds et al. [46] / UNR93 [48]. False uses the nominal tau.
DMC_USE_TAU_EFF = True


def _drift_displacement(drift, tau):
    """The standard step's drift displacement, tau * v with v = grad ln Psi_T: for
    H = -lap/2 the Fokker-Planck drift is D F, with D = 1/2 and the quantum force
    F = 2 grad ln Psi_T. UNR-capped so it stays O(sqrt(tau)) where v diverges at
    a node or a core; the forward and reverse moves share this map, so the
    Metropolis test stays exact."""
    return np.clip(tau * _unr_drift(drift, tau, DMC_DRIFT_CAP_A), -MAX_DRIFT_STEP, MAX_DRIFT_STEP)


def _slater_log_derivative_arrays(gPhi, lPhi, Phi_inv):
    """grad(D_i)/D and lap(D_i)/D for every particle i, from the orbital
    gradient and Laplacian arrays and an inverse Slater matrix. VMC passes its
    incrementally updated inverse; DMC goes through _slater_log_derivatives."""
    gradD_over_D = np.einsum('ijd,ji->id', gPhi, Phi_inv)
    lapD_over_D = np.einsum('ij,ji->i', lPhi, Phi_inv)
    return gradD_over_D, lapD_over_D


def _slater_log_derivatives(R, basis):
    """(sign, logdet, Phi_inv, gradD_over_D, lapD_over_D) for one species' Slater
    determinant, computed from scratch. DMC moves every particle at once, so
    there is no incremental inverse to reuse."""
    Phi, gPhi, lPhi = basis.eval_all_particles_full(R)
    sign, logdet = np.linalg.slogdet(Phi)
    Phi_inv = np.linalg.inv(Phi)
    gradD_over_D, lapD_over_D = _slater_log_derivative_arrays(gPhi, lPhi, Phi_inv)
    return sign, logdet, Phi_inv, gradD_over_D, lapD_over_D


def _kinetic_energy_species(gradD_over_D, lapD_over_D, gradU, lapU):
    """One determinant's local kinetic energy, -1/2 sum_i (lap D/D + 2 grad D/D .
    grad U + |grad U|^2 + lap U), where gradU and lapU are already summed over
    every Jastrow channel the species takes part in."""
    return -0.5 * np.sum(lapD_over_D + 2 * np.sum(gradD_over_D * gradU, axis=1)
                          + np.sum(gradU * gradU, axis=1) + lapU)


def local_energy_and_drift(R, basis, jastrow, L, Rs, V0=None, min_image_fn=None,
                           return_phi=False):
    """Full-configuration local energy + drift vector, for DMC (which moves all
    particles at once, so no incremental Slater-inverse update applies).

    Returns (E_L, drift, sign, logdet, lnJ). logdet is log|Slater det| and lnJ the
    total log-Jastrow; both are free byproducts of work this function already does,
    and DMC consumes them directly rather than recomputing. return_phi=True
    appends, as one-element lists, the determinant's grad D/D and lap D/D and
    the Jastrow's grad U and lap U per particle, which the pair-product step
    (SECTION 13) recombines.

    min_image_fn defaults to plain-PBC min_image; the confined geometries change
    only that.
    """
    if min_image_fn is None:
        min_image_fn = min_image
    sign, logdet, Phi_inv, gradD_over_D, lapD_over_D = _slater_log_derivatives(R, basis)

    gradU, lapU, lnJ, dists_all = _same_species_jastrow_terms(
        R, jastrow, Rs, L, min_image_fn=min_image_fn)

    potential = 0.0
    if V0 is not None:
        potential = V0 * np.sum(dists_all < Rs)

    drift = gradD_over_D + gradU
    E_L_kinetic = _kinetic_energy_species(gradD_over_D, lapD_over_D, gradU, lapU)
    if return_phi:
        return (E_L_kinetic + potential, drift, sign, logdet, lnJ, [gradD_over_D],
                [lapD_over_D], [gradU], [lapU])
    return E_L_kinetic + potential, drift, sign, logdet, lnJ


# ################################################################################
# SECTION 7B: dmc_step
# ################################################################################
#
# Each walker carries (E_L, drift, sign, logdet, lnJ) for its current
# configuration, so a step evaluates local_energy_and_drift once, at the
# proposal. Recomputing the old configuration's slogdet and Jastrow was the
# dominant cost of DMC.

def _dmc_step_core(R_list, local_energy_fn, propose_fn, overlap_fn, tau, E_T, rng,
                    displacement_fn, cached=None):
    """N-species-generic fixed-node DMC move: drift-diffusion proposal, node-crossing
    rejection, Metropolis correction for the finite-tau Green's-function bias, and
    the branching weight. dmc_step (one determinant) and the balanced module's
    dmc_step_balanced (two) are thin wrappers around this.

    R_list is one coordinate array per independent Slater determinant sharing a
    single trial wavefunction and Jastrow: [R], or [R_up, R_down].

    local_energy_fn(R_list) -> (E_L, drift_list, sign_list, logdet_list, lnJ)
      drift/sign/logdet come back one entry PER SPECIES rather than pre-combined.
      Psi_T = (prod_i D_i) * J, so the overall sign is the product of per-species
      signs and log|Psi_T| the sum of per-species logdets plus lnJ, combined here.
      E_L and lnJ are already whole-configuration scalars.

    propose_fn(R_list, drift_disp_list, chi_list) -> R_prop_list
    overlap_fn(R_prop_list) -> bool

    displacement_fn(R_a, R_b) -> the MINIMUM-IMAGE displacement R_a - R_b for this
      geometry: the step a particle actually took, not the raw coordinate
      difference. Required, with no default, because getting it wrong is silent --
      propose_fn wraps the proposal back into the box, so for any particle that
      crossed a face the raw difference is of order +/-L rather than the actual
      O(sqrt(tau)) step, and feeding that to the Green's-function ratio breaks
      detailed balance.

    cached, if given, is a (E_L, drift_list, sign_list, logdet_list, lnJ) tuple for
    the CURRENT configuration, reused instead of recomputed.
    """
    if cached is None:
        E_L_old, drift_old, sign_old, logdet_old, lnJ_old = local_energy_fn(R_list)
    else:
        E_L_old, drift_old, sign_old, logdet_old, lnJ_old = cached

    drift_disp = [_drift_displacement(d, tau) for d in drift_old]
    chi = [rng.normal(0.0, np.sqrt(2 * D_CONST * tau), size=r.shape) for r in R_list]
    R_prop = propose_fn(R_list, drift_disp, chi)

    overlap = overlap_fn(R_prop)

    node_crossed = False
    # Acceptance probability for this step. Stays 0 for proposals killed
    # outright (hard-core overlap, node crossing): those diffuse nowhere and
    # so contribute no effective projection time. Set in the Metropolis
    # branch below.
    p_acc = 0.0
    if overlap:
        (E_L_new, drift_new, sign_new, logdet_new, lnJ_new, R_final, accepted) = \
            (E_L_old, drift_old, sign_old, logdet_old, lnJ_old, R_list, False)
    else:
        E_L_prop, drift_prop, sign_prop, logdet_prop, lnJ_prop = local_energy_fn(R_prop)

        prod_old = 1.0
        for s in sign_old:
            prod_old *= s
        prod_new = 1.0
        for s in sign_prop:
            prod_new *= s

        if prod_new != prod_old:
            (E_L_new, drift_new, sign_new, logdet_new, lnJ_new, R_final, accepted) = \
                (E_L_old, drift_old, sign_old, logdet_old, lnJ_old, R_list, False)
            node_crossed = True
        else:
            drift_disp_rev = [_drift_displacement(d, tau) for d in drift_prop]

            logdet_diff_sum = 0.0
            for ld_new, ld_old in zip(logdet_prop, logdet_old):
                logdet_diff_sum = logdet_diff_sum + (ld_new - ld_old)
            log_psi_ratio_sq = 2 * logdet_diff_sum + 2 * (lnJ_prop - lnJ_old)

            # Minimum-image displacements, NOT raw coordinate differences:
            # R_prop has already been wrapped back into the box by propose_fn,
            # so `Rp - Ro` is off by a full box length for every particle that
            # crossed a face.
            fwd_sumsq = 0.0
            for Rp, Ro, dd in zip(R_prop, R_list, drift_disp):
                fwd_sumsq = fwd_sumsq + np.sum((displacement_fn(Rp, Ro) - dd) ** 2)
            bwd_sumsq = 0.0
            for Ro, Rp, ddr in zip(R_list, R_prop, drift_disp_rev):
                bwd_sumsq = bwd_sumsq + np.sum((displacement_fn(Ro, Rp) - ddr) ** 2)
            log_T_ratio = (fwd_sumsq - bwd_sumsq) / (4 * D_CONST * tau)

            if DMC_CHECK_DISPLACEMENT:
                # The forward displacement is drift_disp + chi by construction,
                # so this checks that displacement_fn picked the image actually
                # travelled to. It fails only if a step exceeded L/2, which
                # would make the ratio above silently wrong.
                for Rp, Ro, dd, c in zip(R_prop, R_list, drift_disp, chi):
                    if not np.allclose(displacement_fn(Rp, Ro), dd + c, atol=1e-9):
                        raise RuntimeError(
                            "DMC proposal moved a particle further than half a box "
                            "length, so the minimum-image displacement is not the "
                            "step actually taken and the Green's-function ratio "
                            "cannot be evaluated. Reduce tau, reduce "
                            "MAX_DRIFT_STEP, or raise `safety` in choose_N so the "
                            "box is larger.")

            log_A = log_psi_ratio_sq + log_T_ratio
            # The acceptance PROBABILITY (not the realized outcome) is what
            # enters tau_eff below -- Umrigar et al. use p_i = P_acc, so a
            # move that happened to be rejected by the random draw still
            # contributes its full P_acc. Clipped at 1 for the log_A > 0 case.
            p_acc = min(1.0, np.exp(min(log_A, 0.0)))
            accepted = np.log(rng.uniform()) < log_A
            if accepted:
                (E_L_new, drift_new, sign_new, logdet_new, lnJ_new, R_final) = \
                    (E_L_prop, drift_prop, sign_prop, logdet_prop, lnJ_prop, R_prop)
            else:
                (E_L_new, drift_new, sign_new, logdet_new, lnJ_new, R_final) = \
                    (E_L_old, drift_old, sign_old, logdet_old, lnJ_old, R_list)

    # Effective time step (Reynolds et al. 1982; UNR93): the accept/reject
    # shortens the distance diffused, so the reweighting acts over
    # tau_eff = p * tau (one p for the whole configuration, since every particle
    # moves at once). Acceptance is 0.94-0.999 here, so this is a correction of a
    # few percent at most.
    tau_branch = p_acc * tau if DMC_USE_TAU_EFF else tau
    weight = np.exp(-tau_branch * (0.5 * (E_L_old + E_L_new) - E_T))
    E_mixed = 0.5 * (E_L_old + E_L_new)
    return dict(R=R_final, E_L=E_L_new, drift=drift_new, sign=sign_new,
                logdet=logdet_new, lnJ=lnJ_new,
                weight=weight, E_mixed=E_mixed, accepted=accepted,
                node_crossed=node_crossed, p_acc=p_acc, tau_eff=tau_branch)


def dmc_step(R, basis, jastrow, L, Rs, tau, E_T, rng, V0=None,
             E_L_old=None, drift_old=None, sign_old=None,
             logdet_old=None, lnJ_old=None,
             min_image_fn=None, propose_fn=None, overlap_fn=None):
    """One fixed-node DMC move for a single determinant; a wrapper around
    _dmc_step_core.

    Three optional hooks adapt it to other confinement geometries:
      min_image_fn(dr, L) -> dr   passed through to local_energy_and_drift, and
                                  used to build the displacement_fn the core needs.
                                  Default: plain-PBC min_image.
      propose_fn(R, drift_disp, chi, L) -> R_prop
                                  turns a drift+diffusion displacement into a
                                  wrapped proposal. Default: (R + disp + chi) % L.
      overlap_fn(R_prop) -> bool  early rejection run BEFORE the expensive (and,
                                  for an invalid configuration, singular) Slater
                                  evaluation. Default: pairs_overlap, the
                                  hard-core check, under min_image_fn.
    """
    if min_image_fn is None:
        min_image_fn = min_image
    N = basis.N
    has_hard_core = (V0 is None)

    def local_energy_fn(R_list):
        E_L, drift, sign, logdet, lnJ = local_energy_and_drift(
            R_list[0], basis, jastrow, L, Rs, V0, min_image_fn=min_image_fn)
        return E_L, [drift], [sign], [logdet], lnJ

    if propose_fn is None:
        def _propose(R_list, drift_disp_list, chi_list):
            return [(R_list[0] + drift_disp_list[0] + chi_list[0]) % L]
    else:
        def _propose(R_list, drift_disp_list, chi_list):
            return [propose_fn(R_list[0], drift_disp_list[0], chi_list[0], L)]

    if overlap_fn is None:
        def _overlap(R_prop_list):
            return has_hard_core and pairs_overlap(R_prop_list[0], min_image_fn, L, Rs)
    else:
        def _overlap(R_prop_list):
            return overlap_fn(R_prop_list[0])

    # The pair-distance min_image_fn also defines a particle's displacement
    # across a wrapped boundary.
    def _displacement(R_a, R_b):
        return min_image_fn(R_a - R_b, L)

    cached = None
    if E_L_old is not None:
        cached = (E_L_old, [drift_old], [sign_old], [logdet_old], lnJ_old)

    out = _dmc_step_core([R], local_energy_fn, _propose, _overlap, tau, E_T, rng,
                          _displacement, cached=cached)
    return dict(R=out['R'][0], E_L=out['E_L'], drift=out['drift'][0], sign=out['sign'][0],
                logdet=out['logdet'][0], lnJ=out['lnJ'], weight=out['weight'],
                E_mixed=out['E_mixed'], accepted=out['accepted'], node_crossed=out['node_crossed'],
                p_acc=out['p_acc'], tau_eff=out['tau_eff'])


class Walker:
    __slots__ = ["R", "E_L", "drift", "sign", "logdet", "lnJ"]

    def __init__(self, R, E_L, drift, sign, logdet, lnJ):
        self.R, self.E_L, self.drift, self.sign = R, E_L, drift, sign
        self.logdet, self.lnJ = logdet, lnJ


# VMC sweeps before the first DMC walker: about five spacings of travel, enough
# to forget the starting lattice. Walkers left near it at weak coupling hold no
# pair in (Rs, Rbar) and return the free energy with zero variance.
VMC_BURN_SWEEPS = 450

# VMC sweeps between walkers. The local energy decorrelates in 1-2 sweeps, so
# 15 suffices; 90 changed nothing measurable at twice the cost.
VMC_WALKER_DECORRELATE_SWEEPS = 15


def init_walkers(vmc_sampler, n_walkers, n_decorrelate=None, seed=None, snapshot_fn=None,
                  n_burn=None):
    """Burn the VMC chain in, then decorrelate for n_decorrelate sweeps and
    snapshot a walker; repeat n_walkers times.

    n_burn (default VMC_BURN_SWEEPS) runs once before the first snapshot, so the
    ensemble is drawn from |Psi_T|^2 rather than inheriting the initial lattice;
    n_decorrelate defaults to VMC_WALKER_DECORRELATE_SWEEPS.

    seed draws the ensemble from its own stream and restores the sampler's
    stream afterwards, so replicates and the two populations of the bias check
    are independent by seed. The draw starts from the sampler's current
    configuration (n_burn washes it out), so it is reproducible within a run,
    not in isolation. seed=None keeps the sampler's own stream.

    snapshot_fn(vmc_sampler) -> Walker defaults to plain PBC; other geometries
    pass their own.
    """
    if n_decorrelate is None:
        n_decorrelate = VMC_WALKER_DECORRELATE_SWEEPS
    if n_burn is None:
        n_burn = VMC_BURN_SWEEPS
    if snapshot_fn is None:
        def snapshot_fn(vmc):
            R = vmc.R.copy()
            E_L, drift, sign, logdet, lnJ = local_energy_and_drift(
                R, vmc.basis, vmc.jastrow, vmc.L, vmc.Rs, vmc.V0)
            return Walker(R, E_L, drift, sign, logdet, lnJ)
    rng_saved = getattr(vmc_sampler, "rng", None)
    if seed is not None and rng_saved is not None:
        vmc_sampler.rng = np.random.default_rng(seed)
    try:
        for _ in range(n_burn):
            vmc_sampler.sweep()
        walkers = []
        for _ in range(n_walkers):
            for _ in range(n_decorrelate):
                vmc_sampler.sweep()
            walkers.append(snapshot_fn(vmc_sampler))
    finally:
        if seed is not None and rng_saved is not None:
            vmc_sampler.rng = rng_saved
    return walkers


def run_dmc_population(walkers, basis, jastrow, L, Rs, tau, E_T_init, V0=None,
                        n_equil_gen=100, n_prod_gen=250, n_target=100, kappa=0.5,
                        max_mult=3, seed=0, verbose=False, verbose_every=50,
                        step_fn=None, make_walker_fn=None, observable_fn=None,
                        observable_every=5, E_ref_window=None):
    """Population-based fixed-node DMC: branching random walk with E_T
    feedback control.

    E_ref_window, if set, takes the feedback's reference energy as the median
    of the last E_ref_window generation energies, so one outlying generation
    cannot swing E_T (the pair-product step uses it); None uses the latest.
    Returns (E_DMC, final_walkers, population_history, per-generation
    weighted-energy sums, per-generation weight sums, diag).

    step_fn(walker, E_T, rng) -> dmc_step-style output dict, and
    make_walker_fn(out, copy) -> Walker, adapt the loop to other geometries and
    species layouts. Both default to a plain-PBC single-determinant walker
    advanced by dmc_step; basis/jastrow/L/Rs/V0 are used only by that default.

    observable_fn(walker) -> float, if given, is averaged over the population
    every observable_every production generations: after branching the walkers
    sample Psi_T * Phi, so that is the MIXED estimate of the operator whose
    local value observable_fn returns. diag then carries observable_mean,
    observable_err (blocked) and observable_series. It draws no random numbers,
    so the walk is identical with or without it.
    """
    rng = np.random.default_rng(seed)
    E_T = E_T_init

    if step_fn is None:
        def step_fn(w, E_T, rng):
            return dmc_step(w.R, basis, jastrow, L, Rs, tau, E_T, rng, V0=V0,
                             E_L_old=w.E_L, drift_old=w.drift, sign_old=w.sign,
                             logdet_old=w.logdet, lnJ_old=w.lnJ)
    if make_walker_fn is None:
        def make_walker_fn(out, copy=False):
            if copy:
                return Walker(out['R'].copy(), out['E_L'], out['drift'].copy(),
                               out['sign'], out['logdet'], out['lnJ'])
            return Walker(out['R'], out['E_L'], out['drift'], out['sign'],
                           out['logdet'], out['lnJ'])

    def one_generation(walkers, E_T):
        new_walkers = []
        sum_wE = sum_w = 0.0
        n_node_cross = n_accept = 0
        sum_tau_eff = 0.0
        n_capped = 0
        for w in walkers:
            out = step_fn(w, E_T, rng)
            raw_mult = int(np.floor(out['weight'] + rng.uniform()))
            mult = min(raw_mult, max_mult)
            # max_mult truncates the branching distribution when it binds, so
            # count it; at a safe tau it should never fire.
            n_capped += int(raw_mult > max_mult)
            n_node_cross += out['node_crossed']
            n_accept += out['accepted']
            sum_tau_eff += out.get('tau_eff', tau)
            sum_wE += out['weight'] * out['E_mixed']
            sum_w += out['weight']
            if mult > 0:
                new_walkers.append(make_walker_fn(out, copy=False))
                for _ in range(mult - 1):
                    new_walkers.append(make_walker_fn(out, copy=True))
        return (new_walkers, sum_wE, sum_w, n_node_cross, n_accept,
                sum_tau_eff, n_capped)

    recent = []

    def reference(E_gen):
        if E_ref_window is None:
            return E_gen
        if np.isfinite(E_gen):
            recent.append(E_gen)
            del recent[:-E_ref_window]
        return float(np.median(recent)) if recent else E_T

    for gen in range(n_equil_gen):
        walkers, sum_wE, sum_w, n_nc, n_acc, _, _ = one_generation(walkers, E_T)
        E_gen = sum_wE / sum_w if sum_w > 0 else E_T
        E_T = reference(E_gen) - (kappa / tau) * np.log(len(walkers) / n_target)
        if verbose and gen % verbose_every == 0:
            print(f"  [equil] gen {gen:4d}: N={len(walkers):4d}  E_T={E_T:.4f}  E_gen={E_gen:.4f}")

    total_wE = total_w = 0.0
    # the run-averaged tau_eff is the tau -> 0 fit's abscissa
    total_tau_eff = 0.0
    n_steps_taken = 0
    total_capped = 0
    pop_history, gen_wE, gen_w = [], [], []
    obs_series = []
    for gen in range(n_prod_gen):
        walkers, sum_wE, sum_w, n_nc, n_acc, sum_te, n_cap = one_generation(walkers, E_T)
        E_gen = sum_wE / sum_w if sum_w > 0 else E_T
        E_T = reference(E_gen) - (kappa / tau) * np.log(len(walkers) / n_target)
        total_wE += sum_wE
        total_w += sum_w
        total_tau_eff += sum_te
        total_capped += n_cap
        gen_wE.append(sum_wE)
        gen_w.append(sum_w)
        pop_history.append(len(walkers))
        if observable_fn is not None and gen % observable_every == 0:
            obs_series.append(float(np.mean([observable_fn(w) for w in walkers])))
        if verbose and gen % verbose_every == 0:
            print(f"  [prod ] gen {gen:4d}: N={len(walkers):4d}  E_T={E_T:.4f}  E_gen={E_gen:.4f}")

    E_DMC = total_wE / total_w
    n_steps_taken = sum(pop_history)
    diag = dict(
        tau_eff_mean=(total_tau_eff / n_steps_taken) if n_steps_taken else tau,
        tau_eff_ratio=((total_tau_eff / n_steps_taken) / tau) if n_steps_taken else 1.0,
        n_branch_capped=total_capped,
        n_steps=n_steps_taken,
    )
    if observable_fn is not None and obs_series:
        o = np.array(obs_series)
        nb = max(2, min(20, len(o) // 2))
        n = len(o) - len(o) % nb
        blocks = o[:n].reshape(nb, -1).mean(axis=1)
        diag.update(observable_mean=float(o.mean()),
                    observable_err=float(blocks.std(ddof=1) / np.sqrt(nb)),
                    observable_series=o.tolist())
    return (E_DMC, walkers, np.array(pop_history), np.array(gen_wE),
            np.array(gen_w), diag)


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


# ################################################################################
# SECTION 8: Theory predictions (paper's Eq. 6: linear + beyond-mean-field)
# ################################################################################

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


# ################################################################################
# SECTION 9: High-level driver functions
# ################################################################################

def run_vmc(potential, alpha, N=None, Rs=1.0,
            sr_n_iters=15, sr_n_samples=300, sr_n_equil=40,
            prod_n_equil=500, prod_n_prod=3000,
            seed=0, verbose=False, safety=2.0, n_max_cap=400,
            adaptive_effort=True, target_rel_err=0.05, n_seeds_max=16,
            sr_per_seed=False):
    """
    Run VMC (with SR-optimized Jastrow healing length Rbar) for the given
    potential at the given alpha = kF^3 * v.

    potential : 'HS', 'SS12', 'SS24', a bare K0 float, or a dict {'K0':...}
    alpha     : k_F^3 * v (dimensionless interaction strength)
    N         : a closed shell (1,7,19,27,33,57,81,...); None picks the
                smallest one >= 33 that keeps the box safely larger than Rs
                (choose_N, with safety and n_max_cap).
    Rs        : sphere diameter, the unit of length.

    Returns a dict with the point's parameters (kF, EF, L, K_fermi, Rbar_opt,
    Rbar_traj, ...), delta, err, E, err_E and timings.
    """
    t0 = time.time()
    if N is None:
        N = choose_N(alpha, potential, Rs, safety=safety, n_min_floor=33, n_max_cap=n_max_cap)
    K0, v, R = resolve_potential(potential, Rs)
    sr = dict(n_iters=sr_n_iters, n_samples_per_iter=sr_n_samples, n_equil_per_iter=sr_n_equil)
    traj, Rbar_opt, _ = sr_optimize_Rbar(alpha, potential, N=N, Rs=Rs, seed=seed,
                                         verbose=verbose, **sr)
    t_sr = time.time() - t0

    kF = kF_from_alpha(alpha, v)
    L = (N / (kF**3 / (6 * np.pi**2))) ** (1 / 3)
    EF = 0.5 * kF**2
    vmc = VMCSampler(N, L, Rs, Rbar_opt, K0=K0, seed=seed + 1000)
    T0 = 0.5 * np.sum(vmc.basis.ksq)

    # Extra seeds reseed the chain at fixed Rbar and geometry; sr_per_seed=True
    # re-optimizes Rbar too (measured unnecessary, see VMC_SR_SEED_OFFSET).
    Rbar_per_seed = []

    def _resample(sd):
        rb = Rbar_opt
        if sr_per_seed:
            _, rb, _ = sr_optimize_Rbar(alpha, potential, N=N, Rs=Rs,
                                        seed=sd + VMC_SR_SEED_OFFSET, verbose=False, **sr)
        Rbar_per_seed.append(float(rb))
        return VMCSampler(N, L, Rs, rb, K0=K0, seed=sd)

    vinfo = _vmc_delta_with_effort(
        vmc, N, EF, T0, resample_fn=_resample, adaptive_effort=adaptive_effort,
        n_equil=prod_n_equil, n_prod=prod_n_prod, n_blocks=25, seed_base=seed + 2000,
        target_rel_err=target_rel_err, n_seeds_max=n_seeds_max, verbose=verbose,
        label=_flag_label(potential=potential, alpha=alpha, N=N))
    return dict(potential=potential if isinstance(potential, str) else "custom",
                alpha=alpha, N=N, Rs=Rs, K0=K0, v=v, R=R, kF=kF, EF=EF, L=L,
                K_fermi=vmc.basis.K_fermi, Rbar_opt=Rbar_opt, Rbar_traj=traj.tolist(),
                Rbar_per_seed=Rbar_per_seed, t_sr=t_sr, t_total=time.time() - t0,
                **_vmc_record_fields(vinfo))


# ################################################################################
# SECTION 9B: Trial-wavefunction preparation, shared by run_dmc and
# run_dmc_population_check so SR runs once per point however many DMC runs
# reuse the result.
# ################################################################################

def _prepare_trial_wavefunction(potential, alpha, N, Rs, seed, verbose, sr_kwargs):
    """SR-optimize Rbar once; return everything downstream VMC/DMC calls need."""
    K0, v, R = resolve_potential(potential, Rs)
    kF = kF_from_alpha(alpha, v)
    n_dens = kF**3 / (6 * np.pi**2)
    L = (N / n_dens) ** (1 / 3)
    EF = 0.5 * kF**2
    traj, Rbar_opt, vmc = sr_optimize_Rbar(alpha, potential, N=N, Rs=Rs, seed=seed,
                                            verbose=verbose, **sr_kwargs)
    # SR hands back its sampler at the LAST iterate; the record, choose_tau and
    # the VMC driver all use the tail average. Guide DMC with that same Rbar, or
    # the VMC and DMC records of one point describe two trial functions.
    vmc.set_Rbar(Rbar_opt)
    T0 = 0.5 * np.sum(vmc.basis.ksq)
    return dict(vmc=vmc, Rbar_opt=Rbar_opt, K0=K0, v=v, R=R, kF=kF, EF=EF, L=L, T0=T0)


# ################################################################################
# SECTION 9A-bis: RUN DIFFICULTY -- one geometry-free measure of how hard a
# point is, and the effort policy keyed off it.
# ################################################################################
#
# WHY NOT alpha. Every pathology this policy controls is a collapse of the
# signal-to-noise of Delta, and small alpha is only one way to reach it: tight
# confinement gets there at fixed alpha, the balanced gas has no alpha, and the
# difficulty is not even monotonic along a sweep axis. So the gate is one
# measured quantity, the significance of the interaction signal in a VMC pilot,
#     Z = (E - T0) / err_block(E),
# rather than the per-sample S = (E - T0) / sigma(E_L), which carries ~80% error
# at weak coupling and can come out negative. Z degrades gracefully (-> 0 when
# the interaction is invisible), and Z < 8 / Z >= 20 separated the points where
# DMC failed at weak coupling from those where it worked. (Counting pairs in the
# Jastrow's range instead is not even monotonic in alpha.)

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


def _vmc_sample(vmc, n_sweeps):
    """Local energies of n_sweeps successive sweeps of an equilibrated sampler."""
    out = []
    for _ in range(n_sweeps):
        vmc.sweep()
        out.append(vmc.local_energy())
    return np.array(out)


def _near_tier_edge(Z_ref):
    return any(t / DIFFICULTY_EDGE_RATIO <= Z_ref <= t * DIFFICULTY_EDGE_RATIO
               for t in (DIFFICULTY_Z_HARD, DIFFICULTY_Z_EASY))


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


def _interaction_sign(vmc):
    """The physical sign of Delta for this sampler's Hamiltonian: +1 for
    repulsion, -1 for attraction (an `interaction_sign` attribute, SECTION 11).
    Z and the wrong-sign flags measure Delta in that direction; otherwise an
    attractive point would read Z < 0 and go to tier 2 however clean."""
    return float(getattr(vmc, "interaction_sign", 1.0))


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


def point_seed(seed_base, *coords):
    """Deterministic seed for one sweep point: seed_base plus a 31-bit BLAKE2b
    digest of the coordinates' repr. Stable across processes (Python's str
    hash is salted per process, so workers would disagree) and free of the
    collisions of int(1000 * alpha). Under numpy 2 repr(np.float64(x)) differs
    from repr(x), so a numpy grid seeds differently from the same floats.
    """
    import hashlib
    key = "|".join(repr(c) for c in coords).encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return int(seed_base) + (int.from_bytes(digest, "big") % (2 ** 31 - 1))


def _flag_label(**fields):
    """Short "who is this" tag for an attention warning, e.g.
    "potential=HS alpha=0.005 N=7". Warnings are printed mid-sweep, where a
    bare message is useless without knowing which point raised it."""
    return " ".join(f"{k}={v}" for k, v in fields.items() if v is not None)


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
# are nearly honest (DMC_PP_BLOCK_TRUST): tier-2 replicates read k <= 1.5 at
# 30 of 33 points, and 41 two-population checks all shifted by < 0.9 sigma.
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


def _vmc_delta(vmc, N, EF, T0, n_equil=300, n_prod=1500, n_blocks=20):
    """(delta, err_delta, mean_E, err_E) for an SR-optimized sampler of any
    geometry; a 4-tuple wrapper over _vmc_delta_full."""
    d = _vmc_delta_full(vmc, N, EF, T0, n_equil=n_equil, n_prod=n_prod,
                        n_blocks=n_blocks)
    return d['delta'], d['err_delta'], d['E'], d['err_E']


# How much a VMC block error understates the honest one. VMC's only correlation
# is Metropolis autocorrelation (1-2 sweeps), which ~60-sweep blocks capture:
# blocking curves are flat and seed scatter over block error is ~1.1-1.3. 1.5 is
# a conservative round number, unlike DMC_BLOCK_TRUST.
VMC_BLOCK_TRUST = 1.5

# sr_per_seed=True (off) re-optimizes Rbar for every VMC seed. It moved Rbar by
# 1.6-2.1 within a run without changing the scatter, so Delta is insensitive to
# where SR lands, and it costs 2.2-2.5x. Its SR streams start at this offset.
VMC_SR_SEED_OFFSET = 5000


# HOW MANY SEEDS, decided before any of them runs: from the pilot that set the
# tier (then discarded), enough that a block_trust-inflated pilot error would
# meet target_rel_err, between 4 and n_seeds_max (n_seeds_max if the pilot
# Delta is not positive). An adaptive stop conditions on the values averaged,
# and with the skewed weak-coupling estimator (a run that misses the rare
# contact events reads high AND looks precise) agreeing seeds are the high ones:
# one point stopped at 1.85x the linear term where eight runs give 1.20x. False
# restores the adaptive rule, with the pilot itself reported at tier 0.
VMC_SEEDS_FROM_PILOT = True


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
    """VMC with the effort policy. A pilot run measures Z and the tier, and
    with VMC_SEEDS_FROM_PILOT is set aside: the reported value is the mean of
    fresh seeds (HOW MANY SEEDS), with error max(seed scatter, block error of
    the mean). A single run's error is block_trust * its block error.
    adaptive_effort=False, or no resample_fn, reports the pilot alone.

    A negative Delta never triggers more seeds: escalating because a value
    came out low pulls low draws up and leaves high ones alone, biasing weak
    coupling. It is flagged (negative_sample, negative_reported) instead.

    Returns the _vmc_delta_full dict with the averaged delta/err_delta, plus
    n_seeds, err_block, err_scatter, seed_target_met and the flags.
    """
    block_trust = VMC_BLOCK_TRUST if block_trust is None else float(block_trust)
    sign = _interaction_sign(vmc)
    # extend the pilot near a tier edge only if it is never the reported value
    sets_pilot_aside = bool(adaptive_effort and resample_fn is not None and VMC_SEEDS_FROM_PILOT)
    info = _difficulty_pilot(vmc, N, EF, T0, n_equil=n_equil, n_prod=n_prod,
                             n_blocks=n_blocks, extend=sets_pilot_aside)
    eff = resolve_effort(info['tier'], enabled=adaptive_effort)
    err_block = info['err_delta']
    out = dict(info)
    out.update(n_seeds=1, err_block=err_block, err_scatter=None,
               seed_target_met=None, negative_sample=bool(sign * info['delta'] < 0),
               negative_reported=bool(sign * info['delta'] < 0), per_seed_delta=[],
               vmc_block_trust=block_trust, effort_applied=bool(eff['applied']))
    if ((eff['tier'] == 0 and not VMC_SEEDS_FROM_PILOT) or not eff['applied']
            or resample_fn is None):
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
    n_fixed = (_pilot_seed_count(info['delta'], err_per_run, target_rel_err, block_trust,
                                 n_seeds_max) if VMC_SEEDS_FROM_PILOT else None)
    seed_info = _adaptive_seed_average(
        _sample, target_rel_err=target_rel_err, block_trust=block_trust,
        n_seeds_max=n_seeds_max, require_nonneg=False,
        seed_base=seed_base, verbose=verbose, n_seeds=n_fixed)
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
def _healing_lengths_str(vmc):
    """The sampler's Jastrow healing length(s) for an error message. The
    balanced sampler has jastrow_ud and jastrow_ss (None without the
    same-species channel) rather than one .jastrow, so read whichever exist."""
    js = (getattr(vmc, a, None) for a in ("jastrow", "jastrow_ss", "jastrow_ud"))
    return ", ".join(f"{j.Rbar:.3g}" for j in js if j is not None)


def _check_vmc_sampled_interaction(out, N, EF, vmc):
    """Raise if the reported VMC value never sampled the interaction -- see
    the comment above. Same ten-orders margin as DMC_ZERO_VARIANCE_RTOL, so it
    cannot fire on a merely precise point."""
    err_E = out['err_delta'] * N * EF
    if err_E > DMC_ZERO_VARIANCE_RTOL * max(abs(out['E']), 1.0):
        return
    detail = ""
    L = getattr(vmc, "L", None)
    if L:
        volume = L * L * getattr(vmc, "Lz", L)
        detail = (f" Geometry: mean spacing {(volume / N) ** (1 / 3):.3g}, Jastrow healing "
                  f"length(s) {_healing_lengths_str(vmc)} beyond Rs={vmc.Rs:.3g}.")
    raise ValueError(
        f"VMC returned a zero-variance energy (Delta={out['delta']:.3g} +/- "
        f"{out['err_delta']:.3g} from {out['n_seeds']} seed(s)): no sample held a "
        f"pair inside the Jastrow's active range, so E is the noninteracting T0 and "
        f"Delta is 0 to roundoff.{detail} Pairs that close are too rare at this "
        f"density for this run length -- raise the production length or the seed "
        f"count, or accept that alpha is too small for VMC to resolve Delta at this N.")


# A stochastic estimator cannot have zero variance: an error far below
# machine-relative precision means no walker's pair ever entered the Jastrow's
# range, so E = T0 exactly. The 1/err-weighted tau fit would then pin itself to
# that spurious zero with a ~1e-17 error bar, so this raises instead.
DMC_ZERO_VARIANCE_RTOL = 1e-12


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

# The same fallback for the pair-product step, whose blocks span more
# correlation times. Measured the same ways: replicate scatter (medians
# 1.05-1.45 by gas and coupling, 40 points) and tau-fit residuals (1.15-1.22
# polarized and slab, 1.55 balanced; the same estimator gives 2.25 for the
# standard step). Against the weak-coupling expansions (41 points) it still
# gives chi2/dof ~ 0.55. A larger measured k still wins.
DMC_PP_BLOCK_TRUST = 1.5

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


def _check_dmc_sampled_interaction(E_dmc, err_E, pop_mean, n_target, tau, n_gen, vmc):
    """Raise if a DMC run never sampled the interaction -- see
    DMC_ZERO_VARIANCE_RTOL. No-op for any run with genuine statistics; the
    margin is about ten orders of magnitude, so it cannot fire on a merely
    well-converged point."""
    if err_E > DMC_ZERO_VARIANCE_RTOL * max(abs(E_dmc), 1.0):
        return
    N = getattr(vmc, "N", None) or (getattr(vmc, "N_up", 0) + getattr(vmc, "N_down", 0))
    detail = ""
    if N and getattr(vmc, "L", None):
        spacing = vmc.L / N ** (1 / 3)
        travel = np.sqrt(tau * max(n_gen, 1))
        detail = (f" Geometry: box L={vmc.L:.3g}, mean spacing={spacing:.3g}, "
                  f"Jastrow active range from Rs={vmc.Rs:.3g} to {_healing_lengths_str(vmc)}, "
                  f"rms walker travel over the run sqrt(tau*n_gen)={travel:.3g} "
                  f"-- i.e. {travel / spacing:.2f} spacings.")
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
        f"small for DMC to resolve Delta at this N. Passing "
        f"init_walkers(n_decorrelate=...) larger only fixes the STARTING "
        f"ensemble, not a run that cannot mix.")


def _dmc_delta_at_tau(vmc, N, EF, T0, tau, n_walkers, dmc_equil_gen, dmc_prod_gen,
                       kappa, seed, init_walkers_fn=None, run_population_fn=None,
                       verbose=False):
    """One fixed-node DMC run at a single tau, on top of the given (already
    SR-optimized) trial wavefunction. Returns (delta_dmc, err_delta_dmc,
    E_dmc, err_E_dmc, pop_mean).

    init_walkers_fn(vmc, n_walkers, seed) -> list of Walkers and
    run_population_fn(walkers, tau, E_T_init, seed, n_equil_gen, n_prod_gen,
    n_target) -> the
    run_dmc_population-style 5-tuple default to the plain single-species
    case; other modules pass closures around their own geometry's versions."""
    if init_walkers_fn is None:
        init_walkers_fn = lambda vmc, n_walkers, seed: init_walkers(
            vmc, n_walkers=n_walkers, seed=seed)
    if run_population_fn is None:
        run_population_fn = lambda walkers, tau, E_T_init, seed, n_eq, n_pr, n_tgt: run_dmc_population(
            walkers, vmc.basis, vmc.jastrow, vmc.L, vmc.Rs, tau=tau, E_T_init=E_T_init,
            V0=vmc.V0, n_equil_gen=n_eq, n_prod_gen=n_pr,
            n_target=n_tgt, kappa=kappa, seed=seed, verbose=verbose)

    walkers = init_walkers_fn(vmc, n_walkers, seed)
    E_T_init = np.mean([w.E_L for w in walkers])
    E_dmc, _, pop_hist, gen_wE, gen_w, diag = run_population_fn(
        walkers, tau, E_T_init, seed + 1, dmc_equil_gen, dmc_prod_gen, n_walkers)
    _, err_dmc_E = blocked_ratio_error(gen_wE, gen_w, n_blocks=20)
    # diagnostic only: it still falls short of replicate scatter (autocorr_ratio_error)
    _, err_auto_E, tau_int_gen, _ = autocorr_ratio_error(gen_wE, gen_w)
    diag = dict(diag, err_E_autocorr=err_auto_E, tau_int_gen=tau_int_gen,
                autocorr_over_block=(err_auto_E / err_dmc_E if err_dmc_E else np.nan))
    pop_mean = float(pop_hist.mean())
    _check_dmc_sampled_interaction(E_dmc, err_dmc_E, pop_mean, n_walkers, tau,
                                    dmc_equil_gen + dmc_prod_gen, vmc)
    return ((E_dmc - T0) / N / EF, err_dmc_E / N / EF, E_dmc, err_dmc_E,
             pop_mean, diag)


# ################################################################################
# SECTION 9C: The DMC point -- tau -> 0 extrapolation, per-point block trust,
# the effort policy and the population-control check, shared by every module.
# ################################################################################

def _inflate_tau_fit_error(err_prop, chi2_red, block_trust):
    """(err_dmc, calibrated chi2_red): err_prop * max(block_trust,
    sqrt(chi2_red)), one-sided, and chi2_red / block_trust^2. The raw chi2_red
    comes from understated block errors, so its expectation is block_trust^2;
    judge fit quality on the calibrated one. Separate from the fit so a
    block_trust measured afterwards can be applied without rerunning."""
    err = err_prop * max(block_trust, np.sqrt(chi2_red if chi2_red else 0.0))
    return err, (None if chi2_red is None else chi2_red / block_trust**2)


def _tau_extrap_core(vmc, N, EF, T0, taus, n_walkers, dmc_equil_gen, dmc_prod_gen,
                      kappa, seed, fit_degree=1, equal_projection_time=True,
                      init_walkers_fn=None, run_population_fn=None, verbose=False,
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
            eq_gen, pr_gen, kappa, seed + 10 * (i + 1),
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

    # Fit against the measured tau_eff: the acceptance depends on tau, so
    # tau_eff = p tau is nonlinear in tau. The fit is linear because the
    # accept/reject leaves the reweighting error O(tau) (Umrigar et al.).
    x_arr = tau_effs_arr if (DMC_USE_TAU_EFF and len(tau_effs_arr) == len(taus_arr)) else taus_arr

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
               fit_degree=1, n_walkers=100, dmc_equil_gen=100, dmc_prod_gen=250, kappa=0.5,
               equal_projection_time=True, block_trust=None, adaptive_effort=True,
               effort_overrides=None, verbose=False, vmc_kwargs=None,
               init_walkers_fn=None, run_population_fn=None, pair_propagator=False):
    """Everything a DMC point does once its trial wavefunction exists, shared by
    every module's DMC driver. The driver supplies the sampler, the energy
    scales, the safe time step tau_max, a label for warnings and, for a
    geometry other than bulk 3D, the two walker hooks _dmc_delta_at_tau takes.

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

    pair_propagator=True (the driver's hooks take the pair-product step) skips
    3 and 5 (PP_EFFORT), floors block_trust at DMC_PP_BLOCK_TRUST and tags the
    record method='dmc_pp'.

    Returns the record fields every module's DMC record shares; the driver adds
    its identity and geometry fields."""
    walk = dict(init_walkers_fn=init_walkers_fn, run_population_fn=run_population_fn)
    vmc_diag = _difficulty_pilot(vmc, N, EF, T0, extend=adaptive_effort, **(vmc_kwargs or {}))
    eff = resolve_effort(vmc_diag['tier'], enabled=adaptive_effort, overrides=effort_overrides,
                         pair_propagator=pair_propagator)
    if pair_propagator and block_trust is None:
        block_trust = DMC_PP_BLOCK_TRUST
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
                                          dmc_prod_gen, kappa, seed + 5000 + 17 * m,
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
                           kappa, fit_seed, fit_degree=fit_degree,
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
            dmc_equil_gen, dmc_prod_gen, kappa, seed + 9000, verbose=verbose,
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


def run_dmc(potential, alpha, N=None, Rs=1.0, taus=None, n_taus=3,
            tau_safety=0.1, fit_degree=1, n_walkers=100,
            dmc_equil_gen=100, dmc_prod_gen=250, kappa=0.5,
            sr_kwargs=None, seed=0, verbose=False, safety=2.0, n_max_cap=200,
            equal_projection_time=True, block_trust=None,
            adaptive_effort=True, effort_overrides=None,
            n_min_floor=DMC_N_MIN_FLOOR,
            pair_propagator=False, pp_tau_EF=None, pp_proj_equil_EF=2.0, pp_proj_prod_EF=5.0):
    """
    tau -> 0 fixed-node DMC, the module's only DMC driver: the SR-optimized
    trial wavefunction at several tau, extrapolated by _dmc_point.

    N : a closed shell; None picks the smallest one >= n_min_floor
        (DMC_N_MIN_FLOOR) that keeps the box larger than Rs (choose_N).
    taus : explicit schedule; None halves down from choose_tau's ceiling.
    fit_degree : 1 (the error is linear in tau); 2 only with >= 4 taus.
    block_trust : floor for the block-error understatement (default
        DMC_BLOCK_TRUST, or DMC_PP_BLOCK_TRUST for the pair-product step); a
        larger measured value is used where replicates ran.

    pair_propagator=True uses the pair-product step (SECTION 13): tau_max =
    pp_tau_EF/EF (default PP_TAU_EF) and generation counts from the projection
    times pp_proj_equil_EF, pp_proj_prod_EF (units of 1/EF), with its own
    effort and error-bar calibration (PP_EFFORT, DMC_PP_BLOCK_TRUST). The
    record is then tagged method='dmc_pp'.

    Returns the point's parameters, delta_vmc/err_vmc, delta_dmc/err_dmc, the
    per-tau data and fit diagnostics, and the effort fields.
    """
    if N is None:
        N = choose_N(alpha, potential, Rs, safety=safety, n_min_floor=n_min_floor,
                     n_max_cap=n_max_cap)
    t0 = time.time()
    prep = _prepare_trial_wavefunction(potential, alpha, N, Rs, seed, verbose, sr_kwargs or {})
    tau_max = choose_tau(prep['kF'], prep['Rbar_opt'], Rs, safety=tau_safety)
    walk, pp = {}, {}
    if pair_propagator:
        # SECTION 13: tau set by the spacing, projection set in 1/E_F
        tau_max = (PP_TAU_EF if pp_tau_EF is None else pp_tau_EF) / prep['EF']
        dmc_equil_gen = int(np.ceil(pp_proj_equil_EF / (prep['EF'] * tau_max)))
        dmc_prod_gen = int(np.ceil(pp_proj_prod_EF / (prep['EF'] * tau_max)))
        walk = pp_walk_hooks_polarized(prep['vmc'], kappa=kappa, verbose=verbose)
        pp = dict(pair_propagator=True, tau_max=tau_max)
    fields = _dmc_point(
        prep['vmc'], N, prep['EF'], prep['T0'], tau_max,
        _flag_label(potential=potential, alpha=alpha, N=N), seed=seed, fit_seed=seed,
        taus=taus, n_taus=n_taus, fit_degree=fit_degree, n_walkers=n_walkers,
        dmc_equil_gen=dmc_equil_gen, dmc_prod_gen=dmc_prod_gen, kappa=kappa,
        equal_projection_time=equal_projection_time, block_trust=block_trust,
        adaptive_effort=adaptive_effort, effort_overrides=effort_overrides, verbose=verbose,
        pair_propagator=pair_propagator, **walk)
    return dict(potential=potential if isinstance(potential, str) else "custom", **pp,
                alpha=alpha, N=N, Rs=Rs, K0=prep['K0'], v=prep['v'], R=prep['R'],
                kF=prep['kF'], EF=prep['EF'], L=prep['L'], K_fermi=prep['vmc'].basis.K_fermi,
                Rbar_opt=prep['Rbar_opt'], t_total=time.time() - t0, **fields)



def _population_check_core(vmc, N, EF, T0, tau, n_walkers_list, dmc_equil_gen,
                            dmc_prod_gen, kappa, seed, init_walkers_fn=None,
                            run_population_fn=None, verbose=False,
                            block_trust=None):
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
            vmc, N, EF, T0, tau, n_walkers, dmc_equil_gen, dmc_prod_gen, kappa,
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
# SECTION 9D: Adaptive seed averaging -- pay for extra statistics only where the
# run itself shows they are needed.
# ################################################################################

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


def _adaptive_seed_average(sample_fn, target_rel_err=0.05, block_trust=1.5,
                            n_seeds_max=16, n_seeds_escalated_min=4,
                            require_nonneg=True, seed_base=0, verbose=False, n_seeds=None):
    """Average one prepared calculation over independent seeds.
    sample_fn(seed) -> (delta, err) runs the production stage at a fixed
    trial wavefunction.

    n_seeds given (the drivers' use, see HOW MANY SEEDS): exactly that many
    seeds, no stopping test. Otherwise the older adaptive rule: a lone run is
    accepted if its block error is within target_rel_err / block_trust, and
    else seeds are added until the seed-scatter error is within target_rel_err.
    That rule conditions the stop on the values, which biases a skewed
    estimator; require_nonneg (escalate on a negative sample) does the same and
    every caller here passes False.

    Returns delta, err (seed scatter when more than one seed ran, else
    block_trust * the block error), err_block, err_scatter, n_seeds,
    per_seed_delta, per_seed_err, target_met, escalated, negative_sample.
    """
    deltas, errs = [], []

    def take(seed):
        d, e = sample_fn(seed)
        deltas.append(float(d)); errs.append(float(e))
        if verbose:
            print(f'    seed {seed}: delta={d:.6g} +/- {e:.2g}')

    if n_seeds is not None:
        for k in range(int(n_seeds)):
            take(seed_base + k)
        n = len(deltas)
        mean = float(np.mean(deltas))
        scatter = float(np.std(deltas, ddof=1) / np.sqrt(n)) if n > 1 else None
        block = float(np.sqrt(np.sum(np.array(errs) ** 2)) / n)
        met = bool(abs(mean) > 0 and max(scatter or 0.0, block) / abs(mean) <= target_rel_err)
        return dict(delta=mean, err=(scatter if scatter is not None else block * block_trust),
                    err_block=block, err_scatter=scatter, n_seeds=n,
                    per_seed_delta=list(deltas), per_seed_err=list(errs), target_met=met,
                    escalated=True, negative_sample=bool(any(d < 0 for d in deltas)))

    take(seed_base)
    lone_block_ok = (abs(deltas[0]) > 0 and
                     errs[0] / abs(deltas[0]) <= target_rel_err / block_trust)
    neg = (deltas[0] < 0) if require_nonneg else False

    if lone_block_ok and not neg:
        # Well-behaved regime: the single run is precise enough that even a
        # block_trust-fold understated error bar would still meet the target.
        return dict(delta=deltas[0], err=errs[0] * block_trust,
                    err_block=errs[0], err_scatter=None, n_seeds=1,
                    per_seed_delta=list(deltas), per_seed_err=list(errs),
                    target_met=True, escalated=False, negative_sample=False)

    # Escalate. A scatter estimate from 2 points has 1 d.o.f. and is nearly
    # meaningless, so go to n_seeds_escalated_min before testing it at all.
    while len(deltas) < n_seeds_max:
        take(seed_base + len(deltas))
        if len(deltas) < max(3, n_seeds_escalated_min):
            continue
        mean = float(np.mean(deltas))
        scatter = float(np.std(deltas, ddof=1) / np.sqrt(len(deltas)))
        if abs(mean) > 0 and scatter / abs(mean) <= target_rel_err:
            break

    mean = float(np.mean(deltas))
    scatter = float(np.std(deltas, ddof=1) / np.sqrt(len(deltas)))
    block = float(np.sqrt(np.sum(np.array(errs) ** 2)) / len(errs))
    met = bool(abs(mean) > 0 and scatter / abs(mean) <= target_rel_err)
    return dict(delta=mean, err=scatter, err_block=block, err_scatter=scatter,
                n_seeds=len(deltas), per_seed_delta=list(deltas),
                per_seed_err=list(errs), target_met=met, escalated=True,
                negative_sample=bool(any(d < 0 for d in deltas)))


def run_dmc_population_check(potential, alpha, N=None, Rs=1.0, tau=None,
                              n_walkers_list=(50, 150), tau_safety=0.1,
                              dmc_equil_gen=100, dmc_prod_gen=250, kappa=0.5,
                              sr_kwargs=None, seed=0, verbose=False, safety=2.0, n_max_cap=200):
    """Population-control check at one point: the same trial wavefunction and
    tau at each population in n_walkers_list (_population_check_core)."""
    sr_kwargs = sr_kwargs or {}
    if N is None:
        N = choose_N(alpha, potential, Rs, safety=safety, n_min_floor=DMC_N_MIN_FLOOR, n_max_cap=n_max_cap)

    prep = _prepare_trial_wavefunction(potential, alpha, N, Rs, seed, verbose, sr_kwargs)
    vmc, Rbar_opt, kF, EF, T0 = prep['vmc'], prep['Rbar_opt'], prep['kF'], prep['EF'], prep['T0']
    if tau is None:
        tau = choose_tau(kF, Rbar_opt, Rs, safety=tau_safety)

    chk = _population_check_core(vmc, N, EF, T0, tau, n_walkers_list,
                                  dmc_equil_gen, dmc_prod_gen, kappa, seed,
                                  verbose=verbose)
    return dict(potential=potential if isinstance(potential, str) else "custom",
                alpha=alpha, N=N, tau=tau, Rbar_opt=Rbar_opt, **chk)


def run_dmc_finite_size_check(potential, alpha, N=None, N2=None, Rs=1.0,
                               safety=2.0, n_max_cap=200, **dmc_kwargs):
    """Residual finite-size check: run_dmc at N and at N2 (default the next
    closed shell). The T0 subtraction removes the leading effect; what remains,
    |delta(N) - delta(N2)|, is added in quadrature to err_dmc. Returns the
    N-run's record plus N2, delta_dmc_N2, err_dmc_N2, finite_size_residual and
    both raw results."""
    if N is None:
        N = choose_N(alpha, potential, Rs, safety=safety, n_min_floor=DMC_N_MIN_FLOOR, n_max_cap=n_max_cap)
    if N2 is None:
        bigger = [n for n in magic_numbers(n_max_cap) if n > N]
        if not bigger:
            raise ValueError(f"No closed shell above N={N} within n_max_cap={n_max_cap}; "
                              f"raise n_max_cap or pass N2 explicitly.")
        N2 = bigger[0]

    result_N = run_dmc(potential, alpha, N=N, Rs=Rs, **dmc_kwargs)
    result_N2 = run_dmc(potential, alpha, N=N2, Rs=Rs, **dmc_kwargs)

    residual = abs(result_N['delta_dmc'] - result_N2['delta_dmc'])
    err_combined = float(np.sqrt(result_N['err_dmc']**2 + residual**2))

    out = dict(result_N)
    out.update(N2=N2, delta_dmc_N2=result_N2['delta_dmc'], err_dmc_N2=result_N2['err_dmc'],
               finite_size_residual=residual, err_dmc=err_combined,
               result_N=result_N, result_N2=result_N2)
    return out


# ################################################################################
# SECTION 10: Tidy-format results, sweep, and Figure 1 reproduction
# ################################################################################
#
# Raw records (what the JSON caches hold) have per-method schemas; the tidy
# frames below give one row per (point, method) with common delta/err columns.

def _format_geometry(r):
    """Geometry summary for verbose sweep output, for every module: kF, the
    finite system's own threshold K_fermi, the box, the density derived from N
    and the box, and Lz and gamma when confined."""
    N, L, Lz = r.get("N"), r.get("L"), r.get("Lz")
    parts = []
    if r.get("kF") is not None:
        parts.append(f"kF={r['kF']:.4f}")
    if r.get("K_fermi") is not None:
        parts.append(f"K={r['K_fermi']:.4f}")
    if L is not None:
        parts.append(f"L={L:.3f}")
    if Lz is not None:
        parts.append(f"Lz={Lz:.3f}")
        if r.get("gamma") is not None:
            parts.append(f"gam={r['gamma']:.4f}")
    if N and L:
        n = N / (L ** 2 * Lz) if Lz else N / L ** 3
        parts.append(f"n={n:.5f}")
    return "  ".join(parts)


# Diagnostics every tidy frame carries. A record written before a field existed
# gives None there, so every cache on disk still loads.
_TIDY_DIAGNOSTICS = ("n_tau_points", "tau_fit_chi2_reduced", "dmc_block_trust",
                     "block_trust_measured", "block_trust_triggered", "n_walkers_used", "n_seeds", "err_block",
                     "err_scatter", "seed_target_met", "difficulty_tier", "effort_applied",
                     "effort_cost_factor", "negative_sample", "negative_reported",
                     "population_bias_significant")


def _records_to_frame(records, identity, has_eps=False, coerce=None):
    """Tidy DataFrame with one row per raw record, shared by every module.

    Columns are the module's `identity` fields; then method and the value columns
    delta, err[, eps], E, err_E, tau, pop_mean, taken from the *_dmc keys of a DMC
    record, with the VMC estimate a DMC run also made as delta_vmc_companion /
    err_vmc_companion (a per-row DMC <= VMC check without a merge); then t_total and
    _TIDY_DIAGNOSTICS. `coerce` maps a column to a function applied to its value.
    A DataFrame passed in is returned unchanged."""
    if isinstance(records, pd.DataFrame):
        return records
    values = ["method", "delta", "err"] + (["eps"] if has_eps else []) + [
        "E", "err_E", "tau", "pop_mean", "delta_vmc_companion", "err_vmc_companion", "t_total"]
    cols = list(identity) + values + list(_TIDY_DIAGNOSTICS)
    rows = []
    for r in records:
        method = record_method(r)
        s = "_dmc" if method in DMC_METHODS else ""
        row = {k: r.get(k) for k in identity}
        row.update({k: fn(row[k]) for k, fn in (coerce or {}).items()})
        row.update(method=method, delta=r[f"delta{s}"], err=r[f"err{s}"],
                   E=r.get(f"E{s}"), err_E=r.get(f"err_E{s}"), t_total=r.get("t_total"))
        if has_eps:
            row["eps"] = r[f"eps{s}"]
        dmc = method in DMC_METHODS
        row.update(tau=r.get("tau") if dmc else np.nan, pop_mean=r.get("pop_mean") if dmc else np.nan,
                   delta_vmc_companion=r.get("delta_vmc") if dmc else np.nan,
                   err_vmc_companion=r.get("err_vmc") if dmc else np.nan)
        row.update({k: r.get(k) for k in _TIDY_DIAGNOSTICS})
        row["n_tau_points"] = len(r["tau_list"]) if r.get("tau_list") is not None else np.nan
        rows.append(row)
    return pd.DataFrame(rows, columns=cols)


# A negative SAMPLE is raised only if the reported mean is within this many
# sigma of zero: the mean is unclipped and unbiased, so one negative draw behind
# a 9-sigma mean is just precision at small Delta.
NEGATIVE_SAMPLE_SIGMA = 2.0


def _reported_delta_err(record):
    """(Delta, error) as the record reports them, whichever schema it uses:
    delta/err for a VMC-style row, delta_dmc/err_dmc for a DMC one. (None, None)
    for a record carrying neither."""
    for d, e in (("delta_dmc", "err_dmc"), ("delta", "err")):
        if record.get(d) is not None and record.get(e) is not None:
            return float(record[d]), float(record[e])
    return None, None


def print_attention_summary(records, label_fields=("potential", "alpha", "kFas", "N")):
    """Print, at the end of a sweep, every point that raised a flag: a
    wrong-sign reported Delta (negative_reported), a wrong-sign sample under a
    mean within NEGATIVE_SAMPLE_SIGMA of zero (negative_sample), or a
    significant population shift. Per-point prints from workers can be lost;
    these fields travel home in the record. Returns the flagged records.
    """
    def _raises(r):
        if r.get("negative_reported") or r.get("population_bias_significant"):
            return True
        if not r.get("negative_sample"):
            return False
        delta, err = _reported_delta_err(r)
        # No reported value to judge it against: raise.
        if delta is None or not err:
            return True
        return abs(delta) < NEGATIVE_SAMPLE_SIGMA * err

    flagged = [r for r in records if _raises(r)]
    if not flagged:
        return []

    def _label(r):
        return _flag_label(**{k: r.get(k) for k in label_fields if r.get(k) is not None})

    print(f"\n{'=' * 72}\nATTENTION: {len(flagged)} of {len(records)} points raised a flag")
    for r in sorted(flagged, key=lambda r: (str(r.get("method")), r.get("alpha") or 0)):
        why = []
        delta, err = _reported_delta_err(r)
        if r.get("negative_reported"):
            why.append(f"REPORTED delta<0 ({delta:.3g})" if delta is not None
                       else "REPORTED delta<0")
        elif r.get("negative_sample"):
            why.append(f"a sample delta<0, and the mean is {abs(delta) / err:.1f} "
                       f"sigma from zero" if delta is not None and err
                       else "a sample delta<0")
        if r.get("population_bias_significant"):
            why.append("population bias")
        tier = r.get("difficulty_tier")
        tier_s = f" tier={tier}" if tier is not None else ""
        print(f"  {str(r.get('method')):11s} {_label(r):34s}{tier_s:9s} {', '.join(why)}")
    print("These points' central values should not be read off a plot without a "
          "second look.\n" + "=" * 72)
    return flagged


def records_to_dataframe(records):
    """Tidy DataFrame from raw run_vmc/run_dmc records (e.g. a JSON cache).
    K_fermi is a diagnostic only (OrbitalBasis)."""
    return _records_to_frame(records, ("potential", "alpha", "N", "Rs", "K0", "v", "R", "kF", "EF",
                                       "L", "K_fermi", "Rbar_opt"))


def load_results(save_path=os.path.join(DIR, "qmc_sweep_results.json")):
    """Load a sweep_and_compare JSON file directly into a tidy DataFrame,
    e.g. for interactive filtering without rerunning anything:
        df = load_results("qmc_sweep_results.json")
        df[(df.potential == 'HS') & (df.method == 'dmc') & (df.alpha < 1)]
    """
    with open(save_path) as f:
        records = json.load(f)
    return records_to_dataframe(records)


def _filter_values(df, column, select_values, atol=1e-9):
    """Keep only rows whose `column` matches one of select_values (within
    atol)."""
    if select_values is None or df.empty:
        return df
    mask = np.zeros(len(df), dtype=bool)
    for v in select_values:
        mask |= np.isclose(df[column].to_numpy(), v, atol=atol)
    return df[mask]


def _load_json_cache(save_path):
    """Load a sweep's incremental JSON cache (a list of raw run_* records), or
    an empty list if save_path doesn't exist yet."""
    if os.path.exists(save_path):
        with open(save_path) as f:
            return json.load(f)
    return []


def _json_cache_saver(results, save_path):
    """Return a zero-argument save() closure that dumps the (mutable)
    `results` list to save_path as JSON -- called after every new point in a
    sweep so a long run can be interrupted and resumed. `results` is
    captured by reference: callers append to the same list."""
    def save():
        with open(save_path, "w") as f:
            json.dump(results, f, indent=2)
    return save


# ################################################################################
# Sweep execution: the same task list, run serially or across worker processes
# ################################################################################
#
# Every sweep builds a list of SweepTask, one per (point, method) not already
# cached, and hands it to run_sweep_tasks, which runs it serially or on a pool.
#   - Processes, not threads: the work is ~20 small numpy calls per walker
#     step, interpreter-bound, which the GIL serializes.
#   - One task per (point, method), dispatched dynamically: costs differ by
#     100x, so fixed batches leave cores idle.
#   - The parent is the only writer of the cache, and fixes every seed
#     (point_seed) before dispatch, so worker count and completion order
#     change no result.

_THREAD_ENV_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")

# WINDOWS. Processes Windows judges nobody is waiting on (hidden windows,
# background jobs) run in efficiency mode, parked on the efficiency cores at low
# clock: eight hidden workers got a quarter of a core each. On AC power each
# sweep process opts out (SetProcessInformation, ProcessPowerThrottling: per
# process, no admin rights, speed only); on battery it is handed back to
# Windows, re-checked every POWER_POLICY_INTERVAL seconds. Sweep processes also
# run at SWEEP_PRIORITY ('below_normal' by default, 'idle' or 'unchanged') so
# interactive work is served first. The parent passes its current values to
# each worker.
SWEEP_UNTHROTTLE_ON_AC = True
POWER_POLICY_INTERVAL = 30.0
SWEEP_PRIORITY = "below_normal"
_PRIORITY_CLASSES = {"idle": 0x40, "below_normal": 0x4000}   # Windows priority classes


def _on_ac_power():
    """True on AC power. False on battery, and when Windows cannot tell (255)."""
    import ctypes
    from ctypes import wintypes

    class _SystemPowerStatus(ctypes.Structure):
        _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                    ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                    ("BatteryLifeTime", wintypes.DWORD), ("BatteryFullLifeTime", wintypes.DWORD)]

    s = _SystemPowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
        return False
    return s.ACLineStatus == 1


def _set_power_throttling(opt_out):
    """opt_out=True: never throttle this process's execution speed. False: hand
    the decision back to Windows. Returns whether the call succeeded."""
    import ctypes
    from ctypes import wintypes

    class _PowerThrottlingState(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                    ("StateMask", wintypes.ULONG)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                          wintypes.DWORD]
    k32.SetProcessInformation.restype = wintypes.BOOL
    # ControlMask EXECUTION_SPEED (0x1) with StateMask 0 = "I manage speed
    # throttling, and it is off"; both 0 = "the system decides". 4 is
    # ProcessPowerThrottling in PROCESS_INFORMATION_CLASS.
    state = _PowerThrottlingState(1, 0x1 if opt_out else 0, 0)
    return bool(k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(state),
                                          ctypes.sizeof(state)))


def _priority_class(priority):
    """The Windows priority class for a SWEEP_PRIORITY value; None for
    'unchanged'. Raises on anything else, so a typo fails before a sweep starts."""
    if priority == "unchanged":
        return None
    if priority not in _PRIORITY_CLASSES:
        raise ValueError(f"SWEEP_PRIORITY must be one of {sorted(_PRIORITY_CLASSES)} or "
                         f"'unchanged', not {priority!r}")
    return _PRIORITY_CLASSES[priority]


def _set_priority_class(cls):
    """Set this process's Windows priority class; returns the previous class, or
    None if either call failed (the process is then left as it was)."""
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.GetPriorityClass.argtypes = [wintypes.HANDLE]
    k32.GetPriorityClass.restype = wintypes.DWORD
    k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.SetPriorityClass.restype = wintypes.BOOL
    handle = k32.GetCurrentProcess()
    old = k32.GetPriorityClass(handle)
    if not old or not k32.SetPriorityClass(handle, cls):
        return None
    return old


def _power_policy_loop(stop, interval, on_ac=_on_ac_power, apply=_set_power_throttling):
    """Keep this process unthrottled on AC and Windows-managed on battery,
    re-reading the power source every `interval` s until `stop` is set, then
    hand the process back to Windows. on_ac and apply are injectable for tests.
    A failed probe or call is retried next interval; it must never take a sweep
    down."""
    applied = None
    while not stop.is_set():
        try:
            now = bool(on_ac())
            if now != applied:
                apply(now)
                applied = now
        except Exception:
            pass
        stop.wait(interval)
    if applied:
        try:
            apply(False)
        except Exception:
            pass


def start_power_policy(interval=None, enabled=None, priority=None):
    """Apply the sweep's process policy to this process: the priority class
    SWEEP_PRIORITY, and the AC/battery throttling policy (see
    SWEEP_UNTHROTTLE_ON_AC) on a daemon thread. Returns a halt() that undoes
    both -- stops the thread, hands throttling back to Windows, restores the
    priority class -- or None where nothing applies (not Windows, or both
    switched off). Arguments default to the module values."""
    enabled = SWEEP_UNTHROTTLE_ON_AC if enabled is None else enabled
    cls = _priority_class(SWEEP_PRIORITY if priority is None else priority)
    if sys.platform != "win32":
        return None
    old_cls = None
    if cls is not None:
        try:
            old_cls = _set_priority_class(cls)
        except Exception:
            old_cls = None
    stop = thread = None
    if enabled:
        import threading
        stop = threading.Event()
        thread = threading.Thread(target=_power_policy_loop, name="power-policy", daemon=True,
                                  args=(stop, POWER_POLICY_INTERVAL if interval is None else interval))
        thread.start()
    if thread is None and old_cls is None:
        return None

    def halt():
        if thread is not None:
            stop.set()
            thread.join(timeout=5)
        if old_cls is not None:
            try:
                _set_priority_class(old_cls)
            except Exception:
                pass
    return halt


def _sweep_worker_init(enabled, interval, priority="unchanged"):
    """Pool initializer: each worker runs the process policy for its lifetime,
    with the settings the parent had when it built the pool."""
    start_power_policy(interval, enabled, priority)


class SweepTask:
    """One independent unit of sweep work: a single (point, method) run.

    fn(**kwargs) is what a worker executes, so both must pickle: fn a
    module-level function (not a lambda or closure), kwargs plain data. `key`
    identifies the (point, method) so a list that names the same one twice runs
    it once, as the serial resume check always guaranteed. `cost_hint` is a
    relative expense estimate used ONLY to order the queue (see cost_hint()).
    on_result(record) and on_skip(exc) run in the PARENT only, after the record
    is saved, so they may be closures and may print.
    """
    __slots__ = ("fn", "kwargs", "key", "cost_hint", "on_result", "on_skip")

    def __init__(self, fn, kwargs, key, cost_hint=None, on_result=None, on_skip=None):
        self.fn = fn
        self.kwargs = kwargs
        self.key = key
        self.cost_hint = cost_hint
        self.on_result = on_result
        self.on_skip = on_skip


# Relative cost of a task, used only to order the queue (longest first). It is
# crude (rank correlation 0.25 with true times) yet lands within ~1% of perfect
# foreknowledge on a replayed sweep, because what matters is starting the
# expensive class first; random order is worse than none.
DMC_COST_WEIGHT = 10.0


def cost_hint(method, N):
    """Relative expense of one (method, N) task. N may be None (auto-selected
    later), which costs the same as the smallest closed shell."""
    weight = DMC_COST_WEIGHT if str(method).startswith("dmc") else 1.0
    return weight * float(N or 7) ** 0.9


def estimate_N(choose_fn, *args, **kwargs):
    """N that a sweep's auto-selection WOULD pick, for cost_hint only, or None
    if it cannot be had. choose_N* raises on an infeasible point (below a
    geometry floor, or past n_max_cap); that is the task's own business to
    report when it runs, so here it just means 'no estimate'."""
    try:
        N = choose_fn(*args, **kwargs)
    except Exception:
        return None
    return N[0] if isinstance(N, tuple) else N


def _call_sweep_task(fn, kwargs):
    """Worker-side entry point; module-level so it pickles under spawn."""
    return fn(**kwargs)


def resolve_n_workers(parallel):
    """Worker count: False -> 1 (serial); True -> $QMC_WORKERS if set, else
    the CPUs this process may use (os.process_cpu_count, a cluster job's
    allocation); int n -> n (n <= 1 serial)."""
    if parallel is False:
        return 1
    if parallel is True:
        env = os.environ.get("QMC_WORKERS")
        if env:
            return max(1, int(env))
        count = getattr(os, "process_cpu_count", os.cpu_count)()
        return max(1, count or 1)
    if isinstance(parallel, (int, np.integer)):
        return max(1, int(parallel))
    raise TypeError(f"parallel must be True, False, an int, or an executor; "
                    f"got {type(parallel).__name__}: {parallel!r}")


def run_sweep_tasks(tasks, results, save, parallel=True, threads_per_worker=1,
                    skip_on_error=True, verbose=True):
    """Run a sweep's task list serially or in parallel, caching each record.

    parallel: True (a local pool, resolve_n_workers), False or 1 (serial, in
    list order: the mode to debug in), an int, or any concurrent.futures
    executor (e.g. mpi4py's MPIPoolExecutor; untested, not shut down here).
    threads_per_worker sets OMP/OpenBLAS/MKL threads for local workers.

    Workers are spawned on every OS (a forked worker inherits numpy's started
    thread pool and ignores the thread settings), so the calling script needs
    an `if __name__ == "__main__":` guard. Seeds are fixed in the parent, so
    results do not depend on worker count or order; they are bit-identical at
    equal BLAS thread counts and equal to round-off otherwise. Local workers
    run under the Windows process policy (SWEEP_PRIORITY,
    SWEEP_UNTHROTTLE_ON_AC).

    A ValueError skips the task when skip_on_error (on_skip is called);
    anything else, or Ctrl-C, cancels the queue and re-raises. Finished points
    are already saved, so a rerun resumes.
    """
    unique, seen = [], set()
    for task in tasks:
        if task.key not in seen:
            seen.add(task.key)
            unique.append(task)
    tasks = unique
    if not tasks:
        return

    external = hasattr(parallel, "submit")
    n_workers = None if external else min(resolve_n_workers(parallel), len(tasks))

    # longest first (cost_hint); serial runs keep list order
    if (external or n_workers > 1) and any(t.cost_hint is not None for t in tasks):
        tasks = sorted(tasks, key=lambda t: -(t.cost_hint or 0.0))

    def finish(task, record):
        results.append(record)
        save()
        if task.on_result is not None:
            task.on_result(record)

    def skip(task, exc):
        if not skip_on_error:
            raise exc
        if task.on_skip is not None:
            task.on_skip(exc)

    _priority_class(SWEEP_PRIORITY)          # a bad setting fails here, not in a worker
    if not external and n_workers <= 1:
        halt = start_power_policy()
        try:
            for task in tasks:
                try:
                    record = task.fn(**task.kwargs)
                except ValueError as e:
                    skip(task, e)
                    continue
                finish(task, record)
        finally:
            if halt is not None:
                halt()
        return

    from concurrent.futures import as_completed
    if verbose:
        where = type(parallel).__name__ if external else f"{n_workers} worker processes"
        print(f"[parallel] {len(tasks)} task(s) on {where}")

    saved_env = {}
    if external:
        pool = parallel
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        if threads_per_worker is not None:
            for var in _THREAD_ENV_VARS:
                saved_env[var] = os.environ.get(var)
                os.environ[var] = str(int(threads_per_worker))
        pool = ProcessPoolExecutor(max_workers=n_workers,
                                   mp_context=multiprocessing.get_context("spawn"),
                                   initializer=_sweep_worker_init,
                                   initargs=(SWEEP_UNTHROTTLE_ON_AC, POWER_POLICY_INTERVAL,
                                             SWEEP_PRIORITY))

    futures = {}
    try:
        for task in tasks:
            futures[pool.submit(_call_sweep_task, task.fn, task.kwargs)] = task
        for fut in as_completed(futures):
            task = futures[fut]
            try:
                record = fut.result()
            except ValueError as e:
                skip(task, e)
                continue
            finish(task, record)
    except BaseException:
        for fut in futures:
            fut.cancel()
        if not external:
            pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        if not external:
            pool.shutdown(wait=True)
    finally:
        # Workers read these at start-up, all of which happened during submit;
        # restoring now keeps the parent's environment as the caller left it.
        for var, old in saved_env.items():
            if old is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = old


# This code's methods and how figures mark them: shape carries the physical
# case, fill the method. 'dmc' is the standard tau -> 0 DMC and 'dmc_pp' the
# same with the pair-product step (SECTION 13); both are DMC records.
OWN_METHODS = ("vmc", "dmc", "dmc_pp")
OWN_METHOD_LABEL = {"vmc": "VMC", "dmc": "DMC", "dmc_pp": "DMC, pair propagator"}
OWN_METHOD_FILL = {"vmc": "none", "dmc": "top", "dmc_pp": "full"}
DMC_METHODS = ("dmc", "dmc_pp")


def record_method(r):
    """A record's method tag. A DMC record made with pair_propagator=True before
    'dmc_pp' existed says method='dmc'; it is read as 'dmc_pp'."""
    m = r.get("method", "vmc")
    return "dmc_pp" if (m == "dmc" and r.get("pair_propagator")) else m


def _resolve_methods(methods, what="methods", allowed=OWN_METHODS):
    """Normalize a method selection to a canonically-ordered tuple, rejecting
    unknown tags loudly rather than silently drawing nothing. None or () mean
    'draw none'; a bare string is accepted as a single tag. `allowed` is
    OWN_METHODS except for a published overlay, whose tags are its own."""
    if methods is None:
        return ()
    if isinstance(methods, str):
        methods = (methods,)
    methods = tuple(methods)
    unknown = [m for m in methods if m not in allowed]
    if unknown:
        raise ValueError(f"{what}: unknown method tag(s) {unknown}; "
                          f"choose from {list(allowed)}.")
    return tuple(m for m in allowed if m in methods)


def _method_plan(methods, what="methods"):
    """A general driver's methods: one selection for every point (a tag or a
    tuple), or a plan {method: coupling values} giving each method its own
    points (the pair-product step only at weak coupling, say). Returns (all
    methods, methods_at), with methods_at(x) the methods to run at coupling x."""
    if isinstance(methods, dict):
        plan = {m: [float(k) for k in np.atleast_1d(ks)] for m, ks in methods.items()}
        all_methods = _resolve_methods(list(plan), what)
        return all_methods, lambda x: tuple(
            m for m in all_methods if any(_same_value(float(x), v) for v in plan[m]))
    all_methods = _resolve_methods(methods, what)
    return all_methods, lambda x: all_methods


def _rows_requested(df, tasks, coords):
    """The rows of a tidy frame at a general driver's requested points and
    methods: tasks are (coordinate values..., methods) tuples in the order of
    the `coords` columns; numbers match as _filter_values does."""
    if df.empty:
        return df
    cols = [df[c].tolist() for c in coords]
    meths = df["method"].tolist()

    def match(a, b):
        if (isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number))
                and not isinstance(a, (bool, np.bool_)) and not isinstance(b, (bool, np.bool_))):
            return bool(np.isclose(a, b, atol=1e-9))
        return _same_value(a, b)
    keep = [any(meths[i] in t[-1] and all(match(col[i], v) for col, v in zip(cols, t[:-1]))
                for t in tasks) for i in range(len(df))]
    return df[np.array(keep, dtype=bool)]


def _plot_own_methods(ax, df, mask, x_col, y_col, color, marker, methods,
                       ms=6.5, zorder=6, label_fmt=None):
    """Draw this code's own points for one already-narrowed subset (one
    potential, or one interaction channel), one series per method in
    `methods`, distinguished by marker fill per OWN_METHOD_FILL.

    Returns {method: plotted sub-DataFrame} for callers that annotate points."""
    drawn = {}
    for m in methods:
        pts = df[mask & (df["method"] == m)].sort_values(x_col)
        if pts.empty:
            continue
        fill = OWN_METHOD_FILL[m]
        ax.errorbar(pts[x_col], pts[y_col], yerr=pts["err"],
                     fmt=marker, ms=ms, lw=0, capsize=3, elinewidth=1.2,
                     mfc=('none' if fill == 'none' else color), mec=color,
                     fillstyle=fill, ecolor=color, zorder=zorder,
                     label=(label_fmt.format(method=OWN_METHOD_LABEL[m])
                            if label_fmt else None))
        drawn[m] = pts
    return drawn


def own_method_legend_handles(methods, color="#444444", marker="^"):
    """Neutral proxy handles explaining the fill convention, so a figure needs
    one legend entry per method for its own data rather than one per
    (case, method) pair -- colour and shape already carry the case."""
    from matplotlib.lines import Line2D
    out = []
    for m in methods:
        fill = OWN_METHOD_FILL[m]
        out.append(Line2D([], [], color=color, marker=marker, linestyle='none', ms=6.5,
                           mfc=('none' if fill == 'none' else color), mec=color,
                           fillstyle=fill,
                           label=f'this work: {OWN_METHOD_LABEL[m]}'))
    return out

# Styling for the Fig. 1 reproduction, chosen to match the published figure
# rather than this codebase's usual POTENTIAL_COLORS/MARKERS: HS black
# squares with a solid BMF curve, SS12 red diamonds dashed, SS24 blue circles
# dash-dot, the universal linear term dotted, and -- the paper's own
# convention -- empty symbols for VMC against filled for DMC.
PAPER_FIG1_COLORS = {"HS": "#000000", "SS12": "#d62728", "SS24": "#1f4fd8"}
PAPER_FIG1_MARKERS = {"HS": "s", "SS12": "D", "SS24": "o"}
# The same shapes as the published layer, which is told apart by lightness and
# size (large, pale) since the two land on the same x on the paper's grid.
OWN_FIG1_MARKERS = dict(PAPER_FIG1_MARKERS)
PAPER_FIG1_PALE = {"HS": "#9a9a9a", "SS12": "#f4a6a3", "SS24": "#a3b8f2"}
PAPER_FIG1_MS, OWN_FIG1_MS = 11.0, 6.5
# Translucent face for the published markers, so error bars shorter than the
# marker still show.
PAPER_FIG1_FACE_ALPHA = 0.4
# The methods the published Fig. 1 data actually carries. These are the
# paper's tags, not this code's: its DMC is labelled plain 'dmc'.
_PAPER_FIG1_METHODS = ("vmc", "dmc")
PAPER_FIG1_BMF_LINESTYLE = {"HS": "-", "SS12": "--", "SS24": "-."}
# the universal linear term, dark green as in the published figure
PAPER_FIG1_LINEAR_COLOR = "#006400"

POTENTIAL_COLORS = {"HS": "#c0392b", "SS12": "#3b6ea5", "SS24": "#2a9d5c"}
POTENTIAL_MARKERS = {"HS": "o", "SS12": "s", "SS24": "^"}
# any other potential takes these, in the order the plot lists it
_EXTRA_COLORS = ("#8e44ad", "#d35400", "#16a085", "#b7950b", "#2c3e50", "#7f8c8d")
_EXTRA_MARKERS = ("D", "v", "P", "X", "<", ">")
_EXTRA_LINESTYLES = ((0, (5, 1, 1, 1)), (0, (3, 1, 1, 1, 1, 1)), (0, (8, 2)), (0, (1, 2)))


def potential_label(potential):
    """A potential's name in legends and progress lines: its preset or 'SS<n>'
    name, 'HS' for None, K0=... for a bare soft sphere."""
    if isinstance(potential, str):
        return potential
    if isinstance(potential, dict):
        potential = potential.get("K0")
    return "HS" if potential is None else f"K0={float(potential):g}"


def potential_style(potential, index, colors=POTENTIAL_COLORS, markers=POTENTIAL_MARKERS,
                    linestyles=None):
    """(colour, marker, linestyle) of a potential on a plot: its own where the
    style tables name it, else the index-th of the extras."""
    name = potential_label(potential)
    ls = (linestyles or {}).get(name, _EXTRA_LINESTYLES[index % len(_EXTRA_LINESTYLES)])
    return (colors.get(name, _EXTRA_COLORS[index % len(_EXTRA_COLORS)]),
            markers.get(name, _EXTRA_MARKERS[index % len(_EXTRA_MARKERS)]), ls)


def _concat_results(results, to_df, dedupe_on=()):
    """One tidy DataFrame from a single result set (a DataFrame or a list of
    records) or several (a list of sets, concatenated and de-duplicated on
    `dedupe_on`), so datasets on different grids can share a panel. `to_df` is
    the caller's records_to_dataframe_*.
    """
    def one(x):
        return to_df(x)

    if isinstance(results, pd.DataFrame):
        frames = [one(results)]
    elif isinstance(results, (list, tuple)):
        if not results:
            frames = [one([])]
        elif all(isinstance(x, dict) for x in results):
            frames = [one(results)]                 # a plain list of records
        else:
            frames = [one([x] if isinstance(x, dict) else x) for x in results]
    else:
        frames = [one(results)]

    frames = [fr for fr in frames if not fr.empty]
    if not frames:
        return one([])
    df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    keys = [c for c in dedupe_on if c in df.columns]
    if keys:
        df = df.drop_duplicates(subset=keys, keep="last").reset_index(drop=True)
    return df


def _data_axis_bound(df, col, methods, ref_bound=None, pad=1.05, fallback=1.1):
    """Upper axis limit covering both a reference bound (a published figure's
    range, or None) and this code's own data, whichever reaches further."""
    own = None
    if methods is not None and len(methods) and not df.empty and col in df.columns:
        m = df.loc[df["method"].isin(methods), col].max()
        if np.isfinite(m):
            own = float(m)
    if ref_bound is None:
        return own * pad if own is not None else fallback
    # pad only when the data reaches past the reference
    if own is None or own <= float(ref_bound):
        return float(ref_bound)
    return own * pad


def _same_value(a, b):
    """Cache-matching equality: booleans by truth value (a record may hold 1 or
    "True"), numbers to 1e-9, anything else exactly."""
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return bool(a) == bool(b)
    if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)):
        # a == b first: abs(inf - inf) is nan, so a unitarity point (kF*a =
        # inf) would otherwise never match its own cached record
        return a == b or abs(a - b) < 1e-9
    return a == b


def _sweep_points(points, runners, methods, save_path, *, n_arg, particles, describe,
                  quantity, label_fields, to_dataframe, common_kwargs=None, seed_base=0,
                  parallel=True, threads_per_worker=1, skip_on_error=True, verbose=True,
                  point_methods=None):
    """Run and cache every (point, method) not already in save_path: the body every
    module's sweep shares.

      points        dicts of the driver arguments that identify one physical point.
                    They match cached records (so a rerun resumes), form the task key,
                    and, in order, seed the point via point_seed.
      runners       {method: (driver, driver_kwargs, N)}
      n_arg         the driver's particle-number argument ("N" or "N_up")
      particles     particles(point, driver_kwargs, N) -> particle count used only to
                    order the queue (cost_hint), or None
      describe      describe(point) -> text naming the point in progress lines
      quantity      "delta" or "eps", the value progress lines print
      label_fields, to_dataframe   for print_attention_summary and the returned frame
      common_kwargs extra driver arguments shared by every task (e.g. Rs)
      point_methods optional, one methods selection per point in place of
                    `methods`, so different points can take different methods in
                    one sweep, on one worker pool.

    A skipped point is always printed: a dropped point is a warning, not progress.
    Returns to_dataframe of every cached record."""
    points = list(points)
    if point_methods is None:
        methods = _resolve_methods(methods, "sweep methods")
        per_point = [methods] * len(points)
    else:
        if len(point_methods) != len(points):
            raise ValueError(f"point_methods has {len(point_methods)} entries for "
                             f"{len(points)} points")
        per_point = [_resolve_methods(m, "sweep methods") for m in point_methods]
        methods = _resolve_methods([m for ms in per_point for m in ms], "sweep methods")
    missing = [m for m in methods if m not in runners]
    if missing:
        raise ValueError(f"this sweep has no runner for method(s) {missing}; "
                         f"it supports {sorted(runners)}.")
    if "dmc" in methods and (runners["dmc"][1] or {}).get("pair_propagator"):
        raise ValueError("dmc_kwargs asks for pair_propagator=True: use method 'dmc_pp' "
                         "for the pair-product step (its records are kept apart from 'dmc').")
    results = _load_json_cache(save_path)
    save = _json_cache_saver(results, save_path)
    t_start = time.time()

    def reporters(method, point):
        def on_result(r):
            if not verbose:
                return
            if method == "vmc":
                value = f"{quantity}={r[quantity]:.5f} +/- {r['err']:.5f}"
            elif method == "dmc_pp":
                value = (f"{quantity}_DMC(pair)={r[quantity + '_dmc']:.5f} +/- {r['err_dmc']:.5f}  "
                         f"(VMC={r[quantity + '_vmc']:.5f}, {len(r['tau_list'])} tau points, "
                         f"chi2_red={r['tau_fit_chi2_reduced']})")
            else:
                value = (f"{quantity}_DMC={r[quantity + '_dmc']:.5f} +/- {r['err_dmc']:.5f}  "
                         f"(VMC={r[quantity + '_vmc']:.5f}, {len(r['tau_list'])} tau points, "
                         f"chi2_red={r['tau_fit_chi2_reduced']})")
            print(f"[{method}] {describe(point)}  {_format_geometry(r)}  N={r['N']}  {value}  "
                  f"[elapsed {time.time() - t_start:.0f}s]")

        def on_skip(e):
            print(f"[{method}] {describe(point)}  SKIPPED: {e}")
        return on_result, on_skip

    tasks = []
    for point, point_meths in zip(points, per_point):
        seed = point_seed(seed_base, *point.values())
        for method in point_meths:
            fn, kw, N = runners[method]
            if any(record_method(r) == method
                   and all(_same_value(r.get(k), v) for k, v in point.items()) for r in results):
                continue
            on_result, on_skip = reporters(method, point)
            tasks.append(SweepTask(
                fn, {**point, n_arg: N, "seed": seed, **(common_kwargs or {}), **kw},
                key=(*point.values(), method),
                cost_hint=cost_hint(method, particles(point, kw, N)),
                on_result=on_result, on_skip=on_skip))

    run_sweep_tasks(tasks, results, save, parallel=parallel, threads_per_worker=threads_per_worker,
                    skip_on_error=skip_on_error, verbose=verbose)
    print_attention_summary(results, label_fields=label_fields)
    return to_dataframe(results)


def sweep_and_compare(alphas, potentials=("HS", "SS12", "SS24"), methods=("vmc",),
                       N_vmc=None, N_dmc=None,
                       save_path=os.path.join(DIR, "qmc_sweep_results.json"),
                       vmc_kwargs=None, dmc_kwargs=None, seed_base=0, verbose=True,
                       return_only=None, skip_on_error=True, parallel=True,
                       threads_per_worker=1, dmc_pp_kwargs=None):
    """
    Sweep alpha for each potential and method, caching every record in
    save_path (JSON) so a rerun computes only what is missing.

    methods : 'vmc', 'dmc' (tau -> 0, run_dmc) and 'dmc_pp' (the pair-product
        step: dmc_kwargs updated by dmc_pp_kwargs), each cached under its own tag.
    N_vmc, N_dmc : None auto-selects per point (choose_N); safety / n_max_cap
        go in vmc_kwargs / dmc_kwargs.
    return_only filters what is returned, never what is computed.
    skip_on_error drops a point whose run raises ValueError, printing SKIPPED
        whatever the verbosity; nothing is written, so a rerun retries it.
    parallel, threads_per_worker : see run_sweep_tasks.

    Returns the tidy DataFrame of the cache (records_to_dataframe).
    """
    df = _sweep_points(
        [dict(potential=p, alpha=a) for p in potentials for a in alphas],
        _polarized_runners(N_vmc, N_dmc, vmc_kwargs, dmc_kwargs, dmc_pp_kwargs), methods,
        save_path, seed_base=seed_base, parallel=parallel, threads_per_worker=threads_per_worker,
        skip_on_error=skip_on_error, verbose=verbose, **_POLARIZED_SWEEP_SPEC)
    return _filter_values(df, "alpha", return_only)


def _polarized_runners(N_vmc, N_dmc, vmc_kwargs, dmc_kwargs, dmc_pp_kwargs):
    """The method -> (driver, kwargs, N) table of the polarized sweeps."""
    return {"vmc": (run_vmc, vmc_kwargs or {}, N_vmc), "dmc": (run_dmc, dmc_kwargs or {}, N_dmc),
            "dmc_pp": (run_dmc, dict(dmc_kwargs or {}, **(dmc_pp_kwargs or {}), pair_propagator=True),
                       N_dmc)}


_POLARIZED_SWEEP_SPEC = dict(
    n_arg="N",
    particles=lambda p, kw, N: N if N is not None else estimate_N(
        choose_N, p["alpha"], p["potential"], n_min_floor=kw.get("n_min_floor", DMC_N_MIN_FLOOR)),
    describe=lambda p: f"{potential_label(p['potential']):6s} alpha={p['alpha']:.4g}",
    quantity="delta", label_fields=("potential", "alpha", "kFas", "N"),
    to_dataframe=records_to_dataframe)


def sweep_polarized_tasks(tasks, N_vmc=None, N_dmc=None,
                          save_path=os.path.join(DIR, "qmc_sweep_results.json"),
                          vmc_kwargs=None, dmc_kwargs=None, dmc_pp_kwargs=None, seed_base=0,
                          verbose=True, skip_on_error=True, parallel=True, threads_per_worker=1):
    """sweep_and_compare for an explicit task list, run as ONE sweep on one
    worker pool: (potential, alpha, methods) tuples, methods a tag or a tuple of
    tags, so points can take different methods. A point listed twice runs the
    union of its methods. Points, seeds and records are those sweep_and_compare
    gives (alpha is used as passed, so a numpy grid seeds as it does there).
    Returns the frame of every cached record."""
    by_point = {}
    for pot, a, meths in tasks:
        by_point.setdefault((pot, a), (dict(potential=pot, alpha=a), []))[1].extend(
            (meths,) if isinstance(meths, str) else meths)
    return _sweep_points(
        [p for p, _ in by_point.values()],
        _polarized_runners(N_vmc, N_dmc, vmc_kwargs, dmc_kwargs, dmc_pp_kwargs), (), save_path,
        point_methods=[ms for _, ms in by_point.values()], seed_base=seed_base, parallel=parallel,
        threads_per_worker=threads_per_worker, skip_on_error=skip_on_error, verbose=verbose,
        **_POLARIZED_SWEEP_SPEC)


# ################################################################################
# The paper's own published data for Fig. 1
# ################################################################################

PAPER_FIG1_DATA = "eosP1.dat"

# The .dat labels each block by its p-wave scattering volume rather than by the
# HS/SS12/SS24 names used here; v = Rs^3/denominator is the mapping, and
# resolve_potential's own v is asserted against it on load so a renamed or
# re-tuned preset cannot silently pair with the wrong block.
_FIG1_V_DENOMINATOR = {3: "HS", 12: "SS12", 24: "SS24"}
_V_MARKER = "v=R_s^3/"


def load_paper_figure1_data(path=None, Rs=1.0):
    """The published data behind the paper's Fig. 1 (eosP1.dat: {VMC, DMC} x
    {HS, SS12, SS24}, N = 33). E/N is in units of EF with the paper's
    finite-size correction at m* = m (its Eq. 5), so delta = E/(N EF) - 3/5
    compares directly with this module's T0-subtracted delta. err is the
    quadrature sum of dE(stat) and dE(finitesize), both also kept.

    Returns potential, method, alpha, eps, delta, err, err_stat, err_finite.
    """
    path = path or os.path.join(DATA_DIR, PAPER_FIG1_DATA)
    method = potential = None
    rows = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            s = line.strip()
            if s.startswith("#"):
                for tag in ("VMC", "DMC"):
                    if f"{tag} equation of state" in s:
                        method = tag.lower()
                if _V_MARKER in s.replace(" ", ""):
                    denom_txt = s.replace(" ", "").split(_V_MARKER)[1]
                    denom = int("".join(c for c in denom_txt if c.isdigit()))
                    if denom not in _FIG1_V_DENOMINATOR:
                        raise ValueError(
                            f"{path}:{lineno}: v=R_s^3/{denom} matches none of this "
                            f"module's potentials {sorted(_FIG1_V_DENOMINATOR.values())}.")
                    potential = _FIG1_V_DENOMINATOR[denom]
                    _, v_here, _ = resolve_potential(potential, Rs)
                    if not np.isclose(v_here, Rs**3 / denom, rtol=1e-9):
                        raise ValueError(
                            f"{path}:{lineno}: block declares v=Rs^3/{denom} but "
                            f"resolve_potential('{potential}') gives v={v_here:.6g}; "
                            f"the preset and the published block no longer agree.")
                continue
            if not s:
                continue
            if method is None or potential is None:
                raise ValueError(f"{path}:{lineno}: data row before any block header.")
            parts = s.split()
            if len(parts) != 4:
                raise ValueError(f"{path}:{lineno}: expected 4 columns "
                                  f"(alpha, E/N, dE_stat, dE_finitesize), got {len(parts)}.")
            alpha, eps, err_stat, err_finite = (float(x) for x in parts)
            rows.append(dict(potential=potential, method=method, alpha=alpha,
                              eps=eps, delta=eps - 0.6,
                              err=float(np.hypot(err_stat, err_finite)),
                              err_stat=err_stat, err_finite=err_finite))

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"{path}: no data rows parsed.")
    got = set(map(tuple, df[["potential", "method"]].drop_duplicates().values))
    want = {(pot, meth) for pot in _FIG1_V_DENOMINATOR.values() for meth in ("vmc", "dmc")}
    if got != want:
        raise ValueError(f"{path}: expected blocks {sorted(want)}, parsed {sorted(got)}.")
    return df


def plot_figure1(results, potentials=("HS", "SS12", "SS24"), Rs=1.0,
                  save_path=None, alpha_max=None,
                  show=True, select_alphas=None, methods=OWN_METHODS, show_paper_data=True,
                  paper_methods=None, title="auto", xlim=None, ylim=None, theory=True):
    """
    The paper's Fig. 1: Delta against alpha for each potential, with the
    linear term and each potential's BMF curve from its own v and R, styled
    as published (colour and shape = potential; any other potential, 'SS<n>'
    or a bare K0, takes the next free style). The published layer is
    large and pale (empty VMC, filled DMC); this code's is small and saturated
    on top, with fill marking the method (open VMC, half DMC, full dmc_pp).

    methods selects this code's points (OWN_METHODS), paper_methods the
    published ones ('vmc', 'dmc'), independently; show_paper_data=False drops
    the published layer. The axis is [0, alpha_max], alpha_max defaulting to 4
    when published data is drawn; xlim = (lo, hi) overrides it, ylim the
    default (0, auto). theory=False drops the curves. title='auto' names the
    paper when its points are drawn.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba

    methods = _resolve_methods(methods, "plot_figure1(methods=...)")
    if not show_paper_data:
        paper_methods = ()
    elif paper_methods is None:
        paper_methods = _PAPER_FIG1_METHODS
    paper_methods = _resolve_methods(paper_methods, "plot_figure1(paper_methods=...)",
                                     allowed=_PAPER_FIG1_METHODS)

    df = _concat_results(results, records_to_dataframe,
                          dedupe_on=("alpha", "potential", "method", "N"))
    df = _filter_values(df, "alpha", select_alphas)

    styles = {potential_label(pot): potential_style(
        pot, i, PAPER_FIG1_COLORS, OWN_FIG1_MARKERS, PAPER_FIG1_BMF_LINESTYLE)
        for i, pot in enumerate(potentials)}
    if xlim is not None:
        alpha_min, alpha_max = xlim
    else:
        alpha_min = 0
        if alpha_max is None:
            alpha_max = _data_axis_bound(df, "alpha", methods,
                                          ref_bound=4.0 if paper_methods else None)
    alpha_fine = np.linspace(alpha_min, alpha_max, 400)

    fig, ax = plt.subplots(figsize=(7.4, 5.8))
    if theory:
        ax.plot(alpha_fine, delta_linear(alpha_fine), ':', color=PAPER_FIG1_LINEAR_COLOR, lw=1.7,
                label='1st order', zorder=1)
        for pot in potentials:
            color, _, ls = styles[potential_label(pot)]
            ax.plot(alpha_fine, [delta_bmf(a, pot, Rs) for a in alpha_fine], ls=ls, color=color,
                    lw=1.5, label=f'BMF {potential_label(pot)}', zorder=2)

    if paper_methods:
        try:
            paper = load_paper_figure1_data(Rs=Rs)
        except (OSError, ValueError) as e:
            print(f"plot_figure1: paper data not overlaid ({e})")
            paper_methods = ()
        else:
            paper = paper[(paper["alpha"] >= alpha_min) & (paper["alpha"] <= alpha_max)]
            for pot in potentials:
                for method in paper_methods:
                    pts = paper[(paper["potential"] == pot) & (paper["method"] == method)]
                    if pts.empty:
                        continue
                    pale = PAPER_FIG1_PALE[pot]
                    face = (to_rgba(pale, PAPER_FIG1_FACE_ALPHA)
                            if method == "dmc" else 'none')
                    ax.errorbar(pts["alpha"], pts["delta"], yerr=pts["err"],
                                 fmt=PAPER_FIG1_MARKERS[pot], ms=PAPER_FIG1_MS,
                                 linestyle='none',
                                 mfc=face,
                                 mec=pale, mew=1.6,
                                 ecolor=pale, elinewidth=1.1, capsize=3,
                                 zorder=3,
                                 label=(f'DMC {pot} (paper)' if method == "dmc" else None))

    # clipped to the panel, or hidden points still drag the y autoscale
    own = df[(df["alpha"] >= alpha_min) & (df["alpha"] <= alpha_max)] if not df.empty else df
    for pot in potentials:
        color, marker, _ = styles[potential_label(pot)]
        _plot_own_methods(ax, own, own["potential"] == pot, "alpha", "delta",
                           color, marker, methods, ms=OWN_FIG1_MS)

    ax.set_xlim(alpha_min, alpha_max)
    ax.set_ylim(*(ylim if ylim is not None else (0, None)))
    ax.set_xlabel(r'$\alpha = k_F^3 v$', fontsize=12)
    ax.set_ylabel(r'$E/N - 3E_F/5$   (units of $E_F$)', fontsize=12)
    if title == "auto":
        title = ('Fully polarized Fermi gas equation of state\n'
                 '(reproduction of Bertaina, Tarallo, Pilati, PRA 107, 053305 (2023), Fig. 1)'
                 if paper_methods else 'Fully polarized Fermi gas equation of state')
    if title:
        ax.set_title(title, fontsize=10.5)

    handles, labels = ax.get_legend_handles_labels()
    if "vmc" in paper_methods:
        from matplotlib.lines import Line2D
        handles.append(Line2D([], [], color=PAPER_FIG1_PALE['HS'], marker='s',
                               linestyle='none', ms=PAPER_FIG1_MS * 0.7,
                               mfc='none', mec=PAPER_FIG1_PALE['HS'], mew=1.6))
        labels.append('paper: empty = VMC')
    # only the methods actually drawn, so the default (all of OWN_METHODS) adds
    # no legend entry for a method the results do not hold
    drawn = set(own["method"]) if not own.empty else set()
    for h in own_method_legend_handles([m for m in methods if m in drawn], marker='o'):
        handles.append(h)
        labels.append(h.get_label())
    ax.legend(handles, labels, fontsize=8.5, loc='upper left', ncol=2)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    return fig

# ################################################################################
# SECTION 11: Attractive interactions and the Jastrow-BCS trial wavefunction
# ################################################################################
#
# An attractive opposite-spin interaction (a < 0 through unitarity, and a > 0)
# pairs the gas, and plane-wave nodes are then wrong. The method of Carlson and
# collaborators:
#   [C03]   Carlson, Chang, Pandharipande, Schmidt, PRL 91, 050401 (2003)
#   [C04]   Chang, Carlson, Pandharipande, Schmidt, PRA 70, 043602 (2004)
#   [GC08]  Gezerlis, Carlson, PRC 77, 032801(R) (2008)
#   [GC10]  Gezerlis, Carlson, PRC 81, 025803 (2010)
#   [FGG12] Forbes, Gandolfi, Gezerlis, PRA 86, 053603 (2012)
#
# HAMILTONIAN: the modified Poschl-Teller well [C03, GC10 Eq. 11]
#     v(r) = -v0 (2 hbar^2/m) mu^2 / cosh^2(mu r),
# no core; v0 = 1 is unitarity (r_e = 2/mu), v0 < 1 gives a < 0. Same spins
# interact only if a potential is given for that channel.
#
# TRIAL WAVEFUNCTION [GC10 Eq. 25, C03], N_up = N_down:
#     Psi_T = prod f(r_ij') [prod f_P(r_ij) prod f_P(r_i'j')] det[phi(r_i - r_j')],
# the BCS state projected to fixed N, with pairing function
#     phi(r) = beta_tilde(r) + sum_{I <= I_C} alpha_I sum_{|n|^2 = I} exp(i k_n.r).
# With beta_tilde off and alpha_I a step at the filled shells, det[phi] is
# exactly D_up D_down: the normal state is a limit of the same code. The
# Jastrows are nodeless, so the nodes are set by phi alone.
#
# OPTIMIZATION: stochastic reconfiguration on the energy, as [FGG12]
# (sr_optimize_params); [C03, C04] optimized the fixed-node energy instead.
#
# UNITS: any consistent unit; the drivers set kF = (3 pi^2 n)^(1/3) = 1 with n
# the TOTAL density.

def _sech2(x):
    """sech^2(x) without overflow: cosh(x) overflows past x ~ 710, which
    exp(-2|x|) simply underflows to zero."""
    e = np.exp(-2.0 * np.abs(np.asarray(x, dtype=float)))
    return 4.0 * e / (1.0 + e) ** 2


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
    zero-energy pair function heals as f = 1 - 3v/r^3 (SECTION 3; v > 0 for the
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
    convention of SECTION 3 and delta_bmf,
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


class PoschlTellerPotential:
    """Modified Poschl-Teller potential [C03 Eq. 2, GC10 Eq. 11], hbar = m = 1:

        V(r) = -2 v0 mu^2 / cosh^2(mu r).

    v0 = 1 is unitarity, with zero-energy solution tanh(mu r)/r and r_e = 2/mu;
    0 < v0 < 1 gives a < 0, 1 < v0 < 3 a two-body bound state and a > 0.

    The scattering length is closed form. With lambda(lambda - 1) = 2 v0,
        mu a = (pi/2) cot(pi lambda/2) + psi(lambda) + gamma_E,
    which matches direct integration (s_wave_scattering) to 1e-10 for
    v0 = 0.2 ... 1.5. The effective range and the p-wave scattering volume are
    numerical (s_wave_scattering, p_wave_scattering_volume) and cached. The
    p-wave volume is NEGATIVE: the well attracts in every partial wave, so a
    same-spin channel with this potential is the attractive (v < 0) side of the
    polarized gas, as for the ee and eg+ clock channels.

    Constructors for the two families in the literature:
      from_scattering_length(a, mu)  fixed range, tuned strength -- cold atoms,
                                     [C03] mu r0 = 12, [GC08] mu r0 = 24.
      from_a_and_re(a, r_e)          both fixed -- neutron matter [GC10],
                                     a = -18.5 fm, r_e = 2.7 fm.
    """

    hard_core = None

    def __init__(self, v0, mu):
        if not (0.0 < v0 < 3.0) or mu <= 0:
            raise ValueError(f"PoschlTellerPotential: need 0 < v0 < 3 and mu > 0, got v0={v0}, mu={mu}")
        self.v0, self.mu = float(v0), float(mu)
        self._re = self._vp = self._Rp = None

    def V(self, r):
        return -2.0 * self.v0 * self.mu**2 * _sech2(self.mu * np.asarray(r, dtype=float))

    __call__ = V

    @property
    def range(self):
        return 1.0 / self.mu

    @property
    def lam(self):
        return 0.5 * (1.0 + np.sqrt(1.0 + 8.0 * self.v0))

    @staticmethod
    def _inv_mu_a(lam):
        """1/(mu a) as a function of lambda, smooth through unitarity (lambda=2,
        where cot diverges and 1/(mu a) passes through zero)."""
        t = np.tan(0.5 * np.pi * lam)
        return t / (0.5 * np.pi + t * (digamma(lam) + np.euler_gamma))

    def inverse_scattering_length(self):
        return self.mu * self._inv_mu_a(self.lam)

    def scattering_length(self):
        """a, or np.inf within roundoff of unitarity (tan(pi) is ~1e-16, not 0,
        so v0 = 1 would otherwise read a ~ -1e16/mu)."""
        x = self.inverse_scattering_length()
        return np.inf if abs(x) < 1e-12 * self.mu else 1.0 / x

    def effective_range(self):
        if self._re is None:
            self._re = s_wave_scattering(self.V, 40.0 / self.mu, 1.0 / self.mu)[1]
        return self._re

    def pwave_scattering_volume(self):
        if self._vp is None:
            self._vp = p_wave_scattering_volume(self.V, 40.0 / self.mu, 1.0 / self.mu)
        return self._vp

    def pwave_effective_range(self):
        """R of the p-wave (p_wave_effective_range), the second parameter of a
        same-spin channel with this potential: negative below v0 = 2.403, where
        it passes through infinity (mu R = -0.044, -0.33, -2.2 at v0 = 0.2, 1, 2;
        +2.4 at 2.9)."""
        if self._Rp is None:
            self._Rp = p_wave_effective_range(self.V, 40.0 / self.mu, 1.0 / self.mu)[1]
        return self._Rp

    def bound_state_energy(self):
        """The two-body s-wave bound state, E = -mu^2 (lambda - 2)^2 in units of
        hbar^2/m (relative motion), present for v0 > 1. On the full line the
        sech^2 well binds at -mu^2 (lambda - 1 - n)^2; the radial s-wave problem
        (u(0) = 0) keeps the odd states, n = 1, 3, ... Returns 0 when unbound.
        E/2 per particle is [C04] Table III's E_mol/2, the BEC-side asymptote."""
        lam = self.lam
        return -(self.mu * (lam - 2.0)) ** 2 if lam > 2.0 else 0.0

    @classmethod
    def unitary(cls, mu):
        return cls(1.0, mu)

    @classmethod
    def from_scattering_length(cls, a, mu):
        """Strength v0 giving scattering length a (a = np.inf for unitarity) at
        fixed mu. 1/(mu a) is monotonic in lambda on (1, 3), from -infinity to
        2/3, so any a < 0, and a > 1.5/mu on the bound-state side, is reachable."""
        target = 0.0 if np.isinf(a) else 1.0 / (mu * a)
        if target == 0.0:
            return cls(1.0, mu)
        lam = brentq(lambda l: cls._inv_mu_a(l) - target, 1.0 + 1e-12, 3.0 - 1e-9, xtol=1e-14)
        return cls(0.5 * lam * (lam - 1.0), mu)

    @classmethod
    def from_a_and_re(cls, a, r_e):
        """Both a and r_e fixed, as for the neutron-matter potential of [GC10]
        (a = -18.5 fm, r_e = 2.7 fm). The ratio r_e/a depends on v0 alone (mu
        cancels), so v0 is a one-dimensional root and mu follows from a.

        Either sign of a: r_e/a rises monotonically with v0, from -infinity at
        v0 -> 0 through 0 at unitarity (v0 = 1) to 0.4436 at v0 -> 3, so a < 0
        is found on 0 < v0 < 1 and a > 0 (the bound-state side) on 1 < v0 < 3.
        The well's r_e is always positive, and on the a > 0 side it cannot
        exceed 0.4436 a."""
        if not (r_e > 0 and np.isfinite(a) and a != 0):
            raise ValueError(f"from_a_and_re: the well has r_e > 0 and finite a != 0, "
                             f"got a={a}, r_e={r_e}")
        ratio = r_e / a

        def mismatch(v0):
            p = cls(v0, 1.0)
            return p.effective_range() * p.inverse_scattering_length() - ratio
        lo, hi = (1e-3, 1.0 - 1e-9) if a < 0 else (1.0 + 1e-9, 3.0 - 1e-9)
        if a > 0 and mismatch(hi) < 0:
            raise ValueError(f"from_a_and_re: r_e/a = {ratio:.4g} is beyond this well's reach "
                             f"on the a > 0 side (r_e/a < 0.4436)")
        v0 = brentq(mismatch, lo, hi, xtol=1e-13)
        mu = cls(v0, 1.0).scattering_length() / a
        return cls(v0, mu)

    def describe(self, kF=1.0):
        a = self.scattering_length()
        return (f"Poschl-Teller v0={self.v0:.6g}, mu/kF={self.mu / kF:.4g}: kF*a={kF * a:.4g}, "
                f"kF*r_e={kF * self.effective_range():.4g}")


class QuinticHermiteTable:
    """C^2 piecewise-quintic interpolant on a uniform grid, built from the exact
    value, first and second derivative at each node. Its own first and second
    derivatives are what the local energy uses, so E_L is exact for the
    tabulated function and the trial wavefunction has no kink anywhere a
    delta function could hide."""

    def __init__(self, x0, h, y, yp, ypp):
        self.x0, self.h = float(x0), float(h)
        self.n = len(y) - 1
        y0, y1 = y[:-1], y[1:]
        d0, d1 = h * yp[:-1], h * yp[1:]
        s0, s1 = h * h * ypp[:-1], h * h * ypp[1:]
        c = np.empty((self.n, 6))
        c[:, 0] = y0
        c[:, 1] = d0
        c[:, 2] = 0.5 * s0
        c[:, 3] = -10 * y0 - 6 * d0 - 1.5 * s0 + 0.5 * s1 - 4 * d1 + 10 * y1
        c[:, 4] = 15 * y0 + 8 * d0 + 1.5 * s0 - s1 + 7 * d1 - 15 * y1
        c[:, 5] = -6 * y0 - 3 * d0 - 0.5 * s0 + 0.5 * s1 - 3 * d1 + 6 * y1
        self.c = c

    def __call__(self, x):
        """(y, y', y'') at x (any shape), by Horner on each interval."""
        t = (np.asarray(x, dtype=float) - self.x0) / self.h
        k = np.clip(np.floor(t).astype(np.int64), 0, self.n - 1)
        t = t - k
        c = self.c[k]
        p, dp, ddp = c[..., 5], 5 * c[..., 5], 20 * c[..., 5]
        for m in (4, 3, 2):
            p = p * t + c[..., m]
            dp = dp * t + m * c[..., m]
            ddp = ddp * t + m * (m - 1) * c[..., m]
        p = p * t + c[..., 1]
        dp = dp * t + c[..., 1]
        p = p * t + c[..., 0]
        return p, dp / self.h, ddp / self.h**2


class LOCVJastrow:
    """Lowest-order constrained-variational pair correlation (Pandharipande &
    Bethe, PRC 7, 1312 (1973); [C04]; [GC10] Eq. 28), hbar = m = 1:

        -f'' - (2/r) f' + v(r) f = lambda f    for r < d,    f = 1 for r >= d,

    regular at the origin, with f(d) = 1, f'(d) = 0 and lambda the LOWEST such
    eigenvalue, so f is nodeless. -(hbar^2/m) laplacian is the relative kinetic
    energy of a pair, so an isolated pair inside d has E_L = lambda exactly.

    For an attractive v, lambda < 0 and f heals DOWN onto 1 from a maximum at
    the origin, a shape the sphere Jastrows cannot take (their real healing
    momentum forces a maximum wherever f' = 0).

    The healing distance d is fixed the LOCV way by from_locv_normalization
    [C04]: one partner on average inside d; the LOCV energy per particle is
    then E_FG + lambda/2. Being nodeless, f cannot move the fixed-node energy.

    lambda is bracketed by the Rayleigh quotient (min v <= lambda <= <v>). The
    solution is tabulated with exact f, f', f'' and evaluated by quintic
    Hermite interpolation, C^2 and consistent with its own derivatives.

    Interface matches the other Jastrows: Rbar (= d), Rs (= 0, no hard core),
    f_and_derivs, u_and_derivs, f_array, plus deriv_arrays, which
    _jastrow_deriv_arrays dispatches to.
    """

    def __init__(self, potential, d, n_grid=3000):
        self.potential = potential
        self.Rbar = self.d = float(d)
        self.Rs = 0.0
        scale = getattr(potential, "range", d / 50)
        self._scale = min(scale, d / 10)
        self.lam = self._solve_lambda()
        r = np.linspace(0.0, self.d, n_grid + 1)
        U = self._shoot(self.lam, dense=True).sol(r)
        u, up = U[0], U[1]
        V = np.asarray(potential(r), dtype=float)
        f, fp, fpp = np.empty_like(r), np.empty_like(r), np.empty_like(r)
        f[1:] = u[1:] / r[1:]
        fp[1:] = (up[1:] - f[1:]) / r[1:]
        fpp[1:] = (V[1:] - self.lam) * f[1:] - 2.0 * fp[1:] / r[1:]
        f[0], fp[0] = up[0], 0.0
        # f'' = (v - lambda) f / 3 at the origin, and the 2f'/r form above
        # cancels badly near it, so use the limit for the first few nodes
        near = r < 1e-3 * self._scale
        fpp[near] = (V[near] - self.lam) * f[near] / 3.0
        fpp[0] = (V[0] - self.lam) * f[0] / 3.0
        norm = f[-1]
        f, fp, fpp = f / norm, fp / norm, fpp / norm
        fp[-1] = 0.0
        if np.any(f <= 0):
            raise RuntimeError(f"LOCVJastrow: solution has a node for d={d} (lambda={self.lam})")
        self.table = QuinticHermiteTable(0.0, self.d / n_grid, f, fp, fpp)

    def _shoot(self, lam, dense=False):
        # PERFORMANCE: solve_ivp calls V one scalar r at a time. For the Argonne
        # potentials (~40 us a call) building the Jastrows takes 1-2 min per
        # run; a scalar fast path or a spline of V for the shooting would fix it.
        V = self.potential
        return solve_ivp(lambda r, y: [y[1], (V(r) - lam) * y[0]], (0.0, self.d), [0.0, 1.0],
                         method="DOP853", rtol=1e-12, atol=1e-14,
                         max_step=min(0.05 * self._scale, self.d / 50), dense_output=dense)

    def _healing_mismatch(self, lam):
        s = self._shoot(lam)
        return self.d * s.y[1, -1] - s.y[0, -1]

    def _solve_lambda(self):
        rg = np.linspace(0.0, self.d, 401)[1:]
        Vs = np.asarray(self.potential(rg), dtype=float)
        lo = min(Vs.min(), 0.0) - 1.0 / self.d**2
        hi = np.sum(Vs * rg**2) / np.sum(rg**2) + 0.5 / self.d**2
        if self._healing_mismatch(lo) <= 0:
            raise RuntimeError("LOCVJastrow: lower bracket failed")
        g_hi = self._healing_mismatch(hi)
        while g_hi > 0:
            hi += 1.0 / self.d**2
            g_hi = self._healing_mismatch(hi)
        return brentq(self._healing_mismatch, lo, hi, xtol=1e-14, rtol=1e-14)

    @classmethod
    def from_locv_normalization(cls, potential, n_partner, d_max, n_grid=3000):
        """LOCV healing distance: n_partner * int_0^d f^2 4 pi r^2 dr = 1 [C04],
        n_partner the density of the particles a given one pairs with (one
        species, N_up/L^3, for the opposite-spin channel). d_max is the largest
        admissible d (below L/2 so f heals before the minimum image switches);
        raises if the root lies beyond it."""
        def mismatch(d):
            J = cls(potential, d, n_grid=600)
            r = np.linspace(0.0, d, 2001)
            return n_partner * np.trapezoid(4 * np.pi * r**2 * J.f_array(r) ** 2, r) - 1.0, J
        d_lo = min(0.5 * (3.0 / (4.0 * np.pi * n_partner)) ** (1 / 3), 0.5 * d_max)
        # a deep well makes f >> 1, and with it the partner count inside d_lo
        while mismatch(d_lo)[0] > 0:
            d_lo *= 0.5
        if mismatch(d_max)[0] < 0:
            raise ValueError(f"LOCVJastrow: the LOCV healing distance exceeds d_max={d_max:.4g}; "
                             f"the box is too small for this density/potential.")
        d = brentq(lambda x: mismatch(x)[0], d_lo, d_max, xtol=1e-7)
        return cls(potential, d, n_grid=n_grid)

    def f_derivs_array(self, r):
        r = np.asarray(r, dtype=float)
        f, fp, fpp = self.table(np.minimum(r, self.d))
        out = r >= self.d
        return np.where(out, 1.0, f), np.where(out, 0.0, fp), np.where(out, 0.0, fpp)

    def f_array(self, r):
        return self.f_derivs_array(r)[0]

    def deriv_arrays(self, r, f):
        """u' and u'' (u = ln f), the vectorized form _jastrow_deriv_arrays uses."""
        _, fp, fpp = self.f_derivs_array(r)
        up = fp / f
        return up, fpp / f - up * up

    def f_and_derivs(self, r):
        f, fp, fpp = self.f_derivs_array(np.array([r]))
        return float(f[0]), float(fp[0]), float(fpp[0])

    def u_and_derivs(self, r):
        f, fp, fpp = self.f_and_derivs(r)
        up = fp / f
        return np.log(f), up, fpp / f - up**2

    def locv_energy_shift(self):
        """lambda/2, the LOCV interaction energy per particle when d comes from
        from_locv_normalization ([C04]: E_LOCV = E_FG + lambda/2)."""
        return 0.5 * self.lam


# ---- Carlson's short-range pairing function beta_tilde [C03 Eqs. 11-12] ----
#
#     beta(r) = [1 + gamma b r][1 - exp(-c b r)] exp(-b r) / (c b r),
#     beta_tilde(r) = beta(r) + beta(2 r_c - r) - 2 beta(r_c)   (r <= r_c), 0 beyond,
#
# with r_c = L/2 in the cubic box. c = 10 throughout [C04]. gamma is fixed by
# beta_tilde'(0) = 0, i.e. beta'(0) = beta'(2 r_c), which is gamma = 1 + c/2 = 6
# as L -> infinity [C04] and is solved exactly here at finite L. beta_tilde and
# its slope vanish at r_c, so phi is C^1 there; its curvature jumps, which only
# makes E_L discontinuous, not singular. b is a variational parameter. [C04]
# Table I quotes b in units of 1/r0 (4 pi r0^3 n/3 = 1): 0.44/r0 at unitarity
# for A = 14, i.e. b ~ 0.23 kF.

_CARLSON_C = 10.0
_CARLSON_SERIES_X = 0.05


def _carlson_H(x):
    """H(x) = (1 - exp(-x))/x and its first two derivatives, by series below
    _CARLSON_SERIES_X where the closed forms cancel catastrophically."""
    x = np.asarray(x, dtype=float)
    H, H1, H2 = np.empty_like(x), np.empty_like(x), np.empty_like(x)
    sm = np.abs(x) < _CARLSON_SERIES_X
    xs = x[sm]
    H[sm] = 1 - xs / 2 + xs**2 / 6 - xs**3 / 24 + xs**4 / 120 - xs**5 / 720 + xs**6 / 5040
    H1[sm] = -1 / 2 + xs / 3 - xs**2 / 8 + xs**3 / 30 - xs**4 / 144 + xs**5 / 840
    H2[sm] = 1 / 3 - xs / 4 + xs**2 / 10 - xs**3 / 36 + xs**4 / 168
    xl = x[~sm]
    e, om = np.exp(-xl), -np.expm1(-xl)
    H[~sm] = om / xl
    H1[~sm] = e / xl - om / xl**2
    H2[~sm] = -e / xl - 2 * e / xl**2 + 2 * om / xl**3
    return H, H1, H2


def _carlson_g_value(s, c, gamma):
    """g(s) alone, cheaply: H(x) = -expm1(-x)/x has no cancellation at small x,
    so the value needs neither the series nor _carlson_H's derivatives."""
    x = c * np.asarray(s, dtype=float)
    xs = np.where(x > 0, x, 1.0)
    H = np.where(x > 0, -np.expm1(-xs) / xs, 1.0)
    return (1 + gamma * s) * H * np.exp(-s)


def _carlson_g(s, c, gamma):
    """g(s) = (1 + gamma s) H(c s) exp(-s), so beta(r) = g(b r), and g', g''."""
    H, H1, H2 = _carlson_H(c * s)
    h, h1, h2 = H, c * H1, c * c * H2
    E = np.exp(-s)
    P = 1 + gamma * s
    return (P * h * E,
            E * (gamma * h + P * (h1 - h)),
            E * (P * (h2 - 2 * h1 + h) + 2 * gamma * (h1 - h)))


def carlson_gamma(b, r_cut, c=_CARLSON_C):
    """gamma making beta_tilde'(0) = 0 exactly: g'(s) = A(s) + gamma B(s) is
    linear in gamma, so gamma = (A(2 b r_c) - A(0)) / (B(0) - B(2 b r_c))."""
    def AB(s):
        H, H1, _ = _carlson_H(np.array([c * s]))
        h, h1, E = H[0], c * H1[0], np.exp(-s)
        return E * (h1 - h), E * (h + s * h1 - s * h)
    A0, B0 = AB(0.0)
    A1, B1 = AB(2.0 * b * r_cut)
    return (A1 - A0) / (B0 - B1)


def carlson_beta_tilde(r, b, r_cut, c=_CARLSON_C, gamma=None, g_cut=None, derivs=True):
    """(beta_tilde, beta_tilde', beta_tilde'') at distances r [C03 Eqs. 11-12],
    or beta_tilde alone with derivs=False. gamma and g_cut = beta(r_cut) depend
    only on (b, r_cut, c); callers that evaluate often pass them precomputed."""
    if gamma is None:
        gamma = carlson_gamma(b, r_cut, c)
    r = np.asarray(r, dtype=float)
    if not derivs:
        gc = _carlson_g_value(b * r_cut, c, gamma) if g_cut is None else g_cut
        ri = np.minimum(r, r_cut)
        val = (_carlson_g_value(b * ri, c, gamma) + _carlson_g_value(b * (2 * r_cut - ri), c, gamma)
               - 2 * gc)
        return np.where(r < r_cut, val, 0.0)
    out = [np.zeros_like(r) for _ in range(3)]
    inside = r < r_cut
    ri = r[inside]
    g, g1, g2 = _carlson_g(b * ri, c, gamma)
    gf, gf1, gf2 = _carlson_g(b * (2 * r_cut - ri), c, gamma)
    gc = _carlson_g(np.array([b * r_cut]), c, gamma)[0][0] if g_cut is None else g_cut
    out[0][inside] = g + gf - 2 * gc
    out[1][inside] = b * (g1 - gf1)
    out[2][inside] = b * b * (g2 + gf2)
    return out[0], out[1], out[2]


def pairing_shells(box, n_shells, rtol=1e-9):
    """The first n_shells shells of degenerate |k|^2 for PBC momenta
    k = 2 pi n / box in any rectangular box (box a scalar side or the three
    periods; the quasi-2D box is (L, L, Lz)), with ONE representative per +/-k
    pair (k = 0 once): a shell is symmetric under k -> -k, so its sum of
    exp(i k.r) is the real sum over representatives of mult * cos(k.r),
    mult = 2 (1 for k = 0).

    Returns (kvecs (K,3), shell (K,), mult (K,), shell_k2 (n_shells,)). For a
    cube this is exactly pairing_shells_cubic. The search range grows until
    the first n_shells values stop changing, so no shell is missed."""
    box = np.broadcast_to(np.asarray(box, dtype=float), (3,))
    if np.allclose(box, box[0]):
        kv, sh, mult, I = pairing_shells_cubic(float(box[0]), n_shells)
        return kv, sh, mult, (2 * np.pi / box[0]) ** 2 * I.astype(float)
    nmax = np.full(3, 2)
    prev = None
    while True:
        rngs = [range(-int(m), int(m) + 1) for m in nmax]
        n = np.array(list(product(*rngs)), dtype=float)
        k = 2 * np.pi * n / box
        k2 = np.sum(k * k, axis=1)
        vals = []
        for v in np.sort(np.unique(np.round(k2 / k2[k2 > 0].min(), 9))):
            if not vals or abs(v - vals[-1]) > rtol * max(v, 1.0):
                vals.append(v)
            if len(vals) == n_shells:
                break
        if len(vals) == n_shells and vals == prev:
            break
        prev = vals
        nmax = nmax + 2
    unit = k2[k2 > 0].min()
    order = np.lexsort((n[:, 2], n[:, 1], n[:, 0], k2))
    reps, shell, seen = [], [], set()
    for idx in order:
        v = tuple(int(x) for x in n[idx])
        lab = [j for j, val in enumerate(vals) if abs(k2[idx] / unit - val) <= rtol * max(val, 1.0)]
        if not lab or tuple(-x for x in v) in seen:
            continue
        seen.add(v)
        reps.append(v)
        shell.append(lab[0])
    reps = np.array(reps, dtype=float)
    mult = np.where(np.all(reps == 0, axis=1), 1.0, 2.0)
    return 2 * np.pi * reps / box, np.array(shell), mult, unit * np.array(vals)


def pairing_shells_cubic(L, n_shells):
    """The first n_shells nonempty shells I = |n|^2 of the cubic PBC lattice,
    k = 2 pi n / L, with ONE representative per +/-k pair (k = 0 once): since a
    shell is symmetric under k -> -k, its sum of exp(i k.r) is the real
    sum over representatives of mult * cos(k.r), mult = 2 (1 for k = 0).

    Returns (kvecs (K,3), shell (K,) shell index of each, mult (K,),
    shell_I (n_shells,) the |n|^2 values). |n|^2 = 7, 15, 23, ... are not sums
    of three squares and are skipped, as are all other empty shells. Any other
    rectangular box: pairing_shells."""
    I_vals, I = [], 0
    while len(I_vals) < n_shells:
        m = int(np.sqrt(I)) + 1
        if any(nx * nx + ny * ny + nz * nz == I
               for nx in range(m) for ny in range(m) for nz in range(m)):
            I_vals.append(I)
        I += 1
    nmax = int(np.ceil(np.sqrt(I_vals[-1])))
    rng = range(-nmax, nmax + 1)
    reps, shell, seen = [], [], set()
    for v in sorted(product(rng, rng, rng), key=lambda v: (v[0]**2 + v[1]**2 + v[2]**2, v)):
        m2 = v[0]**2 + v[1]**2 + v[2]**2
        if m2 not in I_vals or tuple(-x for x in v) in seen:
            continue
        seen.add(v)
        reps.append(v)
        shell.append(I_vals.index(m2))
    reps = np.array(reps, dtype=float)
    mult = np.where(np.all(reps == 0, axis=1), 1.0, 2.0)
    return 2 * np.pi / L * reps, np.array(shell), mult, np.array(I_vals)


class BCSPairingFunction:
    """Carlson's pairing function [C03 Eq. 10, GC10 Eq. 27],

        phi(r) = beta_amp * beta_tilde(|r|) + sum_k w_k cos(k.r),
        w_k = mult_k * alpha_{shell(k)},

    over the representatives of pairing_shells_cubic (or any k set with the same
    layout: the quasi-2D geometry can pass its own). beta_amp multiplies
    Carlson's beta_tilde, whose own normalization is beta(0) = 1, so beta_amp = 1
    with alpha_I free is [C03]'s parametrization and beta_amp = 0 drops the
    short-range part.

    The plane-wave part never evaluates a cosine per PAIR: with
    C_ik = cos(k.r_i), S_ik = sin(k.r_i), cos(k.(r_i - r_j)) = C_ik C_jk + S_ik S_jk,
    so the N_up x N_down matrix and its gradient and Laplacian are matrix
    products over per-particle features.

    params = [alpha_0 .. alpha_{n-1}, beta_amp, b]. The scale of phi is a pure
    gauge -- det[c phi] = c^N_up det[phi] -- which canonical_params fixes
    (max |alpha| = 1, phi(0) > 0), so that trajectories of params can be
    averaged.
    """

    def __init__(self, kvecs, shell, mult, alphas, beta_amp, b, r_cut, c=_CARLSON_C):
        self.kvecs, self.shell, self.mult = kvecs, np.asarray(shell), np.asarray(mult, float)
        self.alphas = np.asarray(alphas, dtype=float)
        self.beta_amp, self.b, self.r_cut, self.c = float(beta_amp), float(b), float(r_cut), float(c)
        self.n_shells = len(self.alphas)
        self.k2 = np.sum(kvecs**2, axis=1)
        self.w = self.alphas[self.shell] * self.mult
        self.gamma = carlson_gamma(self.b, self.r_cut, self.c)
        self._g_cut = _carlson_g(np.array([self.b * self.r_cut]), self.c, self.gamma)[0][0]
        self._shell_weight = np.bincount(self.shell, weights=self.mult, minlength=self.n_shells)

    # ---- parameters ----
    @property
    def params(self):
        return np.concatenate([self.alphas, [self.beta_amp, self.b]])

    def with_params(self, p):
        p = np.asarray(p, dtype=float)
        n = self.n_shells
        return BCSPairingFunction(self.kvecs, self.shell, self.mult, p[:n], p[n], p[n + 1],
                                  self.r_cut, self.c)

    def phi0(self, p=None):
        """phi at r = 0, for the sign gauge."""
        p = self.params if p is None else np.asarray(p, float)
        n = self.n_shells
        bt0 = carlson_beta_tilde(np.array([0.0]), p[n + 1], self.r_cut, self.c)[0][0]
        return p[n] * bt0 + np.sum(self._shell_weight * p[:n])

    def canonical_params(self, p):
        """Fix the gauge: scale the linear parameters (alphas, beta_amp) to
        max|alpha| = 1, sign chosen so phi(0) > 0. Changes Psi_T by a constant."""
        p = np.array(p, dtype=float)
        n = self.n_shells
        m = np.max(np.abs(p[:n]))
        if m > 0:
            p[:n + 1] /= m
        if self.phi0(p) < 0:
            p[:n + 1] *= -1
        return p

    def clip_params(self, p):
        p = np.array(p, dtype=float)
        p[self.n_shells + 1] = np.clip(p[self.n_shells + 1], 1e-3 / self.r_cut, 50.0 / self.r_cut)
        return p

    def nonlinear_param_caps(self):
        """Per-step caps on the RELATIVE change of nonlinear parameters, for SR.
        While beta_amp is small, b barely changes |Psi| and SR's natural-gradient
        step in it is huge: measured at N_up = 7, unitarity, one uncapped step
        took b from 0.42 to the 5/r_c clip."""
        return {self.n_shells + 1: 0.15}

    # ---- evaluation ----
    def features(self, R):
        KR = np.atleast_2d(R) @ self.kvecs.T
        return np.cos(KR), np.sin(KR)

    def beta_tilde(self, d, derivs=True):
        return carlson_beta_tilde(d, self.b, self.r_cut, self.c, self.gamma, self._g_cut,
                                  derivs=derivs)

    def matrix(self, Cu, Su, Cd, Sd, d):
        """phi(r_i - r_j') for features of the up (rows) and down (columns)
        particles and their minimum-image distances d (rows x columns)."""
        M = (Cu * self.w) @ Cd.T + (Su * self.w) @ Sd.T
        if self.beta_amp != 0.0:
            M = M + self.beta_amp * self.beta_tilde(d, derivs=False)
        return M

    def matrix_and_derivs(self, Cu, Su, Cd, Sd, dr, d):
        """(M, G, Lap): phi, grad_{r_i} phi (rows x cols x 3) and its Laplacian at
        every pair, dr the minimum-image r_i - r_j'. The gradient with respect to
        the DOWN particle is -G and the Laplacian is the same."""
        w = self.w
        M = (Cu * w) @ Cd.T + (Su * w) @ Sd.T
        G = np.empty(M.shape + (3,))
        for a in range(3):
            wk = w * self.kvecs[:, a]
            G[..., a] = (Cu * wk) @ Sd.T - (Su * wk) @ Cd.T
        wk2 = w * self.k2
        Lap = -((Cu * wk2) @ Cd.T + (Su * wk2) @ Sd.T)
        if self.beta_amp != 0.0:
            B, B1, B2 = self.beta_tilde(d)
            ds = np.where(d > 0, d, 1.0)
            M = M + self.beta_amp * B
            G = G + (self.beta_amp * B1 / ds)[..., None] * dr
            # beta_tilde'(0) = 0, so 2 beta'/r -> 2 beta''(0) at contact
            Lap = Lap + self.beta_amp * np.where(d > 0, B2 + 2 * B1 / ds, 3 * B2)
        return M, G, Lap

    def log_derivs(self, Minv, Cu, Su, Cd, Sd, d, h_rel=1e-5):
        """O_p = d ln|det M| / dp = tr(M^-1 dM/dp) for every parameter. The alphas
        and beta_amp are linear (exact traces); b by a central difference."""
        X, Y = Minv @ Cu, Minv @ Su
        per_k = np.sum(Cd * X + Sd * Y, axis=0) * self.mult
        O_alpha = np.bincount(self.shell, weights=per_k, minlength=self.n_shells)
        MT = Minv.T
        O_beta = np.sum(MT * self.beta_tilde(d, derivs=False))
        if self.beta_amp != 0.0:
            hb = h_rel * self.b
            Bp = carlson_beta_tilde(d, self.b + hb, self.r_cut, self.c, derivs=False)
            Bm = carlson_beta_tilde(d, self.b - hb, self.r_cut, self.c, derivs=False)
            O_b = self.beta_amp * np.sum(MT * (Bp - Bm)) / (2 * hb)
        else:
            O_b = 0.0
        return np.concatenate([O_alpha, [O_beta, O_b]])


def bcs_leggett_contact(inv_kFa):
    """Continuum BCS-Leggett mean field for a contact interaction, the
    reference [GC10] Sec. II B and the starting point for the pairing
    parameters. kF = 1, EF = 1/2, total density kF^3/(3 pi^2):
        int_0^inf [k^2/(2E) - 1] dk = -pi/(2 a),   int_0^inf k^2 (1 - xi/E) dk = 2/3,
    E = sqrt(xi^2 + Delta^2), xi = k^2/2 - mu. Integrands are written without
    the cancellations of the textbook forms. Returns (mu/EF, Delta/EF);
    unitarity gives (0.5906, 0.6864), the known values."""
    def integrals(mu, D):
        def E(k):
            return np.sqrt((0.5 * k * k - mu) ** 2 + D * D)

        def gap(k):
            e = E(k)
            return (4 * mu * k * k - 4 * mu * mu - 4 * D * D) / (2 * e * (k * k + 2 * e))

        def num(k):
            xi, e = 0.5 * k * k - mu, E(k)
            return k * k * (D * D / (e * (e + xi)) if xi > 0 else 1 - xi / e)
        kc = np.sqrt(2 * mu) if mu > 0 else 0.0
        pts = [kc] if kc > 0 else None
        hi = max(6.0, 4 * kc)
        g = (quad(gap, 0, hi, points=pts, limit=500, epsabs=1e-13)[0]
             + quad(gap, hi, np.inf, limit=500, epsabs=1e-13)[0])
        n = (quad(num, 0, hi, points=pts, limit=500, epsabs=1e-13)[0]
             + quad(num, hi, np.inf, limit=500, epsabs=1e-13)[0])
        return g, n

    def eqs(x):
        g, n = integrals(x[0], np.exp(x[1]))
        return [g + 0.5 * np.pi * inv_kFa, n - 2.0 / 3.0]
    D0 = 8 / np.e**2 * 0.5 * np.exp(0.5 * np.pi * inv_kFa) if inv_kFa < 0 else 0.4
    sol, _, ier, msg = fsolve(eqs, [0.5 if inv_kFa < 0.5 else -0.5, np.log(D0)],
                              xtol=1e-13, full_output=True)
    if ier != 1:
        raise RuntimeError(f"bcs_leggett_contact(1/kFa={inv_kFa}): {msg}")
    return sol[0] / 0.5, np.exp(sol[1]) / 0.5



def bcs_gap_finite_range(potential, kF, n_k=(48, 96, 96), k_max=None, n_r=800, r_max=None,
                         x0=None):
    """Mean-field BCS for a finite-range potential in the continuum, [GC10]
    Eqs. (8)-(10), hbar = m = 1 in the potential's own units:

        Delta(k) = -(1/pi) int dk' k'^2 v(k,k') Delta(k') / E(k'),
        rho = kF^3/(3 pi^2) = (1/(2 pi^2)) int dk k^2 (1 - xi(k)/E(k)),
        v(k,k') = int dr r^2 j0(k r) V(r) j0(k' r),   E = sqrt(xi^2 + Delta^2),  xi = k^2/2 - mu,

    solved for the whole gap function Delta(k) and mu together on a
    Gauss-Legendre k grid dense around kF. A finite-range well needs no
    renormalization.

    Returns dict(Delta_F, mu, EF, k, Delta_k), Delta_F = Delta(kF). A
    zero-range unitary well gives the BCS-Leggett 0.686, 0.591. For Delta/EF
    below ~0.02 raise n_k[1] (the integrand's width at kF is ~Delta/kF).
    x0, a previous result, seeds the solve (continuation along a scan); if
    hybr stalls, Levenberg-Marquardt is tried."""
    V = potential
    mu_r = 1.0 / getattr(V, "range", 1.0 / kF)
    EF = 0.5 * kF**2
    k_hi = k_max if k_max is not None else max(4.0 * kF, kF + 12.0 * mu_r)
    w = 0.5 * kF
    edges = [(0.0, kF - w), (kF - w, kF + w), (kF + w, k_hi)]
    ks, wks = [], []
    for (lo, hi), n in zip(edges, n_k):
        x, wt = np.polynomial.legendre.leggauss(n)
        ks.append(0.5 * (hi - lo) * x + 0.5 * (hi + lo))
        wks.append(0.5 * (hi - lo) * wt)
    k, wk = np.concatenate(ks), np.concatenate(wks)
    r_hi = r_max if r_max is not None else 40.0 / mu_r
    xr, wr = np.polynomial.legendre.leggauss(n_r)
    r = 0.5 * r_hi * (xr + 1.0)
    wr = 0.5 * r_hi * wr

    def j0(x):
        return np.sinc(x / np.pi)
    weight_r = wr * r**2 * np.asarray(V(r), dtype=float)
    Jk = j0(np.outer(k, r))
    vmat = (Jk * weight_r) @ Jk.T
    kern = vmat * (wk * k**2)[None, :] / np.pi
    v_row_F = (j0(kF * r) * weight_r) @ Jk.T
    n_target = kF**3 / (3 * np.pi**2)
    nk = len(k)

    def unpack(x):
        D, m = x[:nk] * EF, x[nk] * EF
        xi = 0.5 * k * k - m
        return D, m, xi, np.sqrt(xi * xi + D * D)

    def resid(x):
        D, m, xi, E = unpack(x)
        dens = np.sum(wk * k * k * (1.0 - xi / E)) / (2 * np.pi**2)
        return np.concatenate([(D + kern @ (D / E)) / EF, [dens / n_target - 1.0]])

    if x0 is None:
        a = V.scattering_length() if hasattr(V, "scattering_length") else -1.0 / kF
        inv = 0.0 if np.isinf(a) else 1.0 / (kF * a)
        try:
            mu0, D0 = bcs_leggett_contact(min(inv, 0.6))
        except RuntimeError:
            mu0, D0 = 1.0, 0.1
        shape = vmat[:, np.argmin(np.abs(k - kF))]
        shape = shape / shape[np.argmin(np.abs(k - kF))]
        x_init = np.concatenate([D0 * shape, [mu0]])
    else:
        # previous solution, rescaled to this kF: Delta/EF and mu/EF on k/kF
        kf0 = np.sqrt(2.0 * x0["EF"])
        x_init = np.concatenate([np.interp(k / kF, x0["k"] / kf0, x0["Delta_k"] / x0["EF"]),
                                 [x0["mu"] / x0["EF"]]])
    sol = root(resid, x_init, method="hybr", options=dict(xtol=1e-11))
    if not sol.success:
        sol = root(resid, x_init, method="lm", options=dict(xtol=1e-12, ftol=1e-12))
        if not sol.success or np.max(np.abs(resid(sol.x))) > 1e-8:
            raise RuntimeError(f"bcs_gap_finite_range(kF={kF}): {sol.message}")
    D, m, xi, E = unpack(sol.x)
    Delta_F = float(-np.sum(v_row_F * wk * k * k * D / E) / np.pi)
    return dict(Delta_F=abs(Delta_F), mu=float(m), EF=EF, k=k, Delta_k=np.abs(D))

def bcs_initial_alphas(shell_k, kF, inv_kFa):
    """alpha_I = v_k/u_k of continuum BCS-Leggett at each shell's |k| -- the
    BCS pairing function of [GC10] Eq. 26 truncated to the shells kept --
    normalized to max 1. Weak coupling tends to the normal state (alpha = 1
    inside the Fermi sea in ratio, ~0 outside)."""
    mu, D = bcs_leggett_contact(inv_kFa)
    EF = 0.5 * kF**2
    xi = 0.5 * np.asarray(shell_k) ** 2 - mu * EF
    E = np.sqrt(xi**2 + (D * EF) ** 2)
    vu = np.where(xi > 0, D * EF / (E + xi), (E - xi) / max(D * EF, 1e-300))
    return vu / vu.max()


def choose_tau_bcs(kF, potential, safety=0.3, tau_max_cap=0.01):
    """Safe DMC time step for the attractive gas: the diffusion length
    sqrt(tau) a fraction `safety` of the tighter of the spacing 1/kF and the
    potential range. The default is looser than choose_tau's 0.1 because there
    is no hard core to land in and the LOCV Jastrow smooths the local energy
    across the well; [C04] ran at tau = 1.2e-3/E_FG = 0.004/kF^2 for
    mu r0 = 12, i.e. tau mu^2 = 0.16, which is safety = 0.4."""
    length = min(1.0 / kF, getattr(potential, "range", 1.0 / kF))
    return min(safety**2 * length**2, tau_max_cap)


def local_energy_and_drift_bcs(R_up, R_down, pairing, jastrow_ud, jastrow_ss, V_ud, V_ss, L,
                               min_image_fn=None, return_phi=False):
    """Full-configuration local energy and drift of the Jastrow-BCS trial
    function, in the (E_L, drift_list, sign_list, logdet_list, lnJ) layout
    _dmc_step_core takes: one determinant for both species, so its sign and
    log|det| go in the first slot and the second slot is the identity (+1, 0).

    Moving up particle i changes row i of M_ij = phi(r_i - r_j'), moving down
    particle j column j, so
        grad_i D/D = sum_j G_ij Minv_ji,    lap_i D/D = sum_j Lap_ij Minv_ji,
        grad_j' D/D = -sum_i G_ij Minv_ji,  lap_j' D/D = sum_i Lap_ij Minv_ji,
    and each species' kinetic term is _kinetic_energy_species, as for the
    Slater-Jastrow samplers. Potential energy is explicit: V_ud over all
    opposite-spin pairs, V_ss (if given) over same-spin pairs. Checked against
    finite differences of ln Psi (drift to 5e-9, E_L to the FD noise)."""
    if min_image_fn is None:
        min_image_fn = min_image
    Cu, Su = pairing.features(R_up)
    Cd, Sd = pairing.features(R_down)
    dr = min_image_fn(R_up[:, None, :] - R_down[None, :, :], L)
    d = np.sqrt(np.einsum("ijk,ijk->ij", dr, dr))
    M, G, Lap = pairing.matrix_and_derivs(Cu, Su, Cd, Sd, dr, d)
    sign, logdet = np.linalg.slogdet(M)
    Minv = np.linalg.inv(M)
    gD_u = np.einsum("ijd,ji->id", G, Minv)
    lD_u = np.einsum("ij,ji->i", Lap, Minv)
    gD_d = -np.einsum("ijd,ji->jd", G, Minv)
    lD_d = np.einsum("ij,ji->j", Lap, Minv)

    gU_u, lU_u, gU_d, lU_d, lnJ, _ = _cross_jastrow_terms_from_geometry(dr, d, jastrow_ud, 0.0)
    potential = float(np.sum(V_ud(d)))
    if jastrow_ss is not None or V_ss is not None:
        for R, is_up in ((R_up, True), (R_down, False)):
            if jastrow_ss is not None:
                gU, lU, lnJ_s, d_ss = _same_species_jastrow_terms(R, jastrow_ss, 0.0, L,
                                                                  min_image_fn=min_image_fn)
                lnJ += lnJ_s
                if is_up:
                    gU_u, lU_u = gU_u + gU, lU_u + lU
                else:
                    gU_d, lU_d = gU_d + gU, lU_d + lU
            else:
                d_ss = _same_species_pair_geometry(R, min_image_fn, L)[2]
            if V_ss is not None and len(d_ss):
                potential += float(np.sum(V_ss(d_ss)))

    E_L = (_kinetic_energy_species(gD_u, lD_u, gU_u, lU_u)
           + _kinetic_energy_species(gD_d, lD_d, gU_d, lU_d) + potential)
    if return_phi:
        # per-species determinant and Jastrow pieces (SECTION 13)
        return (E_L, [gD_u + gU_u, gD_d + gU_d], [sign, 1.0], [logdet, 0.0], lnJ,
                [gD_u, gD_d], [lD_u, lD_d], [gU_u, gU_d], [lU_u, lU_d])
    return E_L, [gD_u + gU_u, gD_d + gU_d], [sign, 1.0], [logdet, 0.0], lnJ


class VMCSamplerJastrowBCS:
    """VMC for N_up = N_down fermions with the Jastrow-BCS trial wavefunction
    (SECTION 11 header), PBC cubic box of side L.

    potential_ud, potential_ss : callables V(r); the opposite-spin interaction
        and, optionally, a same-spin one. No hard core is assumed anywhere.
    jastrow_ud, jastrow_ss : nodeless pair correlations (LOCVJastrow), the
        latter optional ([GC10]'s f_P).
    pairing : a BCSPairingFunction.

    Single-particle Metropolis moves with Sherman-Morrison updates: an up move
    replaces a ROW of M, a down move a COLUMN (the same update on M^T). The
    inverse is rebuilt after every sweep.

    interaction_sign = -1 tells the shared drivers that Delta <= 0 is the
    physical direction here (see _interaction_sign).

    Geometry: a cubic box of side L by default. For another rectangular box
    pass box = its three periods (wrapping) and min_image_fn(dr, L) for its
    minimum image, the convention the quasi-2D module uses (it binds Lz in a
    closure); the pairing function's k set and r_cut must match (pairing_shells,
    r_cut = min(box)/2).

    For SR (sr_optimize_params): params, set_params, O_params,
    canonical_params, clip_params, nonlinear_param_caps.
    """

    interaction_sign = -1.0

    def __init__(self, N_up, L, pairing, potential_ud, jastrow_ud, potential_ss=None,
                 jastrow_ss=None, step_size=None, seed=0, min_image_fn=None, box=None):
        self.N_up = self.N_down = int(N_up)
        self.N = 2 * self.N_up
        self.L, self.Rs = float(L), 0.0
        self.box = np.broadcast_to(np.asarray(L if box is None else box, dtype=float), (3,)).copy()
        self.min_image = min_image if min_image_fn is None else min_image_fn
        self.pairing = pairing
        self.V_ud, self.V_ss = potential_ud, potential_ss
        self.jastrow_ud, self.jastrow_ss = jastrow_ud, jastrow_ss
        self.rng = np.random.default_rng(seed)
        spacing = (np.prod(self.box) / self.N) ** (1 / 3)
        self.step_size = step_size if step_size is not None else 0.15 * spacing
        self.R_up, self.R_down = self._init_config()
        self._refresh()

    def _init_config(self):
        """Up particles on a jittered lattice (a cubic one, stretched to the
        box), each down partner a small offset away, so the gas starts paired;
        burn-in does the rest."""
        base, spacing = _cubic_lattice_base(self.N_up, 1.0, dim=3)
        R_up = ((base + self.rng.uniform(-0.1, 0.1, size=base.shape) * spacing)
                * self.box) % self.box
        R_down = ((base + 0.15 * spacing + self.rng.uniform(-0.1, 0.1, size=base.shape) * spacing)
                  * self.box) % self.box
        return R_up, R_down

    def _cross_dist(self, R_up, R_down):
        dr = self.min_image(R_up[:, None, :] - R_down[None, :, :], self.L)
        return np.sqrt(np.einsum("ijk,ijk->ij", dr, dr))

    def _refresh(self):
        p = self.pairing
        self.Cu, self.Su = p.features(self.R_up)
        self.Cd, self.Sd = p.features(self.R_down)
        self.d = self._cross_dist(self.R_up, self.R_down)
        self.M = p.matrix(self.Cu, self.Su, self.Cd, self.Sd, self.d)
        self.Minv = np.linalg.inv(self.M)

    # ---- parameters (SR) ----
    @property
    def params(self):
        return self.pairing.params

    def set_params(self, p):
        self.pairing = self.pairing.with_params(p)
        self._refresh()

    def O_params(self):
        return self.pairing.log_derivs(self.Minv, self.Cu, self.Su, self.Cd, self.Sd, self.d)

    def canonical_params(self, p):
        return self.pairing.canonical_params(p)

    def clip_params(self, p):
        return self.pairing.clip_params(p)

    def nonlinear_param_caps(self):
        return self.pairing.nonlinear_param_caps()

    # ---- Metropolis sampling ----
    @staticmethod
    def _log_f_change(jastrow, d_new, d_old):
        """sum ln f(d_new) - sum ln f(d_old), in one table evaluation."""
        f = jastrow.f_array(np.concatenate((d_new, d_old)))
        n = len(d_new)
        return np.sum(np.log(f[:n])) - np.sum(np.log(f[n:]))

    def try_move(self, species, i):
        up = species == 'up'
        R_self, R_other = (self.R_up, self.R_down) if up else (self.R_down, self.R_up)
        r_old = R_self[i].copy()
        r_new = (r_old + self.rng.uniform(-1, 1, 3) * self.step_size) % self.box
        # The cross distances of the current configuration are kept in self.d
        # for the pairing matrix, so the old-position Jastrow costs no geometry.
        dn = _distances_from(r_new, R_other, self.min_image, self.L)[0]
        dlogJ = self._log_f_change(self.jastrow_ud, dn, self.d[i, :] if up else self.d[:, i])
        if self.jastrow_ss is not None and len(R_self) > 1:
            others = np.concatenate((R_self[:i], R_self[i + 1:]))
            dlogJ += self._log_f_change(
                self.jastrow_ss, _distances_from(r_new, others, self.min_image, self.L)[0],
                _distances_from(r_old, others, self.min_image, self.L)[0])
        p = self.pairing
        Cn, Sn = p.features(r_new)
        if up:
            vec = p.matrix(Cn, Sn, self.Cd, self.Sd, dn[None, :])[0]
            ratio = vec @ self.Minv[:, i]
        else:
            vec = p.matrix(self.Cu, self.Su, Cn, Sn, dn[:, None])[:, 0]
            ratio = self.Minv[i, :] @ vec
        if self.rng.uniform() >= (ratio * np.exp(dlogJ)) ** 2:
            return False
        if up:
            self.Minv = update_inverse(self.Minv, vec, i, ratio)
            self.M[i, :], self.d[i, :] = vec, dn
            self.Cu[i], self.Su[i] = Cn[0], Sn[0]
            self.R_up[i] = r_new
        else:
            self.Minv = update_inverse(self.Minv.T, vec, i, ratio).T
            self.M[:, i], self.d[:, i] = vec, dn
            self.Cd[i], self.Sd[i] = Cn[0], Sn[0]
            self.R_down[i] = r_new
        return True

    def sweep(self):
        moves = ([('up', i) for i in range(self.N_up)]
                 + [('down', i) for i in range(self.N_down)])
        self.rng.shuffle(moves)
        acc = np.mean([self.try_move(s, i) for s, i in moves])
        self.Minv = np.linalg.inv(self.M)
        return acc

    def local_energy(self):
        """The same function DMC uses, so VMC and DMC local energies agree
        exactly at a shared configuration."""
        return local_energy_and_drift_bcs(self.R_up, self.R_down, self.pairing, self.jastrow_ud,
                                          self.jastrow_ss, self.V_ud, self.V_ss, self.L,
                                          min_image_fn=self.min_image)[0]

    def log_psi(self):
        """(sign, ln|Psi_T|) recomputed from scratch -- for tests."""
        sign, logdet = np.linalg.slogdet(self.M)
        lnJ = np.sum(np.log(self.jastrow_ud.f_array(self.d)))
        if self.jastrow_ss is not None:
            for R in (self.R_up, self.R_down):
                d = _same_species_pair_geometry(R, self.min_image, self.L)[2]
                lnJ += np.sum(np.log(self.jastrow_ss.f_array(d)))
        return sign, logdet + lnJ


class WalkerBCS:
    __slots__ = ["R_up", "R_down", "E_L", "drift_up", "drift_down", "sign", "logdet", "lnJ"]

    def __init__(self, R_up, R_down, E_L, drift_up, drift_down, sign, logdet, lnJ):
        self.R_up, self.R_down, self.E_L = R_up, R_down, E_L
        self.drift_up, self.drift_down = drift_up, drift_down
        self.sign, self.logdet, self.lnJ = sign, logdet, lnJ


def _bcs_local_energy_fn(vmc):
    """The _dmc_step_core local_energy_fn for a Jastrow-BCS sampler's current
    trial function."""
    def fn(R_list):
        return local_energy_and_drift_bcs(R_list[0], R_list[1], vmc.pairing, vmc.jastrow_ud,
                                          vmc.jastrow_ss, vmc.V_ud, vmc.V_ss, vmc.L,
                                          min_image_fn=vmc.min_image)
    return fn


def init_walkers_bcs(vmc, n_walkers, n_decorrelate=None, seed=None):
    """init_walkers with a WalkerBCS snapshot."""
    le = _bcs_local_energy_fn(vmc)

    def snapshot_fn(v):
        R_up, R_down = v.R_up.copy(), v.R_down.copy()
        E_L, drift, sign, logdet, lnJ = le([R_up, R_down])
        return WalkerBCS(R_up, R_down, E_L, drift[0], drift[1], sign[0], logdet[0], lnJ)
    return init_walkers(vmc, n_walkers, n_decorrelate=n_decorrelate, seed=seed,
                        snapshot_fn=snapshot_fn)


def dmc_step_bcs(w, vmc, tau, E_T, rng):
    """One fixed-node DMC move of a WalkerBCS: both species drift-diffuse at
    once through _dmc_step_core. No hard core, so nothing is rejected before the
    determinant is evaluated; the fixed-node test is the sign of det[phi]."""
    L, box = vmc.L, vmc.box

    def propose_fn(R_list, drift_disp_list, chi_list):
        return [(r + dd + c) % box for r, dd, c in zip(R_list, drift_disp_list, chi_list)]

    def displacement_fn(R_a, R_b):
        return vmc.min_image(R_a - R_b, L)

    cached = (w.E_L, [w.drift_up, w.drift_down], [w.sign, 1.0], [w.logdet, 0.0], w.lnJ)
    out = _dmc_step_core([w.R_up, w.R_down], _bcs_local_energy_fn(vmc), propose_fn,
                         lambda R_prop: False, tau, E_T, rng, displacement_fn, cached=cached)
    return dict(R_up=out['R'][0], R_down=out['R'][1], E_L=out['E_L'],
                drift_up=out['drift'][0], drift_down=out['drift'][1], sign=out['sign'][0],
                logdet=out['logdet'][0], lnJ=out['lnJ'], weight=out['weight'],
                E_mixed=out['E_mixed'], accepted=out['accepted'],
                node_crossed=out['node_crossed'], p_acc=out['p_acc'], tau_eff=out['tau_eff'])


def run_dmc_population_bcs(walkers, vmc, tau, E_T_init, n_equil_gen=100, n_prod_gen=250,
                           n_target=100, kappa=0.5, max_mult=3, seed=0, verbose=False,
                           verbose_every=50, observable_fn=None, observable_every=5):
    """run_dmc_population with the Jastrow-BCS step and walker; observable_fn
    takes a WalkerBCS (see run_dmc_population)."""
    def step_fn(w, E_T, rng):
        return dmc_step_bcs(w, vmc, tau, E_T, rng)

    def make_walker_fn(out, copy=False):
        if copy:
            return WalkerBCS(out['R_up'].copy(), out['R_down'].copy(), out['E_L'],
                             out['drift_up'].copy(), out['drift_down'].copy(),
                             out['sign'], out['logdet'], out['lnJ'])
        return WalkerBCS(out['R_up'], out['R_down'], out['E_L'], out['drift_up'],
                         out['drift_down'], out['sign'], out['logdet'], out['lnJ'])

    return run_dmc_population(walkers, None, None, vmc.L, 0.0, tau, E_T_init,
                              n_equil_gen=n_equil_gen, n_prod_gen=n_prod_gen, n_target=n_target,
                              kappa=kappa, max_mult=max_mult, seed=seed, verbose=verbose,
                              verbose_every=verbose_every, step_fn=step_fn,
                              make_walker_fn=make_walker_fn, observable_fn=observable_fn,
                              observable_every=observable_every)


def bcs_walk_hooks(vmc, kappa=0.5, verbose=False, observable_fn=None, observable_every=5):
    """The init_walkers_fn / run_population_fn pair _dmc_point and
    _tau_extrap_core take, for a Jastrow-BCS sampler. With observable_fn
    (WalkerBCS -> float) every rung also reports its mixed estimate, which
    _tau_extrap_core returns as observable_mixed_per_tau."""
    def init_fn(vmc_, n_walkers, seed_):
        return init_walkers_bcs(vmc_, n_walkers=n_walkers, seed=seed_)

    def pop_fn(walkers, tau, E_T_init, seed_, n_eq, n_pr, n_tgt):
        return run_dmc_population_bcs(walkers, vmc, tau, E_T_init, n_equil_gen=n_eq,
                                      n_prod_gen=n_pr, n_target=n_tgt, kappa=kappa,
                                      seed=seed_, verbose=verbose, observable_fn=observable_fn,
                                      observable_every=observable_every)
    return dict(init_walkers_fn=init_fn, run_population_fn=pop_fn)


def sr_optimize_params(vmc, EF, n_iters=20, n_samples=1500, n_equil=5, dt_EF=0.2, trust=0.1,
                       shift=1e-2, eig_cut=1e-6, tail_frac=0.5, backtrack_sigma=3.0,
                       verbose=False):
    """Multi-parameter stochastic reconfiguration (Sorella, PRB 64, 024512
    (2001); used for the Jastrow-BCS pairing coefficients by [FGG12]).

    Each iteration samples O_k = d ln Psi/dp_k and E_L, and steps
        dp = -dt S^-1 g / 2,   S_kl = cov(O_k, O_l),   g_k = 2 cov(O_k, E_L) = dE/dp_k,
    with dt = dt_EF/EF. S is solved in diagonal-normalized coordinates with a
    relative shift and an eigenvalue cutoff, so the scale direction of a
    gauge-invariant ansatz (det[c phi] = c^N det[phi]) -- an exact null vector
    of S -- is dropped rather than inverted. The step is then held to a trust
    radius in the metric S, sqrt(dp.S.dp) <= trust, the change of the
    normalized wavefunction; any vmc.nonlinear_param_caps() bound the relative
    change of individual nonlinear parameters.

    The sampler must provide params, set_params, O_params, sweep and
    local_energy; canonical_params and clip_params are applied after each step
    when present. The returned parameters are the tail average (last tail_frac
    of the trajectory, after canonicalization), as sr_optimize_Rbar does.

    With fewer samples (400) the gradient is noise-dominated and SR wanders
    uphill. BACKTRACKING: when the energy after a step lies more than
    backtrack_sigma combined errors above the one before, the step is undone
    (it never reaches the tail average), the chain re-equilibrated and the trust
    radius halved (one step in twenty once took E/E_FG from 0.59 to 1.09).
    None disables it.

    Returns (p_opt, trajectory (n_iters+1, n_params), E_mean per iteration,
    E_err per iteration).
    """
    canon = getattr(vmc, "canonical_params", None)
    clip = getattr(vmc, "clip_params", None)
    caps = vmc.nonlinear_param_caps() if hasattr(vmc, "nonlinear_param_caps") else {}
    dt = dt_EF / EF
    traj = [np.array(vmc.params, dtype=float)]
    E_mean, E_err = [], []
    for it in range(n_iters):
        for _ in range(n_equil):
            vmc.sweep()
        Os, Es = [], []
        for _ in range(n_samples):
            vmc.sweep()
            Os.append(vmc.O_params())
            Es.append(vmc.local_energy())
        O, E = np.array(Os), np.array(Es)
        if backtrack_sigma is not None and E_mean:
            err_now = float(block_average(E, n_blocks=20)[1])
            if E.mean() > E_mean[-1] + backtrack_sigma * np.hypot(err_now, E_err[-1]):
                traj[-1] = traj[-2].copy()
                vmc.set_params(traj[-1])
                trust *= 0.5
                # the chain holds configurations drawn under the rejected
                # parameters; n_equil alone does not wash them out
                for _ in range(max(50, 10 * n_equil)):
                    vmc.sweep()
                if verbose:
                    print(f"  SR {it:2d}: <E_L> = {E.mean():.5f} after the last step, up from "
                          f"{E_mean[-1]:.5f}: step undone, trust -> {trust:.3g}")
                continue
        dO, dE = O - O.mean(axis=0), E - E.mean()
        g = 2.0 * dO.T @ dE / len(E)
        S = dO.T @ dO / len(E)
        diag = np.diag(S).copy()
        act = diag > 1e-14 * max(diag.max(), 1e-300)
        Sa = S[np.ix_(act, act)]
        sc = np.sqrt(diag[act])
        w, U = np.linalg.eigh(Sa / np.outer(sc, sc) + shift * np.eye(int(act.sum())))
        keep = w > eig_cut * w.max()
        x = U[:, keep] @ ((U[:, keep].T @ (g[act] / sc)) / w[keep])
        dpa = -0.5 * dt * x / sc
        norm = float(np.sqrt(max(dpa @ Sa @ dpa, 0.0)))
        if norm > trust:
            dpa *= trust / norm
        p = np.array(vmc.params, dtype=float)
        dp = np.zeros_like(p)
        dp[act] = dpa
        for k, cap in caps.items():
            dp[k] = np.clip(dp[k], -cap * abs(p[k]), cap * abs(p[k]))
        p = p + dp
        if clip is not None:
            p = clip(p)
        if canon is not None:
            p = canon(p)
        vmc.set_params(p)
        traj.append(p.copy())
        E_mean.append(float(E.mean()))
        E_err.append(float(block_average(E, n_blocks=20)[1]))
        if verbose:
            print(f"  SR {it:2d}: <E_L> = {E_mean[-1]:.5f} +/- {E_err[-1]:.5f}   "
                  f"|dp|_S = {norm:.3f}   p = {np.array2string(p, precision=4)}")
    traj = np.array(traj)
    p_opt = traj[int(round(len(traj) * (1.0 - tail_frac))):].mean(axis=0)
    if canon is not None:
        p_opt = canon(p_opt)
    vmc.set_params(p_opt)
    return p_opt, traj, np.array(E_mean), np.array(E_err)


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

def plot_figure4(RS=1.0, K0_max=5.0, save_path=None,
                 show=True):
    """Recreate the paper's Fig. 4: the low-energy scattering parameters of the
    soft sphere against K0 = (m V0)^(1/2) RS / hbar -- the p-wave v^(1/3) and R
    (v_exact, R_via_residual) and the s-wave a_s and r_s (soft_sphere_s_wave) --
    with the SS24 and SS12 strengths marked and the hard-sphere limits as
    arrows. Deterministic: no Monte Carlo, seconds to run."""
    import matplotlib.pyplot as plt
    K0 = np.linspace(0.02, K0_max, 400)
    v = np.array([v_exact(k, RS) for k in K0])
    R = np.array([R_via_residual(k, RS) for k in K0])
    a_s, r_s = soft_sphere_s_wave(K0, RS)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.plot(K0, np.cbrt(v) / RS, color="#1f4fd8", lw=1.4, label=r"$v^{1/3}/R_S$")
    ax.plot(K0, R / RS, color="#17becf", lw=2.0, label=r"$R/R_S$")
    ax.plot(K0, a_s / RS, ls="-.", color="#d62728", lw=1.6, label=r"$a_s/R_S$")
    ax.plot(K0, r_s / RS, ls="-.", color="#bcbd22", lw=1.6, label=r"$r_s/R_S$")
    for name in ("SS24", "SS12"):
        K = POTENTIAL_PRESETS[name]["K0"] if RS == 1.0 else find_K0_for_v(
            RS**3 / (24 if name == "SS24" else 12), RS)
        ax.axvline(K, color="green", lw=1.0)
        ax.text(K + 0.03, -0.15, name, fontsize=8)
    hs = {r"$v^{1/3}$": (1 / 3) ** (1 / 3), "R": 5 / 18, r"$a_s$": 1.0, r"$r_s$": 2 / 3}
    for i, (lab, y) in enumerate(hs.items()):
        ax.annotate("", xy=(K0_max * 0.98, y), xytext=(K0_max * 0.85, y),
                    arrowprops=dict(arrowstyle="->", color=("#1f4fd8", "#17becf", "#d62728",
                                                            "#bcbd22")[i]))
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlim(0, K0_max)
    ax.set_ylim(-0.2, 1.1)
    ax.set_xlabel(r"$K_0$")
    ax.legend(fontsize=9, loc="upper left")
    ax.set_title("Soft-sphere scattering parameters (Bertaina et al. 2023, Fig. 4)", fontsize=10)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    return fig


# ################################################################################
# SECTION 12: Argonne potentials for dilute neutron matter (AV18 1S0, AV4' triplet)
# ################################################################################
#
# [GC10]'s neutron-matter QMC (its Fig. 3) used two Hamiltonians, both built on
# the Argonne family of R. B. Wiringa:
#   's-wave'  the 1S0 channel of AV18 (Wiringa, Stoks & Schiavilla, PRC 51, 38
#             (1995)) acting between all opposite-spin pairs, the odd-L part of
#             those pairs removed perturbatively; no same-spin interaction ([GC08]).
#   'AV4'     the same AV18 1S0 between all opposite-spin pairs in the propagator,
#             plus the triplet v_P = v_c + v_sigma of AV4' (Wiringa & Pieper, PRL
#             89, 182501 (2002); v4 = v_c + v_sigma s1.s2) between equal spins, and
#             in the odd-L part of opposite-spin pairs by a first-order correction
#             through the space exchange P^M ([GC10] Eqs. 15-18).
#
# The radial functions below are a line-by-line port of subroutines av18op and
# empot of Wiringa's av18pot.f (Argonne theory group web site, file
# av18pot.f, 2007 version), restricted to what two neutrons (T = 1, T_z = -1)
# need. In that code's channel notation p_ST:
#   1S0 nn of AV18:   p01nn + the nn magnetic-moment term (s1.s2 = -3);
#   AV4' triplet:     p11 with the v8' reprojection (p11 + 2 pl211 + 4 pls21/3).
# (For T = 1 the operator sums reduce exactly to these: vnn1+vnn2-3(vnn3+vnn4)
# = p01 and vnn1+vnn2+vnn3+vnn4 = p11; AV18's charge-dependent terms
# 2 vnn15 - 6 vnn16 - 2 vnn18 turn p01 into p01nn.)
#
# Units: r in fm, V in MeV. hbar^2/m_n = hc^2/mn = 41.4426 MeV fm^2 with the
# code's constants (consts, lpot < 100).

_AV_HC = 197.327053
_AV_MPI0, _AV_MPIC = 134.9739, 139.5675
_AV_MP, _AV_MN = 938.27231, 939.56563
_AV_ALPHA = 1.0 / 137.035989
_AV_MUN = -1.9130427
HBAR2_OVER_MN = _AV_HC**2 / _AV_MN      # MeV fm^2


def _argonne_radial(r):
    """The Argonne radial building blocks of av18op (lpot < 100), vectorized:
    returns dict of the channel functions this module needs (MeV)."""
    # Slow for scalar r (~40 us a call), which is how LOCVJastrow._shoot calls
    # it: see the PERFORMANCE note there.
    r = np.asarray(r, dtype=float)
    hc, mpi0, mpic = _AV_HC, _AV_MPI0, _AV_MPIC
    mpi = (mpi0 + 2.0 * mpic) / 3.0
    mu0, muc, mu = mpi0 / hc, mpic / hc, mpi / hc
    fsq, cpi, rws, aiws = 0.075, 2.1, 0.5, 5.0
    small = 1e-4
    rr = np.where(r <= small, small, r)          # safe denominators; branch below
    x, x0, xc = mu * rr, mu0 * rr, muc * rr
    # r > small branch
    rcut = 1.0 - np.exp(-cpi * rr * rr)
    ypi_b = np.exp(-x) * rcut / x
    tpi_b = (1.0 + (3.0 + 3.0 / x) / x) * ypi_b * rcut
    ypi0_b = (mpi0 / mpic) ** 2 * (mpi0 / 3.0) * np.exp(-x0) * rcut / x0
    tpi0_b = (1.0 + (3.0 + 3.0 / x0) / x0) * ypi0_b * rcut
    ypic_b = (mpic / 3.0) * np.exp(-xc) * rcut / xc
    tpic_b = (1.0 + (3.0 + 3.0 / xc) / xc) * ypic_b * rcut
    # r <= small branch (series of the same functions)
    tpi_s = 3.0 * cpi**2 * r / mu**3
    ypi0_s = (mpi0 / mpic) ** 2 * (mpi0 / 3.0) * cpi * r / mu0
    tpi0_s = 3.0 * cpi * ypi0_s / mu0**2
    ypic_s = (mpic / 3.0) * cpi * r / muc
    tpic_s = 3.0 * cpi * ypic_s / muc**2
    sm = r <= small
    tpi = np.where(sm, tpi_s, tpi_b)
    ypi0 = fsq * np.where(sm, ypi0_s, ypi0_b)
    ypic = fsq * np.where(sm, ypic_s, ypic_b)
    tpi0 = fsq * np.where(sm, tpi0_s, tpi0_b)
    tpic = fsq * np.where(sm, tpic_s, tpic_b)
    # NB: tpi2 uses the tpi of the branch above (average pion mass, no fsq),
    # exactly as av18op does before it redefines tpi.
    tpi2 = tpi * tpi
    ws = 1.0 / (1.0 + np.exp(np.minimum((r - rws) * aiws, 700.0)))   # 0 beyond ~140 fm, no overflow
    ws0 = 1.0 / (1.0 + np.exp(-rws * aiws))
    wsp = ws * (1.0 + aiws * np.exp(-rws * aiws) * ws0 * r)
    wsx = ws * (mu * r)
    wsx2 = wsx * (mu * r)
    dypi00 = (mpi0 / mpic) ** 2 * (mpi0 / 3.0) * cpi / mu0
    dypic0 = (mpic / 3.0) * cpi / muc
    ypi0p = ypi0 - fsq * dypi00 * ws * r / ws0
    ypicp = ypic - fsq * dypic0 * ws * r / ws0
    p11pp = -7.62701 * tpi2 + 1815.4920 * wsp + 1847.8059 * wsx2 + ypi0p
    p11np = -7.62701 * tpi2 + 1813.5315 * wsp + 1847.8059 * wsx2 - ypi0p + 2 * ypicp
    p11nn = -7.62701 * tpi2 + 1811.5710 * wsp + 1847.8059 * wsx2 + ypi0p
    pl211 = 0.06709 * tpi2 + 342.0669 * wsp - 615.2339 * wsx2
    pls21 = 0.74129 * tpi2 + 9.3418 * wsp - 376.4384 * wsx2
    p01pp = -11.27028 * tpi2 + 3346.6874 * wsp - 3 * ypi0p
    p01np = -10.66788 * tpi2 + 3126.5542 * wsp - 3 * (-ypi0p + 2 * ypicp)
    p01nn = -11.27028 * tpi2 + 3342.7664 * wsp - 3 * ypi0p
    return dict(p11=(p11pp + p11nn + p11np) / 3.0, p11nn=p11nn, pl211=pl211, pls21=pls21,
                p01=(p01pp + p01nn + p01np) / 3.0, p01nn=p01nn, p01np=p01np)


def _empot_nn_sigma(r):
    """vem(7) of empot for lpot = 1: the nn magnetic-moment s1.s2 term (MeV)."""
    r = np.asarray(r, dtype=float)
    b = 4.27
    br = b * r
    fdelta = b**3 * (1 + br + br**2 / 3) * np.exp(-br) / 16
    return -_AV_ALPHA * _AV_HC**3 * _AV_MUN**2 * fdelta / (6 * _AV_MN**2)


def av18_1s0_nn(r):
    """AV18 in the 1S0 nn channel (MeV, r in fm): p01nn + s1.s2 vem(7) with
    s1.s2 = -3. This is av18pw(1, l=0, s=0, j=0, t=1, t1z=-1, t2z=-1)."""
    return _argonne_radial(r)["p01nn"] - 3.0 * _empot_nn_sigma(r)


def av4p_triplet_t1(r):
    """AV4' triplet T = 1 (odd L), v_P = v_c + v_sigma = p11 + 2 pl211 + 4 pls21/3 (MeV)."""
    d = _argonne_radial(r)
    return d["p11"] + 2.0 * d["pl211"] + 4.0 * d["pls21"] / 3.0


class ArgonnePotential:
    """One Argonne channel as a potential object for the samplers of SECTION
    11, in the code's units: lengths in units of length_fm fm (the drivers use
    1/kF), energies in hbar^2/(m_n length^2).

    channel: 'av18_1s0'     AV18 1S0 nn (av18_1s0_nn),
             'av4_triplet'  AV4' v_P = v_c + v_sigma (T = 1, odd L).

    Checked: av18_1s0 has a = -18.4874 fm and r_e = 2.8405 fm with
    hbar^2/m_n, against AV18's published -18.487 and 2.840. range = 0.5 fm (the
    repulsive core) sets the DMC time step (choose_tau_bcs) and the LOCV grid."""

    hard_core = None
    _CHANNELS = {"av18_1s0": av18_1s0_nn, "av4_triplet": av4p_triplet_t1}

    def __init__(self, channel, length_fm=1.0):
        if channel not in self._CHANNELS:
            raise ValueError(f"ArgonnePotential: unknown channel {channel!r} "
                             f"(use {', '.join(self._CHANNELS)})")
        self.channel, self.length_fm = channel, float(length_fm)
        self._fn = self._CHANNELS[channel]
        self.range = 0.5 / self.length_fm
        self._a = self._re = self._vp = self._Rp = None

    def V(self, r):
        return (self._fn(np.asarray(r, dtype=float) * self.length_fm)
                * self.length_fm**2 / HBAR2_OVER_MN)

    __call__ = V

    def _s_wave(self):
        if self._a is None:
            self._a, self._re = s_wave_scattering(self.V, 40.0 / self.length_fm,
                                                  0.05 / self.length_fm)
        return self._a, self._re

    def scattering_length(self):
        return self._s_wave()[0]

    def effective_range(self):
        return self._s_wave()[1]

    def pwave_scattering_volume(self):
        if self._vp is None:
            self._vp = p_wave_scattering_volume(self.V, 40.0 / self.length_fm,
                                                0.05 / self.length_fm)
        return self._vp

    def pwave_effective_range(self):
        """R of the p-wave (p_wave_effective_range). AV4' triplet:
        v = +0.2251 fm^3, R = +0.0103 fm; AV18 1S0: v = -1.669 fm^3,
        R = -0.164 fm."""
        if self._Rp is None:
            self._Rp = p_wave_effective_range(self.V, 40.0 / self.length_fm,
                                              1.0 / self.length_fm)[1]
        return self._Rp

    def pwave_phase_shift(self, q):
        """delta_1 at relative wavevector q (in 1 / length unit). Steps capped at
        0.05 fm (the adaptive integrator refines inside the core itself):
        tan delta_1 / q^3 at q = 0.01 kF reproduces -v to 3 digits."""
        return p_wave_phase_shift(self.V, q, 40.0 / self.length_fm, 1.0 / self.length_fm)

    def describe(self, kF=1.0):
        return f"Argonne {self.channel} (length unit {self.length_fm:.4g} fm)"


# ---- The space-exchange (Majorana) operator for opposite-spin pairs ----------
#
# [GC08, GC10] propagate opposite-spin pairs with a potential that acts in every
# partial wave, and correct the energy to first order for the part that must
# not: for two neutrons an opposite-spin pair's spatially odd component is its
# S = 1, M_S = 0 part, where the 1S0 potential does not act. With P^M_ij' the
# exchange of the positions of up particle i and down particle j',
#     s-wave model:  Delta V = sum_ij' v_S(r) (P^M - 1)/2,
#     AV4 model:     Delta V = sum_ij' (v_P - v_S)(1 - P^M)/2   ([GC10] Eq. 18),
# with v_S AV18's 1S0 and v_P AV4''s triplet,
# both of the form sum w(r) (P^M - 1). Its local value on Psi_T needs the
# exchange ratio Psi_T(P R)/Psi_T(R), which is exact and cheap here: swapping
# r_i and r_j' replaces row i of M by phi(r_j' - r_k') (the down-down pair
# matrix) and column j by phi(r_l - r_i) (the up-up one), leaving M_ij -- phi is
# even -- so the determinant ratio is a rank-2 update,
#     det(M + e_i u^T + v e_j^T)/det M
#         = (1 + u.Minv[:,i]) (1 + (Minv v)_j) - (u.Minv v) Minv[j,i],
# and the Jastrows change only through pairs that touch i or j'.

def _pair_geometry_all(R_up, R_down, L, min_image_fn):
    """Minimum-image distances up-down (Nu,Nd), up-up and down-down."""
    def dist(A, B):
        dr = min_image_fn(A[:, None, :] - B[None, :, :], L)
        return np.sqrt(np.einsum("ijk,ijk->ij", dr, dr))
    return dist(R_up, R_down), dist(R_up, R_up), dist(R_down, R_down)


def exchange_ratios_bcs(R_up, R_down, pairing, jastrow_ud, jastrow_ss, L, pairs,
                        min_image_fn=None):
    """Psi_T(R with r_i <-> r_j')/Psi_T(R) for each (i, j) in pairs, for the
    Jastrow-BCS trial function (sign included). Checked against recomputing
    Psi_T at the swapped configuration (SECTION 12 tests)."""
    if min_image_fn is None:
        min_image_fn = min_image
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    if len(pairs) == 0:
        return np.zeros(0)
    d_ud, d_uu, d_dd = _pair_geometry_all(R_up, R_down, L, min_image_fn)
    Cu, Su = pairing.features(R_up)
    Cd, Sd = pairing.features(R_down)
    M = pairing.matrix(Cu, Su, Cd, Sd, d_ud)
    Muu = pairing.matrix(Cu, Su, Cu, Su, d_uu)      # phi(r_l - r_i), up-up
    Mdd = pairing.matrix(Cd, Sd, Cd, Sd, d_dd)      # phi(r_j' - r_k'), down-down
    Minv = np.linalg.inv(M)

    def lnf(J, d):
        return np.log(J.f_array(d))
    lnF_ud, lnFud_uu, lnFud_dd = lnf(jastrow_ud, d_ud), lnf(jastrow_ud, d_uu), lnf(jastrow_ud, d_dd)
    if jastrow_ss is not None:
        lnFss_ud, lnFss_uu, lnFss_dd = lnf(jastrow_ss, d_ud), lnf(jastrow_ss, d_uu), lnf(jastrow_ss, d_dd)

    out = np.empty(len(pairs))
    nu, nd = M.shape
    for n, (i, j) in enumerate(pairs):
        u = Mdd[j, :] - M[i, :]
        u[j] = 0.0
        v = Muu[:, i] - M[:, j]
        v[i] = 0.0
        Mv = Minv @ v
        det_ratio = (1.0 + u @ Minv[:, i]) * (1.0 + Mv[j]) - (u @ Mv) * Minv[j, i]
        km = np.arange(nd) != j
        lm = np.arange(nu) != i
        dlnJ = (np.sum(lnFud_dd[j, km] - lnF_ud[i, km])
                + np.sum(lnFud_uu[lm, i] - lnF_ud[lm, j]))
        if jastrow_ss is not None:
            dlnJ += (np.sum(lnFss_ud[lm, j] - lnFss_uu[lm, i])
                     + np.sum(lnFss_ud[i, km] - lnFss_dd[km, j]))
        out[n] = det_ratio * np.exp(dlnJ)
    return out


def odd_wave_correction_bcs(R_up, R_down, pairing, jastrow_ud, jastrow_ss, L, w_fn, r_cut,
                            min_image_fn=None):
    """Local value of sum_{ij'} w(r_ij') (P^M_ij' - 1) on Psi_T, over the
    opposite-spin pairs closer than r_cut (w negligible beyond). Averaged over
    |Psi_T|^2 it is the VMC estimate of the first-order correction, over the
    DMC walkers the mixed one."""
    if min_image_fn is None:
        min_image_fn = min_image
    dr = min_image_fn(R_up[:, None, :] - R_down[None, :, :], L)
    d = np.sqrt(np.einsum("ijk,ijk->ij", dr, dr))
    ii, jj = np.nonzero(d < r_cut)
    if len(ii) == 0:
        return 0.0
    ratios = exchange_ratios_bcs(R_up, R_down, pairing, jastrow_ud, jastrow_ss, L,
                                 np.stack([ii, jj], axis=1), min_image_fn=min_image_fn)
    return float(np.sum(w_fn(d[ii, jj]) * (ratios - 1.0)))


# ################################################################################
# SECTION 13: Exact two-body (pair-product) propagator for DMC
# ################################################################################
#
# The standard step treats V to first order in tau, so sqrt(tau) must resolve
# the interaction range, and at low density one projection time 1/E_F costs
# (k_F R)^-2 steps. The pair-product propagator [GC10 Eq. 22; Pudliner et al.,
# PRC 56, 1720 (1997); Ceperley, RMP 67, 279 (1995)]
#
#     G(R', R; tau) = G_0(R', R; tau) prod_{i<j} rho(r_ij, r'_ij; tau) / rho_0(r_ij, r'_ij; tau)
#
# treats every pair's scattering exactly, so tau is set by the spacing. It
# drops only three particles inside the range at once, rare at low density.
#
# THE PAIR RATIO. For H = -lap + V(r) (reduced mass m/2), rho = sum_l (2l+1)
# P_l(c) rho_l(r, r') / (4 pi r r'). PairPropagator gets rho_l from a
# finite-difference radial Hamiltonian (modes within 40/tau of the ground
# state), subtracts the same-grid free kernel so the discretization error
# cancels, sums partial waves to convergence and tabulates the ratio on
# (r, r', t), t mapping x = r r' (1 - c)/(2 tau) over the window where rho_0
# matters. Beyond the table (r_strong + 6 sqrt(tau)) the primitive
# exp(-tau (V + V')/2) is used. A hard core's planar-wall factor
# 1 - exp(-(r-a)(r'-a)/tau) is divided out before tabulating, so the table is
# smooth up to the wall. channel='all' is an opposite-spin pair; 'odd' an
# equal-spin pair, the ratio of the antisymmetric kernels (odd l), leaving the
# free node to the fixed-node walk.
#
# THE STEP. Pure importance sampling with the exact weight
#
#     W = Psi_T(R') G_0(R', R) prod_{i<j} rho/rho_0 / [Psi_T(R) T(R'|R)]  x e^{tau E_T},
#
# no Metropolis test; a determinant sign change kills the walker, a pair in a
# hard core has ratio 0. The proposal T must follow the exact kernel:
#   * UNR-capped drift-diffusion, except that a NEAR pair (closer than
#     r_feat + PP_NEAR_SQRT_TAU sqrt(tau), r_feat where tau |V| last exceeds
#     PP_NEAR_TAU_V) contributes no Jastrow drift: once sqrt(tau) exceeds the
#     core that drift misleads (single-step weights of e^2.7);
#   * multiple tries: each isolated near pair draws PP_MULTI_TRY relative moves
#     and takes one with probability proportional to its pair weight, the
#     walker carrying the candidates' mean weight (unbiased). This cut the
#     log-weight spread ~3x for neutrons at kF a = -1.
# E_T follows the median of recent generation energies (E_ref_window), and pair
# separations are minimum-image at both ends of the step, as in E_L.
#
# PP_SMOOTH_EXACT = False replaces the far part of W by a local-energy average.
# It is accurate only where Psi_T is smooth on the step scale: fine for hard
# spheres, 0.02 low for neutrons at kF a = -1.

PP_NEAR_TAU_V = 0.05     # r_feat: the radius beyond which tau |V| < this


def _legendre_next(l, c, P_prev, P_cur):
    """P_{l+1}(c) from P_l (P_cur) and P_{l-1} (P_prev)."""
    return ((2 * l + 1) * c * P_cur - l * P_prev) / (l + 1)


class PairPropagator:
    """rho(r, r'; tau) / rho_0(r, r'; tau) for one pair, H = -lap + V(r).

    V : callable V(r) in the code's units, or None (free, or a pure hard core).
    tau : the DMC time step.
    channel : 'all' (opposite spins, every l) or 'odd' (equal spins; ratio of
        the antisymmetric kernels, odd l).
    hard_core : radius a of an infinite wall (HS); 0 for none.
    feature : the smallest length on which V varies (sets the FD step and the
        table spacing near the origin); default V.range, else a, else sqrt(tau).
    r_strong : radius beyond which the primitive form is used (with 6 sqrt(tau)
        of margin); default where tau |V| first stays below 1e-4.

    log_ratio(r, r', c) evaluates ln(rho/rho_0) for arrays; -inf inside a hard
    core."""

    def __init__(self, V, tau, channel="all", hard_core=0.0, feature=None, r_strong=None,
                 x_max=15.0, n_t=49, l_tol=1e-10, l_max_cap=600, fd_per_feature=30,
                 table_per_feature=16, table_per_sqrt_tau=12, n_r_min=60, n_r_max=320):
        if channel not in ("all", "odd"):
            raise ValueError("PairPropagator: channel must be 'all' or 'odd'")
        self.V, self.tau, self.channel = V, float(tau), channel
        self.r_lo = float(hard_core)
        st = np.sqrt(self.tau)
        if feature is None:
            feature = getattr(V, "range", None) if V is not None else None
            feature = feature if feature else (self.r_lo if self.r_lo > 0 else st)
        self.feature = float(min(feature, st))
        self.r_strong = max(float(self._strong_radius() if r_strong is None else r_strong),
                            self.r_lo)
        # where the potential is still strong on the scale of one step (tau |V| >
        # PP_NEAR_TAU_V): the pair-product step treats pairs inside it plus
        # PP_NEAR_SQRT_TAU sqrt(tau) as near
        self.r_feat = max(self._strong_radius(PP_NEAR_TAU_V), self.r_lo)
        self.x_max = float(x_max)
        # FD grid r_lo + k h; r_lo is also a node of the free grid, so both share nodes
        h = self.feature / fd_per_feature
        if self.r_lo > 0:
            h = self.r_lo / np.ceil(self.r_lo / h)
        self.h = h
        k_lo = int(round(self.r_lo / h))
        r_tab = self.r_strong + 6.0 * st
        M = int(np.ceil((r_tab + 10.0 * st - self.r_lo) / h))
        # table nodes: sinh-spaced (dense near the core, ~sqrt(tau)/12 at r_tab),
        # snapped onto FD nodes so no eigenvector is interpolated
        span = r_tab - self.r_lo
        dxi = (st / table_per_sqrt_tau) / span
        a = (self.feature / table_per_feature) / dxi
        xi_max = np.arcsinh(span / a)
        n_r = int(np.clip(np.ceil(xi_max / dxi), n_r_min, n_r_max))
        r_want = self.r_lo + a * np.sinh(np.linspace(0.0, xi_max, n_r))
        k_nodes = np.unique(np.round((r_want - self.r_lo) / h).astype(int))
        k_nodes = k_nodes[k_nodes >= (0 if self.r_lo > 0 else 1)]
        self.r_nodes = self.r_lo + h * k_nodes
        self.r_tab = float(self.r_nodes[-1])
        rn = self.r_nodes
        Ri, Rj = np.meshgrid(rn, rn, indexing="ij")
        z = Ri * Rj / (2 * self.tau)
        gap = (Ri - Rj) ** 2 / (4 * self.tau)
        m = np.minimum(2 * z, self.x_max - gap)          # range of x = z (1 - c) kept
        valid = m > 0
        m = np.where(valid, m, 0.0)
        # D_l = (rho_l - rho_l^0) / [4 pi r r' (4 pi tau)^-3/2 exp(-(r-r')^2/4tau)]
        norm = 4 * np.pi * Ri * Rj * (4 * np.pi * self.tau) ** -1.5 * np.exp(-gap)
        wall = self.r_lo > 0
        bound = np.exp(m)                                 # largest e^x a D_l is multiplied by
        D, quiet = {}, 0
        for l in (range(1, l_max_cap + 1, 2) if channel == "odd" else range(0, l_max_cap + 1)):
            rho_i = self._radial(l, V, self.r_lo, M, h, k_nodes)
            rho_0 = self._radial(l, None, 0.0, M + k_lo, h, k_nodes + k_lo)
            # divide only inside the kept window: beyond it the Gaussian in norm
            # underflows (a soft core at small tau puts grid pairs ~40 sqrt(tau)
            # apart) and the quotient of round-off by ~0 would overflow
            Dl = np.divide(rho_i - rho_0, norm, out=np.zeros_like(norm),
                           where=valid & (norm > 0))
            if wall:
                Dl[0, :] = Dl[:, 0] = 0.0
            D[l] = Dl
            quiet = quiet + 1 if np.max(np.abs((2 * l + 1) * Dl * bound)) < l_tol else 0
            if quiet >= 3:
                break
        else:
            raise RuntimeError("PairPropagator: the partial-wave sum did not converge")
        self.l_max = max(D)
        t = np.linspace(0.0, 1.0, n_t)
        self.t_nodes = t
        x = m[:, :, None] * t[None, None, :]
        zz = z[:, :, None]
        c = np.clip(1.0 - x / zz, -1.0, 1.0)
        cs = c if channel == "all" else np.where(np.abs(c) < 1e-7, np.where(c < 0, -1e-7, 1e-7), c)
        S = np.zeros(c.shape)
        P_prev, P_cur = np.ones(c.shape), cs.copy()       # P_0, P_1
        for l in range(0, self.l_max + 1):
            if l >= 2:
                P_prev, P_cur = P_cur, _legendre_next(l - 1, cs, P_prev, P_cur)
            if l in D:
                Pl = P_prev if l == 0 else P_cur
                S += (2 * l + 1) * D[l][:, :, None] * (Pl if channel == "all" else Pl / cs)
        if channel == "all":
            ratio = 1.0 + np.exp(x) * S
        else:
            # sum over odd l of (2l+1) P_l(c) e^{-z} i_l(z) = e^{-z} sinh(z c); divided by c
            ratio = 1.0 + S / (0.5 * (np.exp(zz * (cs - 1)) - np.exp(-zz * (cs + 1))) / cs)
        if wall:
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = ratio / self._wall_factor(Ri, Rj)[:, :, None]
            ratio[0, 1:, :] = 2 * ratio[1, 1:, :] - ratio[2, 1:, :]
            ratio[1:, 0, :] = 2 * ratio[1:, 1, :] - ratio[1:, 2, :]
            ratio[0, 0, :] = 2 * ratio[1, 1, :] - ratio[2, 2, :]
        self.table = np.where(valid[:, :, None], np.maximum(ratio, 0.0), np.nan).astype(np.float32)

    def _wall_factor(self, r, rp):
        return -np.expm1(-(r - self.r_lo) * (rp - self.r_lo) / self.tau)

    def _strong_radius(self, threshold=1e-4):
        if self.V is None:
            return self.r_lo
        r = np.linspace(self.r_lo, self.r_lo + 400 * np.sqrt(self.tau), 40001)[1:]
        with np.errstate(over="ignore"):
            big = np.nonzero(self.tau * np.abs(self.V(r)) > threshold)[0]
        return r[big[-1]] if len(big) else self.r_lo

    def _radial(self, l, V, r_lo, M, h, k_nodes):
        """rho_l(r_k, r_k'; tau) at grid nodes k (r = r_lo + k h, u = 0 at k = 0, M)."""
        r = r_lo + h * np.arange(1, M)
        d = 2.0 / h ** 2 + l * (l + 1) / r ** 2
        if V is not None:
            d = d + V(r)
        e = -np.ones(M - 2) / h ** 2
        E0 = eigh_tridiagonal(d, e, eigvals_only=True, select="i", select_range=(0, 0))[0]
        w, vec = eigh_tridiagonal(d, e, select="v", select_range=(E0 - 1.0, E0 + 40.0 / self.tau))
        U = np.zeros((len(w), len(k_nodes)))
        inside = k_nodes >= 1
        U[:, inside] = vec[k_nodes[inside] - 1, :].T
        return np.einsum("n,ni,nj->ij", np.exp(-self.tau * w), U, U) / h

    def primitive_log(self, r, rp):
        if self.V is None:
            return np.zeros(np.shape(r))
        return -0.5 * self.tau * (self.V(r) + self.V(rp))

    def log_ratio(self, r, rp, c):
        r, rp, c = np.broadcast_arrays(np.asarray(r, float), np.asarray(rp, float),
                                       np.asarray(c, float))
        out = np.array(self.primitive_log(r, rp), dtype=float)
        dead = ((r <= self.r_lo) | (rp <= self.r_lo)) if self.r_lo > 0 else np.zeros(r.shape, bool)
        near = (r < self.r_tab) & (rp < self.r_tab) & ~dead
        if np.any(near):
            rr = np.maximum(r[near], self.r_nodes[0])
            pp = np.maximum(rp[near], self.r_nodes[0])
            z = rr * pp / (2 * self.tau)
            m = np.minimum(2 * z, self.x_max - (rr - pp) ** 2 / (4 * self.tau))
            x = z * (1 - np.clip(c[near], -1.0, 1.0))
            ok = (m > 0) & (x <= m * (1 + 1e-12))
            val = np.full(rr.shape, np.nan)
            if np.any(ok):
                rn, n_t = self.r_nodes, len(self.t_nodes)
                ro, po = rr[ok], pp[ok]
                i0 = np.clip(np.searchsorted(rn, ro) - 1, 0, len(rn) - 2)
                j0 = np.clip(np.searchsorted(rn, po) - 1, 0, len(rn) - 2)
                ft = np.clip(x[ok] / m[ok], 0, 1) * (n_t - 1)
                k0 = np.clip(np.floor(ft).astype(int), 0, n_t - 2)
                wi = np.clip((ro - rn[i0]) / (rn[i0 + 1] - rn[i0]), 0, 1)
                wj = np.clip((po - rn[j0]) / (rn[j0 + 1] - rn[j0]), 0, 1)
                wk = ft - k0
                T, v = self.table, 0.0
                for di, a_ in ((0, 1 - wi), (1, wi)):
                    for dj, b_ in ((0, 1 - wj), (1, wj)):
                        for dk, c_ in ((0, 1 - wk), (1, wk)):
                            v = v + a_ * b_ * c_ * T[i0 + di, j0 + dj, k0 + dk]
                if self.r_lo > 0:
                    v = v * self._wall_factor(ro, po)
                val[ok] = v
            good = np.isfinite(val)
            sub = out[near]
            with np.errstate(divide="ignore"):
                sub[good] = np.log(np.maximum(val[good], 0.0))
            out[near] = sub
        out[dead] = -np.inf
        return out


def pair_propagator_for(tau, channel, V=None, hard_core=0.0, soft_core=None, **kwargs):
    """PairPropagator for the potentials the samplers use: a callable V (the
    Poschl-Teller and Argonne objects, whose .range is the feature length), a
    hard sphere (hard_core = Rs), or this module's soft sphere, soft_core =
    (V0, Rs) with V0 = K0^2/Rs^2 inside Rs (feature min(Rs, 1/sqrt(V0)))."""
    if soft_core is not None:
        V0, Rs = soft_core
        Vss = lambda r: np.where(np.asarray(r) < Rs, V0, 0.0)
        kwargs.setdefault("feature", min(Rs, 1.0 / np.sqrt(V0)))
        kwargs.setdefault("r_strong", Rs)
        return PairPropagator(Vss, tau, channel=channel, **kwargs)
    return PairPropagator(V, tau, channel=channel, hard_core=hard_core, **kwargs)


PP_DRIFT_CAP_A = 1.0     # UNR drift-cap parameter a in the pair-product step


def _unr_drift(v, tau, a=None):
    """Umrigar-Nightingale-Runge per-particle drift: v (sqrt(1 + 2 a tau v^2) - 1)/(a tau v^2),
    v at small tau v^2, bounded by sqrt(2/(a tau)) near nodes and cores. a
    defaults to PP_DRIFT_CAP_A, read at call time."""
    a = PP_DRIFT_CAP_A if a is None else a
    x = a * tau * np.sum(v * v, axis=1, keepdims=True)
    safe = np.where(x > 1e-12, x, 1.0)
    return v * np.where(x > 1e-12, (np.sqrt(1.0 + 2.0 * safe) - 1.0) / safe, 1.0)


PP_NEAR_SQRT_TAU = 1.0   # near pairs: r < r_feat + this * sqrt(tau) at either end of the step
PP_MULTI_TRY = 32        # candidate relative moves per isolated near pair
PP_E_REF_WINDOW = 20     # E_T feedback: median of the last this-many generation energies
PP_SMOOTH_EXACT = True   # False: local-energy average for the non-near particles (see header)
PP_ENERGY_CAP_A = 0.1    # UNR energy limiter's a: acts near the nodes, ~1 elsewhere


def _channel_pairs(R_list, kind, L, min_image_fn):
    """(i, j, dr) for every pair of a channel: kind 'cross' pairs species 0 with
    species 1, an int s the pairs within species s; dr = min-image r_i - r_j."""
    if kind == "cross":
        n0, n1 = len(R_list[0]), len(R_list[1])
        i, j = np.repeat(np.arange(n0), n1), np.tile(np.arange(n1), n0)
        return i, j, min_image_fn(R_list[0][i] - R_list[1][j], L)
    R = R_list[kind]
    if len(R) < 2:
        return np.array([], int), np.array([], int), np.zeros((0, 3))
    i, j = _pair_indices(len(R))
    return i, j, min_image_fn(R[i] - R[j], L)


def _pair_jastrow_terms(R_list, kind, i, j, dr, jas, Rs):
    """grad U and lap U per particle (per species) from the listed pairs of one
    channel, and their summed u = ln f."""
    out_g = [np.zeros_like(R) for R in R_list]
    out_l = [np.zeros(len(R)) for R in R_list]
    if len(i) == 0:
        return out_g, out_l, 0.0
    r = np.sqrt(np.sum(dr * dr, axis=-1))
    f = _jastrow_f_array(jas, r, Rs)
    up, upp = _jastrow_deriv_arrays(jas, r, Rs, f)
    g = (up / r)[:, None] * dr
    lap = upp + 2.0 * up / r
    a, b = (0, 1) if kind == "cross" else (kind, kind)
    np.add.at(out_g[a], i, g)
    np.add.at(out_g[b], j, -g)
    np.add.at(out_l[a], i, lap)
    np.add.at(out_l[b], j, lap)
    return out_g, out_l, float(np.sum(np.log(f)))


def _multi_try_near(R0, chi, u, tau, rng, L, min_image_fn, channels, pairs):
    """Multiple-try relative moves for the near pairs that share no particle
    with another near pair: chi (the diffusion noise, per species) is rewritten
    in place for the chosen candidates. Returns sum ln(mean w / w_chosen), the
    correction that, added to the chosen candidate's own pair factors (which
    the step evaluates anyway), gives the mean candidate weight."""
    props = {}
    for kind, prop, jas, Rs in channels:
        if jas is not None:
            props[kind] = prop
    used = [set() for _ in R0]
    total = 0.0
    M = PP_MULTI_TRY
    for kind, i, j, dr, jas, Rs, r_near in pairs:
        a, b = (0, 1) if kind == "cross" else (kind, kind)
        near = np.nonzero(np.sum(dr * dr, axis=-1) < r_near * r_near)[0]
        for k in near:
            ii, jj = int(i[k]), int(j[k])
            if ii in used[a] or jj in used[b] or (a == b and (ii in used[b] or jj in used[a])):
                continue
            used[a].add(ii); used[b].add(jj)
            cm = 0.5 * (chi[a][ii] + chi[b][jj])
            rel = np.vstack([chi[a][ii] - chi[b][jj],
                             rng.normal(0.0, np.sqrt(2 * tau), size=(M - 1, 3))])
            d0 = dr[k]
            d1 = min_image_fn(d0 + tau * (u[a][ii] - u[b][jj]) + rel, L)
            r0 = np.sqrt(d0 @ d0)
            r1 = np.sqrt(np.sum(d1 * d1, axis=1))
            c = (d1 @ d0) / (r1 * r0)
            lwk = (props[kind].log_ratio(np.full(M, r0), r1, c)
                   + np.log(_jastrow_f_array(jas, r1, Rs)) - np.log(_jastrow_f_array(jas, np.array([r0]), Rs)))
            fin = np.isfinite(lwk)
            if not np.any(fin):
                continue                          # every candidate dead: keep the original
            top = lwk[fin].max()
            p = np.where(fin, np.exp(lwk - top), 0.0)
            pick = rng.choice(M, p=p / p.sum())
            total += top + np.log(p.mean()) - lwk[pick]
            chi[a][ii] = cm + 0.5 * rel[pick]
            chi[b][jj] = cm - 0.5 * rel[pick]
    return total


def _smooth_kinetic(gD, lD, gU, lU):
    """-1/2 lap Psi_s / Psi_s summed over species, from per-species pieces."""
    return sum(-0.5 * float(np.sum(l_ + 2 * np.sum(g_ * u_, axis=1) + np.sum(u_ * u_, axis=1) + m_))
               for g_, l_, u_, m_ in zip(gD, lD, gU, lU))


def pair_log_ratio(R_list, disp_list, L, min_image_fn, channels):
    """sum over pairs of ln(rho/rho_0) for one step. channels is a list of
    (kind, PairPropagator, ...) with kind 'cross' (species 0 with species 1) or
    an int s (pairs within species s). Both ends are minimum-image separations,
    the images E_L uses (the unwrapped path would put V at different images in
    the ratio and in E_L, a weight error of order tau V)."""
    total = 0.0
    for kind, prop, *_ in channels:
        if kind == "cross":
            dr0 = min_image_fn(R_list[0][:, None, :] - R_list[1][None, :, :], L)
            dr1 = min_image_fn(dr0 + (disp_list[0][:, None, :] - disp_list[1][None, :, :]), L)
        else:
            R, D_ = R_list[kind], disp_list[kind]
            if len(R) < 2:
                continue
            i, j = _pair_indices(len(R))
            dr0 = min_image_fn(R[i] - R[j], L)
            dr1 = min_image_fn(dr0 + (D_[i] - D_[j]), L)
        r0 = np.sqrt(np.sum(dr0 * dr0, axis=-1))
        r1 = np.sqrt(np.sum(dr1 * dr1, axis=-1))
        c = np.sum(dr0 * dr1, axis=-1) / (r0 * r1)
        total += float(np.sum(prop.log_ratio(r0, r1, c)))
        if total == -np.inf:
            return total
    return total


class WalkerPP:
    """Walker of the pair-product step: coordinates per species plus what the
    weight needs at the current configuration -- ext = (E_L, drift_list,
    sign_list, logdet_list, lnJ, gD, lD, gU, lU), the last four per species:
    determinant grad D/D and lap D/D, Jastrow grad U and lap U."""
    __slots__ = ["R_list", "ext"]

    def __init__(self, R_list, ext):
        self.R_list, self.ext = R_list, ext

    E_L = property(lambda self: self.ext[0])
    R = property(lambda self: self.R_list[0])
    R_up = property(lambda self: self.R_list[0])
    R_down = property(lambda self: self.R_list[1])


def _dmc_step_core_pp(w, ext_fn, wrap_fn, tau, E_T, rng, L, min_image_fn, channels,
                      logphi_fn=None):
    """One pair-product DMC move of a WalkerPP (see the SECTION 13 header).
    ext_fn(R_list) -> ext = (E_L, drift, sign, logdet, lnJ, gD, lD, gU, lU) per
    species; wrap_fn(R) puts a coordinate array back in the box;
    logphi_fn(R_list) -> sum of log|det| (the two-stage weight needs it at the
    configuration where only the near-pair particles have moved)."""
    E_L0, _, sign0, logdet0, lnJ0, gD0, lD0, gU0, lU0 = w.ext
    R0 = w.R_list
    st = np.sqrt(tau)
    pairs = []                                   # per Jastrow channel: (kind, i, j, dr, jas, Rs, r_near)
    nearR = [np.zeros_like(R) for R in R0]       # Jastrow drift of the pairs near at R
    for kind, prop, jas, Rs in channels:
        if jas is None:
            continue
        i, j, dr = _channel_pairs(R0, kind, L, min_image_fn)
        r_near = prop.r_feat + PP_NEAR_SQRT_TAU * st
        pairs.append((kind, i, j, dr, jas, Rs, r_near))
        m = np.sum(dr * dr, axis=-1) < r_near * r_near
        g, _, _ = _pair_jastrow_terms(R0, kind, i[m], j[m], dr[m], jas, Rs)
        for a in range(len(R0)):
            nearR[a] += g[a]
    u = [_unr_drift(gd + gu - n, tau) for gd, gu, n in zip(gD0, gU0, nearR)]
    chi = [rng.normal(0.0, st, size=R.shape) for R in R0]
    lw = 0.0
    if PP_MULTI_TRY > 1:
        lw += _multi_try_near(R0, chi, u, tau, rng, L, min_image_fn, channels, pairs)
    disp = [tau * a + c for a, c in zip(u, chi)]
    lw += pair_log_ratio(R0, disp, L, min_image_fn, channels)
    dead = dict(R_list=R0, ext=w.ext, weight=0.0, E_mixed=E_L0, accepted=False,
                node_crossed=False, p_acc=1.0, tau_eff=tau)
    if lw == -np.inf:
        return dead                              # a pair inside a hard core
    R1 = [wrap_fn(R + d) for R, d in zip(R0, disp)]
    ext = ext_fn(R1)
    if np.prod(ext[2]) != np.prod(sign0):
        return dict(dead, node_crossed=True)
    _, _, _, logdet1, lnJ1, gD1, lD1, gU1, lU1 = ext
    if PP_SMOOTH_EXACT:
        # every factor exact: Psi_T'/Psi_T G_0/T prod rho/rho_0
        lw += (sum(logdet1) - sum(logdet0) + lnJ1 - lnJ0 + tau * E_T
               + sum((np.sum(c * c) - np.sum(d * d)) / (2 * tau) for c, d in zip(chi, disp)))
        return dict(R_list=R1, ext=ext, weight=float(np.exp(lw)), E_mixed=ext[0], accepted=True,
                    node_crossed=False, p_acc=1.0, tau_eff=tau)
    # the step's near set S (near at either end) and its particles P
    P = [np.zeros(len(R), bool) for R in R0]
    gS0, lS0 = [x.copy() for x in gU0], [x.copy() for x in lU0]
    gS1, lS1 = [x.copy() for x in gU1], [x.copy() for x in lU1]
    V_near0, V_near1 = 0.0, 0.0
    Vfun = {c[0]: c[1].V for c in channels}
    for kind, i, j, dr, jas, Rs, r_near in pairs:
        a, b = (0, 1) if kind == "cross" else (kind, kind)
        dr1 = min_image_fn(dr + (disp[a][i] - disp[b][j]), L)
        m = ((np.sum(dr * dr, axis=-1) < r_near * r_near)
             | (np.sum(dr1 * dr1, axis=-1) < r_near * r_near))
        if not np.any(m):
            continue
        P[a][i[m]] = True
        P[b][j[m]] = True
        g0, l0, _ = _pair_jastrow_terms(R0, kind, i[m], j[m], dr[m], jas, Rs)
        g1, l1, _ = _pair_jastrow_terms(R1, kind, i[m], j[m], dr1[m], jas, Rs)
        for s_ in range(len(R0)):
            gS0[s_] -= g0[s_]; lS0[s_] -= l0[s_]
            gS1[s_] -= g1[s_]; lS1[s_] -= l1[s_]
        if Vfun.get(kind) is not None:
            V_near0 += float(np.sum(Vfun[kind](np.sqrt(np.sum(dr[m] ** 2, axis=-1)))))
            V_near1 += float(np.sum(Vfun[kind](np.sqrt(np.sum(dr1[m] ** 2, axis=-1)))))
    # stage 1, exact: the near-pair particles move first (R -> R_P), weight
    # Psi_T(R_P)/Psi_T(R) G_0/T for their coordinates
    if any(np.any(x) for x in P):
        RP = [np.where(x[:, None], r1, r0) for x, r0, r1 in zip(P, R0, R1)]
        dlnJ = 0.0
        for kind, prop, jas, Rs in channels:
            if jas is None:
                continue
            i, j, d0 = _channel_pairs(R0, kind, L, min_image_fn)
            a, b = (0, 1) if kind == "cross" else (kind, kind)
            m = P[a][i] | P[b][j]
            if np.any(m):
                _, _, dP = _channel_pairs(RP, kind, L, min_image_fn)
                rP = np.sqrt(np.sum(dP[m] ** 2, axis=-1))
                r0 = np.sqrt(np.sum(d0[m] ** 2, axis=-1))
                dlnJ += float(np.sum(np.log(_jastrow_f_array(jas, rP, Rs))
                                     - np.log(_jastrow_f_array(jas, r0, Rs))))
        lw += logphi_fn(RP) - sum(logdet0) + dlnJ
        for x, c, d in zip(P, chi, disp):
            lw += (np.sum(c[x] ** 2) - np.sum(d[x] ** 2)) / (2 * tau)
    # stage 2, local energy: the other particles, Q, with the smooth local energy
    # E_sQ = sum_Q t_i(Psi_s) + V_far, UNR-limited about E_T near the nodes; the far
    # pairs' potential is already in the pair ratios, so it is added back there
    Es, Vf = [], []
    for (E_L, gD, lD, gU, lU, gS, lS, Vn) in ((E_L0, gD0, lD0, gU0, lU0, gS0, lS0, V_near0),
                                              (ext[0], gD1, lD1, gU1, lU1, gS1, lS1, V_near1)):
        V_far = E_L - _smooth_kinetic(gD, lD, gU, lU) - Vn
        tQ = sum(-0.5 * float(np.sum((l_ + 2 * np.sum(g_ * u_, axis=1) + np.sum(u_ * u_, axis=1) + m_)[~x]))
                 for g_, l_, u_, m_, x in zip(gD, lD, gS, lS, P))
        v = [(gd + gs)[~x] for gd, gs, x in zip(gD, gS, P)]
        nv = np.sqrt(sum(float(np.sum(y * y)) for y in v))
        nc = np.sqrt(sum(float(np.sum(y * y)) for y in (_unr_drift(z, tau, PP_ENERGY_CAP_A) for z in v)))
        ratio = nc / nv if nv > 0 else 1.0
        Es.append(E_T + (tQ + V_far - E_T) * ratio)
        Vf.append(V_far)
    lw += -0.5 * tau * (Es[0] + Es[1]) + 0.5 * tau * (Vf[0] + Vf[1]) + tau * E_T
    us = [_unr_drift(gd + gs, tau) for gd, gs in zip(gD0, gS0)]   # Psi_s's drift at R
    for c, a, b, x in zip(chi, u, us, P):        # ln T_s / T for the Q particles
        q_ = ~x
        lw += (np.sum(c[q_] ** 2) - np.sum((c[q_] + tau * (a[q_] - b[q_])) ** 2)) / (2 * tau)
    return dict(R_list=R1, ext=ext, weight=float(np.exp(lw)), E_mixed=ext[0], accepted=True,
                node_crossed=False, p_acc=1.0, tau_eff=tau)


def _copy_ext(ext):
    return (ext[0], [d.copy() for d in ext[1]], list(ext[2]), list(ext[3]), ext[4],
            *([d.copy() for d in part] for part in ext[5:]))


def pp_walk_hooks(vmc, R_list_fn, ext_fn, wrap_fn, channels_fn, kappa=0.5, verbose=False,
                  observable_fn=None, observable_every=5, max_mult=10, logphi_fn=None):
    """init_walkers_fn / run_population_fn for the pair-product step, for any
    sampler: R_list_fn(vmc) -> the sampler's current coordinates per species,
    ext_fn(R_list) -> WalkerPP.ext, wrap_fn(R) -> R in the box, channels_fn(tau)
    -> the channels (kind, PairPropagator, jastrow, Rs) at that tau (built once
    per tau and cached; jastrow is the channel's pair Jastrow, whose drift the
    near pairs drop, or None).
    max_mult is raised from the standard 3: weights here are exact ratios and
    can exceed 3 near a core, where truncation would bias."""
    cache = {}

    def channels(tau):
        if tau not in cache:
            t0 = time.time()
            cache[tau] = channels_fn(tau)
            if verbose:
                print(f"  pair propagators at tau={tau:.5g}: "
                      + ", ".join(f"{c[0]}: l_max={c[1].l_max}, r_tab={c[1].r_tab:.3g}"
                                  for c in cache[tau]) + f" [{time.time() - t0:.1f}s]")
        return cache[tau]

    def init_fn(vmc_, n_walkers, seed_):
        def snapshot_fn(v):
            R = [x.copy() for x in R_list_fn(v)]
            return WalkerPP(R, ext_fn(R))
        return init_walkers(vmc_, n_walkers, seed=seed_, snapshot_fn=snapshot_fn)

    def pop_fn(walkers, tau, E_T_init, seed_, n_eq, n_pr, n_tgt):
        ch = channels(tau)

        def step_fn(w, E_T, rng):
            return _dmc_step_core_pp(w, ext_fn, wrap_fn, tau, E_T, rng, vmc.L,
                                     vmc_min_image, ch, logphi_fn=logphi_fn)

        def make_walker_fn(out, copy=False):
            if copy:
                return WalkerPP([x.copy() for x in out['R_list']], _copy_ext(out['ext']))
            return WalkerPP(out['R_list'], out['ext'])
        return run_dmc_population(walkers, None, None, vmc.L, 0.0, tau, E_T_init,
                                  n_equil_gen=n_eq, n_prod_gen=n_pr, n_target=n_tgt,
                                  kappa=kappa, max_mult=max_mult, seed=seed_, verbose=verbose,
                                  step_fn=step_fn, make_walker_fn=make_walker_fn,
                                  observable_fn=observable_fn, observable_every=observable_every,
                                  E_ref_window=PP_E_REF_WINDOW)

    vmc_min_image = getattr(vmc, "min_image", min_image)
    return dict(init_walkers_fn=init_fn, run_population_fn=pop_fn)


# The pair-product step lets tau grow to a fraction of 1/E_F. PP_TAU_EF is the
# default tau_max * E_F; the standard rungs tau_max/2, tau_max/4 follow.
PP_TAU_EF = 0.01         # default tau_max * E_F of the pair-product step (pp_tau_EF= per call)


def pp_walk_hooks_polarized(vmc, kappa=0.5, verbose=False, max_mult=10):
    """pp_walk_hooks for a VMCSampler (one species; HS or soft-sphere pairs,
    odd channel)."""
    L, Rs = vmc.L, vmc.Rs

    def ext_fn(R_list):
        E_L, drift, sign, logdet, lnJ, gD, lD, gU, lU = local_energy_and_drift(
            R_list[0], vmc.basis, vmc.jastrow, L, Rs, vmc.V0, return_phi=True)
        return E_L, [drift], [sign], [logdet], lnJ, gD, lD, gU, lU

    def channels_fn(tau):
        if vmc.V0 is None:
            prop = pair_propagator_for(tau, "odd", hard_core=Rs)
        else:
            prop = pair_propagator_for(tau, "odd", soft_core=(vmc.V0, Rs))
        return [(0, prop, vmc.jastrow, Rs)]

    def logphi_fn(R_list):
        return float(np.linalg.slogdet(vmc.basis.eval_all_particles(R_list[0]))[1])

    return pp_walk_hooks(vmc, lambda v: [v.R], ext_fn, lambda R: R % L, channels_fn,
                         kappa=kappa, verbose=verbose, max_mult=max_mult, logphi_fn=logphi_fn)


def pp_walk_hooks_bcs(vmc, kappa=0.5, verbose=False, observable_fn=None, observable_every=5,
                      max_mult=10):
    """pp_walk_hooks for a VMCSamplerJastrowBCS: opposite spins through V_ud
    (every l), equal spins through V_ss when it is set (odd l)."""
    L, box = vmc.L, vmc.box

    def ext_fn(R_list):
        return local_energy_and_drift_bcs(
            R_list[0], R_list[1], vmc.pairing, vmc.jastrow_ud, vmc.jastrow_ss, vmc.V_ud,
            vmc.V_ss, L, min_image_fn=vmc.min_image, return_phi=True)

    def channels_fn(tau):
        ch = [("cross", pair_propagator_for(tau, "all", V=vmc.V_ud), vmc.jastrow_ud, 0.0)]
        if vmc.V_ss is not None:
            prop = pair_propagator_for(tau, "odd", V=vmc.V_ss)
            ch += [(0, prop, vmc.jastrow_ss, 0.0), (1, prop, vmc.jastrow_ss, 0.0)]
        return ch

    def logphi_fn(R_list):
        p_ = vmc.pairing
        Cu, Su = p_.features(R_list[0])
        Cd, Sd = p_.features(R_list[1])
        dr = vmc.min_image(R_list[0][:, None, :] - R_list[1][None, :, :], L)
        d = np.sqrt(np.einsum("ijk,ijk->ij", dr, dr))
        return float(np.linalg.slogdet(p_.matrix(Cu, Su, Cd, Sd, d))[1])

    return pp_walk_hooks(vmc, lambda v: [v.R_up, v.R_down], ext_fn, lambda R: R % box,
                         channels_fn, kappa=kappa, verbose=verbose, observable_fn=observable_fn,
                         observable_every=observable_every, max_mult=max_mult, logphi_fn=logphi_fn)


# THE GENERAL DRIVERS -- sweep_and_plot_polarized here, sweep_and_plot_q2d,
# sweep_and_plot_balanced and sweep_and_plot_bcs -- share one interface:
#     (couplings, family, methods, save_path, N_vmc, N_dmc, vmc_kwargs,
#      dmc_kwargs, dmc_pp_kwargs, parallel, seed_base, verbose,
#      plot, plot_path, show, title, xlim, ylim, theory, ...)
# The family is the potentials (or the balanced configurations, or the BCS
# models). methods is tags for every point or a plan {method: couplings}
# (_method_plan). The run_* defaults are the production settings; the *_kwargs
# override them per method, dmc_pp_kwargs on top of dmc_kwargs. Each sweeps
# every (point, method) as one sweep on one worker pool, cached in save_path
# and resumed, plots against each family's own theory, and returns the frame
# of the requested points. The figure wrappers pass a grid, published points
# and axes, nothing else.

def sweep_and_plot_polarized(alphas, potentials=("HS", "SS12", "SS24"), methods=("vmc", "dmc"),
                             save_path=os.path.join(DIR, "MC_polarized.json"), N_vmc=None,
                             N_dmc=None, vmc_kwargs=None, dmc_kwargs=None, dmc_pp_kwargs=None,
                             parallel=True, seed_base=0, verbose=True, plot=True, plot_path=None,
                             show=True, title="auto", xlim=None, ylim=None, theory=True,
                             show_paper_data=False, **sweep_kwargs):
    """The general driver of the polarized gas (see THE GENERAL DRIVERS above):
    sweep any alphas, potentials and methods as one sweep
    (sweep_polarized_tasks), then plot them against the linear term and each
    potential's BMF (Eq. 6) from its own v and R (plot_figure1).

    potentials  'HS', 'SS12', 'SS24', any 'SS<n>' (v = Rs^3/n) or a bare K0.
    Cached in save_path (default MC_polarized.json beside this module).
    show_paper_data overlays Bertaina et al.'s published points; plot_path=None
    shows without saving. sweep_kwargs go to sweep_polarized_tasks
    (threads_per_worker, skip_on_error). Returns the frame of the requested
    points."""
    all_methods, methods_at = _method_plan(methods, "sweep_and_plot_polarized(methods=...)")
    tasks = [(pot, a, methods_at(a)) for pot in potentials for a in alphas]
    tasks = [t for t in tasks if t[-1]]
    df = sweep_polarized_tasks(tasks, N_vmc=N_vmc, N_dmc=N_dmc, save_path=save_path,
                               vmc_kwargs=vmc_kwargs, dmc_kwargs=dmc_kwargs,
                               dmc_pp_kwargs=dmc_pp_kwargs, seed_base=seed_base, verbose=verbose,
                               parallel=parallel, **sweep_kwargs)
    df = _rows_requested(df, tasks, ("potential", "alpha"))
    if plot:
        plot_figure1(df, potentials=potentials, methods=all_methods, xlim=xlim, ylim=ylim,
                     theory=theory, show_paper_data=show_paper_data, title=title,
                     save_path=plot_path, show=show)
    return df


def reproduce_bertaina_figure1(methods=("vmc", "dmc", "dmc_pp"), alphas=None,
                               potentials=("HS", "SS12", "SS24"), save_path=None,
                               vmc_kwargs=None, dmc_kwargs=None, dmc_pp_kwargs=None,
                               parallel=True,
                               plot_path=None,
                               alpha_max=4.0, show=True, **sweep_kwargs):
    """Bertaina, Tarallo & Pilati Fig. 1 (the polarized p-wave gas, Delta
    against alpha for HS, SS12 and SS24) with any of this code's methods --
    'vmc', 'dmc' (standard step) and 'dmc_pp' (pair-product step) -- swept on
    the paper's own alpha grid (alphas=None) and plotted over the published
    points on [0, alpha_max]: a wrapper of sweep_and_plot_polarized, at the
    production settings. Cached in save_path (default this module's
    MC_polarized.json, which already holds the VMC and DMC sweep), so only what
    is missing runs. sweep_kwargs go to sweep_and_plot_polarized (N_vmc, N_dmc,
    seed_base, threads_per_worker, ...). Returns the sweep's DataFrame."""
    if alphas is None:
        alphas = np.unique(load_paper_figure1_data()["alpha"].to_numpy())
    return sweep_and_plot_polarized(alphas, potentials=potentials, methods=methods,
                                    save_path=save_path or os.path.join(DIR, "MC_polarized.json"),
                                    show_paper_data=True, xlim=(0, alpha_max), title="auto",
                                    plot_path=plot_path, show=show, vmc_kwargs=vmc_kwargs,
                                    dmc_kwargs=dmc_kwargs, dmc_pp_kwargs=dmc_pp_kwargs,
                                    parallel=parallel, **sweep_kwargs)


def main():
    data_path = os.path.join(DIR, "MC_polarized.json")
    # N_vmc/N_dmc left at None: choose_N sizes the box per alpha and potential
    # (SECTION 3B). 'dmc' is the tau->0 extrapolation (SECTION 9C).
    alphas = np.geomspace(.01, 2, 11)
    # The paper's own alpha grid (24 values, 1e-4 to 4), straight out of its
    # published Fig. 1 data -- available here to sweep on instead of `alphas`
    # when a point-by-point rather than curve-to-curve comparison is wanted.
    paper_alphas = np.unique(load_paper_figure1_data()["alpha"].to_numpy())
    #filter = paper_alphas < .015
    # 'dmc_pp' adds the pair-product step (SECTION 13) beside the standard 'dmc';
    # each is cached under its own tag in data_path.
    df = reproduce_bertaina_figure1(methods=('vmc', 'dmc', 'dmc_pp'), alphas=paper_alphas,
                                    save_path=data_path)
    print(df)
    return

# ################################################################################
# Demo / self-test when run directly
# ################################################################################

if __name__ == "__main__":
    main()
    #r = run_vmc('HS', .01, seed=0,verbose=True)
    #print(r)
