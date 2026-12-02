"""Quantum Monte Carlo for the polarized gas in a periodic slab.

An L x L x Lz box, periodic in all three directions, Lz shorter than L.
Sweeping gamma = kF Lz/(2 pi), the count of occupied kz bands, at fixed
coupling runs from the bulk equation of state to the single-band quasi-2D
limit. Orbitals are plane waves in every direction (kz = 2 pi nz/Lz, nz = 0
allowed), so the bulk local energy applies unchanged; minimum image acts in
all three directions, so Lz/2 usually sets the box-safety and healing limits.

DENSITY: the box holds the density the slab's own band structure gives at
threshold kF (_rho_periodic_at), not the bulk kF^3/(6 pi^2), so kF is the
actual Fermi threshold and alpha the coupling at the Fermi surface.

CONFINEMENT INPUT: gamma only; Lz = 2 pi gamma/kF is derived (resolve_Lz) and
recorded. The box-safety floor gamma >= safety Rs kF/pi grows as alpha^(1/3).

THEORY: eps_mf_range_q2d (mean field plus range, any band count),
eps_bmf2_q2d_periodic (full second order, single band), and their truncation
bands (theory_bands_q2d_periodic).

DMC: run_dmc_q2d through the shared _dmc_point, with the same effort policy;
pair_propagator=True takes the core's pair-product step
(pp_walk_hooks_q2d_periodic), with tau capped so the pair table fits in half
the shorter box side (pp_tau_cap_q2d).

DRIVERS: sweep_and_plot_q2d is the general driver, with the interface of the
polarized and balanced ones (THE GENERAL DRIVERS in qmc_polarized_fermi_gas)
plus x: gamma sweeps at fixed alpha or alpha sweeps at fixed gamma, a panel
per fixed value. Potentials as in the polarized gas ('HS', 'SS<n>', a bare
K0). SECTION 8 wraps it for this code's slab results: crossover_q2d (gamma
sweeps), coupling_q2d (alpha sweeps), clock_window_q2d. The run_* defaults
are the production settings. The drivers default to methods=('vmc', 'dmc_pp'): at the low
densities they target the standard step projects only E_F t ~ 0.1 per rung,
while the pair-product step projects 5-10. methods=('vmc', 'dmc') switches.

QUICK START
    r = run_dmc_q2d(0.3, 'HS', gamma=1.5)
    sweep_and_plot_q2d(0.05, [0.4, 0.6, 1.0, 1.5], methods=('vmc', 'dmc', 'dmc_pp'))
    sweep_and_plot_q2d([0.01, 0.05], [0.4, 0.7, 1.0], x='gamma')   # two panels, vmc + dmc_pp
    coupling_q2d(gammas=(1.0, 3.0))                                 # alpha sweeps, a panel per gamma

UNITS: hbar = m = 1.
"""

import numpy as np
import pandas as pd
import os
import time

from qmc_polarized_fermi_gas import (
    _records_to_frame, _population_check_core, _vmc_delta_with_effort, _vmc_record_fields,
    _dmc_point, VMC_SR_SEED_OFFSET, DMC_N_MIN_FLOOR, _flag_label, HardSphereJastrow,
    SoftSphereJastrow, resolve_potential, kF_from_alpha, VMCSamplerBase, local_energy_and_drift, dmc_step,
    init_walkers, run_dmc_population, choose_tau, Walker, _anneal_tau, _sr_newton_step,
    _filter_values, _sweep_points, estimate_N, POTENTIAL_COLORS, POTENTIAL_MARKERS,
    _metropolis_accept_move, _vmc_delta, _cubic_lattice_base, delta_bmf, OWN_METHODS, sr_start_Rbar, SR_MIN_ACTIVE,
    _resolve_methods, _plot_own_methods, _concat_results,
    pp_walk_hooks, pair_propagator_for, PP_TAU_EF, pwave_parameters,
    _method_plan, _rows_requested, potential_label, potential_style, DMC_METHODS,
)

DIR = os.path.dirname(os.path.abspath(__file__))

# ################################################################################
# SECTION 0: Closed-form reference curves for this geometry
# ################################################################################

def eps_mf_range_q2d(kF, Lz, potential, Rs=1.0):
    """
    Mean-field plus effective-range interaction correction (the confined
    counterpart of delta_bmf, compared directly with Delta), at any band
    count. Only the linear term is complete: the alpha^2 coefficient is the
    range piece alone (the rest is known only for n0 = 0, eps_bmf2_q2d_periodic,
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
    bracket of _rho_periodic_at).
    """
    c = theory_coefficients_q2d_periodic(kF, Lz, potential, Rs)
    return c['c1'] * c['alpha'] + c['c2_range'] * c['alpha']**2


ZETA3 = 1.2020569031595943  # Apery's constant, zeta(3)


def eps_bmf2_q2d_periodic(kF, Lz, potential, Rs=1.0):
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
    c = theory_coefficients_q2d_periodic(kF, Lz, potential, Rs)
    return (c['c1_single_band'] * c['alpha']
            + (c['c2_range_single_band'] + c['c2_apery'] + c['c2_log']) * c['alpha']**2)


def theory_coefficients_q2d_periodic(kF, Lz, potential, Rs=1.0):
    """Coefficients of the interaction correction GATHERED BY POWERS OF alpha,

        Delta = c1*alpha + c2*alpha^2 + O(alpha^3),

    the one implementation of both closed-form curves. alpha counts
    interaction vertices; the range stays INSIDE the coefficients, so c2
    carries 1/zeta and is not of order one (c2/c1 ~ -2 for gamma >~ 0.3, -23
    at gamma = 0.11 where the 1/gamma^4 term takes over).

    c1 and c2_range carry general n0; c2_apery and c2_log are the n0 = 0
    expressions only, so above gamma = 1 `c2` is a single-band continuation
    (theory_bands_q2d_periodic accounts for that). (v, R) come from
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


def theory_bands_q2d_periodic(kF, Lz, potential, Rs=1.0):
    """EFT truncation uncertainties for this module's two theory curves, in the
    gathered-alpha counting of theory_coefficients_q2d_periodic.

    eps_bmf2_q2d_periodic, complete through alpha^2: the first omitted order,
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
    c = theory_coefficients_q2d_periodic(kF, Lz, potential, Rs)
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


def _rho_periodic_at(K, Lz):
    """3D density from filling the periodic-z bands (kz = 2 pi n/Lz) up to
    threshold K: the density choose_N_q2d builds the box at (module docstring,
    DENSITY). The bulk kF^3/(6 pi^2) is its Lz -> infinity limit.
    """
    n0 = int(np.floor(K * Lz / (2 * np.pi)))
    return (K**2 / (4 * np.pi * Lz)) * (2 * n0 + 1) * (
        1 - (2 * np.pi / (K * Lz)) ** 2 * (n0 / 3) * (n0 + 1))


def min_image_q2d_periodic(dr, L, Lz):
    """Minimum image in ALL THREE directions: (x,y) wrapped with period L,
    z wrapped with period Lz. Callers bind Lz in a closure, since the shared
    kernels take a min_image_fn(dr, L)."""
    period = np.array((L, L, Lz))
    return dr - period * np.rint(dr / period)


# choose_tau is used unchanged: with no wall there is no confinement curvature
# for the time step to resolve.


# ################################################################################
# SECTION 1: Orbital-filling combinatorics for the periodic anisotropic box
# ################################################################################

def _real_inplane_orbitals(n_max_range):
    """All canonical in-plane real orbitals (ivec=(nx,ny), kind, n_parallel^2)
    up to |nx|,|ny| <= n_max_range, with real_orbital_set's +/-k pairing; the
    truncation to N happens jointly with nz in the caller."""
    rng = range(-n_max_range, n_max_range + 1)
    vecs = [(nx, ny) for nx in rng for ny in rng]
    seen = set()
    orbitals = []
    for v in sorted(vecs, key=lambda w: w[0]**2 + w[1]**2):
        if v == (0, 0):
            orbitals.append((v, '1', 0))
            continue
        if v in seen or (-v[0], -v[1]) in seen:
            continue
        seen.add(v)
        n2 = v[0]**2 + v[1]**2
        orbitals.append((v, 'c', n2))
        orbitals.append((v, 's', n2))
    return orbitals


def resolve_Lz(alpha, potential, Lz=None, gamma=None, Rs=1.0):
    """Exactly one of Lz or gamma = kF Lz/(2 pi) in, both out, with
    kF = (alpha/v)^(1/3). gamma is the input to use: band occupancy follows
    it, so an alpha sweep at fixed Lz would drift across the crossover. It is
    a thermodynamic-limit label; runs also report gamma_K from the finite
    system's own threshold K_fermi.
    """
    if (Lz is None) == (gamma is None):
        raise ValueError(
            "resolve_Lz: give exactly one of Lz or gamma "
            f"(got Lz={Lz!r}, gamma={gamma!r}). gamma = kF*Lz/(2*pi) is the "
            "dimensionless confinement parameter; Lz is the raw box length.")
    _, v, _ = resolve_potential(potential, Rs)
    kF = kF_from_alpha(alpha, v)
    if Lz is None:
        if not (gamma > 0):
            raise ValueError(f"resolve_Lz: gamma must be positive, got {gamma!r}")
        Lz = 2 * np.pi * gamma / kF
    else:
        if not (Lz > 0):
            raise ValueError(f"resolve_Lz: Lz must be positive, got {Lz!r}")
        gamma = kF * Lz / (2 * np.pi)
    return float(Lz), float(gamma)


def _real_z_periodic_orbitals(nz_max):
    """All canonical PERIODIC 1D real z-orbitals (nz, kind) up to nz<=nz_max,
    NOT truncated to any N -- the 1D analogue of _real_inplane_orbitals'
    +/-k pairing: nz=0 gives the constant orbital '1' at zero energy, and
    nz=1,2,...,nz_max each contribute a cos/sin pair."""
    orbitals = [(0, '1')]
    for nz in range(1, nz_max + 1):
        orbitals.append((nz, 'c'))
        orbitals.append((nz, 's'))
    return orbitals


def signed_band_count(nz):
    """Number of occupied kz levels, counting +nz and -nz separately (the real
    basis stores |nz| once per cos/sin pair), so it matches 2 floor(gamma) + 1.
    """
    levels = set(int(n) for n in nz)
    return 2 * len(levels) - (1 if 0 in levels else 0)


def quantized_orbital_set_periodic(N, L, Lz, energy_tol=1e-6, n_max_range0=6, nz_max0=6,
                                    max_grow=40, margin=1.0 + 1e-9, return_gap=False):
    """
    The N lowest-energy single-particle states of
        epsilon(nx,ny,nz) = (2*pi^2/L^2)*(nx^2+ny^2) + (2*pi^2/Lz^2)*nz^2
    (both directions periodic-quantized, so the in-plane and z terms have
    identical structure and differ only by box length), as a list of
    (E, ivec=(nx,ny), kind in {'1','c','s'}, nz, zkind in {'1','c','s'}).

    L/Lz is generically incommensurate, so there is no magic-number table.
    Cutoffs on both quantum numbers grow until (i) no state beyond them could
    undercut the Nth state and (ii) there is a clean gap above it; a
    degenerate N raises (about half of all N are, so find_valid_N_periodic
    searches nearby N). The two completeness bounds decouple because nz = 0 and
    n_parallel = 0 each cost zero.

    return_gap=True also returns (E_N, E_N+1), which set K_fermi.
    """
    n_max_range, nz_max = n_max_range0, nz_max0
    inplane_unit = 2 * np.pi**2 / L**2
    z_unit = 2 * np.pi**2 / Lz**2

    for _ in range(max_grow):
        inplane = _real_inplane_orbitals(n_max_range)
        zorb = _real_z_periodic_orbitals(nz_max)
        candidates = []
        for (ivec, kind, n2) in inplane:
            for (nz, zkind) in zorb:
                E = inplane_unit * n2 + z_unit * nz**2
                candidates.append((E, ivec, kind, nz, zkind))
        candidates.sort(key=lambda c: c[0])

        if len(candidates) < N + 5:
            n_max_range = int(np.ceil(n_max_range * 1.6)) + 2
            nz_max = int(np.ceil(nz_max * 1.6)) + 2
            continue

        E_N = candidates[N - 1][0]
        min_E_beyond_inplane = inplane_unit * (n_max_range + 1)**2  # nz=0 costs 0
        min_E_beyond_nz = z_unit * (nz_max + 1)**2  # n_parallel=0 costs 0

        grew = False
        if min_E_beyond_inplane < margin * E_N:
            n_max_range = int(np.ceil(n_max_range * 1.6)) + 2
            grew = True
        if min_E_beyond_nz < margin * E_N:
            nz_max = int(np.ceil(nz_max * 1.6)) + 2
            grew = True
        if grew:
            continue

        E_Np1 = candidates[N][0]
        natural_scale = min(inplane_unit, z_unit)
        if E_Np1 - E_N < energy_tol * natural_scale:
            raise ValueError(
                f"N={N} does not give a clean (non-degenerate) Fermi surface at "
                f"L={L:.4f}, Lz={Lz:.4f}: E_N={E_N:.6g}, E_(N+1)={E_Np1:.6g}, "
                f"gap={E_Np1 - E_N:.2e}. Try N+/-1 (or a few), or see "
                f"choose_N_q2d for an automatic search.")
        if return_gap:
            return candidates[:N], E_N, E_Np1
        return candidates[:N]

    raise RuntimeError(f"quantized_orbital_set_periodic: cutoffs failed to converge after "
                        f"{max_grow} growth steps for N={N}, L={L}, Lz={Lz}.")


def find_valid_N_periodic(N_target, L_of_N, Lz, max_offset=15, **kwargs):
    """Smallest clean-shell N near N_target: walks outward 0, +1, -1, +2, ...
    and returns the first (N, L, occupied set) that closes a shell, with L
    recomputed per candidate via L_of_N since changing N changes the box.
    Needed because roughly half of all N are degenerate at a generic aspect
    ratio."""
    offsets = [0] + [s * o for o in range(1, max_offset + 1) for s in (1, -1)]
    last_err = None
    for d in offsets:
        N = N_target + d
        if N < 1:
            continue
        L = L_of_N(N)
        try:
            occ = quantized_orbital_set_periodic(N, L, Lz, **kwargs)
            return N, L, occ
        except ValueError as e:
            last_err = e
            continue
    raise ValueError(f"find_valid_N_periodic: no clean N found within +/-{max_offset} of "
                      f"{N_target} at Lz={Lz}. Last error: {last_err}")


# ################################################################################
# SECTION 2: Multiband orbital basis (periodic z)
# ################################################################################

class OrbitalBasisQ2DMultibandPeriodic:
    """
    Orbitals Phi_{(nx,ny),nz}(x,y,z) = g_{(nx,ny)}(x,y) * h_nz(z), built from
    a pre-computed occupied-state list (see quantized_orbital_set_periodic).
    g is the real in-plane construction of the bulk basis; h_nz is the periodic
    1D real orbital: the constant 1 for nz=0, else cos(2*pi*nz*z/Lz) or
    sin(2*pi*nz*z/Lz).

    Same (Phi, gradPhi, lapPhi) contract as the bulk basis; lapPhi = -ksq Phi
    exactly, since every h_nz is a Laplacian eigenfunction.

    K_fermi is the finite system's own threshold, sqrt(E_N + E_N+1). With the
    box built at threshold kF it should equal kF up to in-plane shell
    discreteness (~1% at N ~ 35), so a drift in K_fermi/kF along a sweep would
    mean the box construction had gone wrong.
    """

    def __init__(self, N, L, Lz):
        self.N, self.L, self.Lz = N, L, Lz
        occ, E_N, E_Np1 = quantized_orbital_set_periodic(N, L, Lz, return_gap=True)
        self.K_fermi = np.sqrt(E_N + E_Np1)
        self.kx = np.array([2 * np.pi / L * ivec[0] for (E, ivec, kind, nz, zkind) in occ])
        self.ky = np.array([2 * np.pi / L * ivec[1] for (E, ivec, kind, nz, zkind) in occ])
        self.nz = np.array([nz for (E, ivec, kind, nz, zkind) in occ])
        self.kz = 2 * np.pi / Lz * self.nz
        self.ksq = self.kx**2 + self.ky**2 + self.kz**2
        kinds = np.array([kind for (E, ivec, kind, nz, zkind) in occ])
        self._is_c = (kinds == 'c')
        self._is_s = (kinds == 's')
        zkinds = np.array([zkind for (E, ivec, kind, nz, zkind) in occ])
        self._z_is_1 = (zkinds == '1')
        self._z_is_c = (zkinds == 'c')
        self._z_is_s = (zkinds == 's')

    def eval_all_particles_full(self, R):
        """Batched (Phi, gradPhi, lapPhi) for particle positions R (Np,3)."""
        Np = R.shape[0]
        x, y, z = R[:, 0], R[:, 1], R[:, 2]

        kdotr = x[:, None] * self.kx[None, :] + y[:, None] * self.ky[None, :]
        C, S = np.cos(kdotr), np.sin(kdotr)
        g = np.where(self._is_c, C, np.where(self._is_s, S, 1.0))
        dgdx = np.where(self._is_c, -self.kx * S, np.where(self._is_s, self.kx * C, 0.0))
        dgdy = np.where(self._is_c, -self.ky * S, np.where(self._is_s, self.ky * C, 0.0))

        kzz = z[:, None] * self.kz[None, :]
        Cz, Sz = np.cos(kzz), np.sin(kzz)
        h = np.where(self._z_is_c, Cz, np.where(self._z_is_s, Sz, 1.0))
        hp = np.where(self._z_is_c, -self.kz * Sz, np.where(self._z_is_s, self.kz * Cz, 0.0))

        Phi = g * h
        gPhi = np.empty((Np, self.N, 3))
        gPhi[:, :, 0] = dgdx * h
        gPhi[:, :, 1] = dgdy * h
        gPhi[:, :, 2] = g * hp
        lPhi = -self.ksq[None, :] * Phi
        return Phi, gPhi, lPhi

    def eval_all_particles(self, R):
        Phi, _, _ = self.eval_all_particles_full(R)
        return Phi

    def eval(self, r):
        Phi, gPhi, lPhi = self.eval_all_particles_full(r[None, :])
        return Phi[0], gPhi[0], lPhi[0]


# ################################################################################
# SECTION 3: VMC sampler, with z periodic on its own period Lz
# ################################################################################

class VMCSamplerQ2DMultibandPeriodic(VMCSamplerBase):
    """
    VMC for N polarized fermions in a fully periodic, anisotropic L x L x Lz
    box (periodic in x, y, AND z), with however many z-bands the Fermi
    energy calls for actually populated (via
    OrbitalBasisQ2DMultibandPeriodic). Interaction: same HS/SS pair-Jastrow
    machinery as every other module here.

    Sampling, SR support and the local energy come from VMCSamplerBase once
    self.min_image wraps all three directions: confinement is carried entirely
    by the orbital basis, so there is no confinement term in local_energy.
    """

    def _check_healed(self, Rbar):
        """Refuse a Jastrow that has not healed by the minimum-image cutoff.

        The smallest pair separation at which any minimum-image switch occurs
        is min(L, Lz)/2, and f' = 0 beyond Rbar, so Psi_T is smooth on the
        torus iff Rbar <= min(L, Lz)/2 (exact, not a safety factor). Past it
        Psi_T has a kink whose positive delta function in grad^2 Psi_T the
        local energy never samples, so every energy comes out too low: one
        kinked trial function gave E_VMC 11.9 sigma BELOW the fixed-node energy
        of its own nodes. E_DMC <= E_VMC cannot catch this (both drop), so it
        is enforced here, at construction and in set_Rbar, not only in SR.
        allow_unhealed=True bypasses it, to study the failure; never in
        production.
        """
        hi = min(self.L, self.Lz) / 2
        if Rbar > hi and not self._allow_unhealed:
            which = "Lz" if self.Lz <= self.L else "L"
            raise ValueError(
                f"{type(self).__name__}: Rbar={Rbar:.4g} exceeds min(L,Lz)/2="
                f"{hi:.4g} (binding direction: {which}; L={self.L:.4g}, "
                f"Lz={self.Lz:.4g}). The Jastrow has not healed by the "
                f"minimum-image cutoff, so Psi_T has a derivative "
                f"discontinuity where the {which} image switches and the "
                f"local-energy estimator silently omits a positive term: "
                f"E_VMC stops being a variational upper bound and E_DMC stops "
                f"being guide-independent, with E_DMC <= E_VMC still passing. "
                f"Lower Rbar, or raise Lz. Pass allow_unhealed=True only to "
                f"study this failure deliberately.")

    def set_Rbar(self, Rbar):
        """As VMCSamplerBase.set_Rbar, but validated first -- see
        _check_healed. Overridden here rather than in the base class because
        only this geometry has a periodic direction shorter than L."""
        self._check_healed(Rbar)
        super().set_Rbar(Rbar)

    def __init__(self, N, L, Lz, Rs, Rbar, K0=None, h_param=1e-4,
                 step_size=None, z_step_frac=0.3, seed=0, allow_unhealed=False):
        self.N, self.L, self.Lz, self.Rs, self.K0 = N, L, Lz, Rs, K0
        self._allow_unhealed = allow_unhealed
        self._check_healed(Rbar)
        self.h_param = h_param
        self.min_image = lambda dr, L_: min_image_q2d_periodic(dr, L_, Lz)
        self.basis = OrbitalBasisQ2DMultibandPeriodic(N, L, Lz)
        if K0 is None:
            self.jastrow = HardSphereJastrow(Rs, Rbar)
            self.V0 = None
        else:
            self.jastrow = SoftSphereJastrow(Rs, K0, Rbar)
            self.V0 = K0**2 / Rs**2
        self.rng = np.random.default_rng(seed)
        self.step_size = step_size if step_size is not None else 0.15 * L / N**0.5
        self.z_step = z_step_frac * Lz
        self.R = self._init_config()
        self.Phi = self.basis.eval_all_particles(self.R)
        self.Phi_inv = np.linalg.inv(self.Phi)
        self._rebuild_shifted_jastrows()

    def _init_config(self):
        """A jittered in-plane lattice paired with a jittered 1D lattice over
        [0, Lz): just a non-singular starting configuration."""
        xy_base, spacing = _cubic_lattice_base(self.N, self.L, dim=2)
        xy = xy_base + self.rng.uniform(-0.1, 0.1, size=xy_base.shape) * spacing
        xy %= self.L
        z_spacing = self.Lz / self.N
        z_base = (np.arange(self.N) + 0.5) * z_spacing
        z = (z_base + self.rng.uniform(-0.1, 0.1, size=self.N) * z_spacing) % self.Lz
        return np.column_stack([xy, z])

    def try_move(self, i):
        r_old = self.R[i].copy()
        delta = np.array([self.rng.uniform(-1, 1) * self.step_size,
                           self.rng.uniform(-1, 1) * self.step_size,
                           self.rng.uniform(-1, 1) * self.z_step])
        r_new = r_old + delta
        r_new[:2] %= self.L
        r_new[2] %= self.Lz
        others = np.concatenate((self.R[:i], self.R[i + 1:]))
        logJ_old = self.log_jastrow_sum_for_particle(i, r_old, self.R, others=others)
        logJ_new = self.log_jastrow_sum_for_particle(i, r_new, self.R, others=others)
        if logJ_new == -np.inf:
            return False
        accepted, self.Phi_inv = _metropolis_accept_move(
            self.rng, self.basis, self.R, self.Phi, self.Phi_inv, i, r_new, logJ_old, logJ_new)
        return accepted


# ################################################################################
# SECTION 4: Fixed-node DMC. There is no boundary anywhere, so nothing to guard
# a proposal against beyond the hard core itself.
# ################################################################################

def local_energy_and_drift_q2d_periodic(R, basis, jastrow, L, Rs, Lz, V0=None):
    """local_energy_and_drift under this geometry's three-direction wrap."""
    return local_energy_and_drift(R, basis, jastrow, L, Rs, V0,
                                   min_image_fn=lambda dr, L_: min_image_q2d_periodic(dr, L_, Lz))


def dmc_step_q2d_periodic(R, basis, jastrow, L, Rs, Lz, tau, E_T, rng, V0=None,
                           E_L_old=None, drift_old=None, sign_old=None,
                           logdet_old=None, lnJ_old=None):
    """dmc_step with the proposal wrapped x,y mod L and z mod Lz, and this box's
    anisotropic minimum image (which the default hard-core check also uses)."""
    min_image_fn = lambda dr, L_: min_image_q2d_periodic(dr, L_, Lz)

    def propose_fn(R, drift_disp, chi, L):
        R_prop = R + drift_disp + chi
        R_prop[:, :2] %= L
        R_prop[:, 2] %= Lz
        return R_prop

    return dmc_step(R, basis, jastrow, L, Rs, tau, E_T, rng, V0=V0,
                     E_L_old=E_L_old, drift_old=drift_old, sign_old=sign_old,
                     logdet_old=logdet_old, lnJ_old=lnJ_old,
                     min_image_fn=min_image_fn, propose_fn=propose_fn)


# The pair table spans the core plus 6 sqrt(tau), and its last node is then
# rounded onto the finite-difference grid, whose step is at most sqrt(tau)/30
# (PairPropagator's fd_per_feature): one step of margin covers the rounding.
PP_Q2D_TABLE_MARGIN = 6.0 + 1.0 / 30


def pp_tau_cap_q2d(L, Lz, Rs):
    """The largest tau at which the free-space pair table (core + 6 sqrt(tau),
    plus the grid rounding of its last node) reaches no further than half the
    shorter side of the L x L x Lz box, so a pair meets at most one periodic
    image of its partner within one step."""
    free = 0.5 * min(L, Lz) - Rs
    if free <= 0:
        raise ValueError(f"pp_tau_cap_q2d: half the shorter box side, {0.5 * min(L, Lz):.4g}, "
                         f"does not clear the core Rs={Rs:g}")
    return (free / PP_Q2D_TABLE_MARGIN) ** 2


def pp_walk_hooks_q2d_periodic(vmc, kappa=0.5, verbose=False, max_mult=10):
    """pp_walk_hooks (core SECTION 13) for the periodic slab: one species, the
    sphere's odd channel, positions wrapped x, y mod L and z mod Lz, and the
    sampler's own anisotropic minimum image. Raises if a pair table reaches past
    half the shorter box side (see pp_tau_cap_q2d)."""
    L, Lz, Rs = vmc.L, vmc.Lz, vmc.Rs
    box = np.array([L, L, Lz])
    half = 0.5 * min(L, Lz)

    def ext_fn(R_list):
        E_L, drift, sign, logdet, lnJ, gD, lD, gU, lU = local_energy_and_drift(
            R_list[0], vmc.basis, vmc.jastrow, L, Rs, vmc.V0, min_image_fn=vmc.min_image,
            return_phi=True)
        return E_L, [drift], [sign], [logdet], lnJ, gD, lD, gU, lU

    def channels_fn(tau):
        prop = (pair_propagator_for(tau, "odd", hard_core=Rs) if vmc.V0 is None
                else pair_propagator_for(tau, "odd", soft_core=(vmc.V0, Rs)))
        if prop.r_tab > half:
            raise ValueError(f"pair table at tau={tau:.4g} reaches r={prop.r_tab:.4g}, past half "
                             f"the shorter box side {half:.4g}: lower tau (pp_tau_cap_q2d)")
        return [(0, prop, vmc.jastrow, Rs)]

    def logphi_fn(R_list):
        return float(np.linalg.slogdet(vmc.basis.eval_all_particles(R_list[0]))[1])

    return pp_walk_hooks(vmc, lambda v: [v.R], ext_fn, lambda R: R % box, channels_fn,
                         kappa=kappa, verbose=verbose, max_mult=max_mult, logphi_fn=logphi_fn)


def init_walkers_q2d_periodic(vmc_sampler, n_walkers, n_decorrelate=None, seed=None):
    """init_walkers, snapshotting via local_energy_and_drift_q2d_periodic."""
    def snapshot_fn(vmc):
        R = vmc.R.copy()
        E_L, drift, sign, logdet, lnJ = local_energy_and_drift_q2d_periodic(
            R, vmc.basis, vmc.jastrow, vmc.L, vmc.Rs, vmc.Lz, vmc.V0)
        return Walker(R, E_L, drift, sign, logdet, lnJ)
    return init_walkers(vmc_sampler, n_walkers, n_decorrelate=n_decorrelate, seed=seed,
                         snapshot_fn=snapshot_fn)


def run_dmc_population_q2d_periodic(walkers, basis, jastrow, L, Rs, Lz, tau, E_T_init,
                                     V0=None, n_equil_gen=100, n_prod_gen=250, n_target=100,
                                     kappa=0.5, max_mult=3, seed=0, verbose=False, verbose_every=50):
    """run_dmc_population stepping with dmc_step_q2d_periodic."""
    def step_fn(w, E_T, rng):
        return dmc_step_q2d_periodic(w.R, basis, jastrow, L, Rs, Lz, tau, E_T, rng, V0=V0,
                                      E_L_old=w.E_L, drift_old=w.drift, sign_old=w.sign,
                                      logdet_old=w.logdet, lnJ_old=w.lnJ)
    return run_dmc_population(walkers, basis, jastrow, L, Rs, tau, E_T_init, V0=V0,
                               n_equil_gen=n_equil_gen, n_prod_gen=n_prod_gen,
                               n_target=n_target, kappa=kappa, max_mult=max_mult, seed=seed,
                               verbose=verbose, verbose_every=verbose_every, step_fn=step_fn)


# ################################################################################
# SECTION 5: N/geometry selection and SR
# ################################################################################

def choose_N_q2d(alpha, potential, Lz, Rs=1.0, safety=2.0,
                                     n_min_floor=7, n_max_cap=800, max_offset=15,
                                     aspect_min=1.0):
    """
    N and L = sqrt(N/(rho Lz)) for the slab at given Lz, at the density the
    slab's own bands give at threshold kF, rho = _rho_periodic_at(kF, Lz).
    The bulk kF^3/(6 pi^2) would build a box whose threshold is not kF (off by
    up to a factor 2 in thin slabs, the effective coupling drifting 7x across a
    fixed-alpha sweep). With rho, the finite-N T0 matches the closed-form free
    energy to 4-5 figures.

    N is the closed shell nearest whichever demands more:
    (1) BOX SAFETY on both L and Lz (L/2, Lz/2 >= safety Rs). The Lz side
        cannot be met by growing N, so this raises at once if it fails.
    (2) ASPECT RATIO L >= aspect_min Lz, without which a large-gamma sweep
        would build a rod that never approaches bulk. Bulk-like runs need N in
        the hundreds; n_max_cap raises rather than return a worse geometry.

    Returns (N, L).
    """
    if Lz < 2 * safety * Rs:
        raise ValueError(
            f"choose_N_q2d: Lz={Lz:.4g} is below the minimum-image "
            f"safety floor 2*safety*Rs={2 * safety * Rs:.4g}. z is periodic here, so a "
            f"particle could see its own periodic z-image "
            f"within the interaction range -- this Lz is not a valid periodic box for this "
            f"Rs regardless of N. Raise Lz, lower Rs, or lower `safety` if you understand "
            f"the tradeoff.")

    K0, v, R = resolve_potential(potential, Rs)
    kF = (alpha / v) ** (1 / 3)
    n3D = _rho_periodic_at(kF, Lz)
    n_needed_safety = n3D * Lz * (2 * safety * Rs) ** 2
    n_needed_aspect = n3D * aspect_min**2 * Lz**3
    N_target = int(np.ceil(max(n_min_floor, n_needed_safety, n_needed_aspect)))

    def L_of_N(N):
        return (N / (n3D * Lz)) ** 0.5

    N, L, _ = find_valid_N_periodic(N_target, L_of_N, Lz, max_offset=max_offset)
    if N > n_max_cap:
        raise ValueError(f"choose_N_q2d: needs N={N} > n_max_cap={n_max_cap} "
                          f"for alpha={alpha:.3g}, Lz={Lz:.3g}. Raise n_max_cap (large-Lz "
                          f"bulk-convergence targets are genuinely expensive) or lower "
                          f"aspect_min if you don't need the bulk-convergence geometry "
                          f"for this call.")
    return N, L


def sr_optimize_Rbar_q2d(alpha, potential, Lz, N=None, Rs=1.0, Rbar_init=None,
                                             n_iters=15, tau=0.5, max_step_frac=0.35,
                                             n_equil_per_iter=40, n_samples_per_iter=300,
                                             anneal_after=10, tau_final_frac=0.3,
                                             seed=0, verbose=False, safety=2.0, n_min_floor=33,
                                             aspect_min=1.0, n_max_cap=800):
    """SR-optimizes the Jastrow healing length Rbar for this geometry.

    N=None auto-selects via choose_N_q2d; an explicit N builds L from the
    same confined density, so both paths give the same box.

    Returns (trajectory array, Rbar_final, N, L, final sampler)."""
    K0, v, R = resolve_potential(potential, Rs)
    kF = (alpha / v) ** (1 / 3)
    if N is None:
        N, L = choose_N_q2d(alpha, potential, Lz, Rs=Rs, safety=safety,
                                                n_min_floor=n_min_floor, aspect_min=aspect_min,
                                                n_max_cap=n_max_cap)
    else:
        n3D = _rho_periodic_at(kF, Lz)
        L = (N / (n3D * Lz)) ** 0.5

    # Rbar must heal within min(L, Lz)/2 (VMCSamplerQ2DMultibandPeriodic.
    # _check_healed); the clip keeps SR inside that window.
    Rbar_hi = min(L, Lz)
    if Rbar_hi / 2 * 0.98 <= Rs * 1.05:
        raise ValueError(
            f"sr_optimize_Rbar_q2d: no valid Jastrow healing length "
            f"exists at Lz={Lz:.4g}, Rs={Rs:.4g}. Rbar must satisfy Rs < Rbar < "
            f"min(L,Lz)/2 = {Rbar_hi / 2:.4g}, and that window is empty. This is a "
            f"geometric impossibility for periodic z, not a tuning problem: a pair "
            f"correlated out to Rbar interacts with more than one z-image once "
            f"Rbar > Lz/2. It needs Lz >~ 2.2*Rs at minimum, and choose_N's default "
            f"safety=2.0 (Lz >= 4*Rs) already guarantees it -- this can only trigger "
            f"if `safety` was lowered. Raise Lz or `safety`.")

    if Rbar_init is None:
        Rbar_init = sr_start_Rbar(kF, potential, Rs, Rbar_hi / 2)

    vmc = VMCSamplerQ2DMultibandPeriodic(N, L, Lz, Rs, Rbar_init, K0=K0, seed=seed)
    traj = [vmc.jastrow.Rbar]

    for it in range(n_iters):
        tau_it = _anneal_tau(it, n_iters, tau, anneal_after, tau_final_frac)
        # min(L, Lz), not L: _sr_newton_step clips Rbar to (1.05 Rs, 0.49 arg)
        stats = {}
        new_Rbar, g, S = _sr_newton_step(vmc, vmc.O_param, vmc.jastrow.Rbar, Rs, Rbar_hi,
                                          tau_it, max_step_frac,
                                          n_equil_per_iter, n_samples_per_iter,
                                          min_active=SR_MIN_ACTIVE if it == 0 else 0, stats=stats)
        vmc.set_Rbar(new_Rbar)
        traj.append(new_Rbar)
        if verbose:
            print(f"  iter {it:2d} (tau={tau_it:.2f}): Rbar={traj[-2]:.4f} -> {new_Rbar:.4f}  "
                  f"(g={g:+.4f}, S={S:.4f}, {stats['n_active']} informative samples)")
        if it == 0 and stats['n_active'] < SR_MIN_ACTIVE:
            break   # uninformative at the start: keep it (qmc_polarized_fermi_gas, WHEN SR RUNS)

    traj = np.array(traj)
    Rbar_final = traj[len(traj) // 2:].mean()
    return traj, Rbar_final, N, L, vmc


# ################################################################################
# SECTION 6: High-level driver functions
# ################################################################################

def _periodic_identity(alpha, potential, gamma, Lz, N, L, Rs, vmc, kF, EF, T0, Rbar_opt):
    """The identity and geometry fields every periodic record carries."""
    nz = vmc.basis.nz.tolist()
    return dict(alpha=alpha, potential=potential, N=N, Rs=Rs, Lz=Lz, kF=kF, EF=EF, L=L, T0=T0,
                eps_free=T0 / N / EF, n_bands=signed_band_count(nz), n_abs_nz=len(set(nz)),
                K_fermi=vmc.basis.K_fermi, gamma=gamma,
                gamma_K=vmc.basis.K_fermi * Lz / (2 * np.pi), Rbar_opt=Rbar_opt)


def _prepare_periodic_point(alpha, potential, gamma, N, Rs, sr_kwargs, seed, verbose, safety,
                            n_min_floor, aspect_min, n_max_cap, tau_safety, tau_max_cap, kappa,
                            pair_propagator=False, pp_tau_EF=None):
    """SR-optimize Rbar and build what a periodic DMC run needs: the sampler, the
    energy scales, the safe time step, the walker hooks and the record identity."""
    Lz, gamma = resolve_Lz(alpha, potential, None, gamma, Rs)
    _, Rbar_opt, N, L, vmc = sr_optimize_Rbar_q2d(
        alpha, potential, Lz, N=N, Rs=Rs, seed=seed, verbose=verbose, safety=safety,
        n_min_floor=n_min_floor, aspect_min=aspect_min, n_max_cap=n_max_cap, **(sr_kwargs or {}))
    vmc.set_Rbar(Rbar_opt)   # guide DMC with the recorded Rbar, not SR's last iterate
    kF = (alpha / resolve_potential(potential, Rs)[1]) ** (1 / 3)
    EF = 0.5 * kF**2
    T0 = 0.5 * np.sum(vmc.basis.ksq)

    def init_fn(vmc_, n_walkers, seed_):
        return init_walkers_q2d_periodic(vmc_, n_walkers=n_walkers, seed=seed_)

    def pop_fn(walkers, tau, E_T_init, seed_, n_eq, n_pr, n_tgt):
        return run_dmc_population_q2d_periodic(
            walkers, vmc.basis, vmc.jastrow, vmc.L, vmc.Rs, Lz, tau=tau, E_T_init=E_T_init,
            V0=vmc.V0, n_equil_gen=n_eq, n_prod_gen=n_pr, n_target=n_tgt, kappa=kappa,
            seed=seed_, verbose=verbose)

    tau_max = choose_tau(kF, Rbar_opt, Rs, safety=tau_safety, tau_max_cap=tau_max_cap)
    walk, pp = dict(init_walkers_fn=init_fn, run_population_fn=pop_fn), {}
    if pair_propagator:
        # SECTION 13 of the core: tau set by the spacing, capped so the pair
        # table fits inside half the shorter box side
        tau_pp = (PP_TAU_EF if pp_tau_EF is None else pp_tau_EF) / EF
        cap = pp_tau_cap_q2d(vmc.L, Lz, Rs)
        tau_max = min(tau_pp, cap)
        walk = pp_walk_hooks_q2d_periodic(vmc, kappa=kappa, verbose=verbose)
        pp = dict(pair_propagator=True, tau_max=tau_max, pp_tau_capped=bool(cap < tau_pp))
    return dict(vmc=vmc, N=N, EF=EF, T0=T0, tau_max=tau_max, walk=walk, pp=pp,
                identity=_periodic_identity(alpha, potential, gamma, Lz, N, L, Rs, vmc, kF, EF,
                                            T0, Rbar_opt))


def run_vmc_q2d(alpha, potential, gamma, N=None, Rs=1.0,
                                    sr_n_iters=15, sr_n_samples=300, sr_n_equil=40,
                                    prod_n_equil=500, prod_n_prod=3000,
                                    seed=0, verbose=False, safety=2.0,
                                    aspect_min=1.0, n_max_cap=800,
                                    target_rel_err=0.05, n_seeds_max=16,
                                    adaptive_effort=True, block_trust=None,
                                    sr_per_seed=False):
    """
    VMC (SR-optimized Rbar) for the periodic 3D<->quasi-2D crossover gas.

    gamma sets the confinement; Lz = 2 pi gamma/kF (resolve_Lz) is recorded.
    N=None auto-selects the geometry. Seed averaging follows the shared effort
    policy (_vmc_delta_with_effort); adaptive_effort=False reports the single
    pilot run. The main record fields:

        delta     (E - T0)/(N EF), the interaction energy to plot
        err       its error (max of seed scatter and block error, or
                  VMC_BLOCK_TRUST * the block error for a single run)
        eps       E/(N EF); eps_free = T0/(N EF), this box's free baseline
        n_bands   occupied kz levels, 2 floor(gamma) + 1 in the limit
        K_fermi   the box's own threshold, gamma_K the confinement it implies
        vmc_Z, difficulty_tier, n_seeds, ...  effort-policy diagnostics
    """
    Lz, gamma = resolve_Lz(alpha, potential, None, gamma, Rs)
    t0 = time.time()
    sr = dict(n_iters=sr_n_iters, n_samples_per_iter=sr_n_samples, n_equil_per_iter=sr_n_equil)
    geom = dict(safety=safety, aspect_min=aspect_min, n_max_cap=n_max_cap)
    traj, Rbar_opt, N, L, _ = sr_optimize_Rbar_q2d(
        alpha, potential, Lz, N=N, Rs=Rs, seed=seed, verbose=verbose, **sr, **geom)
    t_sr = time.time() - t0

    K0, v, R = resolve_potential(potential, Rs)
    kF = (alpha / v) ** (1 / 3)
    EF = 0.5 * kF**2
    vmc = VMCSamplerQ2DMultibandPeriodic(N, L, Lz, Rs, Rbar_opt, K0=K0, seed=seed + 1000)
    T0 = 0.5 * np.sum(vmc.basis.ksq)

    # extra seeds reseed the chain at fixed Rbar and geometry (sr_per_seed: see VMC_SR_SEED_OFFSET)
    Rbar_per_seed = []

    def _resample(sd):
        rb = Rbar_opt
        if sr_per_seed:
            _, rb, N_s, L_s, _ = sr_optimize_Rbar_q2d(
                alpha, potential, Lz, N=N, Rs=Rs, seed=sd + VMC_SR_SEED_OFFSET, verbose=False,
                **sr, **geom)
            assert N_s == N and np.isclose(L_s, L), "per-seed SR changed the geometry"
        Rbar_per_seed.append(float(rb))
        return VMCSamplerQ2DMultibandPeriodic(N, L, Lz, Rs, rb, K0=K0, seed=sd)

    # target_rel_err=None disables seed averaging and keeps single-seed cost; the
    # VMC_BLOCK_TRUST floor still applies.
    vinfo = _vmc_delta_with_effort(
        vmc, N, EF, T0, resample_fn=(_resample if target_rel_err is not None else None),
        adaptive_effort=adaptive_effort, n_equil=prod_n_equil, n_prod=prod_n_prod, n_blocks=25,
        seed_base=seed + 2000,
        target_rel_err=(target_rel_err if target_rel_err is not None else 0.05),
        n_seeds_max=n_seeds_max, block_trust=block_trust, verbose=verbose,
        label=_flag_label(potential=potential, alpha=alpha, gamma=round(gamma, 4), N=N))
    fields = _vmc_record_fields(vinfo)
    identity = _periodic_identity(alpha, potential, gamma, Lz, N, L, Rs, vmc, kF, EF, T0, Rbar_opt)
    return dict(identity, Rbar_traj=np.asarray(traj).tolist(), Rbar_per_seed=Rbar_per_seed,
                eps=identity['eps_free'] + fields['delta'], t_sr=t_sr,
                t_total=time.time() - t0, **fields)


def run_dmc_q2d(alpha, potential, gamma, N=None, Rs=1.0,
                                   taus=None, n_taus=3, fit_degree=1,
                                   n_walkers=100, dmc_equil_gen=100,
                                   dmc_prod_gen=250, kappa=0.5,
                                   sr_kwargs=None, seed=0, verbose=False,
                                   safety=2.0, tau_safety=0.1,
                                   tau_max_cap=0.002, vmc_n_equil=300,
                                   vmc_n_prod=1500, aspect_min=1.0,
                                   n_max_cap=800, equal_projection_time=True,
                                   block_trust=None, adaptive_effort=True,
                                   effort_overrides=None, n_min_floor=DMC_N_MIN_FLOOR,
                                   pair_propagator=False, pp_tau_EF=None,
                                   pp_proj_equil_EF=2.0, pp_proj_prod_EF=5.0):
    """tau -> 0 DMC for the periodic slab, this module's only DMC driver
    (the shared _dmc_point and effort policy). tau_max_cap defaults tighter
    than in bulk (0.002): a looser step let walkers reach the near-core region
    and blew up the error bar.

    pair_propagator=True takes the pair-product step
    (pp_walk_hooks_q2d_periodic): tau_max = pp_tau_EF/EF, capped by
    pp_tau_cap_q2d, with generation counts from pp_proj_*_EF and the core's
    pair-product calibration (PP_EFFORT, DMC_PP_BLOCK_TRUST); the record is
    tagged method='dmc_pp' and carries tau_max and pp_tau_capped.

    block_trust: None floors the error at the core's default, DMC_BLOCK_TRUST
    = 2.4 (most standard-step points here measure their own, median ~2.8,
    through the replicates) or DMC_PP_BLOCK_TRUST = 1.5 for the pair-product
    step.

    Returns run_vmc_q2d's geometry fields plus eps/delta/err for DMC (tau -> 0)
    and the VMC companion on the same trial function, the per-tau data and the
    effort fields.
    """
    t0 = time.time()
    p = _prepare_periodic_point(alpha, potential, gamma, N, Rs, sr_kwargs, seed, verbose, safety,
                                n_min_floor, aspect_min, n_max_cap, tau_safety, tau_max_cap, kappa,
                                pair_propagator=pair_propagator, pp_tau_EF=pp_tau_EF)
    ident = p['identity']
    if pair_propagator:
        dmc_equil_gen = int(np.ceil(pp_proj_equil_EF / (p['EF'] * p['tau_max'])))
        dmc_prod_gen = int(np.ceil(pp_proj_prod_EF / (p['EF'] * p['tau_max'])))
    fields = _dmc_point(
        p['vmc'], p['N'], p['EF'], p['T0'], p['tau_max'],
        _flag_label(potential=potential, alpha=alpha, gamma=round(ident['gamma'], 4), N=p['N']),
        seed=seed, fit_seed=seed + 2, taus=taus, n_taus=n_taus, fit_degree=fit_degree,
        n_walkers=n_walkers, dmc_equil_gen=dmc_equil_gen, dmc_prod_gen=dmc_prod_gen,
        kappa=kappa, equal_projection_time=equal_projection_time, block_trust=block_trust,
        adaptive_effort=adaptive_effort, effort_overrides=effort_overrides, verbose=verbose,
        vmc_kwargs=dict(n_equil=vmc_n_equil, n_prod=vmc_n_prod), pair_propagator=pair_propagator,
        **p['walk'])
    return dict(ident, **p['pp'], eps_vmc=ident['eps_free'] + fields['delta_vmc'],
                eps_dmc=ident['eps_free'] + fields['delta_dmc'], t_total=time.time() - t0,
                **fields)


def run_dmc_population_check_q2d(alpha, potential, gamma, N=None, Rs=1.0,
                                               tau=None, n_walkers_list=(50, 200),
                                               dmc_equil_gen=100,
                                               dmc_prod_gen=250, kappa=0.5,
                                               sr_kwargs=None, seed=0, verbose=False,
                                               safety=2.0, tau_safety=0.1,
                                               tau_max_cap=0.002, vmc_n_equil=300,
                                               vmc_n_prod=1500, aspect_min=1.0,
                                               n_max_cap=800):
    """Population-control check for the periodic slab (_population_check_core)."""
    t0 = time.time()
    p = _prepare_periodic_point(alpha, potential, gamma, N, Rs, sr_kwargs, seed, verbose, safety,
                                DMC_N_MIN_FLOOR, aspect_min, n_max_cap, tau_safety, tau_max_cap,
                                kappa)
    tau = p['tau_max'] if tau is None else tau
    delta_vmc, err_delta_vmc, _, _ = _vmc_delta(p['vmc'], p['N'], p['EF'], p['T0'],
                                                n_equil=vmc_n_equil, n_prod=vmc_n_prod, n_blocks=20)
    chk = _population_check_core(p['vmc'], p['N'], p['EF'], p['T0'], tau, list(n_walkers_list),
                                 dmc_equil_gen, dmc_prod_gen, kappa, seed + 2, verbose=verbose,
                                 **p['walk'])
    return dict(p['identity'], tau=tau, delta_vmc=delta_vmc, err_vmc=err_delta_vmc,
                t_total=time.time() - t0, method="dmc_popcheck", **chk)


# ################################################################################
# SECTION 7: Tidy results, and the two exploration sweeps --
#   fixed alpha, sweep gamma -- the crossover proper
#   fixed gamma, sweep alpha -- coupling dependence at fixed band structure
# ################################################################################

def records_to_dataframe_q2d(records):
    """Tidy frame for slab records of either sweep direction; every record
    carries alpha, gamma and Lz, so one schema serves both. K_fermi agrees
    with kF to about a percent."""
    return _records_to_frame(records, ("alpha", "potential", "N", "Rs", "Lz", "kF", "EF", "L", "T0",
                                       "eps_free", "n_bands", "n_abs_nz", "gamma", "gamma_K",
                                       "K_fermi", "Rbar_opt"), has_eps=True)


def _sweep_periodic(points, methods, N_vmc, N_dmc, Rs, save_path, vmc_kwargs, dmc_kwargs,
                    seed_base, verbose, skip_on_error, parallel, threads_per_worker,
                    dmc_pp_kwargs=None, point_methods=None):
    """The shared body of both sweeps: run and cache (potential, alpha, gamma)
    points. A point's seed is point_seed(seed_base, potential, alpha, gamma), so the
    same physical point draws the same random numbers whichever sweep asks for it."""
    def particles(p, kw, N):
        if N is not None:
            return N
        Lz, _ = resolve_Lz(p["alpha"], p["potential"], None, p["gamma"], Rs)
        return estimate_N(choose_N_q2d, p["alpha"], p["potential"], Lz, Rs=Rs,
                          n_min_floor=kw.get("n_min_floor", DMC_N_MIN_FLOOR))

    return _sweep_points(
        [dict(potential=pot, alpha=float(a), gamma=float(g)) for pot, a, g in points],
        {"vmc": (run_vmc_q2d, vmc_kwargs or {}, N_vmc),
         "dmc": (run_dmc_q2d, dmc_kwargs or {}, N_dmc),
         "dmc_pp": (run_dmc_q2d,
                    dict(dmc_kwargs or {}, **(dmc_pp_kwargs or {}), pair_propagator=True), N_dmc)},
        methods, save_path, n_arg="N", particles=particles, point_methods=point_methods,
        describe=lambda p: (f"{potential_label(p['potential']):6s} alpha={p['alpha']:.4g}  "
                            f"gamma={p['gamma']:.4g}"),
        quantity="eps", label_fields=("potential", "alpha", "gamma", "N"),
        to_dataframe=records_to_dataframe_q2d, common_kwargs=dict(Rs=Rs),
        seed_base=seed_base, parallel=parallel, threads_per_worker=threads_per_worker,
        skip_on_error=skip_on_error, verbose=verbose)


def sweep_gamma_q2d(gammas, alpha, potentials=("HS", "SS12", "SS24"),
                                        methods=("vmc",), N_vmc=None, N_dmc=None, Rs=1.0,
                                        save_path=os.path.join(DIR, "qmc_q2d_periodic_gamma_sweep_results.json"),
                                        vmc_kwargs=None, dmc_kwargs=None, seed_base=0,
                                        verbose=True, return_only=None, skip_on_error=True,
                                        parallel=True, threads_per_worker=1, dmc_pp_kwargs=None):
    """Fixed alpha, sweep gamma = kF*Lz/(2*pi): the 3D <-> quasi-2D crossover.

    Potentials share gamma, not Lz (Lz = 2 pi gamma/kF per point). Large gamma
    is expensive: the aspect requirement makes N grow as gamma^3. Points below
    the box-safety floor are skipped (skip_on_error). Effort settings go
    through vmc_kwargs / dmc_kwargs; parallel as in run_sweep_tasks.

    Returns the tidy frame of every record at this alpha in save_path
    (return_only filters it, never what runs)."""
    df = _sweep_periodic([(p, alpha, g) for p in potentials for g in gammas], methods,
                         N_vmc, N_dmc, Rs, save_path, vmc_kwargs, dmc_kwargs, seed_base,
                         verbose, skip_on_error, parallel, threads_per_worker,
                         dmc_pp_kwargs=dmc_pp_kwargs)
    df = _filter_values(df, "alpha", [alpha])
    return _filter_values(df, "gamma", return_only)


def sweep_alpha_q2d(alphas, gamma, potentials=("HS", "SS12", "SS24"),
                                                 methods=("vmc",), N_vmc=None, N_dmc=None, Rs=1.0,
                                                 save_path=os.path.join(DIR, "qmc_q2d_periodic_alpha_at_gamma_sweep_results.json"),
                                                 vmc_kwargs=None, dmc_kwargs=None, seed_base=0,
                                                 verbose=True, return_only=None, skip_on_error=True,
                                                 parallel=True, threads_per_worker=1,
                                                 dmc_pp_kwargs=None):
    """Fixed gamma, sweep alpha: the coupling dependence at fixed band structure.

    Lz moves with alpha so that the band occupancy stays fixed. The
    box-safety floor grows as alpha^(1/3), so a sweep can walk into it (at
    gamma = 1, HS, past alpha ~ 1.2); those points are skipped with a message.
    Otherwise as sweep_gamma_q2d; returns the records at this gamma."""
    df = _sweep_periodic([(p, a, gamma) for p in potentials for a in alphas], methods,
                         N_vmc, N_dmc, Rs, save_path, vmc_kwargs, dmc_kwargs, seed_base,
                         verbose, skip_on_error, parallel, threads_per_worker,
                         dmc_pp_kwargs=dmc_pp_kwargs)
    df = _filter_values(df, "gamma", [gamma])
    return _filter_values(df, "alpha", return_only)


def sweep_q2d_tasks(tasks, N_vmc=None, N_dmc=None, Rs=1.0,
                    save_path=os.path.join(DIR, "qmc_q2d_periodic_gamma_sweep_results.json"),
                    vmc_kwargs=None, dmc_kwargs=None, dmc_pp_kwargs=None, seed_base=0,
                    verbose=True, skip_on_error=True, parallel=True, threads_per_worker=1):
    """The periodic sweeps for an explicit task list, as ONE sweep on one
    worker pool: (potential, alpha, gamma, methods) tuples, methods a tag or a
    tuple of tags, so points can take different methods (the pair-product step
    only at weak coupling, say). A point listed twice runs the union of its
    methods. Points, seeds and records are those sweep_gamma_q2d /
    sweep_alpha_q2d give. Returns the frame of every cached record."""
    by_point = {}
    for pot, a, g, meths in tasks:
        by_point.setdefault((pot, float(a), float(g)), []).extend(
            (meths,) if isinstance(meths, str) else meths)
    return _sweep_periodic(list(by_point), (), N_vmc, N_dmc, Rs, save_path, vmc_kwargs,
                           dmc_kwargs, seed_base, verbose, skip_on_error, parallel,
                           threads_per_worker, dmc_pp_kwargs=dmc_pp_kwargs,
                           point_methods=list(by_point.values()))


def _fit_ylim_ignoring_bands(ax, pad=0.08):
    """Y-limits from the curves and data only (Line2D and the error-bar
    LineCollections), so a wide theory band clips instead of setting the
    scale (at alpha ~ 1 the gamma > 1 band is as large as the curve)."""
    from matplotlib.collections import LineCollection
    ys = []
    for ln in ax.lines:
        d = np.asarray(ln.get_ydata(), dtype=float)
        d = d[np.isfinite(d)]
        if d.size:
            ys.append(d)
    for coll in ax.collections:
        if isinstance(coll, LineCollection):
            for seg in coll.get_segments():
                d = np.asarray(seg, dtype=float)
                if d.ndim == 2 and d.shape[1] == 2:
                    d = d[:, 1][np.isfinite(d[:, 1])]
                    if d.size:
                        ys.append(d)
    if not ys:
        return
    allv = np.concatenate(ys)
    lo, hi = float(allv.min()), float(allv.max())
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        return
    m = (hi - lo) * pad
    ax.set_ylim(lo - m, hi + m)


def _add_theory_band(ax, x_fine, kF_list, Lz_list, pot, color, Rs=1.0,
                     which="mf_range", zorder=1):
    """Shade the truncation band around one theory curve
    (theory_bands_q2d_periodic). which="bmf2" also draws the single-band
    domain band, hatched and separate, wherever gamma > 1."""
    vals, sig, dom = [], [], []
    for kF, Lz in zip(kF_list, Lz_list):
        b = theory_bands_q2d_periodic(kF, Lz, pot, Rs)
        if which == "bmf2":
            vals.append(b["bmf2"]); sig.append(b["sigma_bmf2"]); dom.append(b["domain"])
        else:
            vals.append(b["mf_range"]); sig.append(b["sigma_mf_range"]); dom.append(0.0)
    vals, sig, dom = np.asarray(vals), np.asarray(sig), np.asarray(dom)
    ax.fill_between(x_fine, vals - sig, vals + sig, color=color, alpha=0.12,
                    lw=0, zorder=zorder)
    if which == "bmf2" and np.any(dom > 0):
        ax.fill_between(x_fine, vals - dom, vals + dom, where=(dom > 0),
                        facecolor="none", edgecolor=color, hatch="//",
                        lw=0.0, alpha=0.22, zorder=zorder)


def _add_bmf2_curve(ax, x_fine, kF_list, Lz_list, pot, color, Rs=1.0, zorder=4,
                    band=True):
    """Overlay eps_bmf2_q2d_periodic across the whole plotted range, outside
    its single-band domain too. kF_list and Lz_list give the geometry at each
    x (along an alpha sweep both move)."""
    y = [eps_bmf2_q2d_periodic(kF, Lz, pot, Rs)
         for kF, Lz in zip(kF_list, Lz_list)]
    ax.plot(x_fine, y, '--', color=color, lw=1.5,
            label=f'{potential_label(pot)} periodic full 2nd-order BMF', zorder=zorder)
    if band:
        _add_theory_band(ax, x_fine, kF_list, Lz_list, pot, color, Rs,
                         which="bmf2", zorder=zorder - 3)


# ################################################################################
# SECTION: gamma-parametrized sweep/plot drivers (periodic geometry)
# ################################################################################


def _plot_q2d_sweep(results, sweep, fixed, potentials, Rs, save_path, show, select,
                    show_bulk_reference, annotate_n_bands, methods, theory_bands=True,
                    xscale=None, alpha_max=None, xlim=None, ylim=None, title="auto", ax=None):
    """Delta against `sweep` ("gamma" at fixed alpha, or "alpha" at fixed
    gamma), with the confined theory curves (eps_mf_range_q2d,
    eps_bmf2_q2d_periodic and their bands) evaluated point by point.
    xlim = (lo, hi) sets the axis and the curves' range; given an `ax`, the
    panel is drawn there and saving and showing are left to the caller."""
    import matplotlib.pyplot as plt

    other = "alpha" if sweep == "gamma" else "gamma"
    methods = _resolve_methods(methods, "methods=...")
    df = _concat_results(results, records_to_dataframe_q2d,
                         dedupe_on=("alpha", "potential", "Lz", "method", "N"))
    df = _filter_values(df, other, [fixed])
    df = _filter_values(df, sweep, select)
    if xlim is not None and not df.empty:
        df = df[(df[sweep] >= xlim[0]) & (df[sweep] <= xlim[1])]
    xs = df[sweep].tolist()
    if not xs:
        raise ValueError(f"_plot_q2d_sweep: no rows at {other}={fixed}")
    if xlim is not None:
        x_fine = np.linspace(max(1e-3, xlim[0]), xlim[1], 300)
    elif sweep == "gamma":
        x_fine = np.linspace(max(1e-3, min(xs) * 0.7), max(xs) * 1.15, 300)
    else:
        x_fine = np.linspace(max(1e-3, min(xs) * 0.5), alpha_max or max(xs) * 1.1, 300)
    alpha_fine = x_fine if sweep == "alpha" else np.full_like(x_fine, fixed)
    gamma_fine = x_fine if sweep == "gamma" else np.full_like(x_fine, fixed)

    own_figure = ax is None
    if own_figure:
        fig, ax = plt.subplots(figsize=(7.5, 5.6))
    else:
        fig = ax.figure
    for i, pot in enumerate(potentials):
        color, marker, _ = potential_style(pot, i)
        name = potential_label(pot)

        if show_bulk_reference:
            if sweep == "gamma":
                ax.axhline(delta_bmf(fixed, pot, Rs), ls='-', color=color, lw=1.3, alpha=0.7,
                           label=f'{name} bulk BMF (Eq. 6)', zorder=2)
            else:
                ax.plot(x_fine, [delta_bmf(a, pot, Rs) for a in x_fine], '-', color=color, lw=1.3,
                        alpha=0.7, label=f'{name} bulk BMF (Eq. 6)', zorder=2)
            kF_fine = (alpha_fine / resolve_potential(pot, Rs)[1]) ** (1 / 3)
            Lz_fine = 2 * np.pi * gamma_fine / kF_fine
            ax.plot(x_fine, [eps_mf_range_q2d(kF, Lz, pot, Rs) for kF, Lz in zip(kF_fine, Lz_fine)],
                    ':', color=color, lw=1.6, label=f'{name} confined + MF/range correction',
                    zorder=3)
            if theory_bands:
                _add_theory_band(ax, x_fine, kF_fine, Lz_fine, pot, color, Rs,
                                 which="mf_range", zorder=1)
            _add_bmf2_curve(ax, x_fine, kF_fine, Lz_fine, pot, color, Rs, band=theory_bands)

        drawn = _plot_own_methods(ax, df, df["potential"] == pot, sweep, "delta", color, marker,
                                  methods, ms=7.0, label_fmt=f'{name} {{method}}')
        if annotate_n_bands:
            seen = set()                 # one label per (x, n_bands)
            for pts in drawn.values():
                for _, row in pts.iterrows():
                    key = (row[sweep], int(row['n_bands']))
                    if key not in seen:
                        seen.add(key)
                        ax.annotate(f"{int(row['n_bands'])}", (row[sweep], row['delta']),
                                    textcoords="offset points", xytext=(0, 7), fontsize=7,
                                    color=color, ha='center')

    if xscale:
        ax.set_xscale(xscale)
    ax.set_ylabel(r'$\Delta = (E - T_0)/(N E_F)$', fontsize=12)
    if sweep == "gamma":
        ax.set_xlabel(r'$\gamma = k_F L_z / (2\pi)$', fontsize=12)
        if title == "auto":
            title = ('Quasi-2D crossover gas (periodic z): equation of state vs. confinement\n'
                     fr'(fixed $\alpha$={fixed:.3g}; point labels = occupied $k_z$ levels)')
    else:
        ax.set_xlabel(r'$\alpha = k_F^3 v$', fontsize=12)
        if title == "auto":
            title = ('Quasi-2D crossover gas (periodic z): equation of state vs. interaction\n'
                     fr'(fixed confinement $\gamma$={fixed:.3g}, so $L_z$ moves with $\alpha$; '
                     fr'point labels = occupied $k_z$ levels)')
    if title:
        ax.set_title(title, fontsize=10.5)
    _fit_ylim_ignoring_bands(ax)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.legend(fontsize=8, loc='best' if sweep == "gamma" else 'upper left', ncol=2)
    ax.grid(alpha=0.25)
    if own_figure:
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150)
        if show:
            plt.show()
    return fig


def plot_gamma_q2d(results, alpha, potentials=("HS", "SS12", "SS24"),
                                             Rs=1.0,
                                             save_path=None,
                                             show=True, select_gammas=None,
                                             show_bulk_reference=True, annotate_n_bands=True,
                                             xscale='linear', methods=OWN_METHODS,
                                             theory_bands=True, xlim=None, ylim=None,
                                             title="auto", ax=None):
    """E/(N*EF) vs gamma at fixed alpha -- companion to sweep_gamma_q2d.
    show_bulk_reference=False drops every curve; ax draws into a given panel."""
    return _plot_q2d_sweep(results, "gamma", alpha, potentials, Rs, save_path, show,
                           select_gammas, show_bulk_reference, annotate_n_bands, methods,
                           theory_bands=theory_bands, xscale=xscale, xlim=xlim, ylim=ylim,
                           title=title, ax=ax)


def plot_alpha_q2d(results, gamma,
                                                      potentials=("HS", "SS12", "SS24"),
                                                      Rs=1.0,
                                                      save_path=None,
                                                      alpha_max=None, show=True,
                                                      select_alphas=None,
                                                      show_bulk_reference=True,
                                                      annotate_n_bands=True,
                                                      methods=OWN_METHODS,
                                                      theory_bands=True, xscale=None, xlim=None,
                                                      ylim=None, title="auto", ax=None):
    """E/(N*EF) vs alpha at fixed gamma -- companion to sweep_alpha_q2d. As
    plot_gamma_q2d; alpha_max is the upper end when xlim is not given."""
    return _plot_q2d_sweep(results, "alpha", gamma, potentials, Rs, save_path, show,
                           select_alphas, show_bulk_reference, annotate_n_bands, methods,
                           theory_bands=theory_bands, alpha_max=alpha_max, xscale=xscale,
                           xlim=xlim, ylim=ylim, title=title, ax=ax)


def sweep_and_plot_q2d(alphas, gammas, potentials=("HS",), methods=("vmc", "dmc_pp"), x="auto",
                       save_path=None, N_vmc=None, N_dmc=None, vmc_kwargs=None, dmc_kwargs=None,
                       dmc_pp_kwargs=None, parallel=True, seed_base=0, verbose=True, plot=True,
                       plot_path=None, show=True, title="auto", xlim=None, ylim=None, theory=True,
                       theory_bands=True, annotate_n_bands=True, xscale="linear", Rs=1.0,
                       **sweep_kwargs):
    """The general driver of the periodic slab (see THE GENERAL DRIVERS in
    qmc_polarized_fermi_gas), for both directions: gamma sweeps at fixed alpha
    and alpha sweeps at fixed gamma. x names the axis, 'gamma' or 'alpha', and
    each value of the other coupling is held fixed in a panel of its own;
    x='auto' takes as the axis whichever of alphas / gammas is a list while
    the other is a single value.

    potentials  as in the polarized gas: 'HS', 'SS12', 'SS24', any 'SS<n>'
                (v = Rs^3/n) or a bare K0.
    methods     tags for every point, or a plan {method: values on the x axis};
                the pair-product step by default, ('vmc', 'dmc') for the
                standard one.
    Every (potential, alpha, gamma, method) runs as one sweep on one worker pool
    (sweep_q2d_tasks). Each panel draws Delta against the bulk BMF, the
    confined MF + range curve and the single-band second order with its
    truncation band (plot_gamma_q2d / plot_alpha_q2d), each evaluated point by
    point; theory=False drops the curves, theory_bands=False only the bands.

    Cached in save_path, by default MC_q2d_gamma_sweep.json (x='gamma') or
    MC_q2d_alpha_sweep.json (x='alpha') beside this module, so points already
    there are reused. plot_path=None shows without saving. sweep_kwargs go to
    sweep_q2d_tasks (threads_per_worker, skip_on_error). Returns the frame of
    the requested points."""
    import matplotlib.pyplot as plt

    a_list, g_list = np.ndim(alphas) > 0, np.ndim(gammas) > 0
    if x == "auto":
        if a_list == g_list:
            raise ValueError("sweep_and_plot_q2d: give one of alphas / gammas as a single value "
                             "(held fixed) and the other as a list (the x axis), or name the "
                             "axis with x='gamma' or x='alpha'")
        x = "gamma" if g_list else "alpha"
    if x not in ("gamma", "alpha"):
        raise ValueError(f"sweep_and_plot_q2d: x must be 'gamma', 'alpha' or 'auto', got {x!r}")
    alphas = [float(a) for a in np.atleast_1d(alphas)]
    gammas = [float(g) for g in np.atleast_1d(gammas)]
    grid, fixed_values = (gammas, alphas) if x == "gamma" else (alphas, gammas)
    all_methods, methods_at = _method_plan(methods, "sweep_and_plot_q2d(methods=...)")
    tasks = [(pot, f, v, methods_at(v)) if x == "gamma" else (pot, v, f, methods_at(v))
             for pot in potentials for f in fixed_values for v in grid]
    tasks = [t for t in tasks if t[-1]]
    if save_path is None:
        save_path = os.path.join(DIR, "MC_q2d_gamma_sweep.json" if x == "gamma"
                                 else "MC_q2d_alpha_sweep.json")
    df = sweep_q2d_tasks(tasks, N_vmc=N_vmc, N_dmc=N_dmc, Rs=Rs, save_path=save_path,
                         vmc_kwargs=vmc_kwargs, dmc_kwargs=dmc_kwargs, dmc_pp_kwargs=dmc_pp_kwargs,
                         seed_base=seed_base, verbose=verbose, parallel=parallel, **sweep_kwargs)
    df = _rows_requested(df, tasks, ("potential", "alpha", "gamma"))
    if not plot:
        return df

    other = "alpha" if x == "gamma" else "gamma"
    panel = dict(potentials=potentials, Rs=Rs, show=False, methods=all_methods,
                 show_bulk_reference=theory, annotate_n_bands=annotate_n_bands, xscale=xscale,
                 theory_bands=theory_bands, xlim=xlim, ylim=ylim)
    plot_fn = plot_gamma_q2d if x == "gamma" else plot_alpha_q2d
    select = dict(select_gammas=grid) if x == "gamma" else dict(select_alphas=grid)
    if len(fixed_values) == 1:
        plot_fn(df, fixed_values[0], save_path=plot_path, title=title, **select,
                **dict(panel, show=show))
        return df
    # one panel per fixed value: Delta scales with alpha, so they do not share an axis
    ncols = min(3, len(fixed_values))
    nrows = -(-len(fixed_values) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.4 * ncols, 5.0 * nrows), squeeze=False)
    sym = r"\alpha" if other == "alpha" else r"\gamma"
    for ax, f in zip(axes.flat, fixed_values):
        try:
            plot_fn(df, f, save_path=None, title=fr"${sym}$ = {f:.3g}", ax=ax, **select, **panel)
        except ValueError:          # every point of this panel was skipped
            ax.text(0.5, 0.5, fr"no points at ${sym}$ = {f:.3g}", ha="center",
                    transform=ax.transAxes)
    for ax in list(axes.flat)[len(fixed_values):]:
        ax.set_visible(False)
    if title == "auto":
        title = ("Periodic slab: equation of state vs. confinement" if x == "gamma"
                 else "Periodic slab: equation of state vs. interaction at fixed confinement")
    if title:
        fig.suptitle(f"{title}  (point labels = occupied $k_z$ levels)", fontsize=11)
    fig.tight_layout()
    if plot_path:
        fig.savefig(plot_path, dpi=150)
    if show:
        plt.show()
    return df


# ################################################################################
# SECTION 8: The slab's own results -- thin wrappers of sweep_and_plot_q2d at the
# production settings (the run_* defaults), each printing its DMC points
# against the closed-form curves. There is no published slab data to
# reproduce; these are this code's reference results.
# ################################################################################

def _q2d_ratio_table(df, gamma_max=None, clock=False, multiband=False, fixed="alpha"):
    """Each DMC point against the single-band second order
    (eps_bmf2_q2d_periodic) at its own kF and Lz; clock adds eta kF/kp =
    sqrt(pi) gamma, the lattice-clock reading of gamma. multiband=True
    compares points past the single-band domain (gamma > 1) with the mean field
    + range (eps_mf_range_q2d) instead, and names each row's curve. Rows are
    grouped by the `fixed` coupling, a panel's worth at a time."""
    d = df[df["method"].isin(DMC_METHODS)] if not df.empty else df
    if gamma_max is not None and not d.empty:
        d = d[d["gamma"] < gamma_max]
    if d.empty:
        print("  no DMC points to compare")
        return
    print(f"  {'potential':>9} {'alpha':>7} {'gamma':>6} {'method':>6} {'N':>4} "
          f"{'Delta':>17} {'theory' if multiband else 'BMF2':>9} {'ratio':>7} {'pull':>6}"
          + ("  eta kF/kp" if clock else "") + ("  curve" if multiband else ""))
    ratios = {}
    swept = "gamma" if fixed == "alpha" else "alpha"
    for _, r in d.sort_values(["potential", fixed, swept, "method"]).iterrows():
        single = not multiband or r["gamma"] <= 1 + 1e-9
        curve = "BMF2" if single else "MF+R"
        theory = (eps_bmf2_q2d_periodic if single else eps_mf_range_q2d)(
            r["kF"], r["Lz"], r["potential"], r["Rs"])
        ratios.setdefault(curve, []).append(r["delta"] / theory)
        print(f"  {potential_label(r['potential']):>9} {r['alpha']:7.4g} {r['gamma']:6.3f} "
              f"{r['method']:>6} {int(r['N']):4d} {r['delta']:9.5f}({r['err'] * 1e5:5.0f}) "
              f"{theory:9.5f} {ratios[curve][-1]:7.3f} {(r['delta'] - theory) / r['err']:+6.1f}"
              + (f"  {np.sqrt(np.pi) * r['gamma']:9.3f}" if clock else "")
              + (f"  {curve}" if multiband else ""))
    names = {"BMF2": "the single-band second order", "MF+R": "the mean field + range"}
    for curve, rs in ratios.items():
        rs = np.array(rs)
        print(f"  {np.sum(rs > 1)} of {len(rs)} above {names[curve]}, "
              f"median ratio {np.median(rs):.3f}")


def crossover_q2d(alphas=(0.01, 0.05, .1), gammas=tuple(np.linspace(0.4, 1.0, 10)),
                  potentials=("HS",), methods=("vmc", "dmc_pp"),
                  save_path=os.path.join(DIR, "MC_q2d_gamma_sweep.json"),
                  plot_path=None, show=True, **kwargs):
    """The 3D -> quasi-2D crossover: gamma sweeps at fixed alpha, one panel per
    alpha, against the single-band second order (Eq. q2d-bmf2) and the
    multiband MF + range curve. Below gamma = 1 the standard step's points sat
    mostly above the second order (25 of 34, median ratio 1.10 in the
    summary), under-projected; the pair-product step agrees with it (median
    ratio 1.01 at alpha = 0.01 and 0.05). The table printed here gives each DMC
    point's ratio and pull. The defaults are the grid the existing
    MC_q2d_gamma_sweep.json holds, so only what is missing runs. kwargs go to
    sweep_and_plot_q2d. Returns its frame."""
    import matplotlib.pyplot as plt
    df = sweep_and_plot_q2d(list(alphas), list(gammas), potentials=potentials, methods=methods,
                            x="gamma", save_path=save_path, plot_path=plot_path, show=False,
                            **kwargs)
    print("crossover_q2d: Delta against the single-band second order, gamma < 1")
    _q2d_ratio_table(df, gamma_max=1.0)
    if show:
        plt.show()
    return df


def coupling_q2d(gammas=(1.0, 3.0), alphas=tuple(np.geomspace(0.01, 1.0, 10)),
                 potentials=("HS",), methods=("vmc", "dmc_pp"),
                 save_path=os.path.join(DIR, "MC_q2d_alpha_sweep.json"),
                 plot_path=None, show=True, **kwargs):
    """The coupling dependence at fixed confinement: alpha sweeps at fixed
    gamma, one panel per gamma, against the same curves as crossover_q2d. The
    table printed here gives each DMC point's ratio and pull against the curve
    that holds for its box: the single-band second order (Eq. q2d-bmf2) at
    gamma <= 1, the mean field + range above it. The latter lacks the rest of
    the alpha^2 term, which is positive, so the data rise above it as alpha
    grows. kwargs go to sweep_and_plot_q2d. Returns its frame."""
    import matplotlib.pyplot as plt
    df = sweep_and_plot_q2d(list(alphas), list(gammas), potentials=potentials, methods=methods,
                            x="alpha", save_path=save_path, plot_path=plot_path, show=False,
                            **kwargs)
    print("coupling_q2d: Delta against the single-band second order (gamma <= 1) "
          "or the mean field + range (gamma > 1)")
    _q2d_ratio_table(df, multiband=True, fixed="gamma")
    if show:
        plt.show()
    return df


Q2D_CLOCK_GAMMA_MAX = 1 / np.sqrt(np.pi)    # the lattice pancake is single-band below this


def clock_window_q2d(alpha=0.1, gammas=tuple(np.linspace(0.43, 0.56, 7)), potentials=("HS",),
                     methods=("vmc", "dmc_pp"),
                     save_path=os.path.join(DIR, "MC_q2d_gamma_sweep.json"),
                     plot_path=None, show=True, **kwargs):
    """The lattice-clock window: a pancake of Lamb-Dicke parameter eta probed
    at kp has the slab's O(alpha) energy at gamma = (eta/sqrt(pi)) kF/kp and is
    single-band for gamma < 1/sqrt(pi) = 0.564. With the default box safety
    only HS fits at alpha = 0.1 (gamma >= 0.426); a sweep of gamma there, against
    the single-band second order, which models the pancake to the size of its
    second-order terms. Prints each DMC point's ratio to it (1.02-1.30 in the
    summary, standard step) and eta kF/kp. kwargs go to sweep_and_plot_q2d. Returns its
    frame."""
    import matplotlib.pyplot as plt
    df = sweep_and_plot_q2d(alpha, list(gammas), potentials=potentials, methods=methods,
                            x="gamma", save_path=save_path, plot_path=plot_path, show=False,
                            **kwargs)
    print(f"clock_window_q2d: alpha = {alpha:g}, single band below gamma = {Q2D_CLOCK_GAMMA_MAX:.3f}")
    _q2d_ratio_table(df, clock=True)
    if show:
        plt.show()
    return df


def main():
    """Demo of the two exploration sweeps: (A) fixed alpha, sweep gamma -- the
    crossover; (B) fixed gamma, sweep alpha at fixed band structure.

    The gamma sweep must clear gamma >= safety*Rs*kF/pi, which at alpha=0.01 is
    only 0.198 but grows as alpha^(1/3). Points below the floor are skipped with
    an explanatory message rather than aborting the sweep, so a short result
    table here means a skip, not a failure.
    """
    #sweep_gamma_path = os.path.join(DIR, "MC_q2d_gamma_sweep.json")
    #sweep_alpha_path = os.path.join(DIR, "MC_q2d_alpha_sweep.json")

    #alphas = np.geomspace(0.01, 1.0, 10)
    #gamma_fixed = 3 #3
    #df_alpha_at_gamma = sweep_alpha_q2d(alphas, gamma_fixed, potentials=("HS",), methods=('vmc', 'dmc'),save_path=sweep_alpha_path, return_only=alphas)
    #print(df_alpha_at_gamma)

    #alpha_fixed = 0.05 #0.01, 0.05, 0.1
    #gammas = np.linspace(0.4, 1.0, 10) # np.linspace(0.4, 3.0, 16)
    #df_gamma = sweep_gamma_q2d(gammas, alpha_fixed, potentials=("HS",),methods=('vmc', 'dmc', 'dmc_pp'), save_path=sweep_gamma_path,return_only=gammas)
    #print(df_gamma)

    #plot_alpha_q2d(df_alpha_at_gamma, gamma_fixed,potentials=("HS",), select_alphas=alphas)

    #plot_gamma_q2d(df_gamma, alpha_fixed, potentials=("HS",),methods=('vmc','dmc','dmc_pp'))

    crossover_q2d()
    coupling_q2d()


    return


if __name__ == "__main__":
    main()
