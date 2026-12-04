"""The two-component gas with an attractive opposite-spin interaction, after
Gezerlis & Carlson [GC08, GC10], with the Jastrow-BCS trial wavefunction
[C03, C04, GC10 Eq. 25]:
    Psi_T = prod f(r_ij') [prod f_P(r_ij) prod f_P(r_i'j')] det[phi(r_i - r_j')],
phi = beta_tilde(r) + sum_{I <= I_C} alpha_I sum_{|n|^2 = I} exp(i k_n.r). The
Jastrows (LOCV, nodeless) leave the nodes to phi, whose parameters SR
optimizes on the energy by the natural gradient, as [FGG12].
  [C03]   Carlson, Chang, Pandharipande, Schmidt, PRL 91, 050401 (2003)
  [C04]   Chang, Carlson, Pandharipande, Schmidt, PRA 70, 043602 (2004)
  [GC08]  Gezerlis, Carlson, PRC 77, 032801(R) (2008)
  [GC10]  Gezerlis, Carlson, PRC 81, 025803 (2010)
  [FGG12] Forbes, Gandolfi, Gezerlis, PRA 86, 053603 (2012)

UNITS. kF = (3 pi^2 n)^(1/3) = 1 with n the total density, EF = 1/2,
N = 2 N_up. kF*a is signed (negative on the BCS side; np.inf is unitarity).

TWO ENERGY CONVENTIONS, both recorded:
  E_over_EFG = E / (N 3/5 EF), the ratio to the thermodynamic free gas that
               [C03, C04, GC08, GC10, FGG12] quote; compare with them in this.
  eps        = 3/5 + (E - T0)/(N EF), shell-corrected. The two differ by
               T0/(N 3/5 EF) - 1 (-0.005 at N_up = 33). The shell correction
               suits a normal Fermi liquid and over-corrects a paired gas.

THE MODELS (bcs_potential):
  'neutron'   Poschl-Teller with a = -18.5 fm, r_e = 2.7 fm [GC10]: matches
              a and r_e only, not [GC10]'s neutron Hamiltonian (AV18, with a
              core and no 1S0 force in odd L).
  'cold-atom' range fixed against the spacing, mu r0 = 24 [GC08] (12 in [C03, C04]).
  kF_re=...   any fixed kF*r_e ('fixed-re').
  'av18-1s0'  [GC10]'s s-wave series: AV18 1S0 nn between opposite spins, its
              odd-L part removed to first order, no same-spin interaction.
  'av4p-av18s' [GC10]'s AV4 series: the same AV18 1S0 between opposite spins,
              and AV4''s triplet v_P between equal spins (in the propagator)
              and in the odd-L part of opposite-spin pairs (to first order).
The Argonne models are labelled by kF*a with a = -18.5 fm, as [GC10] does
(AV18's 1S0 has -18.487 fm). The standard step must resolve the potential
range (the 0.5 fm core for Argonne), so the low-density points are where the
pair-product step ('dmc_pp') pays.

THE ODD-WAVE CORRECTION. For two neutrons an opposite-spin pair's spatially
odd component is its S = 1, M_S = 0 part, where the 1S0 potential does not
act. [GC08, GC10] propagate with a potential acting in every partial wave and
correct to first order with sum_ij' w(r_ij') (P^M_ij' - 1), P^M the exchange
of the two positions (bcs_odd_wave_weight): its local value needs the exchange
ratio Psi_T(P R)/Psi_T(R) (qmc.observables), and the DMC estimate is the
extrapolated 2 mixed - VMC [GC10 Eq. 24].

WHAT [GC10] LEAVES OPEN. Which potential acts where is clear from its text;
how its first-order correction was evaluated is not (it does not say which
estimate -- mixed, variational or extrapolated -- it used; this code uses the
extrapolated one). The s-wave series reproduces [GC10] with this correction,
but at kF a = -10 [GC10]'s AV4 - s-wave shift (+0.040) is 2.5-3 times ours
(+0.013 to +0.016 across the three estimates) and the leading-order p-wave
estimate (+0.013, pwave_energy_leading_order), and the whole AV4 series lies
0.005-0.016 below [GC10]. So its AV4 treatment differs from this one in a way
the paper does not state.
"""

import time

import numpy as np

from qmc.analysis import sr_tail_trend
from qmc.geometry import PeriodicBox
from qmc.methods.pair_product import PP_NODE, PP_TAU_EF
from qmc.methods.sr import SR
from qmc.methods.vmc import VMC
from qmc.observables import exchange_sum, vmc_estimate
from qmc.orbitals import RealPlaneWaves, closed_shell_kvectors
from qmc.pairfunctions import LOCVJastrow
from qmc.pairing import BCSPairingFunction, pairing_shells_cubic
from qmc.points import SR_CHAINS, dmc_point, vmc_point
from qmc.potentials import ArgonnePotential, PoschlTellerPotential
from qmc.records import _flag_label
from qmc.system import Composition, System
from qmc.theory.bcs import bcs_leggett_contact
from qmc.wavefunctions import BCSDeterminant, Jastrow, Trial


GC10_NEUTRON_A_FM = -18.5   # n-n 1S0 scattering length [GC10]
GC10_NEUTRON_RE_FM = 2.7    # and effective range


def _r0_over_kF_inverse():
    """r0 * kF for the balanced convention: 4 pi r0^3 n / 3 = 1, n = kF^3/(3 pi^2)."""
    return (9 * np.pi / 4) ** (1 / 3)


def bcs_potential(kFa, model="neutron", mu_r0=24.0, kF_re=None, kF=1.0):
    """The Poschl-Teller potential for one point, in units of kF (the models: the module docstring).
    kF_re, if given, overrides `model` (the 'fixed-re' family)."""
    a = kFa / kF
    if model == "fixed-re" and kF_re is None:
        raise ValueError("bcs_potential: model 'fixed-re' needs kF_re")
    if kF_re is not None:
        if np.isinf(a):
            # unitarity: v0 = 1 and r_e = 2/mu exactly
            return PoschlTellerPotential.unitary(2.0 / (kF_re / kF))
        return PoschlTellerPotential.from_a_and_re(a, kF_re / kF)
    if model == "neutron":
        if not kFa < 0 or np.isinf(kFa):
            raise ValueError("bcs_potential: the neutron model needs a finite kF*a < 0")
        P_fm = PoschlTellerPotential.from_a_and_re(GC10_NEUTRON_A_FM, GC10_NEUTRON_RE_FM)
        kF_fm = kFa / GC10_NEUTRON_A_FM          # kF in fm^-1 at this density
        return PoschlTellerPotential(P_fm.v0, P_fm.mu / kF_fm * kF)
    if model == "cold-atom":
        mu = mu_r0 / (_r0_over_kF_inverse() / kF)
        return PoschlTellerPotential.from_scattering_length(a, mu)
    if model in ARGONNE_MODELS:
        return ArgonnePotential(ARGONNE_MODELS[model][0], length_fm=_argonne_length_fm(kFa, kF))
    raise ValueError(f"bcs_potential: unknown model {model!r} (use 'neutron', 'cold-atom', "
                     f"'av18-1s0', 'av4p-av18s' or kF_re=)")


# model -> (opposite-spin channel, same-spin channel or None)
ARGONNE_MODELS = {"av18-1s0": ("av18_1s0", None), "av4p-av18s": ("av18_1s0", "av4_triplet")}
ODD_WAVE_R_CUT_FM = 6.0     # pairs farther apart carry no correction worth computing


def _argonne_length_fm(kFa, kF=1.0):
    """The code's unit of length in fm for an Argonne point: 1/kF, with kF from
    the [GC10] label kF*a and a = -18.5 fm."""
    if not kFa < 0 or np.isinf(kFa):
        raise ValueError("Argonne models need a finite kF*a < 0 (the label uses a = -18.5 fm)")
    return kF / (kFa / GC10_NEUTRON_A_FM)


def bcs_same_spin_potential(kFa, model, pot_ud, kF=1.0):
    """The same-spin potential of a model: AV4''s triplet for 'av4p-av18s',
    none for 'av18-1s0', and otherwise the opposite-spin well itself (the
    'with intra' configuration)."""
    if model in ARGONNE_MODELS:
        ch = ARGONNE_MODELS[model][1]
        return None if ch is None else ArgonnePotential(ch, length_fm=_argonne_length_fm(kFa, kF))
    return pot_ud


def bcs_odd_wave_weight(model, pot_ud, pot_ss):
    """w(r) of the first-order correction sum_ij' w(r_ij') (P^M - 1) for the
    Argonne models (qmc.potentials), None otherwise:
        'av18-1s0':   w = v_S/2          (the 1S0 potential removed from odd L),
        'av4p-av18s': w = (v_S - v_P)/2  (odd L gets the triplet instead),
    with v_S AV18's 1S0 and v_P AV4''s triplet."""
    if model == "av18-1s0":
        return lambda r: 0.5 * pot_ud(r)
    if model == "av4p-av18s":
        return lambda r: 0.5 * (pot_ud(r) - pot_ss(r))
    return None


def bcs_opposite_spin_odd_potential(model, pot_ud, pot_ss):
    """The potential the odd-L (S = 1, M_S = 0) part of an opposite-spin pair
    feels, as bcs_odd_wave_weight leaves it: none for 'av18-1s0' (removed from
    odd L), the AV4' triplet pot_ss for 'av4p-av18s', and the up-down
    potential itself for the Poschl-Teller models, which act in every partial
    wave. Its p-wave volume is the dilute expansion's v_opp."""
    if model == "av18-1s0":
        return None
    if model == "av4p-av18s":
        return pot_ss
    return pot_ud


def _check_bcs_channels(model, include_same_species):
    """The equal-spin settings the Argonne models are defined with."""
    if model == "av4p-av18s" and not include_same_species:
        raise ValueError(f"model {model!r} acts between equal spins: pass include_same_species=True")
    if model == "av18-1s0" and include_same_species:
        raise ValueError("model 'av18-1s0' has no same-spin interaction ([GC08]): "
                         "include_same_species must be False")


def pwave_energy_leading_order(kFa, model="av4p-av18s", n_q=20):
    """Leading-order p-wave energy of an Argonne model's triplet in the balanced
    gas, E/E_FG: the on-shell T-matrix averaged over the Fermi sea, with the
    channel's actual phase shift. Per species (kF = 1, hbar = m = 1)
        E_int/N = -(2/pi) int_0^1 P(q) tan(delta_1(q)) / q dq,
        P(q) = 24 q^2 (1 - 3q/2 + q^3/2),   q = |k1 - k2|/2,
    which is (2/pi) kF^3 v for tan delta_1 = -v q^3, the 2 v_same of
    eps_dilute_ere; 'ms0' is the M_S = 0 third (v_opp). For the AV4' triplet
    the volume form overstates it ~2.5x at kF a = -10, where its core and
    attraction nearly cancel."""
    pot = bcs_potential(kFa, model=model)
    pot_ss = bcs_same_spin_potential(kFa, model, pot)
    if pot_ss is None or not hasattr(pot_ss, "pwave_phase_shift"):
        raise ValueError(f"model {model!r} has no Argonne same-spin channel")
    x, wq = np.polynomial.legendre.leggauss(n_q)
    q, wq = 0.5 * (x + 1.0), 0.5 * wq
    t = np.array([np.tan(pot_ss.pwave_phase_shift(qi)) for qi in q])
    P = 24 * q**2 * (1 - 1.5 * q + 0.5 * q**3)
    same = -(2 / np.pi) * np.sum(wq * P * t / q) / 0.3
    v = pot_ss.pwave_scattering_volume()
    return dict(kFa=kFa, model=model, kF3_vp=v, same_spin=float(same), ms0=0.5 * float(same),
                total=1.5 * float(same), same_spin_volume=2 * v / np.pi, ms0_volume=v / np.pi)


def _n_filled_shells(N_up, L):
    """How many distinct |n|^2 shells a closed-shell N_up fills."""
    return len({sum(c * c for c in n) for n in closed_shell_kvectors(N_up)})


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


def bcs_initial_pairing(kFa, N_up, L, n_shells_above=5, kF=1.0, beta_amp=None, b=None):
    """Starting BCSPairingFunction for SR.

    alpha_I: continuum BCS-Leggett v/u at each shell (bcs_initial_alphas), the
    BCS pairing function of [GC10] Eq. 26 truncated to the shells kept --
    n_filled + n_shells_above of them, ten at N_up = 33 as in [FGG12].
    beta_amp, b: [C04] Table I has beta_tilde dominant at strong coupling (alphas
    ~0.1-0.3 against beta(0) = 1) with b ~ 0.44/r0, and no beta at kF*a = -1.
    Defaults follow that: beta_amp = 0 for -1 <= kF*a < 0, 1 otherwise, b = 0.44/r0
    (on the BEC side at least 1/a, the molecule's inverse size).
    """
    n_shells = _n_filled_shells(N_up, L) + n_shells_above
    kv, sh, mult, I = pairing_shells_cubic(L, n_shells)
    inv = 0.0 if np.isinf(kFa) else 1.0 / kFa
    alphas = bcs_initial_alphas(2 * np.pi / L * np.sqrt(I), kF, inv)
    if beta_amp is None:
        # weak coupling is -1 <= kF*a < 0 only: on the BEC side a small
        # positive kF*a is the STRONGLY bound end
        beta_amp = 0.0 if -1.0 <= kFa < 0 else 1.0
    if b is None:
        b = 0.44 / (_r0_over_kF_inverse() / kF)
        if 0 < kFa < np.inf:
            # BEC side: the pair is a molecule of size ~a, so start beta's
            # decay there rather than at the unitary 0.44/r0
            b = max(b, kF / kFa)
    return BCSPairingFunction(kv, sh, mult, alphas, beta_amp, b, L / 2)


def choose_tau_bcs(kF, potential, safety=0.3, tau_max_cap=0.01):
    """Safe DMC time step for the attractive gas: the diffusion length
    sqrt(tau) a fraction `safety` of the tighter of the spacing 1/kF and the
    potential range. The default is looser than choose_tau's 0.1 because there
    is no hard core to land in and the LOCV Jastrow smooths the local energy
    across the well; [C04] ran at tau = 1.2e-3/E_FG = 0.004/kF^2 for
    mu r0 = 12, i.e. tau mu^2 = 0.16, which is safety = 0.4."""
    length = min(1.0 / kF, getattr(potential, "range", 1.0 / kF))
    return min(safety**2 * length**2, tau_max_cap)


def _odd_wave_dmc_fields(m_mix, err_mix_unscaled, block_trust, m_vmc, err_vmc,
                         E_dmc, err_E_dmc):
    """The DMC record's odd-wave fields: the extrapolated correction 2*mixed -
    VMC of [GC10] Eq. 24 and the corrected energy E_dmc + extrap.

    The mixed estimate's error is a block error over the same DMC generations
    as the energy's, so it is optimistic by the same factor: it is reported
    as block_trust (the point's dmc_block_trust) times the block error, which
    is kept as err_odd_wave_mixed_unscaled."""
    err_mix = float(block_trust * err_mix_unscaled)
    m_ext, e_ext = 2 * m_mix - m_vmc, float(np.hypot(2 * err_mix, err_vmc))
    return dict(odd_wave_mixed=m_mix, err_odd_wave_mixed=err_mix,
                err_odd_wave_mixed_unscaled=float(err_mix_unscaled),
                odd_wave_block_trust=float(block_trust), odd_wave_vmc=m_vmc,
                err_odd_wave_vmc=err_vmc, odd_wave_extrap=m_ext, err_odd_wave_extrap=e_ext,
                E_over_EFG_dmc_corrected=E_dmc + m_ext,
                err_E_over_EFG_dmc_corrected=float(np.hypot(err_E_dmc, e_ext)))


def rescale_odd_wave_errors(records):
    """Bring older DMC records, whose mixed odd-wave error was the bare block
    error, onto _odd_wave_dmc_fields' convention. Only errors change. Records
    already tagged odd_wave_block_trust, or without a mixed estimate, pass
    unchanged, so it is idempotent. Returns new dicts. To update a cache:
        recs = json.load(open(path))
        json.dump(rescale_odd_wave_errors(recs), open(path, "w"), indent=2)"""
    out = []
    for r in records:
        if "odd_wave_mixed" in r and "odd_wave_block_trust" not in r:
            r = dict(r, **_odd_wave_dmc_fields(
                r["odd_wave_mixed"], r["err_odd_wave_mixed"], r["dmc_block_trust"],
                r["odd_wave_vmc"], r["err_odd_wave_vmc"], r["E_over_EFG_dmc"],
                r["err_E_over_EFG_dmc"]))
        out.append(r)
    return out


def _bcs_energy_fields(delta, err, T0, N, EF, suffix=""):
    """eps and E_over_EFG (the module docstring) from a delta and its error."""
    e_over = (delta + T0 / (N * EF)) / 0.6
    return {f"eps{suffix}": 0.6 + delta, f"E_over_EFG{suffix}": e_over,
            f"err_E_over_EFG{suffix}": err / 0.6}


# ---- The drivers --------------------------------------------------------------

def _identity(kFa, model, N_up, include_same_species, kF, EF, L, pot, jud, pairing, T0,
              K_fermi, mu_r0=None, kF_re=None, pot_ss=None):
    """Identity and geometry fields every BCS record carries, including the
    family's defining parameter (mu_r0, or the requested kF_re) so one cache
    can hold several families, and pairing_params (canonical gauge) to rebuild
    the trial function. kF_re_computed is always the potential's own."""
    kF_re_computed = kF * pot.effective_range()
    return dict(kFa=float(kFa), model=model, N_up=N_up, N_down=N_up, N=2 * N_up,
                include_same_species=bool(include_same_species), kF=kF, EF=EF, L=L,
                K_fermi=K_fermi,
                mu_r0=(float(mu_r0) if model == "cold-atom" else None),
                kF_re=(float(kF_re) if kF_re is not None else kF_re_computed),
                kF_re_computed=kF_re_computed, pt_v0=getattr(pot, "v0", None),
                pt_mu=getattr(pot, "mu", None),
                # the p-wave volume of the potential equal spins actually feel
                # (the opposite-spin well's own when none is set)
                kF3_vp=kF**3 * (pot_ss if pot_ss is not None else pot).pwave_scattering_volume(),
                locv_d=jud.d, locv_xi=1.0 + jud.locv_energy_shift() / (0.6 * EF),
                T0_over_NEFG=T0 / (2 * N_up * 0.6 * EF),
                pairing_n_shells=int(pairing.n_shells),
                pairing_params=[float(x) for x in pairing.params])


def _prepare(kFa, N_up, model, mu_r0, kF_re, include_same_species, sr_kwargs, seed, verbose,
             n_shells_above=5, init_params=None, n_burn=300):
    """Build and SR-optimize the Jastrow-BCS trial for one point.

    The opposite-spin Jastrow is LOCV with the LOCV healing distance [C04]; with
    include_same_species the same-spin potential (bcs_same_spin_potential) acts
    between equal spins and gets its own LOCV f_P [GC10 Eq. 25]. SR moves the
    pairing parameters only (SR.natural_gradient; 40 iterations at trust 0.2:
    at N = 66, 20 at 0.1 were still descending). init_params replaces the BCS
    starting point (a neighbouring point's optimum, say)."""
    kF, EF = 1.0, 0.5
    L = (3 * np.pi**2 * 2 * N_up) ** (1 / 3) / kF
    _check_bcs_channels(model, include_same_species)
    pot = bcs_potential(kFa, model=model, mu_r0=mu_r0, kF_re=kF_re, kF=kF)
    pot_ss = bcs_same_spin_potential(kFa, model, pot, kF=kF) if include_same_species else None
    jud = LOCVJastrow.from_locv_normalization(pot, N_up / L**3, 0.49 * L)
    jss = (LOCVJastrow.from_locv_normalization(pot_ss, (N_up - 1) / L**3, 0.49 * L)
           if include_same_species else None)
    pairing = bcs_initial_pairing(kFa, N_up, L, n_shells_above=n_shells_above, kF=kF)
    if init_params is not None:
        pairing = pairing.with_params(init_params)
    system = System(PeriodicBox.cube(L), Composition((N_up, N_up)),
                    {(0, 1): pot, 0: pot_ss, 1: pot_ss})
    trial = Trial(BCSDeterminant(pairing), Jastrow({(0, 1): jud, 0: jss, 1: jss}))
    vmc = VMC(system, trial, np.random.default_rng(seed), n_chains=SR_CHAINS)
    vmc.equilibrate(n_burn)
    t0 = time.time()
    sr = SR.natural_gradient(EF, **dict(dict(n_iters=40, n_samples=1500, trust=0.2),
                                        **(sr_kwargs or {})), verbose=verbose)
    res = sr.run(vmc, blocks=[trial.param_groups()["antisymmetric"]])
    t_sr = time.time() - t0
    T0 = 2 * RealPlaneWaves.closed_shells(N_up, L).kinetic()
    # Still descending where the parameters were averaged? (sr_tail_trend)
    drop, drop_err, z = sr_tail_trend(res.E, res.E_err, tail_frac=sr.tail_frac)
    e_fg = 2 * N_up * 0.6 * EF
    sr_diag = dict(sr_tail_change=drop / e_fg, sr_tail_change_err=drop_err / e_fg, sr_tail_z=z)
    if np.isfinite(z) and z < -3:
        print(f"  ATTENTION [{_flag_label(kFa=kFa, N_up=N_up)}]: SR was still going downhill over "
              f"its averaging tail (E/E_FG changed {drop / e_fg:+.4f} +/- {drop_err / e_fg:.4f}, "
              f"{z:.1f} sigma). The nodes are not converged; raise sr_kwargs n_iters or trust.")
    w_odd = bcs_odd_wave_weight(model, pot, pot_ss)
    odd = None
    if w_odd is not None:
        r_cut = min(ODD_WAVE_R_CUT_FM / pot.length_fm, 0.5 * L)
        odd = exchange_sum(system, res.trial, (0, 1), w_odd, r_cut, scale=e_fg)
    pairing_opt = res.trial.antisymmetric.pairing
    return dict(system=system, trial=res.trial, chains=vmc.R.copy(), pot=pot, kF=kF, EF=EF,
                N=2 * N_up, T0=T0, t_sr=t_sr, odd_wave=odd, sr_traj=res.trajectory,
                sr_E=res.E, sr_E_err=res.E_err, sr_diag=sr_diag,
                identity=_identity(kFa, model, N_up, include_same_species, kF, EF, L, pot, jud,
                                   pairing_opt, T0, RealPlaneWaves.closed_shells(N_up, L).K_fermi,
                                   mu_r0=mu_r0, kF_re=kF_re, pot_ss=pot_ss))


def _odd_wave_vmc(p, seed, n_samples=4000, every=3, burn=30):
    """VMC estimate (over |Psi_T|^2) of the odd-wave correction, E/E_FG units,
    from SR's chains. It enters 2 mixed - VMC undivided, so it gets many
    samples."""
    vmc = VMC(p['system'], p['trial'], np.random.default_rng(seed + 3000), R=p['chains'])
    vmc.equilibrate(burn)
    return vmc_estimate(vmc, p['odd_wave'], n_samples, every=every)


def run_vmc_bcs(kFa, N_up=33, model="neutron", mu_r0=24.0, kF_re=None,
                include_same_species=False, sr_kwargs=None, prod_n_equil=300, prod_n_prod=2000,
                seed=0, verbose=False, adaptive_effort=True, target_rel_err=0.05,
                n_seeds_max=16, n_shells_above=5, init_params=None):
    """VMC for the attractive two-component gas with the SR-optimized
    Jastrow-BCS trial.

    kFa : signed kF*a (np.inf for unitarity); model / mu_r0 / kF_re choose the
        potential (bcs_potential). N_up : per species, a closed shell; [GC10]
        used N = 66-68, i.e. N_up = 33.

    Returns the identity fields of _identity plus delta, err, eps, E_over_EFG,
    err_E_over_EFG, the SR trajectory, and the shared VMC record fields (seed
    averaging, Z, tier); for the Argonne models also the VMC estimate of the
    odd-wave correction and E_over_EFG_corrected."""
    t0 = time.time()
    p = _prepare(kFa, N_up, model, mu_r0, kF_re, include_same_species, sr_kwargs, seed,
                 verbose, n_shells_above=n_shells_above, init_params=init_params)
    N, EF, T0 = p['N'], p['EF'], p['T0']
    fields, _ = vmc_point(p['system'], p['trial'], N, EF, T0, seed=seed,
                          label=_flag_label(kFa=kFa, N_up=N_up), interaction_sign=-1.0,
                          n_equil=prod_n_equil, n_prod=prod_n_prod,
                          adaptive_effort=adaptive_effort, target_rel_err=target_rel_err,
                          n_seeds_max=n_seeds_max, verbose=verbose)
    energy = _bcs_energy_fields(fields['delta'], fields['err'], T0, N, EF)
    odd = {}
    if p['odd_wave'] is not None:
        m, e = _odd_wave_vmc(p, seed)
        odd = dict(odd_wave_vmc=m, err_odd_wave_vmc=e,
                   E_over_EFG_corrected=energy['E_over_EFG'] + m,
                   err_E_over_EFG_corrected=float(np.hypot(energy['err_E_over_EFG'], e)))
    return dict(p['identity'], **energy, **odd,
                sr_E=p['sr_E'].tolist(), sr_E_err=p['sr_E_err'].tolist(),
                sr_traj=p['sr_traj'].tolist(), t_sr=p['t_sr'], t_total=time.time() - t0,
                **p['sr_diag'], **fields)


def run_dmc_bcs(kFa, N_up=33, model="neutron", mu_r0=24.0, kF_re=None,
                include_same_species=False, taus=None, n_taus=3, tau_safety=0.3, fit_degree=1,
                n_walkers=100, proj_equil_EF=2.0, proj_prod_EF=5.0, dmc_equil_gen=None,
                dmc_prod_gen=None, kappa=0.5, vmc_n_equil=200, vmc_n_prod=2000, sr_kwargs=None,
                seed=0, verbose=False, equal_projection_time=True, block_trust=None,
                adaptive_effort=True, effort_overrides=None, n_shells_above=5,
                init_params=None, observable_every=5, pair_propagator=False, pp_tau_EF=None,
                pp_node=None):
    """tau -> 0 fixed-node DMC for the attractive gas with the Jastrow-BCS nodes
    (the point machinery, qmc.points).

    For the Argonne models the record also carries the first-order odd-wave
    correction of [GC08, GC10] -- odd_wave_mixed (DMC walkers, every
    observable_every generations), odd_wave_vmc, odd_wave_extrap = 2 mixed - VMC
    -- and E_over_EFG_dmc_corrected = E_over_EFG_dmc + odd_wave_extrap, which is
    the quantity [GC10] Fig. 3 plots.

    The projection is set in imaginary time rather than generations:
    proj_equil_EF and proj_prod_EF are the equilibration and production times
    at tau_max in units of 1/EF ([C04] projected ~10/EF), converted to
    generation counts unless dmc_equil_gen / dmc_prod_gen are given. Smaller
    tau rungs get proportionally more generations (equal_projection_time).
    tau_max = choose_tau_bcs(kF, potential, tau_safety).

    pair_propagator=True uses the pair-product step (qmc.methods.pair_product):
    exact two-body propagators for every channel, and tau_max = pp_tau_EF/EF,
    set by the spacing rather than the core, which is what makes kF a = -1
    affordable; effort and error bar follow the pair-product calibration
    (PP_EFFORT, DMC_PP_BLOCK_TRUST). The record is tagged method='dmc_pp'.
    pp_node: its node treatment ('kill', 'planar', 'image'; qmc.methods.pair_product
    NODE CROSSING); None takes PP_NODE. The record carries it.

    Returns the identity fields, delta/err/eps/E_over_EFG for both VMC (_vmc)
    and DMC (_dmc, tau -> 0), the per-tau data and the effort-policy fields."""
    t0 = time.time()
    p = _prepare(kFa, N_up, model, mu_r0, kF_re, include_same_species, sr_kwargs, seed,
                 verbose, n_shells_above=n_shells_above, init_params=init_params)
    N, EF, T0 = p['N'], p['EF'], p['T0']
    tau_max = choose_tau_bcs(p['kF'], p['pot'], safety=tau_safety)
    node = PP_NODE if pp_node is None else pp_node
    if pair_propagator:
        tau_max = (PP_TAU_EF if pp_tau_EF is None else pp_tau_EF) / EF
    if dmc_equil_gen is None:
        dmc_equil_gen = int(np.ceil(proj_equil_EF / (EF * tau_max)))
    if dmc_prod_gen is None:
        dmc_prod_gen = int(np.ceil(proj_prod_EF / (EF * tau_max)))
    fields = dmc_point(
        p['system'], p['trial'], N, EF, T0, tau_max, _flag_label(kFa=kFa, N_up=N_up),
        seed=seed, fit_seed=seed + 2, R0=p['chains'][:1], interaction_sign=-1.0,
        pair_propagator=pair_propagator, kappa=kappa, observable_fn=p['odd_wave'],
        observable_every=observable_every, verbose=verbose, taus=taus, n_taus=n_taus,
        pp_node=node,
        fit_degree=fit_degree, n_walkers=n_walkers, dmc_equil_gen=dmc_equil_gen,
        dmc_prod_gen=dmc_prod_gen, equal_projection_time=equal_projection_time,
        block_trust=block_trust, adaptive_effort=adaptive_effort,
        effort_overrides=effort_overrides,
        vmc_kwargs=dict(n_equil=vmc_n_equil, n_prod=vmc_n_prod))
    e_vmc = _bcs_energy_fields(fields['delta_vmc'], fields['err_vmc'], T0, N, EF, "_vmc")
    e_dmc = _bcs_energy_fields(fields['delta_dmc'], fields['err_dmc'], T0, N, EF, "_dmc")
    odd = {}
    if p['odd_wave'] is not None:
        # The first-order odd-wave correction ([GC08, GC10]): the mixed estimate
        # from the DMC walkers (each rung's population average, combined by
        # inverse variance -- its tau dependence is not resolved at these
        # steps), the VMC one from the trial, and the extrapolated 2 mixed - VMC
        # of [GC10] Eq. 24, which is what is added to E_DMC. The per-rung errors
        # are block errors, scaled by the point's block_trust as the energy's
        # are (_odd_wave_dmc_fields).
        mixed = np.array(fields.get('observable_mixed_per_tau', []))
        mixed_err = np.array(fields.get('observable_mixed_err_per_tau', []))
        wts = 1.0 / np.maximum(mixed_err, 1e-12) ** 2
        m_mix = float(np.sum(wts * mixed) / np.sum(wts))
        e_mix = float(1.0 / np.sqrt(np.sum(wts)))
        m_vmc, err_vmc = _odd_wave_vmc(p, seed)
        odd = _odd_wave_dmc_fields(m_mix, e_mix, fields['dmc_block_trust'], m_vmc, err_vmc,
                                   e_dmc['E_over_EFG_dmc'], e_dmc['err_E_over_EFG_dmc'])
    pp = {'pair_propagator': True, 'pp_node': node} if pair_propagator else {}
    return dict(p['identity'], **odd, **pp,
                **e_vmc, **e_dmc, tau_max=tau_max, dmc_equil_gen=dmc_equil_gen,
                dmc_prod_gen=dmc_prod_gen, sr_E=p['sr_E'].tolist(),
                sr_E_err=p['sr_E_err'].tolist(), t_sr=p['t_sr'], t_total=time.time() - t0,
                **p['sr_diag'], **fields)
