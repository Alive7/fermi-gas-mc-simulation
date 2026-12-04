"""
qmc_examples.py -- a runnable tour of the options in qmc_polarized_fermi_gas
and qmc_balanced_fermi_gas.

Every example_* function below is small (N = 7 per species, short runs,
seconds to a few minutes on one core; `all` takes about half an hour) and
prints what it shows. The numbers are NOT
production quality: the QUICK_* settings cut every run short, and each example
says what the production call looks like. Run them with

    python qmc_examples.py list               the examples and what each shows
    python qmc_examples.py pair_internals     one example
    python qmc_examples.py all                all of them, in order
    options: --out DIR (default ./qmc_examples_output), --show (open the
             figures), --parallel N (sweeps on N worker processes)

Every JSON cache and figure goes to the output directory, never to the
modules' own MC_polarized.json / MC_balanced.json.


MAP OF THE OPTIONS
==================

FOUR SYSTEMS, one DMC machinery:

  polarized p-wave gas    qmc_polarized_fermi_gas   coupling alpha = kF^3 v
      potential 'HS', 'SS12', 'SS24', any 'SS<n>' (v = Rs^3/n), {'K0': ...} or a
      bare K0 (soft sphere)
      run_vmc, run_dmc, sweep_and_compare, plot_figure1, plot_figure4,
      sweep_and_plot_polarized (any alphas, potentials, methods -> plot vs theory),
      reproduce_bertaina_figure1 (a wrapper of it), run_dmc_population_check,
      run_dmc_finite_size_check

  periodic quasi-2D slab  qmc_polarized_quasi2d_fermi_gas   alpha, gamma = kF Lz/(2 pi)
      potential as in the polarized gas; run_vmc_q2d, run_dmc_q2d (pair_propagator=),
      sweep_gamma_q2d, sweep_alpha_q2d, sweep_q2d_tasks, plot_gamma_q2d,
      plot_alpha_q2d, sweep_and_plot_q2d (gamma sweeps at fixed alphas or alpha
      sweeps at fixed gammas, x=..., a panel per fixed value -> plot vs the
      confined theory), its wrappers crossover_q2d, coupling_q2d,
      clock_window_q2d, eps_mf_range_q2d, eps_bmf2_q2d

  balanced hard spheres   qmc_balanced_fermi_gas    coupling kFas = kF a_s
      include_same_species: True (up-up, down-down and up-down hard spheres,
      the paper's Fig. 3 circles) or False (up-down only, the crosses)
      run_vmc_balanced, run_dmc_balanced, sweep_balanced, sweep_balanced_tasks,
      plot_figure3, sweep_and_plot_balanced (any kFas, configurations, methods
      -> plot vs each configuration's expansion), reproduce_bertaina_figure3
      (a wrapper of it), run_dmc_population_check_balanced, eps_wellenhofer,
      hs_ere_parameters + eps_dilute_ere (each configuration's own expansion)

  attractive gas, a < 0   qmc_balanced_fermi_gas    coupling kFa = kF a < 0
      (Jastrow-BCS nodes; np.inf is unitarity), model:
        'neutron'     Poschl-Teller with neutron a and r_e (a stand-in)
        'cold-atom'   Poschl-Teller of fixed range mu r0 (mu_r0=24 default)
        'fixed-re'    Poschl-Teller of fixed kF r_e (kF_re=, kF_re_list=)
        'av18-1s0'    AV18 1S0 nn, the [GC10] s-wave Hamiltonian
        'av4p-av18s'  AV18 1S0 singlet + AV4' triplet, the [GC10] AV4 Hamiltonian
      include_same_species: equal spins interact too (the triplet for the
      Argonne models, the well itself otherwise)
      run_vmc_bcs, run_dmc_bcs, sweep_bcs, sweep_bcs_tasks, plot_bcs, plot_eos_bcs,
      sweep_and_plot_bcs (any kFa, models, settings, methods -> plot vs theory),
      and its wrappers reproduce_gc10_figure3,
      reproduce_gc08_cold_atoms, reproduce_chang2004_crossover,
      reproduce_fgg12_effective_range,
      pwave_energy_leading_order, bcs_ere_parameters + eps_dilute_ere

THREE METHODS, each its own tag in every sweep and cache:

  'vmc'      VMC with an SR-optimized trial function     plotted open
  'dmc'      fixed-node DMC, standard step, tau -> 0      plotted half-filled
  'dmc_pp'   fixed-node DMC, pair-product step, tau -> 0  plotted filled

  A sweep's methods=(...) picks any of them; vmc_kwargs go to the VMC driver,
  dmc_kwargs to both DMC methods, dmc_pp_kwargs on top of dmc_kwargs for
  'dmc_pp' only. A single DMC call switches with pair_propagator=True.

THE DMC OPTIONS (run_dmc, run_dmc_balanced, run_dmc_bcs):
  time step     taus (explicit) or n_taus rungs halved down from the safe
                tau_max (tau_safety scales it); fit_degree 1 or 2 for tau -> 0
  projection    dmc_equil_gen / dmc_prod_gen (repulsive drivers) or
                proj_equil_EF / proj_prod_EF in units of 1/E_F (attractive);
                equal_projection_time gives smaller rungs more generations
  population    n_walkers, kappa (feedback strength)
  trial function  sr_kwargs (the SR optimizer's options), vmc_n_equil/_prod
  effort        adaptive_effort (difficulty tiers), effort_overrides,
                block_trust (error-bar floor factor)
  pair step     pair_propagator=True, pp_tau_EF (tau_max * E_F, default
                PP_TAU_EF = 0.01), pp_proj_equil_EF / pp_proj_prod_EF
                (repulsive drivers; the attractive one uses proj_*_EF)

THE SWEEP OPTIONS (sweep_and_compare, sweep_balanced, sweep_bcs):
  save_path (JSON cache; reruns skip what it holds), return_only (filters what
  is returned, never what runs), parallel (True / False / n / an executor),
  threads_per_worker, seed_base, skip_on_error, N_vmc / N_dmc / N_up.

THE GENERAL DRIVERS (sweep_and_plot_polarized / _q2d / _balanced / _bcs) share
  (couplings, family, methods, save_path, N_vmc, N_dmc, vmc_kwargs, dmc_kwargs,
  dmc_pp_kwargs, parallel, seed_base, verbose, plot, plot_path, show, title,
  xlim, ylim, theory); methods may be a plan {method: couplings}. The run_*
  defaults are the production settings.
"""
import os
import sys
import time

import numpy as np

import qmc_polarized_fermi_gas as q
import qmc_balanced_fermi_gas as b
import qmc_polarized_quasi2d_fermi_gas as m

OUT_DIR = os.path.abspath("qmc_examples_output")
SHOW = False
PARALLEL = False

# Short runs for the examples. Production: drop these (the drivers' defaults
# are the production settings) and leave N = None, which auto-selects N >= 33.
QUICK_VMC = dict(sr_n_iters=3, sr_n_samples=100, prod_n_equil=50, prod_n_prod=400,
                 adaptive_effort=False)
QUICK_DMC = dict(n_walkers=20, dmc_equil_gen=20, dmc_prod_gen=100, adaptive_effort=False,
                 sr_kwargs=dict(n_iters=3, n_samples_per_iter=100))
QUICK_VMC_BAL = dict(sr_n_outer=3, sr_n_samples=100, prod_n_equil=50, prod_n_prod=400,
                     adaptive_effort=False)
QUICK_DMC_BAL = dict(n_walkers=20, dmc_equil_gen=20, dmc_prod_gen=100, adaptive_effort=False,
                     vmc_n_equil=50, vmc_n_prod=400,
                     sr_kwargs=dict(n_outer=3, n_samples_per_iter=100))
QUICK_VMC_BCS = dict(sr_kwargs=dict(n_iters=3, n_samples=150), prod_n_equil=50, prod_n_prod=400,
                     adaptive_effort=False)
QUICK_DMC_BCS = dict(n_walkers=20, proj_equil_EF=0.2, proj_prod_EF=0.4, adaptive_effort=False,
                     vmc_n_equil=50, vmc_n_prod=400, sr_kwargs=dict(n_iters=3, n_samples=150))
# the pair-product step of the repulsive drivers projects in units of 1/E_F
QUICK_PP = dict(pp_proj_equil_EF=0.3, pp_proj_prod_EF=0.6)


def out(name):
    """A path in the output directory."""
    os.makedirs(OUT_DIR, exist_ok=True)
    return os.path.join(OUT_DIR, name)


def show_record(r, keys):
    """Print the listed fields of a record that it has."""
    for k in keys:
        if k in r:
            v = r[k]
            if isinstance(v, float):
                v = f"{v:.5g}"
            elif isinstance(v, (list, tuple)) and v and isinstance(v[0], float):
                v = "[" + ", ".join(f"{x:.4g}" for x in v) + "]"
            print(f"    {k:28s} {v}")


# ################################################################################
# Polarized p-wave gas (qmc_polarized_fermi_gas)
# ################################################################################

def example_potentials():
    """Interaction models of the polarized gas, their scattering parameters and
    the automatic particle number. Deterministic, seconds."""
    # Presets, all of diameter Rs = 1 (the unit of length): the hard sphere and
    # the paper's two soft spheres. resolve_potential returns (K0, v, R): the
    # strength K0 = sqrt(m V0) Rs / hbar (None for HS), the p-wave scattering
    # volume v and the effective range R.
    for name in ("HS", "SS12", "SS24"):
        K0, v, R = q.resolve_potential(name)
        print(f"  {name:5s} K0={K0}  v={v:.5f}  R={float(R):.5f}")
    # Any soft sphere: a dict {'K0': ...} or a bare K0. Every driver accepts
    # these as `potential`, so a sweep over strengths is a loop over K0.
    for pot in ({"K0": 2.0}, 3.0):
        K0, v, R = q.resolve_potential(pot)
        print(f"  {pot!s:13s} K0={K0}  v={float(v):.5f}  R={float(R):.5f}")
    # v of any V(r) by direct integration (here the K0 = 2 sphere again)
    print("  p_wave_scattering_volume, K0=2 sphere:",
          f"{q.p_wave_scattering_volume(lambda r: 4.0 * (r < 1.0), 4.0, 1.0):.5f}")
    # (v, R) of any V(r) and either sign, exactly (p_wave_effective_range); an
    # attractive square well has v < 0 and, when weak, R < 0 as well.
    print("  p_wave_effective_range, square well of depth 1:",
          "v={:+.5f}  R={:+.5f}".format(*q.p_wave_effective_range(lambda r: -1.0 * (r < 1.0),
                                                                  4.0, 1.0)))
    # delta_bmf takes a preset or any potential object (pwave_parameters), with
    # alpha = kF^3 v carrying the sign of v: an attractive channel has alpha < 0.
    P = q.PoschlTellerPotential(0.5, 1.0)
    print("  attractive Poschl-Teller (v0=0.5, mu=1): v={:+.5f}  R={:+.5f}".format(
          *q.pwave_parameters(P)), f" delta_bmf(-0.05) = {q.delta_bmf(-0.05, P):+.6f}")

    # N: closed shells only. N=None in the drivers picks the smallest closed
    # shell >= 33 whose box keeps L/2 >= safety * Rs at this alpha.
    print("  closed shells:", q.magic_numbers(200))
    for alpha in (0.1, 1.0, 3.0):
        print(f"  choose_N(alpha={alpha}, 'SS24') =",
              q.choose_N(alpha, "SS24", n_min_floor=q.DMC_N_MIN_FLOOR))
    # Fig. 4 of the paper: the scattering parameters against K0
    q.plot_figure4(save_path=out("figure4.png"), show=SHOW)
    print("  wrote", out("figure4.png"))


def example_polarized_vmc():
    """run_vmc and its options."""
    t = time.time()
    r = q.run_vmc("SS12", 0.3, N=7, seed=1, **QUICK_VMC)
    # Options (production defaults in brackets):
    #   N=None [auto, >= 33], Rs [1.0], safety / n_max_cap (auto-N only),
    #   sr_n_iters [15], sr_n_samples [300], sr_n_equil [40]  -- the SR
    #       optimization of the Jastrow healing length Rbar,
    #   prod_n_equil [500], prod_n_prod [3000]                 -- production,
    #   adaptive_effort [True]: the pilot's tier sets the seed count for
    #       target_rel_err [0.05], at most n_seeds_max [16].
    print(f"  run_vmc('SS12', alpha=0.3, N=7)  [{time.time() - t:.0f}s]")
    show_record(r, ("method", "N", "delta", "err", "Rbar_opt", "n_seeds", "difficulty_tier"))


def example_polarized_dmc():
    """run_dmc with the standard step: the tau schedule and the extrapolation."""
    t = time.time()
    r = q.run_dmc("SS12", 0.3, N=7, seed=2, **QUICK_DMC)
    print(f"  run_dmc('SS12', alpha=0.3, N=7), default schedule  [{time.time() - t:.0f}s]")
    show_record(r, ("method", "delta_vmc", "delta_dmc", "err_dmc", "tau_list",
                    "delta_dmc_per_tau", "tau_fit_chi2_reduced"))
    # Four rungs, a smaller safe step and a quadratic fit (needs >= 4 rungs).
    # Also: taus=[...] explicit, kappa, equal_projection_time, block_trust,
    # effort_overrides (see example_sweep_infrastructure).
    t = time.time()
    r = q.run_dmc("SS12", 0.3, N=7, seed=2, n_taus=4, tau_safety=0.05, fit_degree=2,
                  **QUICK_DMC)
    print(f"  ... n_taus=4, tau_safety=0.05, fit_degree=2  [{time.time() - t:.0f}s]")
    show_record(r, ("delta_dmc", "err_dmc", "tau_list", "tau_fit_degree"))


def example_polarized_pair():
    """run_dmc with the pair-product step: pair_propagator=True."""
    # tau_max = pp_tau_EF / E_F instead of the core-limited 0.01 Rs^2, and the
    # generation counts follow from the projection times pp_proj_equil_EF,
    # pp_proj_prod_EF (production defaults 2 and 5, in units of 1/E_F).
    # Same-spin pairs, so the spheres' exact ODD-wave propagators are used.
    kw = dict(QUICK_DMC, **QUICK_PP)
    for pot in ("HS", "SS12"):
        t = time.time()
        r = q.run_dmc(pot, 0.1, N=7, seed=3, pair_propagator=True, pp_tau_EF=0.01, **kw)
        print(f"  run_dmc('{pot}', alpha=0.1, N=7, pair_propagator=True)  [{time.time() - t:.0f}s]")
        show_record(r, ("method", "pair_propagator", "tau_max", "delta_vmc", "delta_dmc", "err_dmc",
                        "tau_list", "delta_dmc_per_tau"))
    print("  where it pays: alpha -> 0, where the standard step's tau stays capped by the "
          "core (<= 0.01 Rs^2) while 1/E_F grows as alpha^(-2/3).")


def example_polarized_checks():
    """Population-control and finite-size checks."""
    t = time.time()
    r = q.run_dmc_population_check("SS12", 0.3, N=7, n_walkers_list=(20, 60), dmc_equil_gen=20,
                                   dmc_prod_gen=100, sr_kwargs=QUICK_DMC["sr_kwargs"], seed=4)
    print(f"  run_dmc_population_check, 20 against 60 walkers at one tau  [{time.time() - t:.0f}s]")
    for p in r["per_population"]:
        print(f"    n_walkers={p['n_walkers']:3d}  delta_dmc={p['delta_dmc']:.5f} +/- {p['err_dmc']:.5f}")
    show_record(r, ("population_shift", "population_shift_sigma", "population_bias_significant"))
    t = time.time()
    r = q.run_dmc_finite_size_check("SS12", 0.3, N=7, N2=19, seed=5, **QUICK_DMC)
    print(f"  run_dmc_finite_size_check, N = 7 against 19  [{time.time() - t:.0f}s]")
    show_record(r, ("N", "N2", "delta_dmc", "delta_dmc_N2", "finite_size_residual", "err_dmc"))
    # the balanced gas has run_dmc_population_check_balanced(kFas, ...)


def example_polarized_sweep():
    """sweep_and_compare with all three methods, the cache, plot_figure1 and
    the general driver sweep_and_plot_polarized."""
    path = out("polarized_sweep.json")
    kw = dict(potentials=("HS", "SS12"), methods=("vmc", "dmc", "dmc_pp"), N_vmc=7, N_dmc=7,
              save_path=path, vmc_kwargs=QUICK_VMC, dmc_kwargs=QUICK_DMC, dmc_pp_kwargs=QUICK_PP,
              parallel=PARALLEL, verbose=False)
    t = time.time()
    df = q.sweep_and_compare([0.1, 0.3], **kw)
    print(f"  12 tasks (2 potentials x 2 alphas x 3 methods)  [{time.time() - t:.0f}s]")
    print(df[["potential", "alpha", "method", "N", "delta", "err"]].to_string(index=False))
    # A rerun is free: every (potential, alpha, method) in save_path is skipped.
    t = time.time()
    q.sweep_and_compare([0.1, 0.3], **kw)
    print(f"  rerun: nothing to compute  [{time.time() - t:.1f}s]")
    # return_only narrows what comes back, never what runs; [] alphas with
    # return_only just reads the cache. load_results does the same directly.
    df_one = q.sweep_and_compare([], **dict(kw, return_only=[0.3]))
    print("  return_only=[0.3]:", sorted(set(df_one["alpha"])))
    df_all = q.load_results(path)
    print("  load_results:", len(df_all), "rows;  DMC rows:",
          int(df_all["method"].isin(q.DMC_METHODS).sum()))
    # Plotting: methods picks this code's layer, paper_methods / show_paper_data
    # the published one, select_alphas and alpha_max the range.
    q.plot_figure1(df, potentials=("HS", "SS12"), methods=("vmc", "dmc", "dmc_pp"),
                   alpha_max=0.5, save_path=out("figure1_all_methods.png"), show=SHOW)
    q.plot_figure1(df, potentials=("HS", "SS12"), methods=("dmc", "dmc_pp"),
                   paper_methods=("dmc",), alpha_max=0.5,
                   save_path=out("figure1_dmc_only.png"), show=SHOW)
    print("  wrote figure1_all_methods.png, figure1_dmc_only.png")
    # The general driver: sweep_and_plot_polarized(alphas, potentials, methods)
    # sweeps (here all from the cache, so nothing reruns) and plots against the
    # linear and BMF curves; show_paper_data=True adds the published points.
    # reproduce_bertaina_figure1 is this on the paper's grid with its points.
    q.sweep_and_plot_polarized([0.1, 0.3], xlim=(0, 0.5), plot_path=out("polarized_general.png"),
                               show=SHOW, **kw)
    print("  wrote polarized_general.png")
    # Every point that raised a warning flag, collected at the end of a sweep
    import json
    print("  print_attention_summary (silent when every point is clean):")
    q.print_attention_summary(json.load(open(path)))


def example_bertaina_figure1():
    """reproduce_bertaina_figure1: the paper's Fig. 1 with any methods."""
    # Production, on the paper's own alpha grid and N, cached in this module's
    # MC_polarized.json (which already holds VMC and DMC, so only 'dmc_pp' runs):
    #     q.reproduce_bertaina_figure1(methods=("vmc", "dmc", "dmc_pp"))
    # Here two alphas of one potential, N = 7, in the output directory.
    t = time.time()
    df = q.reproduce_bertaina_figure1(methods=("vmc", "dmc", "dmc_pp"), alphas=[0.05, 0.1],
                                      potentials=("HS",), save_path=out("figure1_repro.json"),
                                      vmc_kwargs=QUICK_VMC, dmc_kwargs=QUICK_DMC,
                                      dmc_pp_kwargs=QUICK_PP, parallel=PARALLEL,
                                      plot_path=out("figure1_repro.png"), alpha_max=0.5,
                                      show=SHOW, N_vmc=7, N_dmc=7, verbose=False)
    print(f"  [{time.time() - t:.0f}s]")
    print(df[["potential", "alpha", "method", "delta", "err"]].to_string(index=False))


# ################################################################################
# Balanced hard-sphere gas (qmc_balanced_fermi_gas)
# ################################################################################

def example_balanced_runs():
    """run_vmc_balanced / run_dmc_balanced, with and without the same-spin
    channel, and the pair-product step."""
    for same in (False, True):
        t = time.time()
        r = b.run_vmc_balanced(0.5, N_up=7, include_same_species=same, seed=6, **QUICK_VMC_BAL)
        print(f"  VMC  kFas=0.5, include_same_species={same}  [{time.time() - t:.0f}s]")
        show_record(r, ("eps", "err", "Rbar_ud_opt", "Rbar_ss_opt"))
    # DMC: the options of run_dmc, plus vmc_n_equil / vmc_n_prod; sr_kwargs go
    # to sr_optimize_balanced (n_outer, n_samples_per_iter, ...).
    t = time.time()
    r = b.run_dmc_balanced(0.5, N_up=7, include_same_species=True, seed=7, **QUICK_DMC_BAL)
    print(f"  DMC, standard step  [{time.time() - t:.0f}s]")
    show_record(r, ("method", "eps_vmc", "eps_dmc", "err_dmc", "tau_list"))
    # Pair-product step: exact hard-sphere propagators, every partial wave for
    # up-down pairs and odd waves for up-up / down-down.
    t = time.time()
    r = b.run_dmc_balanced(0.5, N_up=7, include_same_species=True, seed=7, pair_propagator=True,
                           **dict(QUICK_DMC_BAL, **QUICK_PP))
    print(f"  DMC, pair-product step  [{time.time() - t:.0f}s]")
    show_record(r, ("method", "pair_propagator", "eps_vmc", "eps_dmc", "err_dmc", "tau_list"))


def example_balanced_sweep():
    """sweep_balanced with all three methods, plot_figure3, the dilute
    expansion and sweep_and_plot_balanced."""
    path = out("balanced_sweep.json")
    t = time.time()
    df = b.sweep_balanced([0.25, 0.5], include_same_species_options=(True, False),
                          methods=("vmc", "dmc", "dmc_pp"), N_vmc=7, N_dmc=7, save_path=path,
                          vmc_kwargs=QUICK_VMC_BAL, dmc_kwargs=QUICK_DMC_BAL,
                          dmc_pp_kwargs=QUICK_PP, parallel=PARALLEL, verbose=False)
    print(f"  12 tasks (2 kFas x 2 channel options x 3 methods)  [{time.time() - t:.0f}s]")
    print(df[["kFas", "include_same_species", "method", "eps", "err"]].to_string(index=False))
    # eps = E/(N E_F). The dilute expansions: eps_wellenhofer is the paper's
    # Eq. (8) for the full hard-sphere model; eps_dilute_ere takes each channel's
    # own a, r_e and p-wave volumes, of any sign. hs_ere_parameters gives them for
    # either configuration: up-down only still has the p wave of the M_S = 0
    # triplet (its sphere acts in every partial wave), a third of the full term.
    for x in (0.25, 0.5):
        print(f"  kFas={x}: Wellenhofer O(4) {b.eps_wellenhofer(x):.5f}, "
              f"up-down only {b.eps_dilute_ere(**b.hs_ere_parameters(x, False)):.5f}")
    b.plot_figure3([df], methods=("vmc", "dmc", "dmc_pp"), kFas_max=0.6,
                   save_path=out("figure3_all_methods.png"), show=SHOW)
    print("  wrote figure3_all_methods.png")
    # The general driver: sweep_and_plot_balanced(kFas, include_same_species_options,
    # methods) runs one sweep, then plots each configuration against its own
    # expansion. kFas may be a dict {include_same_species: grid} for
    # configurations on different grids (what reproduce_bertaina_figure3 passes).
    # With methods=("dmc", "dmc_pp") the plot sets the standard step beside the
    # pair-product step at each point. Here every point is in the cache already.
    b.sweep_and_plot_balanced({True: [0.5], False: [0.25, 0.5]}, methods=("dmc", "dmc_pp"),
                              N_vmc=7, N_dmc=7, save_path=path, vmc_kwargs=QUICK_VMC_BAL,
                              dmc_kwargs=QUICK_DMC_BAL, dmc_pp_kwargs=QUICK_PP,
                              parallel=PARALLEL, verbose=False, xlim=(0, 0.6),
                              plot_path=out("balanced_general.png"), show=SHOW)
    print("  wrote balanced_general.png")


def example_bertaina_figure3():
    """reproduce_bertaina_figure3: the paper's Fig. 3 with any methods."""
    # Production, on the paper's grids, cached in MC_balanced.json:
    #     b.reproduce_bertaina_figure3(methods=("vmc", "dmc", "dmc_pp"))
    t = time.time()
    df_inter, df_full = b.reproduce_bertaina_figure3(
        methods=("vmc", "dmc", "dmc_pp"), kFas_full=[0.375], kFas_inter=[0.25],
        save_path=out("figure3_repro.json"), vmc_kwargs=QUICK_VMC_BAL, dmc_kwargs=QUICK_DMC_BAL,
        dmc_pp_kwargs=QUICK_PP, parallel=PARALLEL, plot_path=out("figure3_repro.png"), show=SHOW,
        N_vmc=7, N_dmc=7, verbose=False)
    print(f"  [{time.time() - t:.0f}s]")
    print(df_inter[["kFas", "method", "eps", "err"]].to_string(index=False))
    print(df_full[["kFas", "method", "eps", "err"]].to_string(index=False))


# ################################################################################
# Attractive gas, a < 0 (qmc_balanced_fermi_gas, Jastrow-BCS)
# ################################################################################

def example_attractive_models():
    """The a < 0 models, their same-spin channels and the dilute estimates.
    Deterministic, about a minute (the p-wave phase shifts)."""
    kFa = -2.5
    for model in ("neutron", "cold-atom", "av18-1s0", "av4p-av18s"):
        V = b.bcs_potential(kFa, model=model)
        V_ss = b.bcs_same_spin_potential(kFa, model, V)
        odd = b.bcs_odd_wave_weight(model, V, V_ss)
        print(f"  {model:11s} up-down:   {V.describe()}")
        print(f"  {'':11s} same-spin: {'none' if V_ss is None else V_ss.describe()}"
              f"{'   (+ first-order odd-wave correction)' if odd else ''}")
    print("  fixed-re:  ", b.bcs_potential(kFa, kF_re=0.3).describe())
    print("  cold-atom, mu_r0=12:", b.bcs_potential(kFa, model="cold-atom", mu_r0=12.0).describe())
    # Units: lengths 1/kF, energies hbar^2 kF^2 / m; the Argonne potentials are
    # rescaled with the density (the 'length unit' above is 1/kF in fm).
    # Leading-order estimates of what the same-spin channel adds:
    for x in (-1.0, -5.0):
        lo = b.pwave_energy_leading_order(x, model="av4p-av18s")
        print(f"  pwave_energy_leading_order(kFa={x}, 'av4p-av18s'): {lo}")
    # Each model's own channel parameters at the label kFa = -1, in units of kF
    # (bcs_ere_parameters: integrated from its potentials; the Argonne kF_a is
    # the potential's own, not the label), and its normal-state dilute expansion.
    for model, same in (("neutron", False), ("neutron", True), ("cold-atom", False),
                        ("av18-1s0", False), ("av4p-av18s", True)):
        p = b.bcs_ere_parameters(-1.0, model, same)
        print(f"  {model:9s} same-spin={same!s:5s} "
              + "  ".join(f"{k}={v:+.4g}" for k, v in p.items())
              + f"   E/(N E_F) to O(kF^4): {b.eps_dilute_ere(**p):.5f}")
    print("  [GC10] digitized reference points:", b.GC_REFERENCE["neutron_av4"])
    print("  Published results and the function that makes each:")
    for key, (fn, note) in b.PAPER_FIGURE_DRIVERS.items():
        print(f"    {key:28s} {fn}   ({note})")


def example_bcs_runs():
    """run_vmc_bcs / run_dmc_bcs, standard and pair-product steps."""
    # VMC: kFa, model / mu_r0 / kF_re, include_same_species, sr_kwargs (to
    # sr_optimize_params: n_iters, n_samples, ...), n_shells_above (pairing
    # shells above the Fermi surface), init_params (a starting pairing function).
    t = time.time()
    r = b.run_vmc_bcs(-5.0, N_up=7, model="neutron", seed=8, **QUICK_VMC_BCS)
    print(f"  VMC  neutron, kFa=-5  [{time.time() - t:.0f}s]")
    show_record(r, ("method", "E_over_EFG", "err_E_over_EFG", "kF_re"))
    # DMC, standard step: projection in units of 1/E_F (proj_equil_EF,
    # proj_prod_EF; production 2 and 5), tau_safety scales the safe step.
    t = time.time()
    r = b.run_dmc_bcs(-5.0, N_up=7, model="neutron", seed=9, **QUICK_DMC_BCS)
    print(f"  DMC  neutron, kFa=-5, standard step  [{time.time() - t:.0f}s]")
    show_record(r, ("method", "E_over_EFG_vmc", "E_over_EFG_dmc", "err_E_over_EFG_dmc", "tau_list"))
    # DMC, pair-product step, an Argonne model with its same-spin triplet. The
    # record adds the first-order odd-wave correction ([GC10]) and the energy
    # their Fig. 3 plots, E_over_EFG_dmc_corrected (observable_every sets how
    # often the walkers sample it). A few minutes, mostly the Argonne LOCV
    # setup and the pair tables, whatever N is.
    t = time.time()
    r = b.run_dmc_bcs(-2.5, N_up=7, model="av4p-av18s", include_same_species=True, seed=10,
                      pair_propagator=True, pp_tau_EF=0.01, **QUICK_DMC_BCS)
    print(f"  DMC  av4p-av18s with same-spin triplet, kFa=-2.5, pair-product step  "
          f"[{time.time() - t:.0f}s]")
    show_record(r, ("method", "pair_propagator", "E_over_EFG_dmc", "err_E_over_EFG_dmc",
                    "odd_wave_mixed", "odd_wave_vmc", "odd_wave_extrap",
                    "E_over_EFG_dmc_corrected", "err_E_over_EFG_dmc_corrected", "tau_list"))


def example_bcs_sweep():
    """sweep_bcs with all three methods, plot_eos_bcs, and the general driver
    sweep_and_plot_bcs."""
    path = out("bcs_sweep.json")
    t = time.time()
    df = b.sweep_bcs([-2.5, -5.0], model="neutron", methods=("vmc", "dmc", "dmc_pp"), N_up=7,
                     save_path=path, vmc_kwargs=QUICK_VMC_BCS, dmc_kwargs=QUICK_DMC_BCS,
                     dmc_pp_kwargs=dict(pp_tau_EF=0.01), parallel=PARALLEL, verbose=False)
    print(f"  6 tasks (2 kFa x 3 methods)  [{time.time() - t:.0f}s]")
    print(df[["kFa", "model", "method", "E_over_EFG", "err_E_over_EFG"]].to_string(index=False))
    # Other families in the same call: model='cold-atom' (mu_r0=), model=
    # 'fixed-re' with kF_re_list=[...], or an Argonne model;
    # include_same_species_options=(False, True) runs both channel settings.
    # sweep_bcs_tasks([(kFa, model, include_same_species, methods), ...]) runs
    # points of different models and methods as one sweep on one pool (what
    # reproduce_gc10_figure3 does); same seeds and cache as sweep_bcs.
    b.plot_eos_bcs(df, model="neutron", save_path=out("eos_neutron.png"), show=SHOW)
    print("  wrote eos_neutron.png")
    # The general driver: sweep_and_plot_bcs(kFa_list, models, include_same_species,
    # methods) runs one sweep and plots each family against its own dilute
    # expansion and the matching published values (plot_bcs). methods may be a
    # plan {method: kFa sublist}; x picks -kF a, 1/(kF a) or kF r_e; the
    # reproduce_* drivers are this with a paper's settings. From the cache here.
    b.sweep_and_plot_bcs([-2.5, -5.0], models=("neutron",),
                         methods={"vmc": [-2.5, -5.0], "dmc_pp": [-2.5]}, N_up=7, save_path=path,
                         vmc_kwargs=QUICK_VMC_BCS, dmc_kwargs=QUICK_DMC_BCS,
                         dmc_pp_kwargs=dict(pp_tau_EF=0.01), parallel=PARALLEL, verbose=False,
                         plot_path=out("bcs_general.png"), show=SHOW)
    print("  wrote bcs_general.png")


def example_gc10_figure3():
    """reproduce_gc10_figure3: [GC10] Fig. 3, s-wave and AV4 Hamiltonians."""
    # Production: b.reproduce_gc10_figure3() (N = 66, kF a = -1 ... -10, both
    # Hamiltonians, 1-3 h a point). pair_propagator: 'auto' (pair-product at
    # kF a >= -2.5, standard below), True / False, or 'both'. Here: AV4 at two
    # points, N = 14, pair-product step only.
    t = time.time()
    df = b.reproduce_gc10_figure3(kFa_list=(-2.5, -5.0), series=("av4p-av18s",), N_up=7,
                                  save_path=out("gc10_figure3.json"), pair_propagator=True,
                                  dmc_kwargs=QUICK_DMC_BCS, dmc_pp_kwargs=dict(pp_tau_EF=0.01),
                                  parallel=PARALLEL, plot_path=out("gc10_figure3.png"), show=SHOW)
    print(f"  [{time.time() - t:.0f}s]")
    print(df.to_string(index=False))


# ################################################################################
# Periodic quasi-2D slab (qmc_polarized_quasi2d_fermi_gas)
# ################################################################################

def example_q2d_sweep():
    """sweep_and_plot_q2d: the periodic slab with the standard and pair-product
    steps, against the confined theory."""
    # x names the axis: x="gamma" sweeps gamma at each alpha given (a panel
    # per alpha), x="alpha" the reverse; with one of the two a single value
    # x="auto" finds it. methods may be a plan {method: values on the axis}:
    # here the pair-product step only at gamma = 1. Production calls of this
    # code's slab results, on the default caches beside the module:
    #     m.crossover_q2d()                     gamma sweeps at alpha = 0.01, 0.05
    #     m.coupling_q2d()                      alpha sweeps at gamma = 1, 3
    #     m.clock_window_q2d()                  HS, alpha = 0.1, gamma 0.43-0.56
    # 40 walkers here: at these short runs the walkers barely move, so with too
    # few none may hold a pair in the Jastrow's range and the point is skipped
    # as zero-variance (raise the counts, or go to stronger coupling).
    # The pair-product step runs at tau = pp_tau_EF/E_F unless the pair table
    # would not fit inside half the shorter box side (pp_tau_cap_q2d, thin slabs
    # at weak coupling); records say which with pp_tau_capped.
    t = time.time()
    df = m.sweep_and_plot_q2d([0.1, 0.2], [0.6, 1.0], x="gamma", potentials=("HS",),
                              methods={"vmc": [0.6, 1.0], "dmc": [0.6, 1.0], "dmc_pp": [1.0]},
                              save_path=out("q2d_sweep.json"), plot_path=out("q2d_gamma.png"),
                              show=SHOW, vmc_kwargs=QUICK_VMC,
                              dmc_kwargs=dict(QUICK_DMC, n_walkers=40, n_min_floor=7),
                              dmc_pp_kwargs=QUICK_PP, parallel=PARALLEL, verbose=False)
    print(f"  10 tasks (2 alphas x 2 gammas x vmc, dmc; dmc_pp at gamma = 1)  [{time.time() - t:.0f}s]")
    print(df[["potential", "alpha", "gamma", "method", "N", "delta", "err"]].to_string(index=False))
    for a, g in ((0.01, 0.22), (0.1, 1.0)):
        Lz, _ = m.resolve_Lz(a, "HS", None, g)
        print(f"  pp_tau_cap_q2d at alpha={a}, gamma={g} (Lz={Lz:.3f}): {m.pp_tau_cap_q2d(2 * Lz, Lz, 1.0):.4f}")


# ################################################################################
# The pair-product propagator itself (qmc.methods.propagator, pair_product)
# ################################################################################

PP_CONSTANTS = {
    "PP_TAU_EF": "default tau_max * E_F of the pair-product step (pp_tau_EF= per call)",
    "PP_NEAR_TAU_V": "a pair's feature radius r_feat: where tau |V| falls below this",
    "PP_E_REF_WINDOW": "trial-energy feedback: median of this many recent generations",
    "PP_MAX_MULT": "branching cap of the pair-product walk (exact weights can exceed 3)",
}


def example_pair_internals():
    """PairPropagator, propagator_for and the PP_* constants. Seconds."""
    tau = 0.01
    K0 = q.resolve_potential("SS12")[0]
    V = b.bcs_potential(-1.0, model="av18-1s0")      # lengths in 1/kF
    props = {
        "hard sphere, opposite spins ('all')": q.propagator_for(q.HardSphere(1.0), tau, "all"),
        "hard sphere, equal spins ('odd')": q.propagator_for(q.HardSphere(1.0), tau, "odd"),
        "soft sphere SS12, equal spins": q.propagator_for(q.SoftSphere(1.0, K0), tau, "odd"),
        "AV18 1S0 at kF a = -1, opposite spins": q.propagator_for(V, tau, "all"),
    }
    for name, P in props.items():
        print(f"  {name:40s} r_feat={P.r_feat:.4f}  r_strong={P.r_strong:.4f}  "
              f"table to r={P.r_tab:.4f}  l_max={P.l_max}")
    # ln(rho/rho_0) for pairs that start and end at r, r' with cos(angle) c,
    # against the primitive -tau (V(r) + V(r'))/2 it replaces. -inf inside a
    # hard core.
    P = props["AV18 1S0 at kF a = -1, opposite spins"]
    r = np.array([0.02, 0.05, 0.1, 0.2, 0.4])
    exact = P.log_ratio(r, r, np.ones_like(r))
    prim = -tau * V(r)
    print("  AV18 1S0, r = r', c = 1:")
    for ri, e, p in zip(r, exact, prim):
        print(f"    kF r={ri:5.2f}   exact {e:+.4f}   primitive {p:+.4f}")
    P = props["hard sphere, opposite spins ('all')"]
    print("  hard sphere at r = r' = 0.99, 1.05, 1.2:",
          np.round(P.log_ratio(np.array([0.99, 1.05, 1.2]), np.array([0.99, 1.05, 1.2]),
                               np.ones(3)), 4))
    # The constants are the modules' defaults: assigning one here does not reach
    # the engine. Pass pp_tau_EF= per call; the step's own options (near_sqrt_tau,
    # multi_try, drift_cap_a) are PairProduct's arguments.
    for k, doc in PP_CONSTANTS.items():
        print(f"  {k:17s} = {getattr(q, k)!s:6s} {doc}")


# ################################################################################
# Sweep machinery, effort tiers, seeds
# ################################################################################

def example_sweep_infrastructure():
    """How sweeps run: workers, threads, seeds, effort tiers. No Monte Carlo."""
    # parallel: True = a process pool sized by resolve_n_workers ($QMC_WORKERS
    # if set, else the usable cores), False = serial in this process (the mode
    # to debug in), an int = that many workers, or an executor object
    # (mpi4py / dask) to run across nodes. Results do not depend on it.
    for p in (False, True, 4):
        print(f"  parallel={p!s:5s} -> {q.resolve_n_workers(p)} worker(s)")
    # threads_per_worker: numpy threads per worker (1 suits these sizes).
    # Seeds come from point_seed(seed_base, *coords), fixed in the parent, so
    # the worker count cannot change a point's random numbers.
    print("  point_seed(0, 'HS', 0.3) =", q.point_seed(0, "HS", 0.3),
          "  point_seed(1, 'HS', 0.3) =", q.point_seed(1, "HS", 0.3))
    # Effort tiers: adaptive_effort=True grades each point by its VMC
    # difficulty and raises the effort for marginal and hard points.
    # adaptive_effort=False keeps tier 0 but still reports the tier.
    for tier, eff in q.EFFORT_TIERS.items():
        print(f"  tier {tier}: {eff}")
    # effort_overrides: a flat dict applies to every tier, {tier: {...}} to one
    print("  resolve_effort(1, overrides={'n_taus': 5}) =",
          q.resolve_effort(1, overrides={"n_taus": 5}))
    print(f"  DMC_BLOCK_TRUST = {q.DMC_BLOCK_TRUST} (block_trust= per call)")
    # 'dmc_pp' keeps the tiers' walkers, production and rungs, drops PP_EFFORT's
    # items and floors its error bar at DMC_PP_BLOCK_TRUST[pp_node] instead
    print(f"  PP_EFFORT = {q.PP_EFFORT}, DMC_PP_BLOCK_TRUST = {q.DMC_PP_BLOCK_TRUST}")
    # On Windows, sweep processes run at SWEEP_PRIORITY ('below_normal': your
    # other work comes first, the sweep gets the rest) and are kept out of
    # efficiency mode on AC power (SWEEP_UNTHROTTLE_ON_AC); start_power_policy()
    # applies both to any script.
    print(f"  SWEEP_PRIORITY = {q.SWEEP_PRIORITY!r}, "
          f"SWEEP_UNTHROTTLE_ON_AC = {q.SWEEP_UNTHROTTLE_ON_AC}")
    # skip_on_error=True drops a point whose run raises ValueError (and a rerun
    # retries it); False raises. Method tags of old records: record_method.
    print("  record_method({'method': 'dmc', 'pair_propagator': True}) =",
          q.record_method({"method": "dmc", "pair_propagator": True}))


EXAMPLES = {
    "potentials": example_potentials,
    "polarized_vmc": example_polarized_vmc,
    "polarized_dmc": example_polarized_dmc,
    "polarized_pair": example_polarized_pair,
    "polarized_checks": example_polarized_checks,
    "polarized_sweep": example_polarized_sweep,
    "bertaina_fig1": example_bertaina_figure1,
    "balanced_runs": example_balanced_runs,
    "balanced_sweep": example_balanced_sweep,
    "bertaina_fig3": example_bertaina_figure3,
    "attractive_models": example_attractive_models,
    "bcs_runs": example_bcs_runs,
    "bcs_sweep": example_bcs_sweep,
    "gc10_fig3": example_gc10_figure3,
    "q2d_sweep": example_q2d_sweep,
    "pair_internals": example_pair_internals,
    "sweep_infrastructure": example_sweep_infrastructure,
}


def main(argv):
    global OUT_DIR, SHOW, PARALLEL
    args = list(argv)
    if "--show" in args:
        args.remove("--show")
        SHOW = True
    for flag in ("--out", "--parallel"):
        if flag in args:
            i = args.index(flag)
            value = args[i + 1]
            del args[i:i + 2]
            if flag == "--out":
                OUT_DIR = os.path.abspath(value)
            else:
                PARALLEL = int(value)
    if not SHOW:
        import matplotlib
        matplotlib.use("Agg")
    names = args or ["list"]
    if names == ["list"]:
        for name, fn in EXAMPLES.items():
            print(f"  {name:22s} {fn.__doc__.splitlines()[0]}")
        return
    if names == ["all"]:
        names = list(EXAMPLES)
    unknown = [n for n in names if n not in EXAMPLES]
    if unknown:
        raise SystemExit(f"unknown example(s) {unknown}; 'list' shows them")
    for name in names:
        print(f"\n=== {name}: {EXAMPLES[name].__doc__.splitlines()[0]}")
        t = time.time()
        EXAMPLES[name]()
        print(f"=== {name} done in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1:])
