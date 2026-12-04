"""Quantum Monte Carlo for the polarized p-wave Fermi gas.

Reproduces Bertaina, Tarallo & Pilati, Phys. Rev. A 107, 053305 (2023): a
Slater-Jastrow trial function, VMC, stochastic-reconfiguration optimization of
the Jastrow healing length, and fixed-node DMC extrapolated to tau -> 0, for
hard and soft spheres (HS / SS12 / SS24 / any K0) at any alpha = kF^3 v.

The code is the qmc package (qmc/README.md): the gas in qmc.gases.polarized,
its sweeps and figures in qmc.studies.polarized. This module re-exports their
public names and runs the Fig. 1 reproduction. docs/qmc_pwave_summary.tex
explains the methods.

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

import os

import numpy as np

from qmc.analysis import block_average, sr_tail_trend
from qmc.effort import (DMC_BLOCK_TRUST, DMC_PP_BLOCK_TRUST, EFFORT_TIERS, PP_EFFORT,
                        difficulty_tier, resolve_effort)
from qmc.gases.polarized import (DMC_N_MIN_FLOOR, choose_N, choose_tau, run_dmc,
                                 run_dmc_finite_size_check, run_dmc_population_check, run_vmc,
                                 sr_start_Rbar, weak_coupling_Rbar)
from qmc.methods.pair_product import PP_E_REF_WINDOW, PP_MAX_MULT, PP_TAU_EF
from qmc.methods.propagator import PP_NEAR_TAU_V, PairPropagator, propagator_for
from qmc.orbitals import magic_numbers
from qmc.paths import DATA_DIR, DIR
from qmc.potentials import (POTENTIAL_PRESETS, ArgonnePotential, HardSphere, PoschlTellerPotential,
                            SoftSphere, resolve_potential)
from qmc.power import SWEEP_PRIORITY, SWEEP_UNTHROTTLE_ON_AC
from qmc.records import DMC_METHODS, OWN_METHODS, print_attention_summary, record_method
from qmc.scattering import (R_via_residual, find_K0_for_v, p_wave_effective_range,
                            p_wave_phase_shift, p_wave_scattering_volume, s_wave_scattering,
                            soft_sphere_s_wave, tan_delta1, v_exact)
from qmc.studies.polarized import (PAPER_FIG1_DATA, load_paper_figure1_data, load_results,
                                   plot_figure1, plot_figure4, records_to_dataframe,
                                   reproduce_bertaina_figure1, sweep_and_compare,
                                   sweep_and_plot_polarized, sweep_polarized_tasks)
from qmc.sweep import estimate_N, point_seed, resolve_n_workers
from qmc.theory.polarized import delta_bmf, delta_linear, kF_from_alpha, pwave_parameters


def main():
    data_path = os.path.join(DIR, "MC_polarized.json")
    # N_vmc/N_dmc left at None: choose_N sizes the box per alpha and potential.
    # 'dmc' is the tau -> 0 extrapolation of the standard step.
    alphas = np.geomspace(.01, 2, 11)
    # The paper's own alpha grid (24 values, 1e-4 to 4), straight out of its
    # published Fig. 1 data -- available here to sweep on instead of `alphas`
    # when a point-by-point rather than curve-to-curve comparison is wanted.
    paper_alphas = np.unique(load_paper_figure1_data()["alpha"].to_numpy())
    #filter = paper_alphas < .015
    # 'dmc_pp' adds the pair-product step beside the standard 'dmc'; each is
    # cached under its own tag in data_path.
    df = reproduce_bertaina_figure1(methods=('vmc', 'dmc', 'dmc_pp'), alphas=paper_alphas,
                                    save_path=data_path)
    print(df)
    return


if __name__ == "__main__":
    main()
    #r = run_vmc('HS', .01, seed=0,verbose=True)
    #print(r)
