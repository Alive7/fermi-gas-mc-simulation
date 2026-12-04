"""Quantum Monte Carlo for the spin-balanced two-component Fermi gas.

HARD SPHERES: Sec. V of Bertaina, Tarallo & Pilati, PRA 107, 053305 (2023).
N_up = N_down; a hard sphere between opposite spins always, and between equal
spins either not at all (include_same_species=False) or the same sphere. The
up-down sphere acts in every partial wave, so the interspecies-only gas keeps
the p-wave of the M_S = 0 triplet, a third of the full model's p-wave term;
the difference between the two is the equal-spin two thirds. Benchmarked
against Wellenhofer, Drischler & Schwenk's fourth-order expansion, by channel
(eps_dilute_ere, hs_ere_parameters). Two Slater determinants times a Jastrow
with an opposite-spin and an optional same-spin channel.

ATTRACTIVE WELLS: kF a < 0 through unitarity with Carlson's Jastrow-BCS trial
function: the Poschl-Teller families and [GC10]'s Argonne Hamiltonians with
its odd-wave correction, and drivers for the published figures.

The code is the qmc package (qmc/README.md): the gases in qmc.gases.balanced
and qmc.gases.bcs, their sweeps and figures in qmc.studies.balanced and
qmc.studies.bcs. This module re-exports their public names and runs a figure
reproduction.

QUICK START
    r = run_dmc_balanced(0.5, N_up=19)
    sweep_and_plot_balanced({True: [0.5, 0.75], False: [0.25, 0.5]})
    r = run_dmc_bcs(-10.0, model='neutron')
    sweep_and_plot_bcs([-1, -2.5, -5], models=('av18-1s0', 'av4p-av18s'))

UNITS: hbar = m = 1. kF from the total density, (3 pi^2 n)^(1/3);
eps = E/(N E_F), 3/5 for the free gas.
"""

import os

import numpy as np

from qmc.gases.balanced import (run_dmc_balanced, run_dmc_population_check_balanced,
                                run_vmc_balanced)
from qmc.gases.bcs import (ARGONNE_MODELS, GC10_NEUTRON_A_FM, GC10_NEUTRON_RE_FM,
                           ODD_WAVE_R_CUT_FM, bcs_initial_alphas, bcs_initial_pairing,
                           bcs_odd_wave_weight, bcs_opposite_spin_odd_potential, bcs_potential,
                           bcs_same_spin_potential, choose_tau_bcs, pwave_energy_leading_order,
                           rescale_odd_wave_errors, run_dmc_bcs, run_vmc_bcs)
from qmc.paths import DATA_DIR, DIR
from qmc.potentials import ArgonnePotential, PoschlTellerPotential
from qmc.studies.balanced import (PAPER_FIG3_DATA, load_paper_figure3_data, load_results_balanced,
                                  plot_figure3, records_to_dataframe_balanced,
                                  reproduce_bertaina_figure3, sweep_and_plot_balanced,
                                  sweep_balanced, sweep_balanced_tasks)
from qmc.studies.bcs import (ABCG04_CROSSOVER, ABCG04_REFERENCE, BCS_MODEL_STYLE, CHANG04_TABLE3,
                             GC10_FIG1_PT_DIGITIZED, GC10_FIG3_KFA, GC10_FIG3_PP_KFA_MIN,
                             GC_REFERENCE, GC_REFERENCE_READING_ERR, PAPER_FIGURE_DRIVERS,
                             bcs_ere_parameters, bcs_pairing_from_record, plot_bcs, plot_eos_bcs,
                             plot_pairing_function, records_to_dataframe_bcs,
                             reproduce_chang2004_crossover, reproduce_fgg12_effective_range,
                             reproduce_gc08_cold_atoms, reproduce_gc10_figure1,
                             reproduce_gc10_figure3, sweep_and_plot_bcs, sweep_bcs,
                             sweep_bcs_tasks)
from qmc.theory.balanced import (delta_wellenhofer, eps_dilute_ere, eps_dilute_expansion,
                                 eps_wellenhofer, hs_ere_parameters, xi_unitary_fgg12)
from qmc.theory.bcs import bcs_gap_finite_range, bcs_leggett_contact


def main():
    data_path = os.path.join(DIR, "MC_balanced.json")
    # Modest demo range (DMC cost here is roughly 2x the polarized module's
    # at matched N_up, from the two separate NxN determinants, plus the
    # N_up*N_down cross-Jastrow pairs) -- widen kFas_list for a fuller
    # reproduction; see the module docstring.
    kFas_list = np.linspace(0.5, 1.3, 5)
    # The paper's own kF*as grids, straight out of its published Fig. 3 data.
    # The two blocks sit on DIFFERENT grids and describe different physics, so
    # they are kept apart rather than merged into one array: _full is the
    # paper's own DMC with the intraspecies channel ON (up-up, down-down and
    # up-down), _inter the interspecies-only literature data it compares
    # against. Pair each with the matching include_same_species option when
    # sweeping on them; plot_figure3 draws both published sets regardless.
    _paper_fig3 = load_paper_figure3_data()
    _is_full = _paper_fig3["include_same_species"].to_numpy(dtype=bool)
    paper_kFas_full = np.unique(_paper_fig3["kFas"].to_numpy()[_is_full])
    paper_kFas_inter = np.unique(_paper_fig3["kFas"].to_numpy()[~_is_full])
    # 'dmc_pp' adds the pair-product step beside the standard
    # 'dmc'; each is cached under its own tag in data_path.
    df_inter, df_full = reproduce_bertaina_figure3(
        methods=('vmc', 'dmc', 'dmc_pp'), kFas_full=paper_kFas_full,
        kFas_inter=paper_kFas_inter, save_path=data_path)
    print(df_full)
    return


if __name__ == "__main__":
    #main()
    reproduce_gc10_figure3()