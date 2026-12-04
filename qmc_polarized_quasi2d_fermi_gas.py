"""Quantum Monte Carlo for the polarized gas in a periodic slab.

An L x L x Lz box, periodic in all three directions, Lz shorter than L.
Sweeping gamma = kF Lz/(2 pi), the count of occupied kz bands, at fixed
coupling runs from the bulk equation of state to the single-band quasi-2D
limit. Orbitals are plane waves in every direction (kz = 2 pi nz/Lz, nz = 0
allowed), so the bulk local energy applies unchanged; minimum image acts in
all three directions, so Lz/2 usually sets the box-safety and healing limits.

DENSITY: the box holds the density the slab's own band structure gives at
threshold kF (_rho_at), not the bulk kF^3/(6 pi^2), so kF is the
actual Fermi threshold and alpha the coupling at the Fermi surface.

CONFINEMENT INPUT: gamma only; Lz = 2 pi gamma/kF is derived (resolve_Lz) and
recorded. The box-safety floor gamma >= safety Rs kF/pi grows as alpha^(1/3).

The code is the qmc package (qmc/README.md): the gas in qmc.gases.slab, its
sweeps and figures in qmc.studies.slab. This module re-exports their public
names and runs the two exploration sweeps.

THEORY: eps_mf_range_q2d (mean field plus range, any band count),
eps_bmf2_q2d (full second order, single band), and their truncation
bands (theory_bands_q2d).

DMC: run_dmc_q2d, with the polarized gas's effort policy; pair_propagator=True
takes the pair-product step, with tau capped so the pair table fits in half the
shorter box side (pp_tau_cap_q2d).

DRIVERS: sweep_and_plot_q2d is the general driver, with the interface of the
polarized and balanced ones (THE GENERAL DRIVERS in qmc.studies.polarized)
plus x: gamma sweeps at fixed alpha or alpha sweeps at fixed gamma, a panel
per fixed value. Potentials as in the polarized gas ('HS', 'SS<n>', a bare
K0). Three wrappers give this code's slab results: crossover_q2d (gamma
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

import os

import numpy as np

from qmc.gases.slab import (PP_Q2D_TABLE_MARGIN, choose_N_q2d, pp_tau_cap_q2d, resolve_Lz,
                            run_dmc_population_check_q2d, run_dmc_q2d, run_vmc_q2d)
from qmc.orbitals import find_valid_N_slab, signed_band_count, slab_orbital_set
from qmc.paths import DIR
from qmc.studies.slab import (Q2D_CLOCK_GAMMA_MAX, clock_window_q2d, coupling_q2d, crossover_q2d,
                              plot_alpha_q2d, plot_gamma_q2d, records_to_dataframe_q2d,
                              sweep_alpha_q2d, sweep_and_plot_q2d, sweep_gamma_q2d,
                              sweep_q2d_tasks)
from qmc.theory.slab import (ZETA3, _rho_at, eps_bmf2_q2d, eps_mf_range_q2d, theory_bands_q2d,
                             theory_coefficients_q2d)

# former names, kept for existing scripts
eps_bmf2_q2d_periodic, theory_bands_q2d_periodic = eps_bmf2_q2d, theory_bands_q2d
theory_coefficients_q2d_periodic, _rho_periodic_at = theory_coefficients_q2d, _rho_at
quantized_orbital_set_periodic, find_valid_N_periodic = slab_orbital_set, find_valid_N_slab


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
