"""Simple, runnable examples of what the code does.

Each example is one use case in a few calls at small N and short runs: seconds
to a few minutes on one core, about eight minutes for all of them. The numbers
show what a call returns, not production quality. The production call is the
same call with the QUICK_* settings and N dropped, since the drivers' defaults
are the production settings. Every option of every driver is exercised and
checked in tests/test_examples.py; this module is the tour.

    python -m qmc.examples                 list the examples
    python -m qmc.examples polarized       run one (or several, by name)
    python -m qmc.examples all             run them all, in order
    options: --out DIR   keep the caches and figures in DIR (default: a
                         temporary directory, removed afterwards, and no figures)
             --show      show each figure (it blocks until closed)

The examples import from the package (qmc.gases, qmc.studies, qmc.theory and
the engine), the API underneath the root modules' re-exports. Nothing imports
this module.
"""
import argparse
import os
import sys
import tempfile
import time
from dataclasses import dataclass

import numpy as np

from qmc.analysis import block_average, blocked_ratio_error
from qmc.gases.bcs import run_dmc_bcs
from qmc.gases.polarized import run_dmc, run_vmc
from qmc.geometry import PeriodicBox
from qmc.methods.dmc import DMC, DriftDiffusion
from qmc.methods.pair_product import PP_E_REF_WINDOW, PP_MAX_MULT, PairProduct
from qmc.methods.vmc import VMC
from qmc.orbitals import RealPlaneWaves
from qmc.pairfunctions import LOCVJastrow
from qmc.potentials import PairPotential, PoschlTellerPotential, resolve_potential
from qmc.studies.balanced import reproduce_bertaina_figure3
from qmc.studies.bcs import plot_pairing_function
from qmc.studies.polarized import plot_figure4, sweep_and_plot_polarized
from qmc.studies.slab import sweep_and_plot_q2d
from qmc.system import Composition, System
from qmc.theory.balanced import eps_wellenhofer
from qmc.theory.polarized import delta_bmf, delta_linear
from qmc.wavefunctions import Jastrow, SlaterProduct, Trial


# Short runs. Production: drop these and leave N = None (auto-selected, >= 33).
QUICK_VMC = dict(sr_n_iters=3, sr_n_samples=100, prod_n_equil=50, prod_n_prod=400,
                 adaptive_effort=False)
QUICK_DMC = dict(n_walkers=20, dmc_equil_gen=20, dmc_prod_gen=100, adaptive_effort=False,
                 sr_kwargs=dict(n_iters=3, n_samples_per_iter=100))
QUICK_PP = dict(pp_proj_equil_EF=0.3, pp_proj_prod_EF=0.6)     # the pair step projects in 1/E_F
QUICK_VMC_BAL = dict(sr_n_outer=3, sr_n_samples=100, prod_n_equil=50, prod_n_prod=400,
                     adaptive_effort=False)
QUICK_DMC_BAL = dict(n_walkers=20, dmc_equil_gen=20, dmc_prod_gen=100, adaptive_effort=False,
                     vmc_n_equil=50, vmc_n_prod=400,
                     sr_kwargs=dict(n_outer=3, n_samples_per_iter=100))
QUICK_DMC_BCS = dict(n_walkers=40, proj_equil_EF=0.5, proj_prod_EF=2.0, adaptive_effort=False,
                     vmc_n_equil=50, vmc_n_prod=400, sr_kwargs=dict(n_iters=3, n_samples=150))


@dataclass
class Run:
    """Where an example puts its files, and whether figures are shown."""
    dir: str                    # sweep caches (and figures, when kept)
    keep_figures: bool = False
    show: bool = False

    def cache(self, name):
        return os.path.join(self.dir, name)

    def figure(self, name):
        return os.path.join(self.dir, name) if self.keep_figures else None


def _show_record(r, keys):
    for k in keys:
        if k in r:
            v = r[k]
            if isinstance(v, float):
                v = f"{v:.5g}"
            elif isinstance(v, (list, tuple)) and v and isinstance(v[0], float):
                v = "[" + ", ".join(f"{x:.4g}" for x in v) + "]"
            print(f"    {k:28s} {v}")


# ################################################################################
# The examples
# ################################################################################

def scattering(run):
    """Two-body input: each potential's scattering parameters, which fix the
    couplings and the theory curves. Deterministic, seconds."""
    # Presets have diameter Rs = 1, the unit of length. resolve_potential gives
    # (K0, v, R): strength, p-wave scattering volume, p-wave effective range.
    for pot in ("HS", "SS12", "SS24", "SS6", 2.0):     # 'SS<n>' has v = Rs^3/n; a bare K0
        K0, v, R = resolve_potential(pot)
        print(f"  {pot!s:5s} K0={'inf' if K0 is None else f'{K0:.4f}':7s} v={float(v):.5f}  "
              f"R={float(R):.5f}")
    # Any PairPotential integrates its own a, r_e, v, R, of either sign.
    P = PoschlTellerPotential(0.5, 1.0)
    print(f"  Poschl-Teller (v0=0.5, mu=1): a={P.scattering_length():+.4f}  "
          f"r_e={P.effective_range():+.4f}  v={P.pwave_scattering_volume():+.5f}")
    # Bertaina et al.'s Fig. 4: the soft sphere's v and R against K0
    plot_figure4(save_path=run.figure("figure4.png"), show=run.show)
    return resolve_potential("SS12")


def polarized(run):
    """One point of the polarized p-wave gas: VMC with an SR-optimized
    Jastrow, then fixed-node DMC extrapolated to tau -> 0, against the
    paper's beyond-mean-field series. Seconds."""
    alpha = 0.3
    t = time.time()
    r_vmc = run_vmc("SS12", alpha, N=7, seed=1, **QUICK_VMC)
    r_dmc = run_dmc("SS12", alpha, N=7, seed=2, **QUICK_DMC)
    print(f"  SS12, alpha = kF^3 v = {alpha}, N = 7  [{time.time() - t:.0f}s]")
    print(f"    VMC   Delta = {r_vmc['delta']:.4f} +/- {r_vmc['err']:.4f}")
    print(f"    DMC   Delta = {r_dmc['delta_dmc']:.4f} +/- {r_dmc['err_dmc']:.4f}"
          f"   (taus {', '.join(f'{x:.3g}' for x in r_dmc['tau_list'])})")
    print(f"    theory: linear {delta_linear(alpha):.4f}, with BMF {delta_bmf(alpha, 'SS12'):.4f}"
          "   (N = 7 has its own finite-size offset)")
    # A record is a flat dict: identity, value, error and every diagnostic.
    _show_record(r_dmc, ("method", "N", "L", "Rbar_opt", "difficulty_tier", "tau_fit_chi2_reduced"))
    return r_dmc


def pair_step(run):
    """Weak coupling with the pair-product step: exact two-body propagators
    let the time step follow 1/E_F instead of the core. Under a minute."""
    alpha = 0.05
    for label, kw in (("standard step", {}),
                      ("pair-product step", dict(pair_propagator=True, **QUICK_PP))):
        t = time.time()
        r = run_dmc("HS", alpha, N=7, seed=3, **kw, **QUICK_DMC)
        print(f"  HS, alpha = {alpha}, {label}  [{time.time() - t:.0f}s]")
        print(f"    tau_max E_F = {max(r['tau_list']) * r['EF']:.4f}   "
              f"Delta = {r['delta_dmc']:.4f} +/- {r['err_dmc']:.4f}")
    print(f"  theory with BMF: {delta_bmf(alpha, 'HS'):.4f}. The standard step's tau is capped "
          "near the core, so its projection time shrinks as alpha -> 0; the pair step's does not.")
    return r


def sweep(run):
    """A sweep cached as it runs and plotted against theory: the general
    driver every figure in the code is built on. About two minutes."""
    kw = dict(potentials=("HS", "SS12"), methods=("vmc", "dmc_pp"), N_vmc=7, N_dmc=7,
              save_path=run.cache("polarized.json"), vmc_kwargs=QUICK_VMC,
              dmc_kwargs=QUICK_DMC, dmc_pp_kwargs=QUICK_PP, parallel=False, verbose=False)
    t = time.time()
    df = sweep_and_plot_polarized([0.1, 0.3], xlim=(0, 0.5), plot_path=run.figure("sweep.png"),
                                  show=run.show, **kw)
    print(f"  2 potentials x 2 alphas x 2 methods  [{time.time() - t:.0f}s]")
    print(df[["potential", "alpha", "method", "N", "delta", "err"]].to_string(index=False))
    # Rerunning reads everything from the cache, so an interrupted sweep resumes.
    t = time.time()
    sweep_and_plot_polarized([0.1, 0.3], plot=False, **kw)
    print(f"  rerun from the cache  [{time.time() - t:.1f}s]")
    # parallel=True runs the points on a worker pool (below-normal priority);
    # seeds are fixed per point, so the results do not depend on it.
    # reproduce_bertaina_figure1 is this driver on the paper's grid and points.
    return df


def slab(run):
    """Confinement: the polarized gas in a slab, from bulk toward quasi-2D as
    gamma = kF Lz / 2 pi (the number of kz bands) falls. Under a minute."""
    t = time.time()
    df = sweep_and_plot_q2d(0.2, [0.6, 1.0], x="gamma", potentials=("HS",),
                            methods=("vmc", "dmc_pp"), save_path=run.cache("slab.json"),
                            N_vmc=9, N_dmc=9, vmc_kwargs=QUICK_VMC,
                            dmc_kwargs=dict(QUICK_DMC, n_walkers=40),
                            dmc_pp_kwargs=QUICK_PP, parallel=False, verbose=False,
                            plot_path=run.figure("slab.png"), show=run.show)
    print(f"  HS, alpha = 0.2, gamma = 0.6 and 1.0  [{time.time() - t:.0f}s]")
    print(df[["alpha", "gamma", "method", "N", "delta", "err"]].to_string(index=False))
    # crossover_q2d, coupling_q2d and clock_window_q2d are this code's slab
    # studies: the same driver at production settings.
    return df


def balanced(run):
    """A published figure: Bertaina et al.'s Fig. 3, the two-component
    hard-sphere gas with and without the same-spin channel. Under a minute."""
    t = time.time()
    df_inter, df_full = reproduce_bertaina_figure3(
        methods=("vmc", "dmc_pp"), kFas_full=[0.375], kFas_inter=[0.25],
        save_path=run.cache("balanced.json"), vmc_kwargs=QUICK_VMC_BAL, dmc_kwargs=QUICK_DMC_BAL,
        dmc_pp_kwargs=QUICK_PP, N_vmc=7, N_dmc=7, parallel=False, verbose=False,
        plot_path=run.figure("figure3.png"), show=run.show)
    print(f"  one point per configuration  [{time.time() - t:.0f}s]")
    print("  up-down only:\n" + df_inter[["kFas", "method", "eps", "err"]].to_string(index=False))
    print("  with same-spin:\n" + df_full[["kFas", "method", "eps", "err"]].to_string(index=False))
    print(f"  Wellenhofer et al. at kFas = 0.375 (with same-spin): {eps_wellenhofer(0.375):.4f}")
    # Production: reproduce_bertaina_figure3() on the paper's grids, N_up >= 33.
    return df_full


def attractive(run):
    """Pairing: the attractive gas with Jastrow-BCS nodes, after Gezerlis &
    Carlson. VMC optimizes the pairing function, DMC projects with its nodes.
    Under a minute."""
    t = time.time()
    r = run_dmc_bcs(-5.0, N_up=7, model="neutron", seed=9, **QUICK_DMC_BCS)
    print(f"  Poschl-Teller with the neutrons' a and r_e, kF a = -5, N = 14  "
          f"[{time.time() - t:.0f}s]")
    print(f"    E/E_FG  VMC {r['E_over_EFG_vmc']:.4f}   DMC {r['E_over_EFG_dmc']:.4f} "
          f"+/- {r['err_E_over_EFG_dmc']:.4f}")
    # [GC10] Fig. 2: the optimized pairing function along lattice directions
    plot_pairing_function(r, save_path=run.figure("pairing.png"), show=run.show)
    # Other models: 'cold-atom' (mu_r0=), 'fixed-re' (kF_re=), the Argonne ones
    # below; sweep_and_plot_bcs sweeps them, reproduce_gc10_figure3 and the other
    # reproduce_* drivers give the published figures.
    return r


def neutron_matter(run):
    """A realistic interaction: [GC10]'s AV4' Hamiltonian, with the pair-product
    step through the core and the first-order odd-wave correction. A few
    minutes, mostly the Argonne pair functions and propagator tables."""
    t = time.time()
    r = run_dmc_bcs(-2.5, N_up=7, model="av4p-av18s", include_same_species=True, seed=10,
                    pair_propagator=True, **QUICK_DMC_BCS)
    print(f"  AV18 singlet + AV4' triplet, kF a = -2.5, N = 14  [{time.time() - t:.0f}s]")
    _show_record(r, ("E_over_EFG_dmc", "odd_wave_mixed", "odd_wave_vmc", "odd_wave_extrap",
                     "E_over_EFG_dmc_corrected", "err_E_over_EFG_dmc_corrected"))
    return r


class GaussianCore(PairPotential):
    """V(r) = V0 exp(-(r/b)^2). A new potential needs only __call__ and range;
    its scattering parameters, LOCV Jastrow and pair propagator follow."""

    def __init__(self, V0, b):
        self.V0, self.b, self.range = float(V0), float(b), float(b)

    def __call__(self, r):
        return self.V0 * np.exp(-(np.asarray(r, dtype=float) / self.b) ** 2)


def custom(run):
    """Build a system from the engine's parts: a new potential, a box, a
    Slater-Jastrow trial, VMC, and DMC with either step. Under a minute."""
    V = GaussianCore(V0=50.0, b=0.5)
    N, L, tau, W = 7, 6.0, 0.01, 50
    system = System(PeriodicBox.cube(L), Composition((N,)), {0: V})   # one species, one channel
    orbitals = RealPlaneWaves.closed_shells(N, L)
    trial = Trial(SlaterProduct([orbitals]), Jastrow({0: LOCVJastrow(V, 0.45 * L)}))
    kF = (6 * np.pi**2 * N / L**3) ** (1 / 3)
    EF, T0 = 0.5 * kF**2, orbitals.kinetic()
    alpha = kF**3 * V.pwave_scattering_volume()
    print(f"  Gaussian core: v = {V.pwave_scattering_volume():.5f}, "
          f"R = {V.pwave_effective_range():.4f}; N = {N}, alpha = {alpha:.4f}")

    def delta(E):
        return (E - T0) / (N * EF)

    vmc = VMC(system, trial, np.random.default_rng(1), n_chains=W)
    vmc.equilibrate(200)
    E_vmc, err = block_average(vmc.sample(400, "E")["E"].mean(axis=1))
    print(f"    VMC                      Delta = {delta(E_vmc):.4f} +/- {err / (N * EF):.4f}")
    steps = (("standard step", DriftDiffusion(), {}),
             ("pair-product step", PairProduct.for_system(system, tau),
              dict(max_mult=PP_MAX_MULT, e_ref_window=PP_E_REF_WINDOW)))
    for label, step, kw in steps:
        dmc = DMC(system, trial, step, tau, W, np.random.default_rng(2), **kw)
        res = dmc.run(vmc.R.copy(), E_vmc, n_equil=100, n_prod=400)
        E, err = blocked_ratio_error(res.gen_wE, res.gen_w)
        print(f"    DMC, {label:18s}  Delta = {delta(E):.4f} +/- {err / (N * EF):.4f}"
              f"   (one tau = {tau}; the drivers extrapolate tau -> 0)")
    print(f"    theory: linear {delta_linear(alpha):.4f}, with BMF {delta_bmf(alpha, V):.4f}")
    # qmc/README.md, "Adding things", says what else plugs in this way.
    return delta(E)


EXAMPLES = {
    "scattering": scattering,
    "polarized": polarized,
    "pair_step": pair_step,
    "sweep": sweep,
    "slab": slab,
    "balanced": balanced,
    "attractive": attractive,
    "neutron_matter": neutron_matter,
    "custom": custom,
}


def _first_line(fn):
    return " ".join(fn.__doc__.split("\n\n")[0].split())


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m qmc.examples",
                                     description="Simple examples of what the code does.")
    parser.add_argument("names", nargs="*", help="example names, or 'all'; none lists them")
    parser.add_argument("--out", help="keep caches and figures in this directory")
    parser.add_argument("--show", action="store_true", help="show each figure")
    args = parser.parse_args(argv)
    if not args.names:
        for name, fn in EXAMPLES.items():
            print(f"{name:15s} {_first_line(fn)}")
        return 0
    names = list(EXAMPLES) if args.names == ["all"] else args.names
    unknown = [n for n in names if n not in EXAMPLES]
    if unknown:
        parser.error(f"unknown example(s) {unknown}; choose from {list(EXAMPLES)} or 'all'")

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from qmc.power import start_power_policy
    start_power_policy()          # below-normal priority: your other work comes first
    with tempfile.TemporaryDirectory() as tmp:
        out = args.out or tmp
        os.makedirs(out, exist_ok=True)
        run = Run(out, keep_figures=args.out is not None, show=args.show)
        for name in names:
            print(f"=== {name}: {_first_line(EXAMPLES[name])}")
            t = time.time()
            EXAMPLES[name](run)
            plt.close("all")
            print(f"=== {name} done in {time.time() - t:.0f}s\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
