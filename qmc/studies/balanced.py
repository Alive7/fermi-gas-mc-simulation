"""Sweeps, tidy frames and figures of the balanced hard-sphere gas: Bertaina,
Tarallo & Pilati's Fig. 3 (E/N against kF as, with and without the same-spin
channel) over the published points and Wellenhofer et al.'s expansion.
"""

import json
import os

import numpy as np
import pandas as pd

from qmc.gases.balanced import run_dmc_balanced, run_vmc_balanced
from qmc.gases.polarized import DMC_N_MIN_FLOOR, choose_N
from qmc.methods.pair_product import PP_NODE
from qmc.paths import DATA_DIR, DIR
from qmc.plotting import _data_axis_bound, _plot_own_methods, own_method_legend_handles
from qmc.records import (OWN_METHODS, RECORD_ARGS, _concat_results, _filter_values,
                         _method_plan, _records_to_frame, _resolve_methods, _rows_requested)
from qmc.sweep import _sweep_points, estimate_N
from qmc.theory.balanced import eps_dilute_ere, eps_wellenhofer, hs_ere_parameters


def records_to_dataframe_balanced(records):
    """Tidy frame of balanced records. K_fermi is the run's closed-shell Fermi
    wave vector (identical for both species), a diagnostic distinct from the
    density-defined kF used for EF/eps/delta."""
    # include_same_species is coerced so a record holding 1 or "True" still
    # matches the boolean the plots filter on.
    return _records_to_frame(records, ("kFas", "alpha", "include_same_species", "N_up", "N", "Rs",
                                       "kF", "EF", "L", "K_fermi", "Rbar_ud_opt", "Rbar_ss_opt"),
                             has_eps=True, coerce={"include_same_species": bool})


def load_results_balanced(save_path=os.path.join(DIR, "qmc_balanced_sweep_results.json")):
    with open(save_path) as f:
        records = json.load(f)
    return records_to_dataframe_balanced(records)


def sweep_balanced(kFas_list, include_same_species_options=(True, False), methods=("vmc",),
                    N_vmc=None, N_dmc=None,
                    save_path=os.path.join(DIR, "qmc_balanced_sweep_results.json"),
                    vmc_kwargs=None, dmc_kwargs=None,
                    seed_base=0, verbose=True, return_only=None, skip_on_error=True,
                    parallel=True, threads_per_worker=1, dmc_pp_kwargs=None):
    """
    Sweep kFas (and, by default, both include_same_species options) for each
    method, cached in save_path and resumed on rerun, as sweep_and_compare
    does (methods 'vmc', 'dmc', 'dmc_pp'; return_only, skip_on_error and
    parallel as there). Seeds come from point_seed(seed_base, kFas,
    include_same_species). Returns the tidy frame of the cache.
    """
    df = _sweep_points(
        [dict(kFas=k, include_same_species=bool(s))
         for s in include_same_species_options for k in kFas_list],
        _balanced_runners(N_vmc, N_dmc, vmc_kwargs, dmc_kwargs, dmc_pp_kwargs), methods, save_path,
        seed_base=seed_base, parallel=parallel, threads_per_worker=threads_per_worker,
        skip_on_error=skip_on_error, verbose=verbose, **_BALANCED_SWEEP_SPEC)
    return _filter_values(df, "kFas", return_only)


def _balanced_runners(N_vmc, N_dmc, vmc_kwargs, dmc_kwargs, dmc_pp_kwargs):
    """The method -> (driver, kwargs, N_up) table of the hard-sphere sweeps,
    with dmc_pp's node treatment explicit."""
    return {"vmc": (run_vmc_balanced, vmc_kwargs or {}, N_vmc),
            "dmc": (run_dmc_balanced, dmc_kwargs or {}, N_dmc),
            "dmc_pp": (run_dmc_balanced, {**(dmc_kwargs or {}), "pp_node": PP_NODE,
                                          **(dmc_pp_kwargs or {}), "pair_propagator": True},
                       N_dmc)}


def _balanced_particles(p, kw, N_up):
    if N_up is None:
        N_up = estimate_N(choose_N, p["kFas"] ** 3 / 3, 'HS',
                          n_min_floor=kw.get("n_min_floor", DMC_N_MIN_FLOOR))
    return None if N_up is None else 2 * N_up


_BALANCED_SWEEP_SPEC = dict(
    n_arg="N_up", particles=_balanced_particles,
    describe=lambda p: (f"kFas={p['kFas']:.4g} "
                        f"({'full' if p['include_same_species'] else 'interspecies-only'})"),
    quantity="eps", label_fields=("kFas", "N_up", "include_same_species"),
    to_dataframe=records_to_dataframe_balanced, record_args=RECORD_ARGS)


def sweep_balanced_tasks(tasks, N_vmc=None, N_dmc=None,
                         save_path=os.path.join(DIR, "qmc_balanced_sweep_results.json"),
                         vmc_kwargs=None, dmc_kwargs=None, dmc_pp_kwargs=None, seed_base=0,
                         verbose=True, skip_on_error=True, parallel=True, threads_per_worker=1):
    """sweep_balanced for an explicit task list, run as ONE sweep on one worker
    pool: (kFas, include_same_species, methods) tuples, methods a tag or a tuple
    of tags, so the two configurations can sit on different grids (as in the
    paper's Fig. 3) or take different methods. A point listed twice runs the
    union of its methods. Points, seeds and records are those sweep_balanced
    gives (kFas is used as passed, so a numpy grid seeds as it does there).
    Returns the frame of every cached record."""
    by_point = {}
    for kFas, same, meths in tasks:
        by_point.setdefault((kFas, bool(same)), (dict(kFas=kFas, include_same_species=bool(same)), []))[1].extend(
            (meths,) if isinstance(meths, str) else meths)
    return _sweep_points(
        [p for p, _ in by_point.values()],
        _balanced_runners(N_vmc, N_dmc, vmc_kwargs, dmc_kwargs, dmc_pp_kwargs), (), save_path,
        point_methods=[ms for _, ms in by_point.values()], seed_base=seed_base, parallel=parallel,
        threads_per_worker=threads_per_worker, skip_on_error=skip_on_error, verbose=verbose,
        **_BALANCED_SWEEP_SPEC)


# ################################################################################
# The paper's own published data for Fig. 3
# ################################################################################

PAPER_FIG3_DATA = "eosP0_hs_intra-inter.dat"

# EFG/N = (3/10m)(hbar kF)^2 = (3/5) EF is the ideal-gas energy per particle the
# .dat normalizes by; this code's eps is E/(N*EF). One factor of 3/5 converts.
_EFG_PER_EF = 0.6


def load_paper_figure3_data(path=None):
    """The published data behind the paper's Fig. 3
    (eosP0_hs_intra-inter.dat), both fixed-node DMC: the paper's full model
    (include_same_species=True, blue circles) and the interspecies-only data it
    takes from earlier work (False, black crosses; `source` says which). The
    file's E/N is in units of (3/5)EF, so eps = 0.6 * value; err is the total
    error (statistical and finite-size in quadrature where both are given).

    Returns include_same_species, kFas, eps, err, eps_EFG, source.
    """
    path = path or os.path.join(DATA_DIR, PAPER_FIG3_DATA)
    same_species = None
    source = None
    rows = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            s = line.strip()
            if s.startswith("#"):
                low = s.lower()
                if "no intraspecies" in low:
                    same_species, source = False, "literature (see docstring)"
                elif "up-up" in low and "up-down" in low:
                    same_species, source = True, "Bertaina, Tarallo & Pilati (2023)"
                continue
            if not s:
                continue
            if same_species is None:
                raise ValueError(f"{path}:{lineno}: data row before any block header.")
            parts = s.split()
            if len(parts) == 4:        # kFa, E/N, stat err, size err
                kfa, e, err = float(parts[0]), float(parts[1]), float(np.hypot(float(parts[2]), float(parts[3])))
            elif len(parts) == 3:      # kFa, E/N, single error bar
                kfa, e, err = float(parts[0]), float(parts[1]), float(parts[2])
            else:
                raise ValueError(f"{path}:{lineno}: expected 3 or 4 columns, got {len(parts)}.")
            rows.append(dict(include_same_species=same_species, kFas=kfa,
                              eps=_EFG_PER_EF * e, err=_EFG_PER_EF * err,
                              eps_EFG=e, source=source))

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"{path}: no data rows parsed.")
    got = set(df["include_same_species"])
    if got != {True, False}:
        raise ValueError(f"{path}: expected both interaction blocks, parsed {got}.")
    return df


# Fig. 3: shape is the channel (circle with intra, cross only inter) in both
# layers, which are told apart by lightness and size (published large and
# pale). This code's cross is the filled "X", since the stroke "x" has no face
# to carry the method fill.
PAPER_FIG3_MARKER = {True: "o", False: "x"}
OWN_FIG3_MARKER = {True: "o", False: "X"}
FIG3_PALE_COLOR = {True: "#a3b8f2", False: "#9a9a9a"}
PAPER_FIG3_MS, OWN_FIG3_MS = 11.0, 6.5
PAPER_FIG3_FACE_ALPHA = 0.4
# stroke markers, coloured on the edge
_FIG3_UNFILLED_MARKERS = ("x", "+", "1", "2", "3", "4", "|", "_")
FIG3_CASE_COLOR = {True: "#1f4fd8", False: "#000000"}
FIG3_CASE_LABEL = {True: "with intra", False: "only inter"}


def _concat_results_balanced(results):
    """_concat_results keyed on (kFas, include_same_species, method, N_up);
    include_same_species keeps the interspecies-only and full sweeps apart."""
    return _concat_results(results, records_to_dataframe_balanced,
                            dedupe_on=("kFas", "include_same_species", "method", "N_up"))


def plot_figure3(results, save_path=None,
                  kFas_max=None, show=True, select_kFas=None, jmax_list=(2, 3, 4),
                  methods=OWN_METHODS, show_paper_data=True, inter_only_curves="auto",
                  title="auto", xlim=None, ylim=None):
    """
    The paper's Fig. 3: the balanced hard-sphere equation of state against
    kF*as, in units of (3/5)EF as published (top axis: alpha = (kF as)^3/3).
    Colour and shape are the channel (blue circle with intra, black cross
    only inter); the published layer is large and pale, this code's small and
    saturated with fill marking the method.

    Theory: the paper's Eq. (8) for the full model, and for the
    interspecies-only gas its own expansion from third order on (it keeps the
    M_S = 0 p wave, C3 = 0.172 against 0.384; orders 1-2 are shared), each
    drawn when the plot holds that configuration's points
    (inter_only_curves='auto'; True/False forces it).

    results may be one result set or a list of several (concatenated), so
    the two configurations' different grids can share a panel. methods selects
    this code's points (OWN_METHODS); show_paper_data toggles the published
    layer. The axis is [0, kFas_max]; xlim = (lo, hi) overrides it, ylim the
    default (1, auto); jmax_list=() drops the theory. title='auto' names the
    paper when its data are drawn.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba

    methods = _resolve_methods(methods, "plot_figure3(methods=...)")

    df = _concat_results_balanced(results)
    df = _filter_values(df, "kFas", select_kFas)

    if xlim is not None:
        kFas_min, kFas_max = xlim
    else:
        kFas_min = 0
        if kFas_max is None:
            kFas_max = _data_axis_bound(df, "kFas", methods,
                                         ref_bound=1.2 if show_paper_data else None,
                                         pad=1.04, fallback=2.2)
    kFas_fine = np.linspace(max(1e-3, kFas_min), kFas_max, 400)

    fig, ax = plt.subplots(figsize=(7.4, 5.8))

    order_style = {1: ('#7f7f7f', (0, (1, 1)), '1st order'),
                   2: ('#17becf', '-',  '2nd order'),
                   3: ('#2ca02c', '--', '3rd order'),
                   4: ('#d62790', '-.', '4th order')}
    # theory for the configurations on the plot; the paper's own points bring both
    configs = set(bool(v) for v in df["include_same_species"]) if not df.empty else set()
    if show_paper_data:
        configs = {True, False}
    draw_inter = (False in configs) if inter_only_curves == "auto" else bool(inter_only_curves)
    draw_full = (True in configs) or not draw_inter
    for jmax in jmax_list:
        color, ls, lbl = order_style.get(jmax, ('#333333', '-', f'jmax={jmax}'))
        split = draw_inter and jmax >= 3
        if draw_full or jmax < 3:
            ax.plot(kFas_fine, eps_wellenhofer(kFas_fine, jmax=jmax) / _EFG_PER_EF,
                    ls=ls, color=color, lw=1.5, label=lbl + (', with intra' if split else ''),
                    zorder=2)
        if split:
            ax.plot(kFas_fine, eps_dilute_ere(**hs_ere_parameters(kFas_fine, False), jmax=jmax)
                    / _EFG_PER_EF, ls=ls, color=FIG3_CASE_COLOR[False], lw=1.2,
                    label=f'{lbl}, only inter', zorder=2)

    if show_paper_data:
        try:
            paper = load_paper_figure3_data()
        except (OSError, ValueError) as e:
            print(f"plot_figure3: paper data not overlaid ({e})")
        else:
            paper = paper[(paper["kFas"] >= kFas_min) & (paper["kFas"] <= kFas_max)]
            for case in (True, False):
                pts = paper[paper["include_same_species"] == case]
                if pts.empty:
                    continue
                mk = PAPER_FIG3_MARKER[case]
                filled = mk not in _FIG3_UNFILLED_MARKERS
                pale = FIG3_PALE_COLOR[case]
                ax.errorbar(pts["kFas"], pts["eps_EFG"], yerr=pts["err"] / _EFG_PER_EF,
                             fmt=mk, ms=PAPER_FIG3_MS, linestyle='none',
                             mfc=(to_rgba(pale, PAPER_FIG3_FACE_ALPHA) if filled else 'none'),
                             mec=pale, mew=1.8,
                             ecolor=pale, elinewidth=1.1, capsize=3,
                             zorder=3, label=f'QMC: {FIG3_CASE_LABEL[case]} (paper)')

    if methods and not df.empty:
        # Clipped to the panel like the published overlay is: a point drawn
        # beyond kFas_max is invisible but still drags the y autoscale.
        df = df[(df["kFas"] >= kFas_min) & (df["kFas"] <= kFas_max)]
        df = df.assign(eps_EFG=df["eps"] / _EFG_PER_EF,
                        err=df["err"] / _EFG_PER_EF)
        for case in (True, False):
            _plot_own_methods(ax, df, df["include_same_species"] == case,
                               "kFas", "eps_EFG", FIG3_CASE_COLOR[case],
                               OWN_FIG3_MARKER[case], methods, ms=OWN_FIG3_MS, zorder=6)

    ax.set_xlim(kFas_min, kFas_max)
    ax.set_ylim(*(ylim if ylim is not None else (1.0, None)))
    ax.set_xlabel(r'$k_F a_s$', fontsize=12)
    ax.set_ylabel(r'$E/N$   (units of $3E_F/5$)', fontsize=12)

    secax = ax.secondary_xaxis('top', functions=(lambda x: x**3 / 3.0,
                                                  lambda a: np.cbrt(3.0 * a)))
    secax.set_xlabel(r'$\alpha = k_F^3 v$', fontsize=11)
    secax.set_xticks([t for t in (0.0, 0.021, 0.171, 0.576) if t <= kFas_max**3 / 3.0])

    if title == "auto":
        title = ('Spin-balanced Fermi gas equation of state\n'
                 '(reproduction of Bertaina, Tarallo, Pilati, PRA 107, 053305 (2023), Fig. 3)'
                 if show_paper_data else 'Spin-balanced hard-sphere Fermi gas equation of state')
    if title:
        ax.set_title(title, fontsize=10.5, pad=32)

    handles, labels = ax.get_legend_handles_labels()
    drawn = set(df["method"]) if not df.empty else set()     # only the methods drawn
    for h in own_method_legend_handles([m for m in methods if m in drawn], marker='o'):
        handles.append(h)
        labels.append(h.get_label())
    ax.legend(handles, labels, fontsize=8.5, loc='upper left')
    ax.grid(alpha=0.2)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    return fig


def sweep_and_plot_balanced(kFas, include_same_species_options=(True, False), methods=("vmc", "dmc"),
                            save_path=os.path.join(DIR, "MC_balanced.json"), N_vmc=None,
                            N_dmc=None, vmc_kwargs=None, dmc_kwargs=None, dmc_pp_kwargs=None,
                            parallel=True, seed_base=0, verbose=True, plot=True, plot_path=None,
                            show=True, title="auto", xlim=None, ylim=None, theory=True,
                            show_paper_data=False, jmax_list=(2, 3, 4), **sweep_kwargs):
    """The general driver of the hard-sphere balanced gas (see THE GENERAL
    DRIVERS in qmc.studies.polarized): sweep any kF*as, configurations and
    methods as ONE sweep, then plot them against each configuration's own
    dilute expansion at the orders in jmax_list (plot_figure3).

    kFas: a list, run for every option in include_same_species_options, or a
    dict {include_same_species: list} for configurations on different grids.
    A methods plan {method: kFas} applies to both configurations.
    Cached in save_path (default MC_balanced.json in the project directory, so points
    already there are reused). show_paper_data overlays Bertaina et al.'s
    points; plot_path=None shows without saving. sweep_kwargs go to
    sweep_balanced_tasks (threads_per_worker, skip_on_error). Returns the frame
    of the requested points."""
    all_methods, methods_at = _method_plan(methods, "sweep_and_plot_balanced(methods=...)")
    grids = ({bool(k): list(v) for k, v in kFas.items()} if isinstance(kFas, dict)
             else {bool(o): list(kFas) for o in include_same_species_options})
    tasks = [(k, flag, methods_at(k)) for flag, ks in grids.items() for k in ks]
    tasks = [t for t in tasks if t[-1]]
    df = sweep_balanced_tasks(tasks, N_vmc=N_vmc, N_dmc=N_dmc, save_path=save_path,
                              vmc_kwargs=vmc_kwargs, dmc_kwargs=dmc_kwargs,
                              dmc_pp_kwargs=dmc_pp_kwargs, seed_base=seed_base, verbose=verbose,
                              parallel=parallel, **sweep_kwargs)
    df = _rows_requested(df, tasks, ("kFas", "include_same_species"))
    if plot:
        plot_figure3([df], methods=all_methods, show_paper_data=show_paper_data, xlim=xlim,
                     ylim=ylim, jmax_list=jmax_list if theory else (), title=title,
                     save_path=plot_path, show=show)
    return df


def reproduce_bertaina_figure3(methods=("vmc", "dmc", "dmc_pp"), kFas_full=None,
                               kFas_inter=None, save_path=None, vmc_kwargs=None,
                               dmc_kwargs=None, dmc_pp_kwargs=None, parallel=True,
                               plot_path=None, show=True,
                               **sweep_kwargs):
    """Bertaina, Tarallo & Pilati Fig. 3 (the spin-balanced hard-sphere gas,
    E/N against kF*as, with and without the same-spin channel) with any of this
    code's methods -- 'vmc', 'dmc' (standard step) and 'dmc_pp' (pair-product
    step) -- swept on the paper's own two grids (None) and plotted over the
    published points and the Wellenhofer expansion. A wrapper of
    sweep_and_plot_balanced: both grids run as one sweep on one worker pool.
    Cached in save_path (default the project's MC_balanced.json, which already
    holds the VMC and DMC sweep), so only what is missing runs. sweep_kwargs go
    to sweep_and_plot_balanced (N_vmc, N_dmc, seed_base, threads_per_worker,
    ...). Returns (df_inter, df_full)."""
    paper = load_paper_figure3_data()
    full = paper["include_same_species"].to_numpy(dtype=bool)
    if kFas_full is None:
        kFas_full = np.unique(paper["kFas"].to_numpy()[full])
    if kFas_inter is None:
        kFas_inter = np.unique(paper["kFas"].to_numpy()[~full])
    df = sweep_and_plot_balanced({True: kFas_full, False: kFas_inter}, methods=methods,
                                 save_path=save_path or os.path.join(DIR, "MC_balanced.json"),
                                 show_paper_data=True, title="auto", plot_path=plot_path, show=show,
                                 vmc_kwargs=vmc_kwargs, dmc_kwargs=dmc_kwargs,
                                 dmc_pp_kwargs=dmc_pp_kwargs, parallel=parallel, **sweep_kwargs)
    same = df["include_same_species"].to_numpy(dtype=bool)
    return df[~same], df[same]
