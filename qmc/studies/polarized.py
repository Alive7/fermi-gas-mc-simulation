"""Sweeps, tidy frames and figures of the polarized gas: Bertaina, Tarallo &
Pilati's Fig. 1 (Delta against alpha) and Fig. 4 (the soft sphere's scattering
parameters), with the published points of Fig. 1.

THE GENERAL DRIVERS (sweep_and_plot_polarized here; sweep_and_plot_q2d,
sweep_and_plot_balanced and sweep_and_plot_bcs) share one interface, described
above sweep_and_plot_polarized.
"""

import json
import os

import numpy as np
import pandas as pd

from qmc.gases.polarized import DMC_N_MIN_FLOOR, choose_N, run_dmc, run_vmc
from qmc.methods.pair_product import PP_NODE
from qmc.paths import DATA_DIR, DIR
from qmc.plotting import (_data_axis_bound, _plot_own_methods, own_method_legend_handles,
                          potential_label, potential_style)
from qmc.potentials import POTENTIAL_PRESETS, resolve_potential
from qmc.records import (OWN_METHODS, RECORD_ARGS, _concat_results, _filter_values,
                         _method_plan, _records_to_frame, _resolve_methods, _rows_requested)
from qmc.scattering import R_via_residual, find_K0_for_v, soft_sphere_s_wave, v_exact
from qmc.sweep import _sweep_points, estimate_N
from qmc.theory.polarized import delta_bmf, delta_linear


def records_to_dataframe(records):
    """Tidy DataFrame from raw run_vmc/run_dmc records (e.g. a JSON cache).
    K_fermi (the closed shell's) is a diagnostic only."""
    return _records_to_frame(records, ("potential", "alpha", "N", "Rs", "K0", "v", "R", "kF", "EF",
                                       "L", "K_fermi", "Rbar_opt", "jastrow"),
                             coerce=dict(jastrow=lambda j: j or "s"))


def load_results(save_path=os.path.join(DIR, "qmc_sweep_results.json")):
    """Load a sweep_and_compare JSON file directly into a tidy DataFrame,
    e.g. for interactive filtering without rerunning anything:
        df = load_results("qmc_sweep_results.json")
        df[(df.potential == 'HS') & (df.method == 'dmc') & (df.alpha < 1)]
    """
    with open(save_path) as f:
        records = json.load(f)
    return records_to_dataframe(records)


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
        The Jastrow form (jastrow=) is 's' for vmc and dmc and 'p' for dmc_pp
        unless their own kwargs say otherwise (dmc_pp from dmc_pp_kwargs only);
        records of another form are neither reused nor returned.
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
    """The method -> (driver, kwargs, N) table of the polarized sweeps, with
    each method's Jastrow form and dmc_pp's node treatment explicit (see
    sweep_and_compare)."""
    return {"vmc": (run_vmc, {"jastrow": "s", **(vmc_kwargs or {})}, N_vmc),
            "dmc": (run_dmc, {"jastrow": "s", **(dmc_kwargs or {})}, N_dmc),
            "dmc_pp": (run_dmc, {**(dmc_kwargs or {}), "jastrow": "p", "pp_node": PP_NODE,
                                 **(dmc_pp_kwargs or {}), "pair_propagator": True}, N_dmc)}


_POLARIZED_SWEEP_SPEC = dict(
    n_arg="N",
    particles=lambda p, kw, N: N if N is not None else estimate_N(
        choose_N, p["alpha"], p["potential"], n_min_floor=kw.get("n_min_floor", DMC_N_MIN_FLOOR)),
    describe=lambda p: f"{potential_label(p['potential']):6s} alpha={p['alpha']:.4g}",
    quantity="delta", label_fields=("potential", "alpha", "kFas", "N"),
    to_dataframe=records_to_dataframe, record_args=dict(RECORD_ARGS, jastrow="s"))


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
    compares directly with this code's T0-subtracted delta. err is the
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
    Cached in save_path (default MC_polarized.json in the project directory).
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
    production settings. Cached in save_path (default the project's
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
