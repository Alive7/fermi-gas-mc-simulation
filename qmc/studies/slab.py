"""Sweeps, tidy frames and figures of the slab: gamma sweeps at fixed alpha
(the crossover) and alpha sweeps at fixed gamma, a panel per fixed value, against
the mean-field-plus-range and second-order curves with their truncation bands.
"""

import os

import numpy as np

from qmc.gases.polarized import DMC_N_MIN_FLOOR
from qmc.gases.slab import choose_N_q2d, resolve_Lz, run_dmc_q2d, run_vmc_q2d
from qmc.methods.pair_product import PP_NODE
from qmc.paths import DIR
from qmc.plotting import _plot_own_methods, potential_label, potential_style
from qmc.potentials import resolve_potential
from qmc.records import (DMC_METHODS, OWN_METHODS, RECORD_ARGS, _concat_results, _filter_values,
                         _method_plan, _records_to_frame, _resolve_methods, _rows_requested)
from qmc.sweep import _sweep_points, estimate_N
from qmc.theory.polarized import delta_bmf
from qmc.theory.slab import eps_bmf2_q2d, eps_mf_range_q2d, theory_bands_q2d


def records_to_dataframe_q2d(records):
    """Tidy frame for slab records of either sweep direction; every record
    carries alpha, gamma and Lz, so one schema serves both. K_fermi agrees
    with kF to about a percent."""
    return _records_to_frame(records, ("alpha", "potential", "N", "Rs", "Lz", "kF", "EF", "L", "T0",
                                       "eps_free", "n_bands", "n_abs_nz", "gamma", "gamma_K",
                                       "K_fermi", "Rbar_opt", "jastrow"), has_eps=True,
                             coerce=dict(jastrow=lambda j: j or "s"))


def _sweep_slab(points, methods, N_vmc, N_dmc, Rs, save_path, vmc_kwargs, dmc_kwargs,
                    seed_base, verbose, skip_on_error, parallel, threads_per_worker,
                    dmc_pp_kwargs=None, point_methods=None):
    """The shared body of both sweeps: run and cache (potential, alpha, gamma)
    points. A point's seed is point_seed(seed_base, potential, alpha, gamma), so the
    same physical point draws the same random numbers whichever sweep asks for it.
    The Jastrow form follows the polarized sweeps ('p' for dmc_pp, else 's')."""
    def particles(p, kw, N):
        if N is not None:
            return N
        Lz, _ = resolve_Lz(p["alpha"], p["potential"], None, p["gamma"], Rs)
        return estimate_N(choose_N_q2d, p["alpha"], p["potential"], Lz, Rs=Rs,
                          n_min_floor=kw.get("n_min_floor", DMC_N_MIN_FLOOR))

    return _sweep_points(
        [dict(potential=pot, alpha=float(a), gamma=float(g)) for pot, a, g in points],
        {"vmc": (run_vmc_q2d, {"jastrow": "s", **(vmc_kwargs or {})}, N_vmc),
         "dmc": (run_dmc_q2d, {"jastrow": "s", **(dmc_kwargs or {})}, N_dmc),
         "dmc_pp": (run_dmc_q2d, {**(dmc_kwargs or {}), "jastrow": "p", "pp_node": PP_NODE,
                                  **(dmc_pp_kwargs or {}), "pair_propagator": True}, N_dmc)},
        methods, save_path, n_arg="N", particles=particles, point_methods=point_methods,
        describe=lambda p: (f"{potential_label(p['potential']):6s} alpha={p['alpha']:.4g}  "
                            f"gamma={p['gamma']:.4g}"),
        quantity="eps", label_fields=("potential", "alpha", "gamma", "N"),
        to_dataframe=records_to_dataframe_q2d, common_kwargs=dict(Rs=Rs),
        record_args=dict(RECORD_ARGS, jastrow="s"),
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
    df = _sweep_slab([(p, alpha, g) for p in potentials for g in gammas], methods,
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
    df = _sweep_slab([(p, a, gamma) for p in potentials for a in alphas], methods,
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
    return _sweep_slab(list(by_point), (), N_vmc, N_dmc, Rs, save_path, vmc_kwargs,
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
    (theory_bands_q2d). which="bmf2" also draws the single-band
    domain band, hatched and separate, wherever gamma > 1."""
    vals, sig, dom = [], [], []
    for kF, Lz in zip(kF_list, Lz_list):
        b = theory_bands_q2d(kF, Lz, pot, Rs)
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
    """Overlay eps_bmf2_q2d across the whole plotted range, outside
    its single-band domain too. kF_list and Lz_list give the geometry at each
    x (along an alpha sweep both move)."""
    y = [eps_bmf2_q2d(kF, Lz, pot, Rs)
         for kF, Lz in zip(kF_list, Lz_list)]
    ax.plot(x_fine, y, '--', color=color, lw=1.5,
            label=f'{potential_label(pot)} periodic full 2nd-order BMF', zorder=zorder)
    if band:
        _add_theory_band(ax, x_fine, kF_list, Lz_list, pot, color, Rs,
                         which="bmf2", zorder=zorder - 3)


# ################################################################################
# The sweep and plot drivers, gamma or alpha on the axis
# ################################################################################


def _plot_q2d_sweep(results, sweep, fixed, potentials, Rs, save_path, show, select,
                    show_bulk_reference, annotate_n_bands, methods, theory_bands=True,
                    xscale=None, alpha_max=None, xlim=None, ylim=None, title="auto", ax=None):
    """Delta against `sweep` ("gamma" at fixed alpha, or "alpha" at fixed
    gamma), with the confined theory curves (eps_mf_range_q2d,
    eps_bmf2_q2d and their bands) evaluated point by point.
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
    qmc.studies.polarized), for both directions: gamma sweeps at fixed alpha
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
    MC_q2d_alpha_sweep.json (x='alpha') in the project directory, so points already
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
# The slab's own results -- thin wrappers of sweep_and_plot_q2d at the
# production settings (the run_* defaults), each printing its DMC points
# against the closed-form curves. There is no published slab data to
# reproduce; these are this code's reference results.
# ################################################################################

def _q2d_ratio_table(df, gamma_max=None, clock=False, multiband=False, fixed="alpha"):
    """Each DMC point against the single-band second order
    (eps_bmf2_q2d) at its own kF and Lz; clock adds eta kF/kp =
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
        theory = (eps_bmf2_q2d if single else eps_mf_range_q2d)(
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
