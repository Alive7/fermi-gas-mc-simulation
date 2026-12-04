"""Sweeps, tidy frames, references and figures of the attractive gas: the
published equations of state ([GC08, GC10, C04, ABCG04, FGG12]) and one driver
per published figure (PAPER_FIGURE_DRIVERS). References as in qmc.gases.bcs.
"""

import os
from functools import lru_cache

import numpy as np
import pandas as pd

from qmc.gases.bcs import (GC10_NEUTRON_A_FM, GC10_NEUTRON_RE_FM, _check_bcs_channels,
                           _n_filled_shells, bcs_initial_pairing, bcs_opposite_spin_odd_potential,
                           bcs_potential, bcs_same_spin_potential, rescale_odd_wave_errors,
                           run_dmc_bcs, run_vmc_bcs)
from qmc.geometry import PeriodicBox
from qmc.methods.pair_product import PP_NODE
from qmc.paths import DIR
from qmc.plotting import OWN_METHOD_FILL, OWN_METHOD_LABEL
from qmc.potentials import PoschlTellerPotential
from qmc.records import (DMC_METHODS, OWN_METHODS, RECORD_ARGS, _filter_values, _method_plan,
                         _records_to_frame, _resolve_methods, _same_value, record_method)
from qmc.sweep import _load_json_cache, _sweep_points
from qmc.theory.balanced import eps_dilute_ere, xi_unitary_fgg12
from qmc.theory.bcs import bcs_gap_finite_range


# ---- Reference values to compare against --------------------------------------
#


@lru_cache(maxsize=None)
def _bcs_ere_point(model, include_same_species, mu_r0, kF_re, kFa):
    """(kF a, kF r_e, kF^3 v_same, kF^3 v_opp) of one model point, from its
    potentials exactly as qmc.gases.bcs builds them (cached)."""
    pot = bcs_potential(kFa, model=model, mu_r0=mu_r0, kF_re=kF_re)
    pot_ss = bcs_same_spin_potential(kFa, model, pot)
    odd = bcs_opposite_spin_odd_potential(model, pot, pot_ss)
    return (pot.scattering_length(), pot.effective_range(),
            pot_ss.pwave_scattering_volume() if include_same_species else 0.0,
            odd.pwave_scattering_volume() if odd is not None else 0.0)


def bcs_ere_parameters(kFa, model="neutron", include_same_species=False, mu_r0=24.0,
                       kF_re=None):
    """Each channel's effective-range parameters (units of kF, as eps_dilute_ere
    takes them) of a BCS model at the label kF*a, integrated from the model's
    own potentials: the opposite-spin s wave, the equal-spin p wave (with
    include_same_species), and the odd-L p wave of opposite-spin pairs
    (bcs_opposite_spin_odd_potential).

    kF_a is the potential's own, not the label: the Argonne models are labelled
    with a = -18.5 fm as [GC10] does, and AV18's 1S0 has -18.487 fm.
    'neutron' and the Argonne models are fixed in fm, so their values scale
    with the label (kF^3 v as its cube) and are integrated once; 'cold-atom'
    (range tied to the spacing) and kF_re= change shape with kF a and are
    integrated at every point.

    Scalar kFa gives floats, an array gives arrays."""
    _check_bcs_channels(model, include_same_species)
    k = np.atleast_1d(np.asarray(kFa, dtype=float))
    if kF_re is None and model != "cold-atom":
        unit = np.array(_bcs_ere_point(model, bool(include_same_species), float(mu_r0), None, -1.0))
        rows = unit[None, :] * np.column_stack([-k, -k, -k**3, -k**3])
    else:
        rows = np.array([_bcs_ere_point(model, bool(include_same_species), float(mu_r0),
                                        kF_re, float(x)) for x in k])
    out = dict(zip(("kF_a", "kF_re", "kF3_v_same", "kF3_v_opp"), rows.T))
    return out if np.ndim(kFa) else {key: float(val[0]) for key, val in out.items()}


# Gezerlis & Carlson, s-wave interaction, N = 66-68, fixed-node GFMC with
# optimized Jastrow-BCS nodes. DIGITIZED FROM THE FIGURES -- the papers give no
# table -- so the values carry ~+/-0.005 of reading error on top of their own
# (smaller-than-symbol) statistical bars. E/E_FG against kF*a.
#   neutron:   [GC10] Fig. 3 (red circles), also the review arXiv:1109.4946 Fig. 2.
#              AV18 1S0 with an odd-wave correction, not this code's
#              'neutron' Poschl-Teller model -- see THE MODELS above.
#   cold-atom: [GC08] via arXiv:1109.4946 Fig. 2 (squares), mu r0 = 24.
#   neutron_av4: [GC10] Fig. 3 (squares; the kF a = -1 and -2.5 values, hidden
#              behind the circles there, read from its Fig. 4), the s-wave
#              Hamiltonian plus AV4''s triplet ('av4p-av18s').
GC_REFERENCE = {
    "neutron":     {-1.0: 0.80, -2.5: 0.667, -5.0: 0.594, -7.5: 0.563, -10.0: 0.548},
    "neutron_av4": {-1.0: 0.80, -2.5: 0.665, -5.0: 0.604, -7.5: 0.589, -10.0: 0.588},
    "cold-atom":   {-2.5: 0.652, -5.0: 0.560, -10.0: 0.482},
}
GC_REFERENCE_READING_ERR = 0.005

# Astrakharchik, Boronat, Casulleras & Giorgini, PRL 93, 200404 (2004),
# fixed-node DMC, N = 66, square well with n R0^3 = 1e-6 (zero range), BCS side
# of their table: E/E_FG against kF*a. Above -1/(kF a) = 0.4 their Jastrow-Slater
# (normal-state) trial function gave the lower energy, so those points carry
# Slater nodes.
ABCG04_REFERENCE = {-1 / 0.2: (0.62, 0.03), -1 / 0.4: (0.72, 0.03), -1.0: (0.79, 0.02),
                    -0.5: (0.87, 0.01), -0.25: (0.92, 0.01), -1 / 6: (0.94, 0.01)}


# ---- Sweep and tidy results ----------------------------------------------------

def records_to_dataframe_bcs(records):
    """Tidy frame of BCS records, with E_over_EFG (raw) beside eps. Both come
    from the reported delta (seed-averaged for VMC, tau -> 0 for DMC), not from
    the E column, which for VMC is the tier pilot's."""
    df = _records_to_frame(records, ("kFa", "model", "mu_r0", "include_same_species", "N_up",
                                      "N", "kF", "EF", "L", "K_fermi", "kF_re", "pt_v0", "pt_mu",
                                      "T0_over_NEFG"),
                           has_eps=True, coerce={"include_same_species": bool})
    if isinstance(records, pd.DataFrame):
        return df
    return df.assign(E_over_EFG=pd.to_numeric(df["delta"]) / 0.6 + pd.to_numeric(df["T0_over_NEFG"]),
                     err_E_over_EFG=pd.to_numeric(df["err"]) / 0.6)


def sweep_bcs(kFa_list, model="neutron", include_same_species_options=(False,),
              methods=("vmc",), N_up=33, save_path=os.path.join(DIR, "qmc_bcs_sweep_results.json"),
              vmc_kwargs=None, dmc_kwargs=None, seed_base=0, verbose=True, return_only=None,
              skip_on_error=True, parallel=True, threads_per_worker=1, mu_r0=24.0,
              kF_re_list=None, dmc_pp_kwargs=None):
    """Sweep the attractive gas over kF*a, cached and resumable exactly as
    sweep_balanced is (one task per (point, method), seeds from point_seed,
    parallel by default). Methods 'vmc', 'dmc' and 'dmc_pp' (run_dmc_bcs with
    pair_propagator=True, dmc_kwargs updated by dmc_pp_kwargs).

    The potential family is part of every point's identity, so one cache can
    hold several: model='neutron'; model='cold-atom' with its mu_r0; or
    model='fixed-re', which sweeps kF_re_list at each kFa in kFa_list (the
    effective-range scans of [FGG12] use kFa = np.inf)."""
    if model == "fixed-re":
        if not kF_re_list:
            raise ValueError("sweep_bcs: model='fixed-re' needs kF_re_list")
        extra = [dict(kF_re=float(r)) for r in kF_re_list]
    elif model == "cold-atom":
        extra = [dict(mu_r0=float(mu_r0))]
    else:
        extra = [{}]

    df = _sweep_points(
        [dict(kFa=float(k), model=model, include_same_species=bool(s), **e)
         for s in include_same_species_options for k in kFa_list for e in extra],
        _bcs_runners(N_up, vmc_kwargs, dmc_kwargs, dmc_pp_kwargs), methods, save_path,
        seed_base=seed_base, parallel=parallel, threads_per_worker=threads_per_worker,
        skip_on_error=skip_on_error, verbose=verbose, **_bcs_sweep_spec(N_up))
    return _filter_values(df, "kFa", return_only)


def _bcs_runners(N_up, vmc_kwargs, dmc_kwargs, dmc_pp_kwargs):
    """The method -> (driver, kwargs, N_up) table of the attractive sweeps,
    with dmc_pp's node treatment explicit."""
    return {"vmc": (run_vmc_bcs, vmc_kwargs or {}, N_up),
            "dmc": (run_dmc_bcs, dmc_kwargs or {}, N_up),
            "dmc_pp": (run_dmc_bcs, {**(dmc_kwargs or {}), "pp_node": PP_NODE,
                                     **(dmc_pp_kwargs or {}), "pair_propagator": True}, N_up)}


def _bcs_sweep_spec(N_up):
    """The _sweep_points arguments every attractive sweep shares."""
    def particles(p, kw, n_up):
        return 2 * (n_up or N_up)

    def describe(p):
        fam = (f", mu_r0={p['mu_r0']:g}" if "mu_r0" in p else "") + \
              (f", kF_re={p['kF_re']:g}" if "kF_re" in p else "")
        same = ", with same-spin" if p["include_same_species"] else ""
        return f"kFa={p['kFa']:.4g} ({p['model']}{fam}{same})"

    return dict(n_arg="N_up", particles=particles, describe=describe, quantity="eps",
                label_fields=("kFa", "model", "N_up", "include_same_species"),
                to_dataframe=records_to_dataframe_bcs, record_args=RECORD_ARGS)


def sweep_bcs_tasks(tasks, N_up=33, save_path=os.path.join(DIR, "qmc_bcs_sweep_results.json"),
                    vmc_kwargs=None,
                    dmc_kwargs=None, dmc_pp_kwargs=None, mu_r0=24.0, seed_base=0, verbose=True,
                    skip_on_error=True, parallel=True, threads_per_worker=1):
    """sweep_bcs for an explicit task list, run as one sweep on one worker pool.

    tasks: (kFa, model, include_same_species, methods) tuples, methods a tag or
    a tuple of tags; a 'fixed-re' task adds its kF*r_e as a fifth element.
    Points may mix models and methods, and a point listed twice runs the union
    of its methods. mu_r0 applies to every 'cold-atom' point. Points, seeds and
    records are exactly those sweep_bcs gives, so one cache serves both and
    resumes either. Returns the frame of every cached record."""
    by_point = {}
    for task in tasks:
        kFa, model, same, meths = task[:4]
        kF_re = task[4] if len(task) > 4 else None
        if model == "fixed-re" and kF_re is None:
            raise ValueError("sweep_bcs_tasks: a 'fixed-re' task carries kF*r_e as a fifth element")
        point = dict(kFa=float(kFa), model=model, include_same_species=bool(same),
                     **({"mu_r0": float(mu_r0)} if model == "cold-atom" else {}),
                     **({"kF_re": float(kF_re)} if model == "fixed-re" else {}))
        key = tuple(point.items())
        by_point.setdefault(key, (point, []))[1].extend(
            (meths,) if isinstance(meths, str) else meths)
    points = [p for p, _ in by_point.values()]
    return _sweep_points(
        points, _bcs_runners(N_up, vmc_kwargs, dmc_kwargs, dmc_pp_kwargs), (), save_path,
        point_methods=[ms for _, ms in by_point.values()], seed_base=seed_base,
        parallel=parallel, threads_per_worker=threads_per_worker, skip_on_error=skip_on_error,
        verbose=verbose, **_bcs_sweep_spec(N_up))


BCS_MODEL_STYLE = {          # colour, marker, label of each attractive model
    "av18-1s0": ("#d62728", "o", "s-wave, AV18 1S0"),
    "av4p-av18s": ("#1f4fd8", "s", "AV4: AV18 1S0 + AV4' triplet"),
    "neutron": ("#000000", "o", "neutron Poschl-Teller"),
    "cold-atom": ("#7b3fb5", "^", "cold atoms"),
    "fixed-re": ("#e07b00", "v", "fixed kF r_e"),
}
BCS_EXPANSION_KFA_MAX = 1.2    # the dilute expansion is drawn for |kF a| up to this


def _draw_bcs_expansion(ax, model, settings, mu_r0=24.0, kF_re=None, x_max=BCS_EXPANSION_KFA_MAX,
                        colors=("#555555", "#555555"), tag="", axis="-kFa"):
    """The dilute expansion of a BCS model at orders 2 and 4, from its own
    channels (bcs_ere_parameters), for each equal-spin setting in `settings`,
    over |kF a| <= x_max -- where the series means something -- against -kF*a
    (axis='-kFa') or 1/(kF a) (axis='1/kFa'). Order 2 has no p wave, so it is
    drawn once."""
    per_point = model in ("cold-atom", "fixed-re") or kF_re is not None
    k = np.linspace(0.02 if axis == "-kFa" else 0.15, x_max, 40 if per_point else 200)
    xs = k if axis == "-kFa" else -1.0 / k
    for i, same in enumerate(settings):
        p = bcs_ere_parameters(-k, model, same, mu_r0=mu_r0, kF_re=kF_re)
        suffix = " (with same-spin)" if same and len(settings) > 1 else ""
        for jmax, ls in ((2, ":"), (4, "-" if i == 0 else "--")):
            if jmax == 2 and i > 0:
                continue
            ax.plot(xs, eps_dilute_ere(**p, jmax=jmax) / 0.6, ls, color=colors[i % len(colors)],
                    lw=1.2, label=f"dilute expansion{tag}, order {jmax}" + ("" if jmax == 2 else suffix))


def _bcs_points(results, energy="corrected"):
    """Tidy frame of attractive-gas points for plotting. results: raw records, a
    cache path, or a frame from records_to_dataframe_bcs (or from here).

    E_raw, err_raw are E/E_FG from the reported delta, as in
    records_to_dataframe_bcs; E_corrected, err_corrected and odd_wave are
    [GC10]'s first-order odd-wave correction where a record carries one (the
    Argonne models); E, err are the corrected value where one exists, unless
    energy='raw', and `corrected` says which."""
    if isinstance(results, str):
        results = _load_json_cache(results)
    if isinstance(results, pd.DataFrame):
        df = results.copy()
        for c in ("E_corrected", "err_corrected", "odd_wave"):
            if c not in df:
                df[c] = np.nan
    else:
        recs = rescale_odd_wave_errors(results)    # older records' odd-wave errors
        df = records_to_dataframe_bcs(recs)
        corr = []
        for r in recs:
            s = "_dmc" if record_method(r) in DMC_METHODS else ""
            corr.append((r.get(f"E_over_EFG{s}_corrected", np.nan),
                         r.get(f"err_E_over_EFG{s}_corrected", np.nan),
                         r.get("odd_wave_extrap" if s else "odd_wave_vmc", np.nan)))
        corr = np.array(corr, dtype=float).reshape(-1, 3)
        df = df.assign(E_corrected=corr[:, 0], err_corrected=corr[:, 1], odd_wave=corr[:, 2])
    df = df.assign(E_raw=pd.to_numeric(df["E_over_EFG"]), err_raw=pd.to_numeric(df["err_E_over_EFG"]))
    use = (pd.to_numeric(df["E_corrected"]).notna() & (energy != "raw")).to_numpy(dtype=bool)
    return df.assign(E=np.where(use, df["E_corrected"], df["E_raw"]).astype(float),
                     err=np.where(use, df["err_corrected"], df["err_raw"]).astype(float),
                     corrected=use)


_BCS_REFERENCE_NAMES = ("gc10_swave", "gc10_av4", "gc08", "abcg04", "chang04", "abcg04_crossover",
                        "fgg12")


def _draw_bcs_references(ax, names, x, kF_re_max=0.35):
    """Published values on the current axis: [GC10] Fig. 3's s-wave and AV4
    series, [GC08]'s cold atoms, Astrakharchik et al.'s zero-range points (BCS
    side, and their crossover), [C04] Table III, and [FGG12]'s xi(kF r_e) band.
    A set is drawn only where it has points on this axis."""
    to_x = (lambda k: -np.asarray(k)) if x == "-kFa" else (lambda k: 1.0 / np.asarray(k))
    gc = {"gc10_swave": ("neutron", "#d62728", "o", "Gezerlis & Carlson 2010, QMC s-wave (digitized)"),
          "gc10_av4": ("neutron_av4", "#1f4fd8", "s", "Gezerlis & Carlson 2010, QMC AV4 (digitized)"),
          "gc08": ("cold-atom", "#7b3fb5", "^", "Gezerlis & Carlson 2008, QMC cold atoms (digitized)")}
    for name in names:
        if name in gc and x != "kF_re":
            key, col, mk, lab = gc[name]
            k = np.array(sorted(GC_REFERENCE[key]))
            ax.errorbar(to_x(k), [GC_REFERENCE[key][v] for v in k], yerr=GC_REFERENCE_READING_ERR,
                        fmt=mk, ms=10, mfc="none", mec=col, ecolor=col, capsize=2, label=lab)
        elif name == "abcg04" and x != "kF_re":
            k = np.array(sorted(ABCG04_REFERENCE))
            ax.errorbar(to_x(k), [ABCG04_REFERENCE[v][0] for v in k],
                        yerr=[ABCG04_REFERENCE[v][1] for v in k], fmt="D", ms=6, mfc="none",
                        mec="#2a9d5c", ecolor="#2a9d5c", capsize=2,
                        label="Astrakharchik et al. 2004 (zero range)")
        elif name in ("chang04", "abcg04_crossover") and x != "kF_re":
            table = CHANG04_TABLE3 if name == "chang04" else ABCG04_CROSSOVER
            inv = np.array(sorted(table))
            if x == "-kFa":
                inv = inv[inv < 0]          # the BCS side, where E_mol = 0
            xs = inv if x == "1/kFa" else -1.0 / inv
            style = (dict(fmt="s", ms=8, mfc="#a3b8f2", mec="#1f4fd8", ecolor="#1f4fd8",
                          label="Chang et al. 2004 (A=14-20)") if name == "chang04" else
                     dict(fmt="D", ms=5, mfc="none", mec="#2a9d5c", ecolor="#2a9d5c",
                          label="Astrakharchik et al. 2004 (zero range)"))
            ax.errorbar(xs, [table[v][0] - table[v][2] for v in inv], yerr=[table[v][1] for v in inv],
                        capsize=2, **style)
        elif name == "fgg12" and x == "kF_re":
            xr = np.linspace(0, kF_re_max, 50)
            ax.fill_between(xr, xi_unitary_fgg12(xr, 0.12), xi_unitary_fgg12(xr, 0.14),
                            color="#f4a6a3", alpha=0.6,
                            label=r"FGG12: $0.3898+\zeta k_F r_e$, $\zeta=0.12$-$0.14$")


def _shade(color, j):
    """A lighter shade of `color` for the j-th extra series of one model."""
    from matplotlib.colors import to_rgb
    f = min(0.6, 0.3 * j)
    return tuple(c + (1 - c) * f for c in to_rgb(color))


def plot_bcs(results, models=None, methods=OWN_METHODS, energy="corrected", x="auto", theory=True,
             references="auto", subtract_binding=True, xlim=None, ylim=None, title="auto",
             save_path=None, show=True):
    """The general plot of the attractive gas: any models, equal-spin
    settings, methods and points, each family against its own theory curves on
    the domain where they apply, with the published values that fit the axis.

    results    raw records, a cache path, or a records_to_dataframe_bcs frame;
               models (None: all present) and methods narrow it.
    energy     'corrected' uses [GC10]'s odd-wave-corrected E/E_FG where a
               record has it (the Argonne models), 'raw' never.
    x          '-kFa' (the BCS side), '1/kFa' (through unitarity to the BEC
               side, where with subtract_binding the molecules' E_mol/2 per
               particle is taken off, as in [C04]), 'kF_re' (unitarity scans
               of the 'fixed-re' family), or 'auto': kF_re for a fixed-re
               unitarity scan, 1/kFa when any point is at or past unitarity,
               -kFa otherwise.
    theory     each family's dilute expansion at orders 2 and 4 from its own
               a, r_e and p-wave volumes (bcs_ere_parameters), for
               |kF a| <= BCS_EXPANSION_KFA_MAX; at unitarity the [FGG12] band.
    references 'auto' (the sets matching the models and axis), None, or names
               from _BCS_REFERENCE_NAMES ('gc10' = both GC10 series).

    A family is one (model, include_same_species, mu_r0 for cold atoms, kF_re
    for fixed-re off the kF_re axis): colour and marker by model
    (BCS_MODEL_STYLE), fill by method -- open VMC, half DMC, filled pair-
    product DMC -- with the methods of a family offset slightly in x. Returns
    the figure."""
    import matplotlib.pyplot as plt
    methods = _resolve_methods(methods, "plot_bcs(methods=...)")
    df = _bcs_points(results, energy)
    if not df.empty:
        df = df[df["method"].isin(methods) & (df["model"].isin(models) if models is not None else True)]
    kfa = pd.to_numeric(df["kFa"]).to_numpy(dtype=float) if not df.empty else np.array([])
    if x == "auto":
        if len(kfa) and (df["model"] == "fixed-re").all() and np.isinf(kfa).all():
            x = "kF_re"
        elif np.any(np.isinf(kfa) | (kfa > 0)):
            x = "1/kFa"
        else:
            x = "-kFa"
    model_list = list(models) if models is not None else list(dict.fromkeys(df["model"]))

    def series_key(row):
        mu = float(row["mu_r0"]) if row["model"] == "cold-atom" and row["mu_r0"] is not None else np.nan
        re = float(row["kF_re"]) if row["model"] == "fixed-re" and x != "kF_re" else np.nan
        return (row["model"], bool(row["include_same_species"]), mu, re)
    if not df.empty:
        skeys = [series_key(r) for _, r in df.iterrows()]
        keys = list(dict.fromkeys(skeys))
        sid = {k: i for i, k in enumerate(keys)}
        df = df.assign(_sid=[sid[k] for k in skeys])
    else:
        keys = [(m, m == "av4p-av18s", 24.0 if m == "cold-atom" else np.nan, np.nan)
                for m in model_list]
    if not df.empty:
        if x == "-kFa":
            df = df.assign(_x=-kfa)
        elif x == "1/kFa":
            df = df.assign(_x=np.where(np.isinf(kfa), 0.0, 1.0 / kfa))
        else:
            df = df.assign(_x=pd.to_numeric(df["kF_re"]).to_numpy(dtype=float))
        y = df["E"].to_numpy(dtype=float).copy()
        if x == "1/kFa" and subtract_binding:
            for i, (_, r) in enumerate(df.iterrows()):
                if np.isfinite(kfa[i]) and kfa[i] > 0:
                    pot = bcs_potential(kfa[i], model=r["model"],
                                        mu_r0=(r["mu_r0"] if r["mu_r0"] is not None else 24.0),
                                        kF_re=(r["kF_re"] if r["model"] == "fixed-re" else None))
                    if hasattr(pot, "bound_state_energy"):
                        y[i] -= pot.bound_state_energy() / 2 / 0.3
        df = df.assign(_y=y)

    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    per_model = {}
    style = {}
    for key in keys:
        model, same, mu, re = key
        col, mk, lab = BCS_MODEL_STYLE.get(model, ("#555555", "o", model))
        j = per_model.get(model, 0)
        per_model[model] = j + 1
        if model in ("neutron", "cold-atom", "fixed-re") and same:
            mk = "s"
        if model == "cold-atom":
            lab = rf"cold atoms, $\mu r_0$={mu:g}"
        if model == "fixed-re" and np.isfinite(re):
            lab = rf"$k_F r_e$={re:g}"
        if same and model in ("neutron", "cold-atom", "fixed-re"):
            lab += " with same-spin"
        style[key] = (col if j == 0 else _shade(col, j), mk, lab)

    if theory and x in ("-kFa", "1/kFa"):
        for key in keys:
            model, same, mu, re = key
            if model == "fixed-re" and not np.isfinite(re):
                continue
            _draw_bcs_expansion(ax, model, [same], mu_r0=(mu if np.isfinite(mu) else 24.0),
                                kF_re=(re if np.isfinite(re) else None), colors=(style[key][0],),
                                tag=(f" ({style[key][2]})" if len(keys) > 1 else ""), axis=x)
    if references == "auto":
        ms = set(model_list)
        refs = []
        if x in ("-kFa", "1/kFa"):
            if ms & {"av18-1s0", "neutron"}:
                refs.append("gc10_swave")
            if ms & {"av4p-av18s", "neutron"}:
                refs.append("gc10_av4")
            if "cold-atom" in ms:
                refs += ["gc08", "abcg04"] if x == "-kFa" else ["chang04", "abcg04_crossover"]
        elif x == "kF_re" and theory:
            refs.append("fgg12")
    else:
        refs = []
        for n in (references or ()):
            refs += ["gc10_swave", "gc10_av4"] if n == "gc10" else [n]
        unknown = [n for n in refs if n not in _BCS_REFERENCE_NAMES]
        if unknown:
            raise ValueError(f"plot_bcs: unknown reference(s) {unknown}; use {_BCS_REFERENCE_NAMES}")
    kre = (pd.to_numeric(df["kF_re"]).max() if not df.empty and x == "kF_re" else 0.0)
    _draw_bcs_references(ax, refs, x, kF_re_max=max(0.35, 1.05 * float(kre or 0.0)))

    if not df.empty:
        if xlim is not None:
            span = xlim[1] - xlim[0]
        else:
            span = (df["_x"].max() - df["_x"].min()) or 1.0
        step = 0.018 * span
        for i_key, key in enumerate(keys):
            d = df[df["_sid"] == i_key]
            col, mk, lab = style[key]
            present = [m for m in methods if m in set(d["method"])]
            for i, method in enumerate(present):
                dm = d[d["method"] == method]
                ax.errorbar(dm["_x"] + (i - (len(present) - 1) / 2) * step, dm["_y"], yerr=dm["err"],
                            fmt=mk, ms=5, mfc=col, fillstyle=OWN_METHOD_FILL[method], mec=col,
                            ecolor=col, capsize=2, zorder=6,
                            label=f"this code, {lab}, {OWN_METHOD_LABEL[method]}")
    ax.set_xlabel({"-kFa": r"$-k_F a$", "1/kFa": r"$1/(k_F a)$", "kF_re": r"$k_F r_e$"}[x])
    ax.set_ylabel(r"$(E/N - E_{mol}/2)\,/\,E_{FG}$" if x == "1/kFa" and subtract_binding
                  else r"$E/E_{FG}$" + (" at unitarity" if x == "kF_re" else ""))
    if xlim is not None:
        ax.set_xlim(*xlim)
    elif x in ("-kFa", "kF_re"):
        ax.set_xlim(0, None)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(alpha=0.2)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7)
    if title == "auto":
        names = ", ".join(style[k][2] for k in keys)
        title = "Attractive two-component gas" + (f": {names}" if len(names) <= 55 else "")
    if title:
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    return fig


def plot_eos_bcs(results, model="neutron", save_path=None, show=True, methods=OWN_METHODS,
                 mu_r0=None, kF_re=None):
    """plot_bcs for one model against -kF*a (the layout of [GC10] Fig. 3): this
    code's VMC (open), DMC (half-filled) and pair-propagator DMC (filled)
    points, the published values for that model, and its dilute expansion
    from its own a, r_e and p-wave volumes, for each equal-spin setting the
    results hold. mu_r0 ('cold-atom') and kF_re ('fixed-re') keep only that
    family's points when the results hold several. Returns the figure."""
    df = _bcs_points(results)
    if not df.empty:
        df = df[df["model"] == model]
        if mu_r0 is not None and model == "cold-atom":
            df = df[np.isclose(pd.to_numeric(df["mu_r0"]), float(mu_r0))]
        if kF_re is not None and model == "fixed-re":
            df = df[np.isclose(pd.to_numeric(df["kF_re"]), float(kF_re))]
    return plot_bcs(df, models=(model,), methods=methods, x="-kFa",
                    title=f"Attractive two-component gas, {model} potential", save_path=save_path,
                    show=show)


def _bcs_settings(model, include_same_species):
    """The equal-spin settings to run for a model: its own (the Argonne AV4
    model with the triplet, the rest without) for None, else the requested
    ones the model allows."""
    if include_same_species is None:
        return [model == "av4p-av18s"]
    opts = include_same_species if isinstance(include_same_species, (tuple, list)) else (include_same_species,)
    allowed = [bool(o) for o in opts
               if not (model == "av4p-av18s" and not o) and not (model == "av18-1s0" and o)]
    if not allowed:
        print(f"  sweep_and_plot_bcs: model {model!r} cannot take include_same_species="
              f"{include_same_species!r}; skipped")
    return allowed


def sweep_and_plot_bcs(kFa_list, models=("neutron",), include_same_species=None,
                       methods=("vmc", "dmc"), N_up=33, mu_r0=24.0, kF_re_list=None,
                       save_path=os.path.join(DIR, "MC_bcs.json"), vmc_kwargs=None, dmc_kwargs=None,
                       dmc_pp_kwargs=None, parallel=True, plot=True, plot_path=None, show=True,
                       energy="corrected", x="auto", references="auto", theory=True, xlim=None,
                       ylim=None, title="auto", seed_base=0, verbose=True, **sweep_kwargs):
    """The general driver of the attractive gas (see THE GENERAL DRIVERS in
    qmc.studies.polarized; one N_up serves every method): sweep any kF*a,
    models, equal-spin settings and methods as ONE sweep (sweep_bcs_tasks, one
    worker pool), then plot them against each family's theory with plot_bcs.

    kFa_list   kF*a values (np.inf for unitarity, > 0 for the BEC side).
    models     any of 'neutron', 'cold-atom' (mu_r0), 'fixed-re' (kF_re_list),
               'av18-1s0', 'av4p-av18s'.
    include_same_species  None runs each model's own setting (the AV4 model
               with their triplet, the rest without); a bool or a tuple of
               bools runs those, where the model allows them.
    methods    tags for every point, or a plan {method: kFa sublist} -- e.g.
               the pair-product step only at low density.
    Cached in save_path (default MC_bcs.json in the project directory). plot_path=None
    shows without saving; the plot arguments go to plot_bcs, sweep_kwargs to
    sweep_bcs_tasks (threads_per_worker, skip_on_error). Returns the tidy
    frame of the requested points (_bcs_points columns: E/err as plotted,
    E_raw, E_corrected, odd_wave, ...)."""
    kFa_list = [float(k) for k in kFa_list]
    all_methods, methods_at = _method_plan(methods, "sweep_and_plot_bcs(methods=...)")
    tasks = []
    for model in models:
        if model == "fixed-re" and not kF_re_list:
            raise ValueError("sweep_and_plot_bcs: model 'fixed-re' needs kF_re_list")
        for same in _bcs_settings(model, include_same_species):
            for k in kFa_list:
                ms = methods_at(k)
                for re in (kF_re_list if model == "fixed-re" else [None]):
                    if ms:
                        tasks.append((k, model, same, ms) + ((float(re),) if re is not None else ()))
    sweep_bcs_tasks(tasks, N_up=N_up, save_path=save_path, vmc_kwargs=vmc_kwargs,
                    dmc_kwargs=dmc_kwargs, dmc_pp_kwargs=dmc_pp_kwargs, mu_r0=mu_r0,
                    seed_base=seed_base, verbose=verbose, parallel=parallel, **sweep_kwargs)

    def requested(r):
        if r.get("N_up") != N_up:
            return False
        for t in tasks:
            k, model, same, ms = t[:4]
            if (r.get("model") == model and bool(r.get("include_same_species")) == same
                    and _same_value(r.get("kFa"), k) and record_method(r) in ms
                    and (model != "cold-atom" or _same_value(r.get("mu_r0"), float(mu_r0)))
                    and (model != "fixed-re" or _same_value(r.get("kF_re"), t[4]))):
                return True
        return False
    recs = [r for r in _load_json_cache(save_path) if requested(r)]
    if x == "auto":                       # from the requested points, so it holds before any exist
        ks = np.array([t[0] for t in tasks], dtype=float)
        x = ("kF_re" if len(ks) and all(t[1] == "fixed-re" for t in tasks) and np.isinf(ks).all()
             else "1/kFa" if np.any(np.isinf(ks) | (ks > 0)) else "-kFa")
    if plot:
        plot_bcs(recs, models=models, methods=all_methods, energy=energy, x=x, theory=theory,
                 references=references, xlim=xlim, ylim=ylim, title=title, save_path=plot_path,
                 show=show)
    return _bcs_points(recs, energy)


# ################################################################################
# Drivers that reproduce published figures (attractive side)
# ################################################################################
#
# One function per published result (PAPER_FIGURE_DRIVERS). Each gas has a
# sweep (sweep_balanced / sweep_bcs, and the one-pool task-list forms), a plot
# that draws any points against each family's own theory (plot_figure3 /
# plot_bcs), and a general driver that does both (sweep_and_plot_balanced /
# sweep_and_plot_bcs); the figure drivers here are thin wrappers that pass a
# paper's grid, references and axes. Caches default to files in the project
# directory and resume like every sweep.

def bcs_pairing_from_record(r):
    """The BCSPairingFunction a BCS record was run with, rebuilt from its
    pairing_params (canonical gauge) and geometry."""
    N_up, L = int(r["N_up"]), float(r["L"])
    n_shells = int(r.get("pairing_n_shells", len(r["pairing_params"]) - 2))
    above = n_shells - _n_filled_shells(N_up, L)
    return bcs_initial_pairing(float(r["kFa"]), N_up, L, n_shells_above=above,
                               kF=float(r.get("kF", 1.0))).with_params(r["pairing_params"])


# [GC10] Fig. 1, the modified Poschl-Teller (continuum) curve, Delta/EF against
# kF in fm^-1. DIGITIZED FROM THE FIGURE (reading error ~+/-0.01). The AV18
# curve lies on top of it ("virtually indistinguishable", [GC10]).
GC10_FIG1_PT_DIGITIZED = {0.05: 0.17, 0.10: 0.32, 0.20: 0.425, 0.25: 0.435, 0.30: 0.43,
                          0.40: 0.40, 0.50: 0.36, 0.60: 0.32, 0.67: 0.30}


def reproduce_gc10_figure1(kF_fm=None, cold_atom_mu_r0=24.0,
                           save_path=None,
                           show=True):
    """[GC10] Fig. 1: the mean-field BCS gap Delta/EF of the neutron-matter
    Poschl-Teller well (a = -18.5 fm, r_e = 2.7 fm) against kF, from the
    continuum gap equation (bcs_gap_finite_range, [GC10] Eqs. 8-10), with the
    digitized published curve. Also the cold-atom BCS curve (range fixed at
    mu r0 = cold_atom_mu_r0) on the same -kF*a axis, which is the 'atoms' line of
    the review arXiv:1109.4946 Fig. 1 and tends to Leggett's 0.686 at unitarity.

    Not reproduced: the AV18 curve and the N = 66 box curve ([GC10] Eqs. 5
    and 7). Within 0.015 of the digitized points everywhere.

    Returns a DataFrame (kF_fm, kFa, Delta_over_EF_neutron, Delta_over_EF_cold_atom)."""
    import matplotlib.pyplot as plt
    kF_fm = np.linspace(0.05, 0.67, 32) if kF_fm is None else np.asarray(kF_fm, float)
    P_n = PoschlTellerPotential.from_a_and_re(GC10_NEUTRON_A_FM, GC10_NEUTRON_RE_FM)
    rows = []
    g_n = None
    for k in kF_fm:
        kFa = k * GC10_NEUTRON_A_FM
        g_n = bcs_gap_finite_range(P_n, k, x0=g_n)        # continuation along kF
        P_c = bcs_potential(kFa, model="cold-atom", mu_r0=cold_atom_mu_r0)
        g_c = bcs_gap_finite_range(P_c, 1.0)
        rows.append(dict(kF_fm=k, kFa=kFa, Delta_over_EF_neutron=g_n["Delta_F"] / g_n["EF"],
                         Delta_over_EF_cold_atom=g_c["Delta_F"] / g_c["EF"]))
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.plot(-df["kFa"], df["Delta_over_EF_neutron"], "--", color="#d62728",
            label="neutron Poschl-Teller, this code")
    ax.plot(-df["kFa"], df["Delta_over_EF_cold_atom"], "-", color="#000000",
            label=fr"cold atoms ($\mu r_0={cold_atom_mu_r0:g}$), this code")
    kd = np.array(sorted(GC10_FIG1_PT_DIGITIZED))
    ax.errorbar(-kd * GC10_NEUTRON_A_FM, [GC10_FIG1_PT_DIGITIZED[x] for x in kd], yerr=0.01,
                fmt="o", ms=6, mfc="none", mec="#d62728", ecolor="#d62728", capsize=2,
                label="Gezerlis & Carlson 2010 Fig. 1 (digitized)")
    ax.axhline(0.6864, color="#888888", lw=0.8, ls=":", label="BCS-Leggett at unitarity")
    ax.set_xlabel(r"$-k_F a$")
    ax.set_ylabel(r"$\Delta/E_F$")
    ax.set_xlim(0, None)
    sec = ax.secondary_xaxis("top", functions=(lambda x: -x / GC10_NEUTRON_A_FM,
                                               lambda k: -k * GC10_NEUTRON_A_FM))
    sec.set_xlabel(r"neutron $k_F$ [fm$^{-1}$]")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    return df


def plot_pairing_function(records, directions=((0, 0, 1), (0, 1, 1), (1, 1, 1)),
                          save_path=None, show=True):
    """[GC10] Fig. 2: the optimized pairing function phi(r)/phi(0) along lattice
    directions, against kF r out to the edge of the box, for one or more BCS
    records (e.g. kF*a = -10 and -1). The paper's curves are for its own AV4
    optimization, so the comparison is of shape: phi(r) dips negative near
    kF r ~ 6 and the directions separate at long range, more so at weak
    coupling where the plane-wave part dominates."""
    import matplotlib.pyplot as plt
    if isinstance(records, dict):
        records = [records]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    styles = ["-", ":", "--", "-."]
    for ri, r in enumerate(records):
        pr = bcs_pairing_from_record(r)
        L, kF = float(r["L"]), float(r.get("kF", 1.0))
        zero = np.zeros((1, 3))
        C0, S0 = pr.features(zero)
        phi0 = pr.matrix(C0, S0, C0, S0, np.zeros((1, 1)))[0, 0]
        for di, dvec in enumerate(directions):
            u = np.asarray(dvec, float) / np.linalg.norm(dvec)
            r_max = 0.5 * L * np.sqrt(np.count_nonzero(dvec))
            t = np.linspace(0.0, r_max, 300)
            pts = t[:, None] * u
            Cp, Sp = pr.features(pts)
            dist = np.linalg.norm(PeriodicBox.cube(L).min_image(pts), axis=1)
            phi = pr.matrix(C0, S0, Cp, Sp, dist[None, :])[0]
            ax.plot(kF * t, phi / phi0, styles[ri % 4], color=("#000000", "#d62728", "#1f4fd8")[di],
                    label=f"kFa={r['kFa']:g} ({''.join(map(str, dvec))})")
    ax.axhline(0, color="#888888", lw=0.6)
    ax.set_xlabel(r"$k_F r$")
    ax.set_ylabel(r"$\phi(r)/\phi(0)$")
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("Optimized pairing function (cf. Gezerlis & Carlson 2010 Fig. 2)", fontsize=10)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    return fig


# [C04] Table III: GFMC E/(A E_FG) and E_mol/(2 E_FG) through the crossover,
# A = 10-20 (closed shell 14 used here), mu r0 = 12. Their potential is the one
# bcs_potential(model='cold-atom', mu_r0=12) builds: its closed-form E_mol/2
# matches their column to the quoted digits (-2.325 vs -2.31(1), -12.854 vs
# -12.86(3), ...).
CHANG04_TABLE3 = {0.0: (0.44, 0.01, 0.0), 0.1: (0.34, 0.01, -0.01), 1 / 3: (0.02, 0.01, -0.20),
                  0.5: (-0.33, 0.01, -0.49), 1.0: (-2.23, 0.01, -2.31),
                  4 / 3: (-4.58, 0.02, -4.63), 2.0: (-12.84, 0.03, -12.86)}
# Astrakharchik et al. 2004 (square well, n R0^3 = 1e-6, N = 66), whole crossover:
# 1/(kF a) -> (E/E_FG, err, their eps_b/2 in E_FG units).
ABCG04_CROSSOVER = {-6: (0.94, 0.01, 0.0), -4: (0.92, 0.01, 0.0), -2: (0.87, 0.01, 0.0),
                    -1: (0.79, 0.02, 0.0), -0.4: (0.72, 0.03, 0.0), -0.2: (0.62, 0.03, 0.0),
                    0.0: (0.42, 0.01, 0.0), 0.2: (0.223, 0.001, -0.0671),
                    0.4: (-0.087, 0.006, -0.2700), 1.0: (-1.649, 0.003, -1.7196),
                    2.0: (-7.071, 0.002, -7.1018), 4.0: (-30.336, 0.002, -30.3486),
                    6.0: (-73.170, 0.002, -73.1804)}


def reproduce_chang2004_crossover(inv_kFa=(-1.0, -0.5, 0.0), N_up=7, mu_r0=12.0,
                                  methods=("dmc",),
                                  save_path=os.path.join(DIR, "chang2004_crossover.json"),
                                  dmc_kwargs=None, parallel=True,
                                  plot_path=None, show=True):
    """[C04]'s crossover at A = 2 N_up = 14 with its own potential (mu r0 = 12)
    and trial-function form. Unitarity is like-for-like with Table III's
    0.44(1) (this driver: 0.428(11)); BCS-side points are compared with
    Astrakharchik et al.'s zero-range values, which differ by the effective
    range.

    THE BEC SIDE IS NOT VALIDATED: the default trial function does not hold
    molecules together (the VMC energy drifts positive as pairs dissociate or
    the all-pairs Jastrow builds clusters). Those points run with a warning.

    A wrapper of sweep_and_plot_bcs (x = 1/(kF a), E_mol/2 taken off on the
    BEC side) that also prints the table side by side. ~20 core-minutes per
    point. Returns the tidy frame of the requested points."""
    import matplotlib.pyplot as plt
    if any(x > 0 for x in inv_kFa):
        print("  WARNING reproduce_chang2004_crossover: BEC-side points (1/(kF a) > 0) are not "
              "validated -- the default trial function does not bind molecules (see docstring).")
    kFa_list = [np.inf if x == 0 else 1.0 / x for x in inv_kFa]
    df = sweep_and_plot_bcs(kFa_list, models=("cold-atom",), mu_r0=mu_r0, N_up=N_up, methods=methods,
                            save_path=save_path, dmc_kwargs=dmc_kwargs, parallel=parallel,
                            x="1/kFa", xlim=(-1.2, 2.2),
                            title=rf"BCS-BEC crossover, $\mu r_0={mu_r0:g}$, N={2 * N_up}",
                            plot_path=plot_path, show=False)
    print(f"{'1/(kF a)':>9} {'method':>6} {'E/E_FG this code':>18} {'[C04]':>12} "
          f"{'E_mol/2 here':>12} {'[C04]':>8}")
    for x in sorted(inv_kFa):
        kFa = np.inf if x == 0 else 1.0 / x
        E_mol = bcs_potential(kFa, model="cold-atom", mu_r0=mu_r0).bound_state_energy() / 2 / 0.3
        ref = CHANG04_TABLE3.get(x)
        for _, r in df[np.isclose(1.0 / df["kFa"].astype(float), x)].iterrows():
            print(f"{x:9.3f} {r['method']:>6} {r['E']:12.4f} +/- {r['err']:.4f} "
                  + (f"{ref[0]:7.2f}({ref[1]:.2f})" if ref else " " * 12)
                  + f" {E_mol:12.3f}" + (f" {ref[2]:8.2f}" if ref else ""))
    if show:
        plt.show()
    return df


def reproduce_fgg12_effective_range(kF_re_list=(0.15, 0.3, 0.45, 0.6), N_up=33,
                                    methods=("dmc",),
                                    save_path=os.path.join(DIR, "fgg12_effective_range.json"),
                                    dmc_kwargs=None, parallel=True,
                                    plot_path=None,
                                    show=True):
    """[FGG12]: the unitary-gas energy at N = 66 against the effective range of
    the Poschl-Teller well, xi_66(kF r_e), with their N = 66 fit
    0.3898 + zeta kF r_e, zeta ~ 0.12-0.14 (their data extend to kF r_e ~ 0.3 and
    need a quadratic term there; the band is only the linear part). Same
    potential, particle number and optimization (SR) as the paper. At
    kF r_e = 0.3 DMC sits 2 sigma below the linear fit; points below 0.2 are
    the sharpest test and the most expensive (tau scales as r_e^2).

    A wrapper of sweep_and_plot_bcs ('fixed-re' at unitarity, x = kF r_e).
    Returns the tidy frame of the requested points."""
    return sweep_and_plot_bcs([np.inf], models=("fixed-re",), kF_re_list=kF_re_list, N_up=N_up,
                              methods=methods, save_path=save_path, dmc_kwargs=dmc_kwargs,
                              parallel=parallel, x="kF_re",
                              title=f"Unitary gas, N={2 * N_up}: effective-range dependence",
                              plot_path=plot_path, show=show)


def reproduce_gc08_cold_atoms(kFa_list=(-2.5, -5.0, -10.0), N_up=33, mu_r0=24.0,
                              methods=("vmc", "dmc"),
                              save_path=os.path.join(DIR, "gc08_cold_atoms.json"),
                              dmc_kwargs=None, vmc_kwargs=None, parallel=True,
                              plot_path=None, show=True):
    """[GC08] cold-atom equation of state at N = 66, mu r0 = 24 (r_e = r0/12):
    like-for-like with the squares of arXiv:1109.4946 Fig. 2 (0.652, 0.560,
    0.482 at kF a = -2.5, -5, -10, digitized). The narrow well (mu = 12.5 kF)
    forces tau ~ 1e-3/kF^2, so each DMC point is several core-hours; the
    kF a = -1 point the paper also shows costs more again. mu_r0 = 12 halves
    the cost per point for a check at larger range.

    A wrapper of sweep_and_plot_bcs; returns the tidy frame of the requested
    points."""
    return sweep_and_plot_bcs(kFa_list, models=("cold-atom",), mu_r0=mu_r0, N_up=N_up,
                              methods=methods, save_path=save_path, dmc_kwargs=dmc_kwargs,
                              vmc_kwargs=vmc_kwargs, parallel=parallel, x="-kFa",
                              title=rf"Cold atoms, $\mu r_0={mu_r0:g}$ (Gezerlis & Carlson 2008)",
                              plot_path=plot_path, show=show)


GC10_FIG3_KFA = (-1.0, -2.5, -5.0, -7.5, -10.0)
GC10_FIG3_PP_KFA_MIN = -2.5      # 'auto': the pair propagator at kF a >= this


def reproduce_gc10_figure3(kFa_list=GC10_FIG3_KFA, series=("av18-1s0", "av4p-av18s"), N_up=33,
                           save_path=os.path.join(DIR, "gc10_figure3.json"), pair_propagator="auto",
                           dmc_kwargs=None, dmc_pp_kwargs=None, parallel=True,
                           plot_path=None, show=True):
    """[GC10] Fig. 3, like-for-like: the neutron-matter equation of state at
    N = 66 with the s-wave ('av18-1s0') and AV4 ('av4p-av18s') Hamiltonians,
    the same odd-wave corrections, trial-function form and particle number
    (what [GC10] leaves open: qmc.gases.bcs). Plotted is
    E_over_EFG_dmc_corrected (tau -> 0 DMC plus 2 mixed - VMC), against each
    Hamiltonian's own dilute expansion.

    pair_propagator chooses the step per point: 'auto' uses 'dmc_pp' where
    kF a >= GC10_FIG3_PP_KFA_MIN, as [GC10] did "for the lowest densities
    considered", and 'dmc' below (resolving the 0.5 fm core at kF a = -1 would
    take days); True / False force one; 'both' runs both. dmc_pp_kwargs default
    to pp_tau_EF = 0.005, where kF a = -1 matches the core-resolving standard
    step.

    Returns the plotted points (model, kFa, method, E_over_EFG, err,
    E_uncorrected, odd_wave)."""
    kFa_list = [float(k) for k in kFa_list]
    if pair_propagator == "auto":
        plan = {"dmc": [k for k in kFa_list if k < GC10_FIG3_PP_KFA_MIN],
                "dmc_pp": [k for k in kFa_list if k >= GC10_FIG3_PP_KFA_MIN]}
    elif pair_propagator == "both":
        plan = {"dmc": list(kFa_list), "dmc_pp": list(kFa_list)}
    elif pair_propagator:
        plan = {"dmc_pp": list(kFa_list)}
    else:
        plan = {"dmc": list(kFa_list)}
    pts = sweep_and_plot_bcs(kFa_list, models=series, methods=plan, N_up=N_up, save_path=save_path,
                             dmc_kwargs=dmc_kwargs,
                             dmc_pp_kwargs=dict({"pp_tau_EF": 0.005}, **(dmc_pp_kwargs or {})),
                             parallel=parallel, energy="corrected", x="-kFa", xlim=(0, 11),
                             ylim=(0.5, 1.0), title="Neutron matter (Gezerlis & Carlson 2010, Fig. 3)",
                             plot_path=plot_path, show=show)
    if pts.empty:
        return pd.DataFrame()
    return pd.DataFrame(dict(model=pts["model"], kFa=pts["kFa"], method=pts["method"],
                             E_over_EFG=pts["E"], err=pts["err"], E_uncorrected=pts["E_raw"],
                             odd_wave=pts["odd_wave"])).sort_values(["model", "kFa", "method"])


# Every published result this code reproduces or compares against, and the
# function that makes it. 'like-for-like' means same Hamiltonian, particle
# number and trial-function form as the paper.
PAPER_FIGURE_DRIVERS = {
    "Bertaina2023_Fig1": ("qmc_polarized_fermi_gas.reproduce_bertaina_figure1", "like-for-like; "
                          "methods vmc / dmc / dmc_pp"),
    "Bertaina2023_Fig3": ("reproduce_bertaina_figure3", "like-for-like; methods vmc / dmc / dmc_pp"),
    "Bertaina2023_Fig4": ("qmc_polarized_fermi_gas.plot_figure4", "exact (no MC)"),
    "GC10_Fig1": ("reproduce_gc10_figure1", "PT curve exact (mean field); AV18 and box curves not"),
    "GC10_Fig2": ("plot_pairing_function", "shape comparison (their nodes were optimized for AV4)"),
    "GC10_Fig3": ("reproduce_gc10_figure3", "like-for-like (AV18 1S0, and AV18 1S0 + AV4' triplet), "
                                            "kF a = -1 ... -10; "
                                            "pair propagator at kF a >= -2.5"),
    "GC08_cold_atoms": ("reproduce_gc08_cold_atoms", "like-for-like, expensive"),
    "C04_unitarity_and_BCS_side": ("reproduce_chang2004_crossover",
                                   "unitarity like-for-like; BCS side vs zero range; BEC side open"),
    "C03_xi_N38": ("run_dmc_bcs(np.inf, N_up=19, model='cold-atom', mu_r0=12)", "like-for-like"),
    "FGG12_xi_vs_re": ("reproduce_fgg12_effective_range", "like-for-like"),
}
