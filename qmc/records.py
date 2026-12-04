"""Run records and their tidy frames.

A record is the dict a point's driver returns and the JSON caches hold. Its
method tag ('vmc', 'dmc', 'dmc_pp') selects the schema: a DMC record reports
delta_dmc/err_dmc and carries its VMC companion. The tidy frame has one row per
record with common delta/err columns.
"""

import numpy as np
import pandas as pd


# This code's methods: 'dmc' is the standard tau -> 0 DMC and 'dmc_pp' the
# same with the pair-product step; both are DMC records.
OWN_METHODS = ("vmc", "dmc", "dmc_pp")
DMC_METHODS = ("dmc", "dmc_pp")

# Driver settings a record carries that tell records of one point and method
# apart (the sweeps' record_args), each with the value a record without the
# field was run with: the pair-product step's node treatment (a 'dmc_pp'
# setting; qmc.methods.pair_product).
RECORD_ARGS = dict(pp_node="kill")


def record_method(r):
    """A record's method tag. A DMC record made with pair_propagator=True before
    'dmc_pp' existed says method='dmc'; it is read as 'dmc_pp'."""
    m = r.get("method", "vmc")
    return "dmc_pp" if (m == "dmc" and r.get("pair_propagator")) else m


def _resolve_methods(methods, what="methods", allowed=OWN_METHODS):
    """Normalize a method selection to a canonically-ordered tuple, rejecting
    unknown tags loudly rather than silently drawing nothing. None or () mean
    'draw none'; a bare string is accepted as a single tag. `allowed` is
    OWN_METHODS except for a published overlay, whose tags are its own."""
    if methods is None:
        return ()
    if isinstance(methods, str):
        methods = (methods,)
    methods = tuple(methods)
    unknown = [m for m in methods if m not in allowed]
    if unknown:
        raise ValueError(f"{what}: unknown method tag(s) {unknown}; "
                          f"choose from {list(allowed)}.")
    return tuple(m for m in allowed if m in methods)


def _method_plan(methods, what="methods"):
    """A general driver's methods: one selection for every point (a tag or a
    tuple), or a plan {method: coupling values} giving each method its own
    points (the pair-product step only at weak coupling, say). Returns (all
    methods, methods_at), with methods_at(x) the methods to run at coupling x."""
    if isinstance(methods, dict):
        plan = {m: [float(k) for k in np.atleast_1d(ks)] for m, ks in methods.items()}
        all_methods = _resolve_methods(list(plan), what)
        return all_methods, lambda x: tuple(
            m for m in all_methods if any(_same_value(float(x), v) for v in plan[m]))
    all_methods = _resolve_methods(methods, what)
    return all_methods, lambda x: all_methods


def _same_value(a, b):
    """Cache-matching equality: booleans by truth value (a record may hold 1 or
    "True"), numbers to 1e-9, anything else exactly."""
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return bool(a) == bool(b)
    if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)):
        # a == b first: abs(inf - inf) is nan, so a unitarity point (kF*a =
        # inf) would otherwise never match its own cached record
        return a == b or abs(a - b) < 1e-9
    return a == b


def _flag_label(**fields):
    """Short "who is this" tag for an attention warning, e.g.
    "potential=HS alpha=0.005 N=7". Warnings are printed mid-sweep, where a
    bare message is useless without knowing which point raised it."""
    return " ".join(f"{k}={v}" for k, v in fields.items() if v is not None)


def _format_geometry(r):
    """Geometry summary for verbose sweep output, for every module: kF, the
    finite system's own threshold K_fermi, the box, the density derived from N
    and the box, and Lz and gamma when confined."""
    N, L, Lz = r.get("N"), r.get("L"), r.get("Lz")
    parts = []
    if r.get("kF") is not None:
        parts.append(f"kF={r['kF']:.4f}")
    if r.get("K_fermi") is not None:
        parts.append(f"K={r['K_fermi']:.4f}")
    if L is not None:
        parts.append(f"L={L:.3f}")
    if Lz is not None:
        parts.append(f"Lz={Lz:.3f}")
        if r.get("gamma") is not None:
            parts.append(f"gam={r['gamma']:.4f}")
    if N and L:
        n = N / (L ** 2 * Lz) if Lz else N / L ** 3
        parts.append(f"n={n:.5f}")
    return "  ".join(parts)


# Diagnostics every tidy frame carries. A record written before a field existed
# gives None there, so every cache on disk still loads.
_TIDY_DIAGNOSTICS = ("n_tau_points", "tau_fit_chi2_reduced", "dmc_block_trust",
                     "block_trust_measured", "block_trust_triggered", "n_walkers_used", "n_seeds", "err_block",
                     "err_scatter", "seed_target_met", "difficulty_tier", "effort_applied",
                     "effort_cost_factor", "negative_sample", "negative_reported",
                     "population_bias_significant")


def _records_to_frame(records, identity, has_eps=False, coerce=None):
    """Tidy DataFrame with one row per raw record, shared by every module.

    Columns are the module's `identity` fields; then method, pp_node (a 'dmc_pp'
    row's node treatment, None otherwise) and the value columns
    delta, err[, eps], E, err_E, tau, pop_mean, taken from the *_dmc keys of a DMC
    record, with the VMC estimate a DMC run also made as delta_vmc_companion /
    err_vmc_companion (a per-row DMC <= VMC check without a merge); then t_total and
    _TIDY_DIAGNOSTICS. `coerce` maps a column to a function applied to its value.
    A DataFrame passed in is returned unchanged."""
    if isinstance(records, pd.DataFrame):
        return records
    values = ["method", "pp_node", "delta", "err"] + (["eps"] if has_eps else []) + [
        "E", "err_E", "tau", "pop_mean", "delta_vmc_companion", "err_vmc_companion", "t_total"]
    cols = list(identity) + values + list(_TIDY_DIAGNOSTICS)
    rows = []
    for r in records:
        method = record_method(r)
        s = "_dmc" if method in DMC_METHODS else ""
        row = {k: r.get(k) for k in identity}
        row.update({k: fn(row[k]) for k, fn in (coerce or {}).items()})
        row.update(method=method,
                   pp_node=r.get("pp_node", RECORD_ARGS["pp_node"]) if method == "dmc_pp" else None,
                   delta=r[f"delta{s}"], err=r[f"err{s}"],
                   E=r.get(f"E{s}"), err_E=r.get(f"err_E{s}"), t_total=r.get("t_total"))
        if has_eps:
            row["eps"] = r[f"eps{s}"]
        dmc = method in DMC_METHODS
        row.update(tau=r.get("tau") if dmc else np.nan, pop_mean=r.get("pop_mean") if dmc else np.nan,
                   delta_vmc_companion=r.get("delta_vmc") if dmc else np.nan,
                   err_vmc_companion=r.get("err_vmc") if dmc else np.nan)
        row.update({k: r.get(k) for k in _TIDY_DIAGNOSTICS})
        row["n_tau_points"] = len(r["tau_list"]) if r.get("tau_list") is not None else np.nan
        rows.append(row)
    return pd.DataFrame(rows, columns=cols)


# A negative SAMPLE is raised only if the reported mean is within this many
# sigma of zero: the mean is unclipped and unbiased, so one negative draw behind
# a 9-sigma mean is just precision at small Delta.
NEGATIVE_SAMPLE_SIGMA = 2.0


def _reported_delta_err(record):
    """(Delta, error) as the record reports them, whichever schema it uses:
    delta/err for a VMC-style row, delta_dmc/err_dmc for a DMC one. (None, None)
    for a record carrying neither."""
    for d, e in (("delta_dmc", "err_dmc"), ("delta", "err")):
        if record.get(d) is not None and record.get(e) is not None:
            return float(record[d]), float(record[e])
    return None, None


def print_attention_summary(records, label_fields=("potential", "alpha", "kFas", "N")):
    """Print, at the end of a sweep, every point that raised a flag: a
    wrong-sign reported Delta (negative_reported), a wrong-sign sample under a
    mean within NEGATIVE_SAMPLE_SIGMA of zero (negative_sample), or a
    significant population shift. Per-point prints from workers can be lost;
    these fields travel home in the record. Returns the flagged records.
    """
    def _raises(r):
        if r.get("negative_reported") or r.get("population_bias_significant"):
            return True
        if not r.get("negative_sample"):
            return False
        delta, err = _reported_delta_err(r)
        # No reported value to judge it against: raise.
        if delta is None or not err:
            return True
        return abs(delta) < NEGATIVE_SAMPLE_SIGMA * err

    flagged = [r for r in records if _raises(r)]
    if not flagged:
        return []

    def _label(r):
        return _flag_label(**{k: r.get(k) for k in label_fields if r.get(k) is not None})

    print(f"\n{'=' * 72}\nATTENTION: {len(flagged)} of {len(records)} points raised a flag")
    for r in sorted(flagged, key=lambda r: (str(r.get("method")), r.get("alpha") or 0)):
        why = []
        delta, err = _reported_delta_err(r)
        if r.get("negative_reported"):
            why.append(f"REPORTED delta<0 ({delta:.3g})" if delta is not None
                       else "REPORTED delta<0")
        elif r.get("negative_sample"):
            why.append(f"a sample delta<0, and the mean is {abs(delta) / err:.1f} "
                       f"sigma from zero" if delta is not None and err
                       else "a sample delta<0")
        if r.get("population_bias_significant"):
            why.append("population bias")
        tier = r.get("difficulty_tier")
        tier_s = f" tier={tier}" if tier is not None else ""
        print(f"  {str(r.get('method')):11s} {_label(r):34s}{tier_s:9s} {', '.join(why)}")
    print("These points' central values should not be read off a plot without a "
          "second look.\n" + "=" * 72)
    return flagged


def _filter_values(df, column, select_values, atol=1e-9):
    """Keep only rows whose `column` matches one of select_values (within
    atol)."""
    if select_values is None or df.empty:
        return df
    mask = np.zeros(len(df), dtype=bool)
    for v in select_values:
        mask |= np.isclose(df[column].to_numpy(), v, atol=atol)
    return df[mask]


def _concat_results(results, to_df, dedupe_on=()):
    """One tidy DataFrame from a single result set (a DataFrame or a list of
    records) or several (a list of sets, concatenated and de-duplicated on
    `dedupe_on`), so datasets on different grids can share a panel. `to_df` is
    the caller's records_to_dataframe_*.
    """
    def one(x):
        return to_df(x)

    if isinstance(results, pd.DataFrame):
        frames = [one(results)]
    elif isinstance(results, (list, tuple)):
        if not results:
            frames = [one([])]
        elif all(isinstance(x, dict) for x in results):
            frames = [one(results)]                 # a plain list of records
        else:
            frames = [one([x] if isinstance(x, dict) else x) for x in results]
    else:
        frames = [one(results)]

    frames = [fr for fr in frames if not fr.empty]
    if not frames:
        return one([])
    df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    keys = [c for c in dedupe_on if c in df.columns]
    if keys:
        df = df.drop_duplicates(subset=keys, keep="last").reset_index(drop=True)
    return df


def _rows_requested(df, tasks, coords):
    """The rows of a tidy frame at a general driver's requested points and
    methods: tasks are (coordinate values..., methods) tuples in the order of
    the `coords` columns; numbers match as _filter_values does."""
    if df.empty:
        return df
    cols = [df[c].tolist() for c in coords]
    meths = df["method"].tolist()

    def match(a, b):
        if (isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number))
                and not isinstance(a, (bool, np.bool_)) and not isinstance(b, (bool, np.bool_))):
            return bool(np.isclose(a, b, atol=1e-9))
        return _same_value(a, b)
    keep = [any(meths[i] in t[-1] and all(match(col[i], v) for col, v in zip(cols, t[:-1]))
                for t in tasks) for i in range(len(df))]
    return df[np.array(keep, dtype=bool)]
