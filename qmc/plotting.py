"""Shared figure conventions: marker shape and colour carry the physical
case, marker fill the method.
"""

import numpy as np


# how figures mark each method: shape carries the physical case, fill the method
OWN_METHOD_LABEL = {"vmc": "VMC", "dmc": "DMC", "dmc_pp": "DMC, pair propagator"}
OWN_METHOD_FILL = {"vmc": "none", "dmc": "top", "dmc_pp": "full"}


def _plot_own_methods(ax, df, mask, x_col, y_col, color, marker, methods,
                       ms=6.5, zorder=6, label_fmt=None):
    """Draw this code's own points for one already-narrowed subset (one
    potential, or one interaction channel), one series per method in
    `methods`, distinguished by marker fill per OWN_METHOD_FILL.

    Returns {method: plotted sub-DataFrame} for callers that annotate points."""
    drawn = {}
    for m in methods:
        pts = df[mask & (df["method"] == m)].sort_values(x_col)
        if pts.empty:
            continue
        fill = OWN_METHOD_FILL[m]
        ax.errorbar(pts[x_col], pts[y_col], yerr=pts["err"],
                     fmt=marker, ms=ms, lw=0, capsize=3, elinewidth=1.2,
                     mfc=('none' if fill == 'none' else color), mec=color,
                     fillstyle=fill, ecolor=color, zorder=zorder,
                     label=(label_fmt.format(method=OWN_METHOD_LABEL[m])
                            if label_fmt else None))
        drawn[m] = pts
    return drawn


def own_method_legend_handles(methods, color="#444444", marker="^"):
    """Neutral proxy handles explaining the fill convention, so a figure needs
    one legend entry per method for its own data rather than one per
    (case, method) pair -- colour and shape already carry the case."""
    from matplotlib.lines import Line2D
    out = []
    for m in methods:
        fill = OWN_METHOD_FILL[m]
        out.append(Line2D([], [], color=color, marker=marker, linestyle='none', ms=6.5,
                           mfc=('none' if fill == 'none' else color), mec=color,
                           fillstyle=fill,
                           label=f'this work: {OWN_METHOD_LABEL[m]}'))
    return out


POTENTIAL_COLORS = {"HS": "#c0392b", "SS12": "#3b6ea5", "SS24": "#2a9d5c"}
POTENTIAL_MARKERS = {"HS": "o", "SS12": "s", "SS24": "^"}
# any other potential takes these, in the order the plot lists it
_EXTRA_COLORS = ("#8e44ad", "#d35400", "#16a085", "#b7950b", "#2c3e50", "#7f8c8d")
_EXTRA_MARKERS = ("D", "v", "P", "X", "<", ">")
_EXTRA_LINESTYLES = ((0, (5, 1, 1, 1)), (0, (3, 1, 1, 1, 1, 1)), (0, (8, 2)), (0, (1, 2)))


def potential_label(potential):
    """A potential's name in legends and progress lines: its preset or 'SS<n>'
    name, 'HS' for None, K0=... for a bare soft sphere."""
    if isinstance(potential, str):
        return potential
    if isinstance(potential, dict):
        potential = potential.get("K0")
    return "HS" if potential is None else f"K0={float(potential):g}"


def potential_style(potential, index, colors=POTENTIAL_COLORS, markers=POTENTIAL_MARKERS,
                    linestyles=None):
    """(colour, marker, linestyle) of a potential on a plot: its own where the
    style tables name it, else the index-th of the extras."""
    name = potential_label(potential)
    ls = (linestyles or {}).get(name, _EXTRA_LINESTYLES[index % len(_EXTRA_LINESTYLES)])
    return (colors.get(name, _EXTRA_COLORS[index % len(_EXTRA_COLORS)]),
            markers.get(name, _EXTRA_MARKERS[index % len(_EXTRA_MARKERS)]), ls)


def _data_axis_bound(df, col, methods, ref_bound=None, pad=1.05, fallback=1.1):
    """Upper axis limit covering both a reference bound (a published figure's
    range, or None) and this code's own data, whichever reaches further."""
    own = None
    if methods is not None and len(methods) and not df.empty and col in df.columns:
        m = df.loc[df["method"].isin(methods), col].max()
        if np.isfinite(m):
            own = float(m)
    if ref_bound is None:
        return own * pad if own is not None else fallback
    # pad only when the data reaches past the reference
    if own is None or own <= float(ref_bound):
        return float(ref_bound)
    return own * pad
