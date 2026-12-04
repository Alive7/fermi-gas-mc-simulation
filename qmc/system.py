"""The physical system: geometry, species, and Hamiltonian.

Particles of all species are stacked in one array R[..., i, a], species in
composition order. Pairs are grouped into channels, one per unordered species
pair (s, t), s <= t; s == t is equal-species pairs. Each channel's pairs are
listed once, i < j, so per-channel arrays are (..., n_pairs).

hbar = 1 and each species has a mass, so H = sum_s -(1/2 m_s) sum_{i in s}
lap_i + sum_channels sum_pairs V_st(r) + external.
"""

from functools import cached_property

import numpy as np


class Composition:
    """Species counts and masses. counts=(N,) is a polarized gas, (N_up, N_down)
    a two-component one, balanced or not."""

    def __init__(self, counts, masses=None, names=None):
        self.counts = tuple(int(c) for c in counts)
        if not self.counts or min(self.counts) < 0:
            raise ValueError(f"Composition: counts must be non-negative, got {counts}")
        self.n_species = len(self.counts)
        self.masses = np.ones(self.n_species) if masses is None else np.asarray(masses, float)
        if self.masses.shape != (self.n_species,):
            raise ValueError("Composition: one mass per species")
        self.names = tuple(names) if names is not None else tuple(
            ("up", "down")[s] if self.n_species == 2 else f"s{s}" for s in range(self.n_species))
        self.N = sum(self.counts)
        offsets = np.concatenate([[0], np.cumsum(self.counts)])
        self.slices = tuple(slice(int(offsets[s]), int(offsets[s + 1]))
                            for s in range(self.n_species))
        self.species = np.repeat(np.arange(self.n_species), self.counts)
        self.mass = self.masses[self.species]          # per particle

    @property
    def channels(self):
        """Every unordered species pair (s, t), s <= t, with at least one pair."""
        out = []
        for s in range(self.n_species):
            for t in range(s, self.n_species):
                n = self.counts[s] * (self.counts[t] - (1 if s == t else 0))
                if n > 0:
                    out.append((s, t))
        return tuple(out)

    @cached_property
    def pair_indices(self):
        """channel -> (i, j) global particle indices of its pairs, i < j: the upper
        triangle within one species, all (i, j) row-major across two."""
        out = {}
        for s, t in self.channels:
            a, b = self.slices[s], self.slices[t]
            if s == t:
                iu = np.triu_indices(self.counts[s], k=1)
                out[(s, t)] = (iu[0] + a.start, iu[1] + a.start)
            else:
                i, j = np.meshgrid(np.arange(a.start, a.stop), np.arange(b.start, b.stop),
                                   indexing="ij")
                out[(s, t)] = (i.ravel(), j.ravel())
        return out

    def channel_of(self, s, t):
        return (s, t) if s <= t else (t, s)

    def __repr__(self):
        return f"Composition({self.counts})"


def channel_key(ch):
    """A channel given as (s, t) in either order, or as one species s for (s, s)."""
    if isinstance(ch, (int, np.integer)):
        return (int(ch), int(ch))
    s, t = ch
    return (int(s), int(t)) if s <= t else (int(t), int(s))


class System:
    """Geometry + composition + Hamiltonian.

    potentials: channel -> PairPotential (or None for no interaction), channels
    given as (s, t) or s for equal species. Pair geometry is computed here, once
    per configuration, for every component that needs it.
    """

    def __init__(self, geometry, composition, potentials=None):
        self.geometry, self.composition = geometry, composition
        self.potentials = {}
        for ch, V in (potentials or {}).items():
            if V is not None:
                self.potentials[channel_key(ch)] = V
        for ch in self.potentials:
            if ch not in composition.channels:
                raise ValueError(f"System: no pairs in channel {ch} of {composition}")
        self._others = {}

    @property
    def dim(self):
        return self.geometry.dim

    @property
    def N(self):
        return self.composition.N

    def hard_core(self, ch):
        V = self.potentials.get(channel_key(ch))
        return float(getattr(V, "hard_core", 0.0) or 0.0) if V is not None else 0.0

    def others(self, i, t):
        """Indices of species t's particles other than particle i (cached)."""
        key = (int(i), int(t))
        idx = self._others.get(key)
        if idx is None:
            sl = self.composition.slices[t]
            idx = np.arange(sl.start, sl.stop)
            idx = self._others[key] = idx[idx != i]
        return idx

    def pair_geometry(self, R, ch):
        """(dr, r): minimum-image displacements r_i - r_j (..., n_pairs, d) and their
        lengths (..., n_pairs) of one channel's pairs."""
        i, j = self.composition.pair_indices[channel_key(ch)]
        dr = self.geometry.min_image(R[..., i, :] - R[..., j, :])
        return dr, np.sqrt(np.einsum("...a,...a->...", dr, dr))

    def potential_energy(self, R, pair_r=None):
        """sum over channels and pairs of V(r), plus the external potential, per
        configuration. pair_r: channel -> r, when the caller has them."""
        V = self.geometry.external_potential(R)
        for ch, pot in self.potentials.items():
            r = pair_r[ch] if pair_r is not None and ch in pair_r else self.pair_geometry(R, ch)[1]
            V = V + np.sum(pot(r), axis=-1)
        return V

    def kinetic_prefactor(self):
        """1/(2 m_i) per particle."""
        return 0.5 / self.composition.mass

    def __repr__(self):
        return (f"System({self.geometry!r}, {self.composition!r}, "
                f"potentials={ {k: type(v).__name__ for k, v in self.potentials.items()} })")
