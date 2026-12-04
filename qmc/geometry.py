"""Geometries: a region of space and its boundary conditions.

A geometry knows its dimension, its periods (inf along an open axis), how to
take a displacement to its minimum image and a position into the primary
cell, and any external potential. Configurations are arrays R[..., i, a]; every
method here broadcasts over the leading axes.
"""

import numpy as np


class Geometry:
    """Base class. A subclass sets dim, lengths and periodic, and overrides
    external_potential if it has a trap or a wall.

    max_radius is the largest pair distance a correlation may extend to: half
    the smallest period, where the minimum image of a pair switches."""

    dim = 3
    lengths = None
    periodic = None

    @property
    def volume(self):
        return float(np.prod(self.lengths))

    @property
    def max_radius(self):
        L = np.asarray(self.lengths)[np.asarray(self.periodic)]
        return 0.5 * float(np.min(L)) if L.size else np.inf

    def min_image(self, dr):
        raise NotImplementedError

    def wrap(self, R):
        raise NotImplementedError

    def lattice(self, n, rng, jitter=0.1):
        """n points of a jittered simple lattice filling the box (the exact
        lattice makes plane-wave determinants singular): spacing alike on every
        axis, so an anisotropic box gets more points along its longer sides."""
        L = np.asarray(self.lengths, dtype=float)
        a = (np.prod(L) / n) ** (1.0 / self.dim)
        counts = np.maximum(1, np.round(L / a)).astype(int)
        while np.prod(counts) < n:
            counts[np.argmax(L / counts)] += 1
        grids = np.meshgrid(*[(np.arange(c) + 0.5) * (l / c) for c, l in zip(counts, L)],
                            indexing="ij")
        pts = np.stack([g.ravel() for g in grids], axis=-1)[:n]
        spacing = L / counts
        return self.wrap(pts + rng.uniform(-jitter, jitter, size=pts.shape) * spacing)

    def external_potential(self, R):
        """Sum of the one-body potential over particles, per configuration."""
        return np.zeros(np.shape(R)[:-2])


class PeriodicBox(Geometry):
    """A box periodic along every axis with the given periods: the cubic box
    (L, L, L), the slab (L, L, Lz), or any rectangular cell in any dimension."""

    def __init__(self, lengths):
        self.lengths = np.asarray(lengths, dtype=float)
        if self.lengths.ndim != 1 or np.any(self.lengths <= 0):
            raise ValueError(f"PeriodicBox: periods must be positive, got {lengths}")
        self.dim = len(self.lengths)
        self.periodic = (True,) * self.dim

    def min_image(self, dr):
        q = dr / self.lengths            # in place from here: one temporary
        np.rint(q, out=q)
        q *= self.lengths
        return np.subtract(dr, q, out=q)

    def wrap(self, R):
        return R % self.lengths

    @classmethod
    def cube(cls, L, dim=3):
        return cls((L,) * dim)

    def __repr__(self):
        return f"PeriodicBox({tuple(float(x) for x in self.lengths)})"
