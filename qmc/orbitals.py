"""One-body orbital sets: real plane waves filling closed shells of a periodic
box, the cubic box's shells and the slab's in-plane shells times kz bands.
"""

import numpy as np
from itertools import product


def closed_shell_kvectors(N_target, n_max_range=6):
    """Integer wavevector triplets (nx,ny,nz) filling closed shells up to N_target.
    Valid N_target (the paper's 'magic numbers'): 1,7,19,27,33,57,81,93,123,171,..."""
    rng = range(-n_max_range, n_max_range + 1)
    vecs = [(nx, ny, nz) for nx, ny, nz in product(rng, rng, rng)]
    vecs.sort(key=lambda v: v[0]**2 + v[1]**2 + v[2]**2)

    shells = {}
    for v in vecs:
        m2 = v[0]**2 + v[1]**2 + v[2]**2
        shells.setdefault(m2, []).append(v)
    shells = sorted(shells.items())

    chosen, cum = [], 0
    for m2, vs in shells:
        cum += len(vs)
        chosen.extend(vs)
        if cum == N_target:
            return chosen
    raise ValueError(f"N={N_target} is not a closed shell (try one of the magic "
                      f"numbers 1,7,19,27,33,57,81,93,123,171,...)")


def real_orbital_set(N_target):
    """N_target real orbitals: k=0 -> constant; each +/-k pair -> cos(k.r), sin(k.r)."""
    ivecs = closed_shell_kvectors(N_target)
    seen = set()
    orbitals = []
    for v in ivecs:
        if v == (0, 0, 0):
            orbitals.append((np.array(v, dtype=float), '1'))
            continue
        if v in seen or tuple(-c for c in v) in seen:
            continue
        seen.add(v)
        orbitals.append((np.array(v, dtype=float), 'c'))
        orbitals.append((np.array(v, dtype=float), 's'))
    assert len(orbitals) == N_target
    return orbitals


def _shell_cumulative_counts(n_max_range):
    """Cumulative particle count after each successively-filled closed shell,
    for orbitals (nx,ny,nz) with each |component| <= n_max_range."""
    rng = range(-n_max_range, n_max_range + 1)
    shells = {}
    for nx in rng:
        for ny in rng:
            for nz in rng:
                m2 = nx*nx + ny*ny + nz*nz
                shells[m2] = shells.get(m2, 0) + 1
    cum, cums = 0, []
    for m2 in sorted(shells):
        cum += shells[m2]
        cums.append(cum)
    return cums


def magic_numbers(n_max, r0=6, step=3):
    """All valid closed-shell particle numbers (the 'magic numbers') up to
    n_max: 1, 7, 19, 27, 33, 57, 81, 93, 123, 147, 171, 179, ... The search range
    is widened until a further widening changes nothing, so no shell below
    n_max can be missed."""
    r = max(r0, int(np.ceil(n_max ** (1 / 3))) + 2)
    prev = None
    while True:
        valid = [c for c in _shell_cumulative_counts(r) if c <= n_max]
        if valid == prev:
            return valid
        prev = valid
        r += step


def _real_inplane_orbitals(n_max_range):
    """All canonical in-plane real orbitals (ivec=(nx,ny), kind, n_parallel^2)
    up to |nx|,|ny| <= n_max_range, with real_orbital_set's +/-k pairing; the
    truncation to N happens jointly with nz in the caller."""
    rng = range(-n_max_range, n_max_range + 1)
    vecs = [(nx, ny) for nx in rng for ny in rng]
    seen = set()
    orbitals = []
    for v in sorted(vecs, key=lambda w: w[0]**2 + w[1]**2):
        if v == (0, 0):
            orbitals.append((v, '1', 0))
            continue
        if v in seen or (-v[0], -v[1]) in seen:
            continue
        seen.add(v)
        n2 = v[0]**2 + v[1]**2
        orbitals.append((v, 'c', n2))
        orbitals.append((v, 's', n2))
    return orbitals


def _real_z_orbitals(nz_max):
    """All canonical PERIODIC 1D real z-orbitals (nz, kind) up to nz<=nz_max,
    NOT truncated to any N -- the 1D analogue of _real_inplane_orbitals'
    +/-k pairing: nz=0 gives the constant orbital '1' at zero energy, and
    nz=1,2,...,nz_max each contribute a cos/sin pair."""
    orbitals = [(0, '1')]
    for nz in range(1, nz_max + 1):
        orbitals.append((nz, 'c'))
        orbitals.append((nz, 's'))
    return orbitals


def signed_band_count(nz):
    """Number of occupied kz levels, counting +nz and -nz separately (the real
    basis stores |nz| once per cos/sin pair), so it matches 2 floor(gamma) + 1.
    """
    levels = set(int(n) for n in nz)
    return 2 * len(levels) - (1 if 0 in levels else 0)


def slab_orbital_set(N, L, Lz, energy_tol=1e-6, n_max_range0=6, nz_max0=6,
                                    max_grow=40, margin=1.0 + 1e-9, return_gap=False):
    """
    The N lowest-energy single-particle states of
        epsilon(nx,ny,nz) = (2*pi^2/L^2)*(nx^2+ny^2) + (2*pi^2/Lz^2)*nz^2
    (both directions periodic-quantized, so the in-plane and z terms have
    identical structure and differ only by box length), as a list of
    (E, ivec=(nx,ny), kind in {'1','c','s'}, nz, zkind in {'1','c','s'}).

    L/Lz is generically incommensurate, so there is no magic-number table.
    Cutoffs on both quantum numbers grow until (i) no state beyond them could
    undercut the Nth state and (ii) there is a clean gap above it; a
    degenerate N raises (about half of all N are, so find_valid_N_slab
    searches nearby N). The two completeness bounds decouple because nz = 0 and
    n_parallel = 0 each cost zero.

    return_gap=True also returns (E_N, E_N+1), which set K_fermi.
    """
    n_max_range, nz_max = n_max_range0, nz_max0
    inplane_unit = 2 * np.pi**2 / L**2
    z_unit = 2 * np.pi**2 / Lz**2

    for _ in range(max_grow):
        inplane = _real_inplane_orbitals(n_max_range)
        zorb = _real_z_orbitals(nz_max)
        candidates = []
        for (ivec, kind, n2) in inplane:
            for (nz, zkind) in zorb:
                E = inplane_unit * n2 + z_unit * nz**2
                candidates.append((E, ivec, kind, nz, zkind))
        candidates.sort(key=lambda c: c[0])

        if len(candidates) < N + 5:
            n_max_range = int(np.ceil(n_max_range * 1.6)) + 2
            nz_max = int(np.ceil(nz_max * 1.6)) + 2
            continue

        E_N = candidates[N - 1][0]
        min_E_beyond_inplane = inplane_unit * (n_max_range + 1)**2  # nz=0 costs 0
        min_E_beyond_nz = z_unit * (nz_max + 1)**2  # n_parallel=0 costs 0

        grew = False
        if min_E_beyond_inplane < margin * E_N:
            n_max_range = int(np.ceil(n_max_range * 1.6)) + 2
            grew = True
        if min_E_beyond_nz < margin * E_N:
            nz_max = int(np.ceil(nz_max * 1.6)) + 2
            grew = True
        if grew:
            continue

        E_Np1 = candidates[N][0]
        natural_scale = min(inplane_unit, z_unit)
        if E_Np1 - E_N < energy_tol * natural_scale:
            raise ValueError(
                f"N={N} does not give a clean (non-degenerate) Fermi surface at "
                f"L={L:.4f}, Lz={Lz:.4f}: E_N={E_N:.6g}, E_(N+1)={E_Np1:.6g}, "
                f"gap={E_Np1 - E_N:.2e}. Try N+/-1 (or a few), or see "
                f"choose_N_q2d for an automatic search.")
        if return_gap:
            return candidates[:N], E_N, E_Np1
        return candidates[:N]

    raise RuntimeError(f"slab_orbital_set: cutoffs failed to converge after "
                        f"{max_grow} growth steps for N={N}, L={L}, Lz={Lz}.")


def find_valid_N_slab(N_target, L_of_N, Lz, max_offset=15, **kwargs):
    """Smallest clean-shell N near N_target: walks outward 0, +1, -1, +2, ...
    and returns the first (N, L, occupied set) that closes a shell, with L
    recomputed per candidate via L_of_N since changing N changes the box.
    Needed because roughly half of all N are degenerate at a generic aspect
    ratio."""
    offsets = [0] + [s * o for o in range(1, max_offset + 1) for s in (1, -1)]
    last_err = None
    for d in offsets:
        N = N_target + d
        if N < 1:
            continue
        L = L_of_N(N)
        try:
            occ = slab_orbital_set(N, L, Lz, **kwargs)
            return N, L, occ
        except ValueError as e:
            last_err = e
            continue
    raise ValueError(f"find_valid_N_slab: no clean N found within +/-{max_offset} of "
                      f"{N_target} at Lz={Lz}. Last error: {last_err}")


# ---- The OrbitalSet protocol --------------------------------------------------

class OrbitalSet:
    """n one-body orbitals phi_j(r) of one species.

    A subclass implements values_derivs(r) -> (phi, grad phi, lap phi), shapes
    (..., n), (..., n, d), (..., n) for positions r of shape (..., d), and
    kinetic(mass), the noninteracting kinetic energy of the filled set (T0)."""

    n = 0

    def values_derivs(self, r):
        raise NotImplementedError

    def values(self, r):
        return self.values_derivs(r)[0]

    def kinetic(self, mass=1.0):
        raise NotImplementedError


_ONE, _COS, _SIN = 0, 1, 2
_KIND_CODE = {"1": _ONE, "c": _COS, "s": _SIN}


class RealPlaneWaves(OrbitalSet):
    """Real plane waves in a periodic box, filled by shells.

    The axes are split into groups filled independently, and orbital j is the
    product over groups g of f_gj(k_gj . r_g), each f one of 1, cos, sin: one
    group of all axes gives cos(k.r) and sin(k.r) (the cubic box's shells), the
    groups (x, y) and (z) give in-plane waves times kz bands (the slab). Every
    orbital is a Laplacian eigenfunction, lap phi = -k^2 phi.

    k: (n, d) wavevectors; kinds: (n, n_groups) of '1', 'c', 's'; groups: one
    tuple of axes per group. K_fermi: the set's own Fermi wavevector, a
    diagnostic."""

    def __init__(self, k, kinds, groups, K_fermi=None):
        self.k = np.asarray(k, dtype=float)
        self.n, self.dim = self.k.shape
        self.groups = tuple(tuple(int(a) for a in g) for g in groups)
        if sorted(a for g in self.groups for a in g) != list(range(self.dim)):
            raise ValueError(f"RealPlaneWaves: groups {groups} must partition the {self.dim} axes")
        codes = np.array([[_KIND_CODE[c] for c in row] for row in np.atleast_2d(kinds)])
        if codes.shape != (self.n, len(self.groups)):
            raise ValueError("RealPlaneWaves: one kind per orbital and group")
        self.kinds = codes
        self._cos, self._sin = codes == _COS, codes == _SIN     # (n, n_groups) masks
        self.ksq = np.sum(self.k**2, axis=1)
        self.K_fermi = float(np.sqrt(np.max(self.ksq))) if K_fermi is None else float(K_fermi)

    @classmethod
    def closed_shells(cls, N, L):
        """The cubic box of side L: N (a closed-shell number) orbitals cos(k.r),
        sin(k.r) over +-k pairs, k = 2 pi n / L."""
        orb = real_orbital_set(N)
        k = 2 * np.pi / L * np.array([o[0] for o in orb])
        return cls(k, [[o[1]] for o in orb], ((0, 1, 2),))

    @classmethod
    def slab(cls, N, L, Lz):
        """The slab L x L x Lz, periodic in z: the N lowest products of in-plane
        waves (x, y) and z harmonics (slab_orbital_set; N must
        close a shell). K_fermi = sqrt(E_N + E_N+1)."""
        occ, E_N, E_Np1 = slab_orbital_set(N, L, Lz, return_gap=True)
        k = np.array([[2 * np.pi / L * iv[0], 2 * np.pi / L * iv[1], 2 * np.pi / Lz * nz]
                      for (_, iv, _, nz, _) in occ])
        kinds = [[kind, zkind] for (_, _, kind, _, zkind) in occ]
        return cls(k, kinds, ((0, 1), (2,)), K_fermi=np.sqrt(E_N + E_Np1))

    def _factors(self, r, derivs=True):
        """Per group: (f, f') at every orbital, shapes (..., n); f' is None
        without derivs."""
        out = []
        for g, axes in enumerate(self.groups):
            phase = r[..., axes] @ self.k[:, axes].T
            c, s = np.cos(phase), np.sin(phase)
            is_cos, is_sin = self._cos[:, g], self._sin[:, g]
            out.append((np.where(is_cos, c, np.where(is_sin, s, 1.0)),
                        np.where(is_cos, -s, np.where(is_sin, c, 0.0)) if derivs else None))
        return out

    def values(self, r):
        r = np.asarray(r, dtype=float)
        phi = None
        for f, _ in self._factors(r, derivs=False):
            phi = f if phi is None else phi * f
        return phi

    def values_derivs(self, r):
        r = np.asarray(r, dtype=float)
        fac = self._factors(r)
        phi = None
        for f, _ in fac:
            phi = f if phi is None else phi * f
        grad = np.empty(phi.shape + (self.dim,))
        for g, axes in enumerate(self.groups):
            other = None
            for h, (f, _) in enumerate(fac):
                if h != g:
                    other = f if other is None else other * f
            dg = fac[g][1] if other is None else fac[g][1] * other
            for a in axes:
                grad[..., a] = dg * self.k[:, a]
        return phi, grad, -self.ksq * phi

    def kinetic(self, mass=1.0):
        return 0.5 * float(np.sum(self.ksq)) / mass

    def __repr__(self):
        return f"RealPlaneWaves(n={self.n}, groups={self.groups})"
