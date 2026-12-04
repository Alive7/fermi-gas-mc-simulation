"""Pair potentials: the hard and soft spheres, the modified Poschl-Teller
well, and the Argonne neutron-neutron channels.

Every potential is a PairPotential: V(r) of one pair channel, hbar = m = 1, so
the relative motion of a pair is -lap + V.
"""

import numpy as np
from functools import lru_cache
from scipy.optimize import brentq
from scipy.special import digamma

from qmc.scattering import (R_via_residual, find_K0_for_v, p_wave_effective_range,
                            p_wave_phase_shift, p_wave_scattering_volume, s_wave_scattering,
                            soft_sphere_s_wave, v_exact)

class PairPotential:
    """V(r) of one pair channel.

    A subclass implements __call__(r), vectorized over any shape. hard_core:
    Psi_T must vanish for r <= hard_core, where V is infinite and never
    evaluated (0 for none). range: the length on which V varies, which sets the
    integration grids of the scattering parameters and the LOCV solution;
    feature_length (range by default) sets the pair propagator's resolution.

    The low-energy scattering parameters (s-wave a, r_e; p-wave v, R) are
    integrated numerically (qmc.scattering) by default and cached; a subclass
    overrides them where it has closed forms.
    """

    hard_core = 0.0
    range = 1.0

    def __call__(self, r):
        raise NotImplementedError

    @property
    def feature_length(self):
        """The smallest length the pair problem varies on, which a pair
        propagator's table resolves: range, unless a potential has a shorter one."""
        return self.range

    def _scattering(self, key, fn):
        cache = self.__dict__.setdefault("_scattering_cache", {})
        if key not in cache:
            if self.hard_core:
                raise NotImplementedError(f"{type(self).__name__}: numerical scattering "
                                          f"parameters need closed forms with a hard core")
            cache[key] = fn(self.__call__, 40.0 * self.range, self.range)
        return cache[key]

    def scattering_length(self):
        return self._scattering("s", s_wave_scattering)[0]

    def effective_range(self):
        return self._scattering("s", s_wave_scattering)[1]

    def pwave_scattering_volume(self):
        return self._scattering("p_v", p_wave_scattering_volume)

    def pwave_effective_range(self):
        return self._scattering("p", p_wave_effective_range)[1]


class HardSphere(PairPotential):
    """V = infinity for r <= Rs, 0 beyond: a = Rs, r_e = 2Rs/3, v = Rs^3/3,
    R = 5Rs/18."""

    def __init__(self, Rs=1.0):
        self.Rs = self.hard_core = self.range = float(Rs)

    def __call__(self, r):
        return np.zeros(np.shape(r))

    def scattering_length(self):
        return self.Rs

    def effective_range(self):
        return 2.0 * self.Rs / 3.0

    def pwave_scattering_volume(self):
        return self.Rs**3 / 3.0

    def pwave_effective_range(self):
        return 5.0 * self.Rs / 18.0

    def __repr__(self):
        return f"HardSphere(Rs={self.Rs:g})"


class SoftSphere(PairPotential):
    """V = V0 for r < Rs, 0 beyond, with strength K0^2 = V0 Rs^2 (hbar = m = 1)."""

    def __init__(self, Rs, K0):
        self.Rs = self.range = float(Rs)
        self.K0 = float(K0)
        self.V0 = self.K0**2 / self.Rs**2

    def __call__(self, r):
        return np.where(np.asarray(r) < self.Rs, self.V0, 0.0)

    @property
    def feature_length(self):
        """The radius, or the decay length 1/sqrt(V0) inside the sphere."""
        return min(self.Rs, 1.0 / np.sqrt(self.V0))

    def scattering_length(self):
        return float(soft_sphere_s_wave(self.K0, self.Rs)[0])

    def effective_range(self):
        return float(soft_sphere_s_wave(self.K0, self.Rs)[1])

    def pwave_scattering_volume(self):
        return float(v_exact(self.K0, self.Rs))

    def pwave_effective_range(self):
        return float(R_via_residual(self.K0, self.Rs))

    def __repr__(self):
        return f"SoftSphere(Rs={self.Rs:g}, K0={self.K0:.6g})"


def sphere_potential(potential, Rs=1.0):
    """The hard or soft sphere of a name ('HS', 'SS12', 'SS<n>'), a dict with
    'K0', or a bare K0 (None for the hard sphere), as resolve_potential reads
    them."""
    K0 = resolve_potential(potential, Rs)[0]
    return HardSphere(Rs) if K0 is None else SoftSphere(Rs, K0)



# ---- Hard and soft spheres, by name --------------------------------------------

def _build_potential_presets(RS=1.0):
    presets = {
        "HS":   dict(K0=None, v=RS**3 / 3, R=5 * RS / 18),
    }
    for name, v_frac in [("SS12", RS**3 / 12), ("SS24", RS**3 / 24)]:
        K0 = find_K0_for_v(v_frac, RS)
        presets[name] = dict(K0=K0, v=v_frac, R=R_via_residual(K0, RS))
    return presets


POTENTIAL_PRESETS = _build_potential_presets(RS=1.0)  # HS, SS12, SS24 at Rs=1


@lru_cache(maxsize=None)
def _soft_sphere_by_name(name, Rs):
    """'SS<n>', the paper's naming of SS12 and SS24 for any n > 3: the soft
    sphere with v = Rs^3/n. Returns (K0, v, R)."""
    import re
    m = re.fullmatch(r"SS(\d+(?:\.\d+)?)", name)
    if not m or float(m.group(1)) <= 3:
        raise ValueError(f"resolve_potential: unknown potential {name!r}; use 'HS', 'SS<n>' "
                         f"(the soft sphere with v = Rs^3/n, n > 3), a dict with 'K0', or a bare K0")
    v = Rs**3 / float(m.group(1))
    K0 = find_K0_for_v(v, Rs)
    return K0, v, R_via_residual(K0, Rs)


def resolve_potential(potential, Rs=1.0):
    """Accepts a preset name ('HS','SS12','SS24'), any 'SS<n>' (v = Rs^3/n),
    a dict {'K0':...,'v':...}, or a bare K0 value (float) -- returns (K0, v, R)."""
    if isinstance(potential, str):
        presets = POTENTIAL_PRESETS if Rs == 1.0 else _build_potential_presets(Rs)
        if potential not in presets:
            return _soft_sphere_by_name(potential, float(Rs))
        p = presets[potential]
        return p["K0"], p["v"], p["R"]
    elif isinstance(potential, dict):
        K0 = potential["K0"]
        v = potential.get("v", v_exact(K0, Rs) if K0 is not None else Rs**3/3)
        R = potential.get("R", R_via_residual(K0, Rs) if K0 is not None else 5*Rs/18)
        return K0, v, R
    elif potential is None or isinstance(potential, (int, float, np.floating, np.integer)):
        # A bare K0: the soft-sphere strength, with v and R derived exactly
        # from it. None means the hard-sphere limit K0 -> infinity, matching
        # the dict branch's K0=None convention and the presets' HS entry.
        if potential is None:
            return None, Rs**3 / 3, 5 * Rs / 18
        K0 = float(potential)
        if K0 <= 0:
            raise ValueError(f"resolve_potential: bare K0 must be positive, got {K0}")
        return K0, v_exact(K0, Rs), R_via_residual(K0, Rs)
    raise TypeError(
        f"resolve_potential: expected a preset name ({', '.join(POTENTIAL_PRESETS)}), "
        f"a dict with a 'K0' key, a bare K0 float, or None for the hard-sphere "
        f"limit -- got {type(potential).__name__}: {potential!r}")


# ---- The modified Poschl-Teller well -------------------------------------------

def _sech2(x):
    """sech^2(x) without overflow: cosh(x) overflows past x ~ 710, which
    exp(-2|x|) simply underflows to zero."""
    e = np.exp(-2.0 * np.abs(np.asarray(x, dtype=float)))
    return 4.0 * e / (1.0 + e) ** 2


class PoschlTellerPotential(PairPotential):
    """Modified Poschl-Teller potential [C03 Eq. 2, GC10 Eq. 11], hbar = m = 1:

        V(r) = -2 v0 mu^2 / cosh^2(mu r).

    v0 = 1 is unitarity, with zero-energy solution tanh(mu r)/r and r_e = 2/mu;
    0 < v0 < 1 gives a < 0, 1 < v0 < 3 a two-body bound state and a > 0.

    The scattering length is closed form. With lambda(lambda - 1) = 2 v0,
        mu a = (pi/2) cot(pi lambda/2) + psi(lambda) + gamma_E,
    which matches direct integration (s_wave_scattering) to 1e-10 for
    v0 = 0.2 ... 1.5. The effective range and the p-wave scattering volume are
    numerical (s_wave_scattering, p_wave_scattering_volume) and cached. The
    p-wave volume is NEGATIVE: the well attracts in every partial wave, so a
    same-spin channel with this potential is the attractive (v < 0) side of the
    polarized gas, as for the ee and eg+ clock channels.

    Constructors for the two families in the literature:
      from_scattering_length(a, mu)  fixed range, tuned strength -- cold atoms,
                                     [C03] mu r0 = 12, [GC08] mu r0 = 24.
      from_a_and_re(a, r_e)          both fixed -- neutron matter [GC10],
                                     a = -18.5 fm, r_e = 2.7 fm.
    """

    def __init__(self, v0, mu):
        if not (0.0 < v0 < 3.0) or mu <= 0:
            raise ValueError(f"PoschlTellerPotential: need 0 < v0 < 3 and mu > 0, got v0={v0}, mu={mu}")
        self.v0, self.mu = float(v0), float(mu)
        self._re = self._vp = self._Rp = None

    def V(self, r):
        return -2.0 * self.v0 * self.mu**2 * _sech2(self.mu * np.asarray(r, dtype=float))

    __call__ = V

    @property
    def range(self):
        return 1.0 / self.mu

    @property
    def lam(self):
        return 0.5 * (1.0 + np.sqrt(1.0 + 8.0 * self.v0))

    @staticmethod
    def _inv_mu_a(lam):
        """1/(mu a) as a function of lambda, smooth through unitarity (lambda=2,
        where cot diverges and 1/(mu a) passes through zero)."""
        t = np.tan(0.5 * np.pi * lam)
        return t / (0.5 * np.pi + t * (digamma(lam) + np.euler_gamma))

    def inverse_scattering_length(self):
        return self.mu * self._inv_mu_a(self.lam)

    def scattering_length(self):
        """a, or np.inf within roundoff of unitarity (tan(pi) is ~1e-16, not 0,
        so v0 = 1 would otherwise read a ~ -1e16/mu)."""
        x = self.inverse_scattering_length()
        return np.inf if abs(x) < 1e-12 * self.mu else 1.0 / x

    def effective_range(self):
        if self._re is None:
            self._re = s_wave_scattering(self.V, 40.0 / self.mu, 1.0 / self.mu)[1]
        return self._re

    def pwave_scattering_volume(self):
        if self._vp is None:
            self._vp = p_wave_scattering_volume(self.V, 40.0 / self.mu, 1.0 / self.mu)
        return self._vp

    def pwave_effective_range(self):
        """R of the p-wave (p_wave_effective_range), the second parameter of a
        same-spin channel with this potential: negative below v0 = 2.403, where
        it passes through infinity (mu R = -0.044, -0.33, -2.2 at v0 = 0.2, 1, 2;
        +2.4 at 2.9)."""
        if self._Rp is None:
            self._Rp = p_wave_effective_range(self.V, 40.0 / self.mu, 1.0 / self.mu)[1]
        return self._Rp

    def bound_state_energy(self):
        """The two-body s-wave bound state, E = -mu^2 (lambda - 2)^2 in units of
        hbar^2/m (relative motion), present for v0 > 1. On the full line the
        sech^2 well binds at -mu^2 (lambda - 1 - n)^2; the radial s-wave problem
        (u(0) = 0) keeps the odd states, n = 1, 3, ... Returns 0 when unbound.
        E/2 per particle is [C04] Table III's E_mol/2, the BEC-side asymptote."""
        lam = self.lam
        return -(self.mu * (lam - 2.0)) ** 2 if lam > 2.0 else 0.0

    @classmethod
    def unitary(cls, mu):
        return cls(1.0, mu)

    @classmethod
    def from_scattering_length(cls, a, mu):
        """Strength v0 giving scattering length a (a = np.inf for unitarity) at
        fixed mu. 1/(mu a) is monotonic in lambda on (1, 3), from -infinity to
        2/3, so any a < 0, and a > 1.5/mu on the bound-state side, is reachable."""
        target = 0.0 if np.isinf(a) else 1.0 / (mu * a)
        if target == 0.0:
            return cls(1.0, mu)
        lam = brentq(lambda l: cls._inv_mu_a(l) - target, 1.0 + 1e-12, 3.0 - 1e-9, xtol=1e-14)
        return cls(0.5 * lam * (lam - 1.0), mu)

    @classmethod
    def from_a_and_re(cls, a, r_e):
        """Both a and r_e fixed, as for the neutron-matter potential of [GC10]
        (a = -18.5 fm, r_e = 2.7 fm). The ratio r_e/a depends on v0 alone (mu
        cancels), so v0 is a one-dimensional root and mu follows from a.

        Either sign of a: r_e/a rises monotonically with v0, from -infinity at
        v0 -> 0 through 0 at unitarity (v0 = 1) to 0.4436 at v0 -> 3, so a < 0
        is found on 0 < v0 < 1 and a > 0 (the bound-state side) on 1 < v0 < 3.
        The well's r_e is always positive, and on the a > 0 side it cannot
        exceed 0.4436 a."""
        if not (r_e > 0 and np.isfinite(a) and a != 0):
            raise ValueError(f"from_a_and_re: the well has r_e > 0 and finite a != 0, "
                             f"got a={a}, r_e={r_e}")
        ratio = r_e / a

        def mismatch(v0):
            p = cls(v0, 1.0)
            return p.effective_range() * p.inverse_scattering_length() - ratio
        lo, hi = (1e-3, 1.0 - 1e-9) if a < 0 else (1.0 + 1e-9, 3.0 - 1e-9)
        if a > 0 and mismatch(hi) < 0:
            raise ValueError(f"from_a_and_re: r_e/a = {ratio:.4g} is beyond this well's reach "
                             f"on the a > 0 side (r_e/a < 0.4436)")
        v0 = brentq(mismatch, lo, hi, xtol=1e-13)
        mu = cls(v0, 1.0).scattering_length() / a
        return cls(v0, mu)

    def describe(self, kF=1.0):
        a = self.scattering_length()
        return (f"Poschl-Teller v0={self.v0:.6g}, mu/kF={self.mu / kF:.4g}: kF*a={kF * a:.4g}, "
                f"kF*r_e={kF * self.effective_range():.4g}")


# ---- Argonne potentials for dilute neutron matter (AV18 1S0, AV4' triplet) ----
#
# [GC10]'s neutron-matter QMC (its Fig. 3) used two Hamiltonians, both built on
# the Argonne family of R. B. Wiringa:
#   's-wave'  the 1S0 channel of AV18 (Wiringa, Stoks & Schiavilla, PRC 51, 38
#             (1995)) acting between all opposite-spin pairs, the odd-L part of
#             those pairs removed perturbatively; no same-spin interaction ([GC08]).
#   'AV4'     the same AV18 1S0 between all opposite-spin pairs in the propagator,
#             plus the triplet v_P = v_c + v_sigma of AV4' (Wiringa & Pieper, PRL
#             89, 182501 (2002); v4 = v_c + v_sigma s1.s2) between equal spins, and
#             in the odd-L part of opposite-spin pairs by a first-order correction
#             through the space exchange P^M ([GC10] Eqs. 15-18).
#
# The radial functions below are a line-by-line port of subroutines av18op and
# empot of Wiringa's av18pot.f (Argonne theory group web site, file
# av18pot.f, 2007 version), restricted to what two neutrons (T = 1, T_z = -1)
# need. In that code's channel notation p_ST:
#   1S0 nn of AV18:   p01nn + the nn magnetic-moment term (s1.s2 = -3);
#   AV4' triplet:     p11 with the v8' reprojection (p11 + 2 pl211 + 4 pls21/3).
# (For T = 1 the operator sums reduce exactly to these: vnn1+vnn2-3(vnn3+vnn4)
# = p01 and vnn1+vnn2+vnn3+vnn4 = p11; AV18's charge-dependent terms
# 2 vnn15 - 6 vnn16 - 2 vnn18 turn p01 into p01nn.)
#
# Units: r in fm, V in MeV. hbar^2/m_n = hc^2/mn = 41.4426 MeV fm^2 with the
# code's constants (consts, lpot < 100).


_AV_HC = 197.327053
_AV_MPI0, _AV_MPIC = 134.9739, 139.5675
_AV_MP, _AV_MN = 938.27231, 939.56563
_AV_ALPHA = 1.0 / 137.035989
_AV_MUN = -1.9130427
HBAR2_OVER_MN = _AV_HC**2 / _AV_MN      # MeV fm^2


def _argonne_radial(r):
    """The Argonne radial building blocks of av18op (lpot < 100), vectorized:
    returns dict of the channel functions this module needs (MeV)."""
    # Slow for scalar r (~40 us a call), which is how LOCVJastrow._shoot calls
    # it: see the PERFORMANCE note there.
    r = np.asarray(r, dtype=float)
    hc, mpi0, mpic = _AV_HC, _AV_MPI0, _AV_MPIC
    mpi = (mpi0 + 2.0 * mpic) / 3.0
    mu0, muc, mu = mpi0 / hc, mpic / hc, mpi / hc
    fsq, cpi, rws, aiws = 0.075, 2.1, 0.5, 5.0
    small = 1e-4
    rr = np.where(r <= small, small, r)          # safe denominators; branch below
    x, x0, xc = mu * rr, mu0 * rr, muc * rr
    # r > small branch
    rcut = 1.0 - np.exp(-cpi * rr * rr)
    ypi_b = np.exp(-x) * rcut / x
    tpi_b = (1.0 + (3.0 + 3.0 / x) / x) * ypi_b * rcut
    ypi0_b = (mpi0 / mpic) ** 2 * (mpi0 / 3.0) * np.exp(-x0) * rcut / x0
    tpi0_b = (1.0 + (3.0 + 3.0 / x0) / x0) * ypi0_b * rcut
    ypic_b = (mpic / 3.0) * np.exp(-xc) * rcut / xc
    tpic_b = (1.0 + (3.0 + 3.0 / xc) / xc) * ypic_b * rcut
    # r <= small branch (series of the same functions)
    tpi_s = 3.0 * cpi**2 * r / mu**3
    ypi0_s = (mpi0 / mpic) ** 2 * (mpi0 / 3.0) * cpi * r / mu0
    tpi0_s = 3.0 * cpi * ypi0_s / mu0**2
    ypic_s = (mpic / 3.0) * cpi * r / muc
    tpic_s = 3.0 * cpi * ypic_s / muc**2
    sm = r <= small
    tpi = np.where(sm, tpi_s, tpi_b)
    ypi0 = fsq * np.where(sm, ypi0_s, ypi0_b)
    ypic = fsq * np.where(sm, ypic_s, ypic_b)
    tpi0 = fsq * np.where(sm, tpi0_s, tpi0_b)
    tpic = fsq * np.where(sm, tpic_s, tpic_b)
    # NB: tpi2 uses the tpi of the branch above (average pion mass, no fsq),
    # exactly as av18op does before it redefines tpi.
    tpi2 = tpi * tpi
    ws = 1.0 / (1.0 + np.exp(np.minimum((r - rws) * aiws, 700.0)))   # 0 beyond ~140 fm, no overflow
    ws0 = 1.0 / (1.0 + np.exp(-rws * aiws))
    wsp = ws * (1.0 + aiws * np.exp(-rws * aiws) * ws0 * r)
    wsx = ws * (mu * r)
    wsx2 = wsx * (mu * r)
    dypi00 = (mpi0 / mpic) ** 2 * (mpi0 / 3.0) * cpi / mu0
    dypic0 = (mpic / 3.0) * cpi / muc
    ypi0p = ypi0 - fsq * dypi00 * ws * r / ws0
    ypicp = ypic - fsq * dypic0 * ws * r / ws0
    p11pp = -7.62701 * tpi2 + 1815.4920 * wsp + 1847.8059 * wsx2 + ypi0p
    p11np = -7.62701 * tpi2 + 1813.5315 * wsp + 1847.8059 * wsx2 - ypi0p + 2 * ypicp
    p11nn = -7.62701 * tpi2 + 1811.5710 * wsp + 1847.8059 * wsx2 + ypi0p
    pl211 = 0.06709 * tpi2 + 342.0669 * wsp - 615.2339 * wsx2
    pls21 = 0.74129 * tpi2 + 9.3418 * wsp - 376.4384 * wsx2
    p01pp = -11.27028 * tpi2 + 3346.6874 * wsp - 3 * ypi0p
    p01np = -10.66788 * tpi2 + 3126.5542 * wsp - 3 * (-ypi0p + 2 * ypicp)
    p01nn = -11.27028 * tpi2 + 3342.7664 * wsp - 3 * ypi0p
    return dict(p11=(p11pp + p11nn + p11np) / 3.0, p11nn=p11nn, pl211=pl211, pls21=pls21,
                p01=(p01pp + p01nn + p01np) / 3.0, p01nn=p01nn, p01np=p01np)


def _empot_nn_sigma(r):
    """vem(7) of empot for lpot = 1: the nn magnetic-moment s1.s2 term (MeV)."""
    r = np.asarray(r, dtype=float)
    b = 4.27
    br = b * r
    fdelta = b**3 * (1 + br + br**2 / 3) * np.exp(-br) / 16
    return -_AV_ALPHA * _AV_HC**3 * _AV_MUN**2 * fdelta / (6 * _AV_MN**2)


def av18_1s0_nn(r):
    """AV18 in the 1S0 nn channel (MeV, r in fm): p01nn + s1.s2 vem(7) with
    s1.s2 = -3. This is av18pw(1, l=0, s=0, j=0, t=1, t1z=-1, t2z=-1)."""
    return _argonne_radial(r)["p01nn"] - 3.0 * _empot_nn_sigma(r)


def av4p_triplet_t1(r):
    """AV4' triplet T = 1 (odd L), v_P = v_c + v_sigma = p11 + 2 pl211 + 4 pls21/3 (MeV)."""
    d = _argonne_radial(r)
    return d["p11"] + 2.0 * d["pl211"] + 4.0 * d["pls21"] / 3.0


class ArgonnePotential(PairPotential):
    """One Argonne channel as a potential object for the Jastrow-BCS samplers,
    in the code's units: lengths in units of length_fm fm (the drivers use
    1/kF), energies in hbar^2/(m_n length^2).

    channel: 'av18_1s0'     AV18 1S0 nn (av18_1s0_nn),
             'av4_triplet'  AV4' v_P = v_c + v_sigma (T = 1, odd L).

    Checked: av18_1s0 has a = -18.4874 fm and r_e = 2.8405 fm with
    hbar^2/m_n, against AV18's published -18.487 and 2.840. range = 0.5 fm (the
    repulsive core) sets the DMC time step (choose_tau_bcs) and the LOCV grid."""

    _CHANNELS = {"av18_1s0": av18_1s0_nn, "av4_triplet": av4p_triplet_t1}

    def __init__(self, channel, length_fm=1.0):
        if channel not in self._CHANNELS:
            raise ValueError(f"ArgonnePotential: unknown channel {channel!r} "
                             f"(use {', '.join(self._CHANNELS)})")
        self.channel, self.length_fm = channel, float(length_fm)
        self._fn = self._CHANNELS[channel]
        self.range = 0.5 / self.length_fm
        self._a = self._re = self._vp = self._Rp = None

    def V(self, r):
        return (self._fn(np.asarray(r, dtype=float) * self.length_fm)
                * self.length_fm**2 / HBAR2_OVER_MN)

    __call__ = V

    def _s_wave(self):
        if self._a is None:
            self._a, self._re = s_wave_scattering(self.V, 40.0 / self.length_fm,
                                                  0.05 / self.length_fm)
        return self._a, self._re

    def scattering_length(self):
        return self._s_wave()[0]

    def effective_range(self):
        return self._s_wave()[1]

    def pwave_scattering_volume(self):
        if self._vp is None:
            self._vp = p_wave_scattering_volume(self.V, 40.0 / self.length_fm,
                                                0.05 / self.length_fm)
        return self._vp

    def pwave_effective_range(self):
        """R of the p-wave (p_wave_effective_range). AV4' triplet:
        v = +0.2251 fm^3, R = +0.0103 fm; AV18 1S0: v = -1.669 fm^3,
        R = -0.164 fm."""
        if self._Rp is None:
            self._Rp = p_wave_effective_range(self.V, 40.0 / self.length_fm,
                                              1.0 / self.length_fm)[1]
        return self._Rp

    def pwave_phase_shift(self, q):
        """delta_1 at relative wavevector q (in 1 / length unit). Steps capped at
        0.05 fm (the adaptive integrator refines inside the core itself):
        tan delta_1 / q^3 at q = 0.01 kF reproduces -v to 3 digits."""
        return p_wave_phase_shift(self.V, q, 40.0 / self.length_fm, 1.0 / self.length_fm)

    def describe(self, kF=1.0):
        return f"Argonne {self.channel} (length unit {self.length_fm:.4g} fm)"
