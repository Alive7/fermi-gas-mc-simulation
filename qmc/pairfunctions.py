"""Radial pair correlations f(r) = exp(u(r)), the Jastrow factor of one pair
channel: the hard- and soft-sphere healing functions (s-wave, and p-wave for
identical fermions) and the LOCV solution for any potential.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import spherical_in, spherical_jn, spherical_yn


class PairFunction:
    """A Jastrow factor f(r) = exp(u(r)) of one pair channel.

    A subclass implements u_derivs(r) -> (u, u', u'') for an array of distances
    of any shape, and sets hard_core (f = 0 for r <= hard_core, where u = -inf
    and u' = u'' = 0; 0 if there is none) and cutoff (u = 0 beyond it).

    Variational parameters: params (1-D array, empty by default) and
    with_params(p), a new instance. dlog_dparams(r), the derivative of u with
    respect to each parameter, defaults to central differences of step
    fd_step; a subclass with a closed form overrides it."""

    hard_core = 0.0
    cutoff = np.inf
    fd_step = 1e-4

    def u_derivs(self, r):
        raise NotImplementedError

    def u(self, r):
        """u alone (hard-core pairs give -inf)."""
        return self.u_derivs(r)[0]

    @property
    def params(self):
        return np.zeros(0)

    def with_params(self, p):
        if len(p):
            raise NotImplementedError(f"{type(self).__name__} has no parameters to set")
        return self

    def param_bounds(self, max_radius):
        """(lo, hi) arrays bounding each parameter; max_radius is the geometry's
        largest admissible pair distance. Unbounded by default."""
        n = len(self.params)
        return np.full(n, -np.inf), np.full(n, np.inf)

    def dlog_dparams(self, r):
        """d u(r) / d p_k, shape (n_params,) + r.shape; 0 inside a hard core."""
        r = np.asarray(r, dtype=float)
        p = np.asarray(self.params, dtype=float)
        out = np.zeros((len(p),) + r.shape)
        if not len(p):
            return out
        shifted = self.__dict__.setdefault("_fd_shifted", {})
        ok = r > self.hard_core
        for k in range(len(p)):
            if k not in shifted:
                h = np.zeros_like(p)
                h[k] = self.fd_step
                shifted[k] = (self.with_params(p + h), self.with_params(p - h))
            plus, minus = shifted[k]
            out[k][ok] = (plus.u(r[ok]) - minus.u(r[ok])) / (2 * self.fd_step)
        return out


def _radial_u_from_f(f, fp, fpp):
    """(u, u', u'') of u = ln f from f and its first two derivatives."""
    up = fp / f
    return np.log(f), up, fpp / f - up * up


class HardSphereJastrow(PairFunction):
    """
    f(r) = 0                       r <= Rs
    f(r) = (b/r) sin[k(r - Rs)]    Rs < r < Rbar
    f(r) = 1                       r >= Rbar
    k solved from tan[k(Rbar-Rs)] = k*Rbar (from f(Rbar)=1, f'(Rbar)=0).
    """

    def __init__(self, Rs, Rbar):
        assert Rbar > Rs
        self.Rs, self.Rbar = Rs, Rbar
        d = Rbar - Rs
        g = lambda k: np.tan(k * d) - k * Rbar
        kmax = 0.5 * np.pi / d
        self.k = brentq(g, 1e-8 * kmax, kmax * (1 - 1e-8))
        self.b = Rbar / np.sin(self.k * d)

    # ---- PairFunction protocol ----
    @property
    def hard_core(self):
        return self.Rs

    @property
    def cutoff(self):
        return self.Rbar

    @property
    def params(self):
        return np.array([self.Rbar])

    def param_bounds(self, max_radius):
        """Rbar heals outside the sphere and inside half the smallest period."""
        return np.array([1.05 * self.Rs]), np.array([0.98 * max_radius])

    def with_params(self, p):
        return HardSphereJastrow(self.Rs, float(p[0]))

    def u_derivs(self, r):
        r = np.asarray(r, dtype=float)
        u, up, upp = np.zeros_like(r), np.zeros_like(r), np.zeros_like(r)
        inside = (r > self.Rs) & (r < self.Rbar)
        ri = r[inside]
        k, b = self.k, self.b
        x = k * (ri - self.Rs)
        s, c = np.sin(x), np.cos(x)
        f = b * s / ri
        fp = b * (k * c / ri - s / ri**2)
        fpp = b * (-k**2 * s / ri - 2 * k * c / ri**2 + 2 * s / ri**3)
        u[inside], up[inside], upp[inside] = _radial_u_from_f(f, fp, fpp)
        u[r <= self.Rs] = -np.inf
        return u, up, upp

    def u(self, r):
        r = np.asarray(r, dtype=float)
        u = np.zeros_like(r)
        inside = (r > self.Rs) & (r < self.Rbar)
        u[inside] = np.log(self.b * np.sin(self.k * (r[inside] - self.Rs)) / r[inside])
        u[r <= self.Rs] = -np.inf
        return u

    def f_and_derivs(self, r):
        Rs, Rbar, k, b = self.Rs, self.Rbar, self.k, self.b
        if r <= Rs:
            return 0.0, 0.0, 0.0
        if r >= Rbar:
            return 1.0, 0.0, 0.0
        x = k * (r - Rs)
        s, c = np.sin(x), np.cos(x)
        f = b * s / r
        fp = b * (k * c / r - s / r**2)
        fpp = b * (-k**2 * s / r - 2 * k * c / r**2 + 2 * s / r**3)
        return f, fp, fpp

    def u_and_derivs(self, r):
        f, fp, fpp = self.f_and_derivs(r)
        up = fp / f
        upp = fpp / f - up**2
        return np.log(f), up, upp

    def f_array(self, r):
        """Vectorized f(r) for an array of distances (needed for SR's O(R))."""
        Rs, Rbar, k, b = self.Rs, self.Rbar, self.k, self.b
        f = np.ones_like(r)
        inside = (r > Rs) & (r < Rbar)
        x = k * (r[inside] - Rs)
        f[inside] = b * np.sin(x) / r[inside]
        f[r <= Rs] = 1e-300  # never actually sampled (hard core), guard only
        return f


class SoftSphereJastrow(PairFunction):
    """
    s-wave two-body correlation function for the soft-sphere potential:
        f_in(r)  = C * sinh(kappa_j * r) / r,     0 < r < RS
        f_out(r) = D * sin(k_j * r + phi) / r,    RS < r < Rbar
        f(r) = 1,                                  r >= Rbar
    where k_j emerges from the healing/boundary-value problem (regularity at
    r=0, continuity of f & f' at RS, f(Rbar)=1, f'(Rbar)=0) -- NOT from any
    physical scattering energy. Validated: all 4 boundary conditions hold to
    machine precision, and this reduces EXACTLY to HardSphereJastrow's k as
    K0 -> infinity.
    """

    def __init__(self, RS, K0, Rbar):
        assert Rbar > RS
        self.RS, self.K0, self.Rbar = RS, K0, Rbar
        self.kj = self._solve_kj()
        self.kappa_j = np.sqrt((K0 / RS)**2 - self.kj**2)
        self.phi = np.arctan(self.kj * Rbar) - self.kj * Rbar
        self.D = Rbar / np.sin(self.kj * Rbar + self.phi)
        f_out_RS = self.D * np.sin(self.kj * RS + self.phi) / RS
        self.C = f_out_RS * RS / np.sinh(self.kappa_j * RS)

    def _solve_kj(self):
        RS, K0, Rbar = self.RS, self.K0, self.Rbar

        def g(kj):
            kappa_j = np.sqrt((K0 / RS)**2 - kj**2)
            coth_val = 1.0 / np.tanh(kappa_j * RS)
            arccot_arg = (kappa_j / kj) * coth_val
            lhs = np.pi/2 - np.arctan(arccot_arg)  # arccot(x) = pi/2 - arctan(x)
            rhs = np.arctan(kj * Rbar) - kj * (Rbar - RS)
            return lhs - rhs

        kj_max = (K0 / RS) * 0.999999
        kjs = np.linspace(1e-6, kj_max, 2000)
        vals = [g(kj) for kj in kjs]
        for i in range(len(kjs) - 1):
            if np.sign(vals[i]) != np.sign(vals[i+1]) and np.isfinite(vals[i]) and np.isfinite(vals[i+1]):
                return brentq(g, kjs[i], kjs[i+1])
        raise RuntimeError(f"no root found for RS={RS}, K0={K0}, Rbar={Rbar}")

    # ---- PairFunction protocol ----
    @property
    def cutoff(self):
        return self.Rbar

    @property
    def params(self):
        return np.array([self.Rbar])

    def param_bounds(self, max_radius):
        """Rbar heals outside the sphere and inside half the smallest period."""
        return np.array([1.05 * self.RS]), np.array([0.98 * max_radius])

    def with_params(self, p):
        return SoftSphereJastrow(self.RS, self.K0, float(p[0]))

    def u_derivs(self, r):
        r = np.asarray(r, dtype=float)
        u, up, upp = np.zeros_like(r), np.zeros_like(r), np.zeros_like(r)
        inner = r < self.RS
        middle = (r >= self.RS) & (r < self.Rbar)
        kap, C = self.kappa_j, self.C
        ri = r[inner]
        s, c = np.sinh(kap * ri), np.cosh(kap * ri)
        u[inner], up[inner], upp[inner] = _radial_u_from_f(
            C * s / ri, C * (kap * c / ri - s / ri**2),
            C * (kap**2 * s / ri - 2 * kap * c / ri**2 + 2 * s / ri**3))
        kj, phi, D = self.kj, self.phi, self.D
        rm = r[middle]
        sm, cm = np.sin(kj * rm + phi), np.cos(kj * rm + phi)
        u[middle], up[middle], upp[middle] = _radial_u_from_f(
            D * sm / rm, D * (kj * cm / rm - sm / rm**2),
            D * (-kj**2 * sm / rm - 2 * kj * cm / rm**2 + 2 * sm / rm**3))
        return u, up, upp

    def u(self, r):
        return np.log(self.f_array(np.asarray(r, dtype=float)))

    def f_and_derivs(self, r):
        RS, Rbar = self.RS, self.Rbar
        if r <= 0:
            return 0.0, 0.0, 0.0
        if r < RS:
            kap, C = self.kappa_j, self.C
            s, c = np.sinh(kap * r), np.cosh(kap * r)
            f = C * s / r
            fp = C * (kap * c / r - s / r**2)
            fpp = C * (kap**2 * s / r - 2 * kap * c / r**2 + 2 * s / r**3)
            return f, fp, fpp
        elif r < Rbar:
            k, phi, D = self.kj, self.phi, self.D
            s, c = np.sin(k * r + phi), np.cos(k * r + phi)
            f = D * s / r
            fp = D * (k * c / r - s / r**2)
            fpp = D * (-k**2 * s / r - 2 * k * c / r**2 + 2 * s / r**3)
            return f, fp, fpp
        else:
            return 1.0, 0.0, 0.0

    def u_and_derivs(self, r):
        f, fp, fpp = self.f_and_derivs(r)
        up = fp / f
        upp = fpp / f - up**2
        return np.log(f), up, upp

    def f_array(self, r):
        """Vectorized f(r) for an array of distances (needed for SR's O(R))."""
        RS, Rbar = self.RS, self.Rbar
        f = np.ones_like(r)
        inner = r < RS
        middle = (r >= RS) & (r < Rbar)
        f[inner] = self.C * np.sinh(self.kappa_j * r[inner]) / r[inner]
        f[middle] = self.D * np.sin(self.kj * r[middle] + self.phi) / r[middle]
        return f


def _i1_over_x(x):
    """g = i1(x)/x with g' and g'' (from g'' + (4/x) g' - g = 0): the interior
    of a p-wave soft sphere, by series near the origin."""
    x = np.asarray(x, dtype=float)
    small = x < 1e-4
    xs = np.where(small, 1.0, x)
    x2 = x * x
    g = np.where(small, 1 / 3 + x2 / 30 + x2 * x2 / 840, spherical_in(1, xs) / xs)
    h = np.where(small, 1 / 15 + x2 / 210, spherical_in(2, xs) / xs**2)      # g'/x
    return g, h * x, g - 4 * h


class PWaveSphereJastrow(PairFunction):
    """
    p-wave healing function of a hard (K0 None) or soft sphere, for pairs of
    identical fermions. Near coincidence their determinant is odd in the
    relative coordinate, psi ~ (r.a) f(r), so f obeys the l = 1 equation

        -f'' - (4/r) f' + v(r) f = k^2 f   (r < Rbar),   f(Rbar) = 1, f'(Rbar) = 0,

    f = 1 beyond, k the lowest such value: f = R_1(r)/r, R_1 = C i_1(kappa r)
    inside a soft sphere (kappa^2 = K0^2/Rs^2 - k^2 > 0: the trial f = 1 bounds
    k^2 by V0 (Rs/Rbar)^5), j_1(kr) - t y_1(kr) outside, vanishing at a hard
    core. A pair whose
    determinant is linear in r then has E_L = k^2 exactly. Against the s-wave
    forms: no contact divergence, and the interaction energy is shared by all
    pairs within Rbar (k^2 -> 45 v / Rbar^5) instead of carried by rare close
    ones, so the variational energy falls, not rises, as Rbar grows toward the
    spacing. As Rbar -> infinity, f -> 1 - 3v/r^3. Nodeless, so it cannot move a
    fixed-node energy.
    """

    def __init__(self, Rs, K0, Rbar):
        if not Rbar > Rs:
            raise ValueError(f"PWaveSphereJastrow: Rbar={Rbar} must exceed Rs={Rs}")
        self.Rs, self.Rbar = float(Rs), float(Rbar)
        self.K0 = None if K0 is None else float(K0)
        self.V0 = None if K0 is None else (self.K0 / self.Rs) ** 2
        # the mismatch starts positive (the zero-energy solution rises too fast
        # at Rbar); its first zero is the nodeless solution
        k_hi = 4.4934 / (self.Rbar - self.Rs)
        ks = np.geomspace(1e-9 * k_hi, k_hi, 4000)        # k^2 ~ 45 v / Rbar^5 can be tiny
        h = self._mismatch(ks)
        i = np.flatnonzero((h[:-1] > 0) & (h[1:] <= 0))
        if not len(i):
            raise RuntimeError(f"PWaveSphereJastrow: no healing solution for Rs={Rs}, "
                               f"K0={K0}, Rbar={Rbar}")
        self.k = brentq(self._mismatch, ks[i[0]], ks[i[0] + 1], xtol=1e-15, rtol=1e-14)
        self.t = float(self._t(np.array([self.k]))[0])
        self.norm = self._R(self.Rbar)[0] / self.Rbar
        if self.V0 is not None:
            self.kappa = np.sqrt(self.V0 - self.k**2)
            g_Rs = _i1_over_x(self.kappa * self.Rs)[0]
            self.c_in = self._R(self.Rs)[0] / (self.norm * self.Rs * g_Rs)

    def _t(self, k):
        """Exterior coefficient: R_1 = j1(kr) - t y1(kr), matched at Rs."""
        x = k * self.Rs
        j, y = spherical_jn(1, x), spherical_yn(1, x)
        if self.V0 is None:
            return j / y
        # interior log-derivative R_1'/R_1 at Rs; k stays below sqrt(V0)
        kap = np.sqrt(np.maximum(self.V0 - k**2, 1e-300))
        xi = np.maximum(kap * self.Rs, 1e-8)
        L = kap * spherical_in(1, xi, derivative=True) / spherical_in(1, xi)
        jp, yp = spherical_jn(1, x, derivative=True), spherical_yn(1, x, derivative=True)
        return (k * jp - L * j) / (k * yp - L * y)

    def _mismatch(self, k):
        k = np.atleast_1d(np.asarray(k, dtype=float))
        t, x = self._t(k), k * self.Rbar
        R = spherical_jn(1, x) - t * spherical_yn(1, x)
        Rp = k * (spherical_jn(1, x, derivative=True) - t * spherical_yn(1, x, derivative=True))
        out = self.Rbar * Rp / R - 1.0
        return out if out.size > 1 else float(out[0])

    def _R(self, r):
        """R_1 and R_1' outside the sphere."""
        x = self.k * r
        return (spherical_jn(1, x) - self.t * spherical_yn(1, x),
                self.k * (spherical_jn(1, x, derivative=True)
                          - self.t * spherical_yn(1, x, derivative=True)))

    # ---- PairFunction protocol ----
    @property
    def hard_core(self):
        return self.Rs if self.K0 is None else 0.0

    @property
    def cutoff(self):
        return self.Rbar

    @property
    def params(self):
        return np.array([self.Rbar])

    def param_bounds(self, max_radius):
        """Rbar heals outside the sphere and inside half the smallest period."""
        return np.array([1.05 * self.Rs]), np.array([0.98 * max_radius])

    def with_params(self, p):
        return PWaveSphereJastrow(self.Rs, self.K0, float(p[0]))

    def u_derivs(self, r):
        r = np.asarray(r, dtype=float)
        u, up, upp = np.zeros_like(r), np.zeros_like(r), np.zeros_like(r)
        out = (r > self.Rs) & (r < self.Rbar)
        ro = r[out]
        R, Rp = self._R(ro)
        Rpp = -2 * Rp / ro + (2 / ro**2 - self.k**2) * R
        n = self.norm
        u[out], up[out], upp[out] = _radial_u_from_f(
            R / (n * ro), (Rp / ro - R / ro**2) / n, (Rpp / ro - 2 * Rp / ro**2 + 2 * R / ro**3) / n)
        if self.V0 is None:
            u[r <= self.Rs] = -np.inf
        else:
            inn = r <= self.Rs
            q, c = self.kappa, self.c_in
            g, gp, gpp = _i1_over_x(q * r[inn])
            u[inn], up[inn], upp[inn] = _radial_u_from_f(c * g, c * q * gp, c * q * q * gpp)
        return u, up, upp

    def u(self, r):
        return self.u_derivs(r)[0]


class QuinticHermiteTable:
    """C^2 piecewise-quintic interpolant on a uniform grid, built from the exact
    value, first and second derivative at each node. Its own first and second
    derivatives are what the local energy uses, so E_L is exact for the
    tabulated function and the trial wavefunction has no kink anywhere a
    delta function could hide."""

    def __init__(self, x0, h, y, yp, ypp):
        self.x0, self.h = float(x0), float(h)
        self.n = len(y) - 1
        y0, y1 = y[:-1], y[1:]
        d0, d1 = h * yp[:-1], h * yp[1:]
        s0, s1 = h * h * ypp[:-1], h * h * ypp[1:]
        c = np.empty((self.n, 6))
        c[:, 0] = y0
        c[:, 1] = d0
        c[:, 2] = 0.5 * s0
        c[:, 3] = -10 * y0 - 6 * d0 - 1.5 * s0 + 0.5 * s1 - 4 * d1 + 10 * y1
        c[:, 4] = 15 * y0 + 8 * d0 + 1.5 * s0 - s1 + 7 * d1 - 15 * y1
        c[:, 5] = -6 * y0 - 3 * d0 - 0.5 * s0 + 0.5 * s1 - 3 * d1 + 6 * y1
        self.c = c

    def __call__(self, x):
        """(y, y', y'') at x (any shape), by Horner on each interval."""
        t = (np.asarray(x, dtype=float) - self.x0) / self.h
        k = np.clip(np.floor(t).astype(np.int64), 0, self.n - 1)
        t = t - k
        c = self.c[k]
        p, dp, ddp = c[..., 5], 5 * c[..., 5], 20 * c[..., 5]
        for m in (4, 3, 2):
            p = p * t + c[..., m]
            dp = dp * t + m * c[..., m]
            ddp = ddp * t + m * (m - 1) * c[..., m]
        p = p * t + c[..., 1]
        dp = dp * t + c[..., 1]
        p = p * t + c[..., 0]
        return p, dp / self.h, ddp / self.h**2


class LOCVJastrow(PairFunction):
    """Lowest-order constrained-variational pair correlation (Pandharipande &
    Bethe, PRC 7, 1312 (1973); [C04]; [GC10] Eq. 28), hbar = m = 1:

        -f'' - (2/r) f' + v(r) f = lambda f    for r < d,    f = 1 for r >= d,

    regular at the origin, with f(d) = 1, f'(d) = 0 and lambda the LOWEST such
    eigenvalue, so f is nodeless. -(hbar^2/m) laplacian is the relative kinetic
    energy of a pair, so an isolated pair inside d has E_L = lambda exactly.

    For an attractive v, lambda < 0 and f heals DOWN onto 1 from a maximum at
    the origin, a shape the sphere Jastrows cannot take (their real healing
    momentum forces a maximum wherever f' = 0).

    The healing distance d is fixed the LOCV way by from_locv_normalization
    [C04]: one partner on average inside d; the LOCV energy per particle is
    then E_FG + lambda/2. Being nodeless, f cannot move the fixed-node energy.

    lambda is bracketed by the Rayleigh quotient (min v <= lambda <= <v>). The
    solution is tabulated with exact f, f', f'' and evaluated by quintic
    Hermite interpolation, C^2 and consistent with its own derivatives.

    Interface matches the other Jastrows: Rbar (= d), Rs (= 0, no hard core),
    f_and_derivs, u_and_derivs, f_array, plus deriv_arrays, which
    _jastrow_deriv_arrays dispatches to.
    """

    def __init__(self, potential, d, n_grid=3000):
        self.potential = potential
        self.Rbar = self.d = float(d)
        self.Rs = 0.0
        scale = getattr(potential, "range", d / 50)
        self._scale = min(scale, d / 10)
        self.lam = self._solve_lambda()
        r = np.linspace(0.0, self.d, n_grid + 1)
        U = self._shoot(self.lam, dense=True).sol(r)
        u, up = U[0], U[1]
        V = np.asarray(potential(r), dtype=float)
        f, fp, fpp = np.empty_like(r), np.empty_like(r), np.empty_like(r)
        f[1:] = u[1:] / r[1:]
        fp[1:] = (up[1:] - f[1:]) / r[1:]
        fpp[1:] = (V[1:] - self.lam) * f[1:] - 2.0 * fp[1:] / r[1:]
        f[0], fp[0] = up[0], 0.0
        # f'' = (v - lambda) f / 3 at the origin, and the 2f'/r form above
        # cancels badly near it, so use the limit for the first few nodes
        near = r < 1e-3 * self._scale
        fpp[near] = (V[near] - self.lam) * f[near] / 3.0
        fpp[0] = (V[0] - self.lam) * f[0] / 3.0
        norm = f[-1]
        f, fp, fpp = f / norm, fp / norm, fpp / norm
        fp[-1] = 0.0
        if np.any(f <= 0):
            raise RuntimeError(f"LOCVJastrow: solution has a node for d={d} (lambda={self.lam})")
        self.table = QuinticHermiteTable(0.0, self.d / n_grid, f, fp, fpp)

    def _shoot(self, lam, dense=False):
        # PERFORMANCE: solve_ivp calls V one scalar r at a time. For the Argonne
        # potentials (~40 us a call) building the Jastrows takes 1-2 min per
        # run; a scalar fast path or a spline of V for the shooting would fix it.
        V = self.potential
        return solve_ivp(lambda r, y: [y[1], (V(r) - lam) * y[0]], (0.0, self.d), [0.0, 1.0],
                         method="DOP853", rtol=1e-12, atol=1e-14,
                         max_step=min(0.05 * self._scale, self.d / 50), dense_output=dense)

    def _healing_mismatch(self, lam):
        s = self._shoot(lam)
        return self.d * s.y[1, -1] - s.y[0, -1]

    def _solve_lambda(self):
        rg = np.linspace(0.0, self.d, 401)[1:]
        Vs = np.asarray(self.potential(rg), dtype=float)
        lo = min(Vs.min(), 0.0) - 1.0 / self.d**2
        hi = np.sum(Vs * rg**2) / np.sum(rg**2) + 0.5 / self.d**2
        if self._healing_mismatch(lo) <= 0:
            raise RuntimeError("LOCVJastrow: lower bracket failed")
        g_hi = self._healing_mismatch(hi)
        while g_hi > 0:
            hi += 1.0 / self.d**2
            g_hi = self._healing_mismatch(hi)
        return brentq(self._healing_mismatch, lo, hi, xtol=1e-14, rtol=1e-14)

    @classmethod
    def from_locv_normalization(cls, potential, n_partner, d_max, n_grid=3000):
        """LOCV healing distance: n_partner * int_0^d f^2 4 pi r^2 dr = 1 [C04],
        n_partner the density of the particles a given one pairs with (one
        species, N_up/L^3, for the opposite-spin channel). d_max is the largest
        admissible d (below L/2 so f heals before the minimum image switches);
        raises if the root lies beyond it."""
        def mismatch(d):
            J = cls(potential, d, n_grid=600)
            r = np.linspace(0.0, d, 2001)
            return n_partner * np.trapezoid(4 * np.pi * r**2 * J.f_array(r) ** 2, r) - 1.0, J
        d_lo = min(0.5 * (3.0 / (4.0 * np.pi * n_partner)) ** (1 / 3), 0.5 * d_max)
        # a deep well makes f >> 1, and with it the partner count inside d_lo
        while mismatch(d_lo)[0] > 0:
            d_lo *= 0.5
        if mismatch(d_max)[0] < 0:
            raise ValueError(f"LOCVJastrow: the LOCV healing distance exceeds d_max={d_max:.4g}; "
                             f"the box is too small for this density/potential.")
        d = brentq(lambda x: mismatch(x)[0], d_lo, d_max, xtol=1e-7)
        return cls(potential, d, n_grid=n_grid)

    # ---- PairFunction protocol (no parameters: d is set by the LOCV condition) ----
    @property
    def cutoff(self):
        return self.d

    def u_derivs(self, r):
        return _radial_u_from_f(*self.f_derivs_array(r))

    def u(self, r):
        return np.log(self.f_array(r))

    def f_derivs_array(self, r):
        r = np.asarray(r, dtype=float)
        f, fp, fpp = self.table(np.minimum(r, self.d))
        out = r >= self.d
        return np.where(out, 1.0, f), np.where(out, 0.0, fp), np.where(out, 0.0, fpp)

    def f_array(self, r):
        return self.f_derivs_array(r)[0]

    def deriv_arrays(self, r, f):
        """u' and u'' (u = ln f), the vectorized form _jastrow_deriv_arrays uses."""
        _, fp, fpp = self.f_derivs_array(r)
        up = fp / f
        return up, fpp / f - up * up

    def f_and_derivs(self, r):
        f, fp, fpp = self.f_derivs_array(np.array([r]))
        return float(f[0]), float(fp[0]), float(fpp[0])

    def u_and_derivs(self, r):
        f, fp, fpp = self.f_and_derivs(r)
        up = fp / f
        return np.log(f), up, fpp / f - up**2

    def locv_energy_shift(self):
        """lambda/2, the LOCV interaction energy per particle when d comes from
        from_locv_normalization ([C04]: E_LOCV = E_FG + lambda/2)."""
        return 0.5 * self.lam
