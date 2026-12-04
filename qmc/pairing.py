"""Pairing functions phi(r_up - r_down), the two-body orbitals of a BCS
determinant: Carlson's short-range beta_tilde plus plane waves by shell.
"""

import numpy as np
from itertools import product


# ---- Carlson's short-range pairing function beta_tilde [C03 Eqs. 11-12] ----
#
#     beta(r) = [1 + gamma b r][1 - exp(-c b r)] exp(-b r) / (c b r),
#     beta_tilde(r) = beta(r) + beta(2 r_c - r) - 2 beta(r_c)   (r <= r_c), 0 beyond,
#
# with r_c = L/2 in the cubic box. c = 10 throughout [C04]. gamma is fixed by
# beta_tilde'(0) = 0, i.e. beta'(0) = beta'(2 r_c), which is gamma = 1 + c/2 = 6
# as L -> infinity [C04] and is solved exactly here at finite L. beta_tilde and
# its slope vanish at r_c, so phi is C^1 there; its curvature jumps, which only
# makes E_L discontinuous, not singular. b is a variational parameter. [C04]
# Table I quotes b in units of 1/r0 (4 pi r0^3 n/3 = 1): 0.44/r0 at unitarity
# for A = 14, i.e. b ~ 0.23 kF.


_CARLSON_C = 10.0
_CARLSON_SERIES_X = 0.05


def _carlson_H(x):
    """H(x) = (1 - exp(-x))/x and its first two derivatives, by series below
    _CARLSON_SERIES_X where the closed forms cancel catastrophically."""
    x = np.asarray(x, dtype=float)
    H, H1, H2 = np.empty_like(x), np.empty_like(x), np.empty_like(x)
    sm = np.abs(x) < _CARLSON_SERIES_X
    xs = x[sm]
    H[sm] = 1 - xs / 2 + xs**2 / 6 - xs**3 / 24 + xs**4 / 120 - xs**5 / 720 + xs**6 / 5040
    H1[sm] = -1 / 2 + xs / 3 - xs**2 / 8 + xs**3 / 30 - xs**4 / 144 + xs**5 / 840
    H2[sm] = 1 / 3 - xs / 4 + xs**2 / 10 - xs**3 / 36 + xs**4 / 168
    xl = x[~sm]
    e, om = np.exp(-xl), -np.expm1(-xl)
    H[~sm] = om / xl
    H1[~sm] = e / xl - om / xl**2
    H2[~sm] = -e / xl - 2 * e / xl**2 + 2 * om / xl**3
    return H, H1, H2


def _carlson_g_value(s, c, gamma):
    """g(s) alone, cheaply: H(x) = -expm1(-x)/x has no cancellation at small x,
    so the value needs neither the series nor _carlson_H's derivatives."""
    x = c * np.asarray(s, dtype=float)
    xs = np.where(x > 0, x, 1.0)
    H = np.where(x > 0, -np.expm1(-xs) / xs, 1.0)
    return (1 + gamma * s) * H * np.exp(-s)


def _carlson_g(s, c, gamma):
    """g(s) = (1 + gamma s) H(c s) exp(-s), so beta(r) = g(b r), and g', g''."""
    H, H1, H2 = _carlson_H(c * s)
    h, h1, h2 = H, c * H1, c * c * H2
    E = np.exp(-s)
    P = 1 + gamma * s
    return (P * h * E,
            E * (gamma * h + P * (h1 - h)),
            E * (P * (h2 - 2 * h1 + h) + 2 * gamma * (h1 - h)))


def carlson_gamma(b, r_cut, c=_CARLSON_C):
    """gamma making beta_tilde'(0) = 0 exactly: g'(s) = A(s) + gamma B(s) is
    linear in gamma, so gamma = (A(2 b r_c) - A(0)) / (B(0) - B(2 b r_c))."""
    def AB(s):
        H, H1, _ = _carlson_H(np.array([c * s]))
        h, h1, E = H[0], c * H1[0], np.exp(-s)
        return E * (h1 - h), E * (h + s * h1 - s * h)
    A0, B0 = AB(0.0)
    A1, B1 = AB(2.0 * b * r_cut)
    return (A1 - A0) / (B0 - B1)


def carlson_beta_tilde(r, b, r_cut, c=_CARLSON_C, gamma=None, g_cut=None, derivs=True):
    """(beta_tilde, beta_tilde', beta_tilde'') at distances r [C03 Eqs. 11-12],
    or beta_tilde alone with derivs=False. gamma and g_cut = beta(r_cut) depend
    only on (b, r_cut, c); callers that evaluate often pass them precomputed."""
    if gamma is None:
        gamma = carlson_gamma(b, r_cut, c)
    r = np.asarray(r, dtype=float)
    if not derivs:
        gc = _carlson_g_value(b * r_cut, c, gamma) if g_cut is None else g_cut
        ri = np.minimum(r, r_cut)
        val = (_carlson_g_value(b * ri, c, gamma) + _carlson_g_value(b * (2 * r_cut - ri), c, gamma)
               - 2 * gc)
        return np.where(r < r_cut, val, 0.0)
    out = [np.zeros_like(r) for _ in range(3)]
    inside = r < r_cut
    ri = r[inside]
    g, g1, g2 = _carlson_g(b * ri, c, gamma)
    gf, gf1, gf2 = _carlson_g(b * (2 * r_cut - ri), c, gamma)
    gc = _carlson_g(np.array([b * r_cut]), c, gamma)[0][0] if g_cut is None else g_cut
    out[0][inside] = g + gf - 2 * gc
    out[1][inside] = b * (g1 - gf1)
    out[2][inside] = b * b * (g2 + gf2)
    return out[0], out[1], out[2]


def pairing_shells(box, n_shells, rtol=1e-9):
    """The first n_shells shells of degenerate |k|^2 for PBC momenta
    k = 2 pi n / box in any rectangular box (box a scalar side or the three
    periods; the quasi-2D box is (L, L, Lz)), with ONE representative per +/-k
    pair (k = 0 once): a shell is symmetric under k -> -k, so its sum of
    exp(i k.r) is the real sum over representatives of mult * cos(k.r),
    mult = 2 (1 for k = 0).

    Returns (kvecs (K,3), shell (K,), mult (K,), shell_k2 (n_shells,)). For a
    cube this is exactly pairing_shells_cubic. The search range grows until
    the first n_shells values stop changing, so no shell is missed."""
    box = np.broadcast_to(np.asarray(box, dtype=float), (3,))
    if np.allclose(box, box[0]):
        kv, sh, mult, I = pairing_shells_cubic(float(box[0]), n_shells)
        return kv, sh, mult, (2 * np.pi / box[0]) ** 2 * I.astype(float)
    nmax = np.full(3, 2)
    prev = None
    while True:
        rngs = [range(-int(m), int(m) + 1) for m in nmax]
        n = np.array(list(product(*rngs)), dtype=float)
        k = 2 * np.pi * n / box
        k2 = np.sum(k * k, axis=1)
        vals = []
        for v in np.sort(np.unique(np.round(k2 / k2[k2 > 0].min(), 9))):
            if not vals or abs(v - vals[-1]) > rtol * max(v, 1.0):
                vals.append(v)
            if len(vals) == n_shells:
                break
        if len(vals) == n_shells and vals == prev:
            break
        prev = vals
        nmax = nmax + 2
    unit = k2[k2 > 0].min()
    order = np.lexsort((n[:, 2], n[:, 1], n[:, 0], k2))
    reps, shell, seen = [], [], set()
    for idx in order:
        v = tuple(int(x) for x in n[idx])
        lab = [j for j, val in enumerate(vals) if abs(k2[idx] / unit - val) <= rtol * max(val, 1.0)]
        if not lab or tuple(-x for x in v) in seen:
            continue
        seen.add(v)
        reps.append(v)
        shell.append(lab[0])
    reps = np.array(reps, dtype=float)
    mult = np.where(np.all(reps == 0, axis=1), 1.0, 2.0)
    return 2 * np.pi * reps / box, np.array(shell), mult, unit * np.array(vals)


def pairing_shells_cubic(L, n_shells):
    """The first n_shells nonempty shells I = |n|^2 of the cubic PBC lattice,
    k = 2 pi n / L, with ONE representative per +/-k pair (k = 0 once): since a
    shell is symmetric under k -> -k, its sum of exp(i k.r) is the real
    sum over representatives of mult * cos(k.r), mult = 2 (1 for k = 0).

    Returns (kvecs (K,3), shell (K,) shell index of each, mult (K,),
    shell_I (n_shells,) the |n|^2 values). |n|^2 = 7, 15, 23, ... are not sums
    of three squares and are skipped, as are all other empty shells. Any other
    rectangular box: pairing_shells."""
    I_vals, I = [], 0
    while len(I_vals) < n_shells:
        m = int(np.sqrt(I)) + 1
        if any(nx * nx + ny * ny + nz * nz == I
               for nx in range(m) for ny in range(m) for nz in range(m)):
            I_vals.append(I)
        I += 1
    nmax = int(np.ceil(np.sqrt(I_vals[-1])))
    rng = range(-nmax, nmax + 1)
    reps, shell, seen = [], [], set()
    for v in sorted(product(rng, rng, rng), key=lambda v: (v[0]**2 + v[1]**2 + v[2]**2, v)):
        m2 = v[0]**2 + v[1]**2 + v[2]**2
        if m2 not in I_vals or tuple(-x for x in v) in seen:
            continue
        seen.add(v)
        reps.append(v)
        shell.append(I_vals.index(m2))
    reps = np.array(reps, dtype=float)
    mult = np.where(np.all(reps == 0, axis=1), 1.0, 2.0)
    return 2 * np.pi / L * reps, np.array(shell), mult, np.array(I_vals)


class BCSPairingFunction:
    """Carlson's pairing function [C03 Eq. 10, GC10 Eq. 27],

        phi(r) = beta_amp * beta_tilde(|r|) + sum_k w_k cos(k.r),
        w_k = mult_k * alpha_{shell(k)},

    over the representatives of pairing_shells_cubic (or any k set with the same
    layout: the quasi-2D geometry can pass its own). beta_amp multiplies
    Carlson's beta_tilde, whose own normalization is beta(0) = 1, so beta_amp = 1
    with alpha_I free is [C03]'s parametrization and beta_amp = 0 drops the
    short-range part.

    The plane-wave part never evaluates a cosine per PAIR: with
    C_ik = cos(k.r_i), S_ik = sin(k.r_i), cos(k.(r_i - r_j)) = C_ik C_jk + S_ik S_jk,
    so the N_up x N_down matrix and its gradient and Laplacian are matrix
    products over per-particle features.

    params = [alpha_0 .. alpha_{n-1}, beta_amp, b]. The scale of phi is a pure
    gauge -- det[c phi] = c^N_up det[phi] -- which canonical_params fixes
    (max |alpha| = 1, phi(0) > 0), so that trajectories of params can be
    averaged.
    """

    def __init__(self, kvecs, shell, mult, alphas, beta_amp, b, r_cut, c=_CARLSON_C):
        self.kvecs, self.shell, self.mult = kvecs, np.asarray(shell), np.asarray(mult, float)
        self.alphas = np.asarray(alphas, dtype=float)
        self.beta_amp, self.b, self.r_cut, self.c = float(beta_amp), float(b), float(r_cut), float(c)
        self.n_shells = len(self.alphas)
        self.k2 = np.sum(kvecs**2, axis=1)
        self.w = self.alphas[self.shell] * self.mult
        self.gamma = carlson_gamma(self.b, self.r_cut, self.c)
        self._g_cut = _carlson_g(np.array([self.b * self.r_cut]), self.c, self.gamma)[0][0]
        self._shell_weight = np.bincount(self.shell, weights=self.mult, minlength=self.n_shells)

    # ---- parameters ----
    @property
    def params(self):
        return np.concatenate([self.alphas, [self.beta_amp, self.b]])

    def with_params(self, p):
        p = np.asarray(p, dtype=float)
        n = self.n_shells
        return BCSPairingFunction(self.kvecs, self.shell, self.mult, p[:n], p[n], p[n + 1],
                                  self.r_cut, self.c)

    def phi0(self, p=None):
        """phi at r = 0, for the sign gauge."""
        p = self.params if p is None else np.asarray(p, float)
        n = self.n_shells
        bt0 = carlson_beta_tilde(np.array([0.0]), p[n + 1], self.r_cut, self.c)[0][0]
        return p[n] * bt0 + np.sum(self._shell_weight * p[:n])

    def canonical_params(self, p):
        """Fix the gauge: scale the linear parameters (alphas, beta_amp) to
        max|alpha| = 1, sign chosen so phi(0) > 0. Changes Psi_T by a constant."""
        p = np.array(p, dtype=float)
        n = self.n_shells
        m = np.max(np.abs(p[:n]))
        if m > 0:
            p[:n + 1] /= m
        if self.phi0(p) < 0:
            p[:n + 1] *= -1
        return p

    def clip_params(self, p):
        p = np.array(p, dtype=float)
        p[self.n_shells + 1] = np.clip(p[self.n_shells + 1], 1e-3 / self.r_cut, 50.0 / self.r_cut)
        return p

    def nonlinear_param_caps(self):
        """Per-step caps on the RELATIVE change of nonlinear parameters, for SR.
        While beta_amp is small, b barely changes |Psi| and SR's natural-gradient
        step in it is huge: measured at N_up = 7, unitarity, one uncapped step
        took b from 0.42 to the 5/r_c clip."""
        return {self.n_shells + 1: 0.15}

    # ---- evaluation ----
    def features(self, R):
        KR = np.atleast_2d(R) @ self.kvecs.T
        return np.cos(KR), np.sin(KR)

    def beta_tilde(self, d, derivs=True):
        return carlson_beta_tilde(d, self.b, self.r_cut, self.c, self.gamma, self._g_cut,
                                  derivs=derivs)

    def matrix(self, Cu, Su, Cd, Sd, d):
        """phi(r_i - r_j') for features of the up (rows) and down (columns)
        particles and their minimum-image distances d (rows x columns)."""
        M = (Cu * self.w) @ Cd.T + (Su * self.w) @ Sd.T
        if self.beta_amp != 0.0:
            M = M + self.beta_amp * self.beta_tilde(d, derivs=False)
        return M

    def matrix_and_derivs(self, Cu, Su, Cd, Sd, dr, d):
        """(M, G, Lap): phi, grad_{r_i} phi (rows x cols x 3) and its Laplacian at
        every pair, dr the minimum-image r_i - r_j'. The gradient with respect to
        the DOWN particle is -G and the Laplacian is the same."""
        w = self.w
        M = (Cu * w) @ Cd.T + (Su * w) @ Sd.T
        G = np.empty(M.shape + (3,))
        for a in range(3):
            wk = w * self.kvecs[:, a]
            G[..., a] = (Cu * wk) @ Sd.T - (Su * wk) @ Cd.T
        wk2 = w * self.k2
        Lap = -((Cu * wk2) @ Cd.T + (Su * wk2) @ Sd.T)
        if self.beta_amp != 0.0:
            B, B1, B2 = self.beta_tilde(d)
            ds = np.where(d > 0, d, 1.0)
            M = M + self.beta_amp * B
            G = G + (self.beta_amp * B1 / ds)[..., None] * dr
            # beta_tilde'(0) = 0, so 2 beta'/r -> 2 beta''(0) at contact
            Lap = Lap + self.beta_amp * np.where(d > 0, B2 + 2 * B1 / ds, 3 * B2)
        return M, G, Lap

    def log_derivs(self, Minv, Cu, Su, Cd, Sd, d, h_rel=1e-5):
        """O_p = d ln|det M| / dp = tr(M^-1 dM/dp) for every parameter. The alphas
        and beta_amp are linear (exact traces); b by a central difference."""
        X, Y = Minv @ Cu, Minv @ Su
        per_k = np.sum(Cd * X + Sd * Y, axis=0) * self.mult
        O_alpha = np.bincount(self.shell, weights=per_k, minlength=self.n_shells)
        MT = Minv.T
        O_beta = np.sum(MT * self.beta_tilde(d, derivs=False))
        if self.beta_amp != 0.0:
            hb = h_rel * self.b
            Bp = carlson_beta_tilde(d, self.b + hb, self.r_cut, self.c, derivs=False)
            Bm = carlson_beta_tilde(d, self.b - hb, self.r_cut, self.c, derivs=False)
            O_b = self.beta_amp * np.sum(MT * (Bp - Bm)) / (2 * hb)
        else:
            O_b = 0.0
        return np.concatenate([O_alpha, [O_beta, O_b]])

    # ---- batched evaluation (any leading axes), for the qmc engine ----
    @property
    def dim(self):
        return self.kvecs.shape[1]

    def _shell_onehot(self):
        onehot = np.zeros((len(self.shell), self.n_shells))
        onehot[np.arange(len(self.shell)), self.shell] = 1.0
        return onehot

    def pair_values(self, Fi, Fj, d):
        """phi(r_i - r_j) for the features Fi = features(R_i), (..., n, K) each, of
        the rows, Fj of the columns, and their distances d (..., n, m)."""
        (Ci, Si), (Cj, Sj) = Fi, Fj
        w = self.w
        M = (Ci * w) @ np.swapaxes(Cj, -1, -2) + (Si * w) @ np.swapaxes(Sj, -1, -2)
        if self.beta_amp != 0.0:
            M = M + self.beta_amp * self.beta_tilde(d, derivs=False)
        return M

    def pair_values_derivs(self, Fi, Fj, dr, d):
        """(M, G, Lap): phi(r_i - r_j), its gradient in r_i (..., n, m, dim) and
        Laplacian, dr the minimum-image r_i - r_j. The gradient in r_j is -G."""
        (Ci, Si), (Cj, Sj) = Fi, Fj
        CjT, SjT = np.swapaxes(Cj, -1, -2), np.swapaxes(Sj, -1, -2)
        w = self.w
        M = (Ci * w) @ CjT + (Si * w) @ SjT
        G = np.empty(M.shape + (self.dim,))
        for a in range(self.dim):
            wk = w * self.kvecs[:, a]
            G[..., a] = (Ci * wk) @ SjT - (Si * wk) @ CjT
        wk2 = w * self.k2
        Lap = -((Ci * wk2) @ CjT + (Si * wk2) @ SjT)
        if self.beta_amp != 0.0:
            B, B1, B2 = self.beta_tilde(d)
            ds = np.where(d > 0, d, 1.0)
            M = M + self.beta_amp * B
            G = G + (self.beta_amp * B1 / ds)[..., None] * dr
            # beta_tilde'(0) = 0, so (dim - 1) beta'/r -> (dim - 1) beta''(0) at contact
            Lap = Lap + self.beta_amp * np.where(d > 0, B2 + (self.dim - 1) * B1 / ds,
                                                 self.dim * B2)
        return M, G, Lap

    def log_derivatives(self, Minv, Fu, Fd, d, h_rel=1e-5):
        """O_p = d ln|det M| / dp = tr(M^-1 dM/dp), (..., n_params), with Minv
        (..., m, n) the inverse of M = pair_values(Fu, Fd, d) (..., n, m). The
        alphas and beta_amp are linear (exact traces); b by a central difference."""
        (Cu, Su), (Cd, Sd) = Fu, Fd
        X, Y = Minv @ Cu, Minv @ Su
        per_k = np.sum(Cd * X + Sd * Y, axis=-2) * self.mult
        O_alpha = per_k @ self._shell_onehot()
        MT = np.swapaxes(Minv, -1, -2)
        O_beta = np.sum(MT * self.beta_tilde(d, derivs=False), axis=(-2, -1))
        if self.beta_amp != 0.0:
            hb = h_rel * self.b
            Bp = carlson_beta_tilde(d, self.b + hb, self.r_cut, self.c, derivs=False)
            Bm = carlson_beta_tilde(d, self.b - hb, self.r_cut, self.c, derivs=False)
            O_b = self.beta_amp * np.sum(MT * (Bp - Bm), axis=(-2, -1)) / (2 * hb)
        else:
            O_b = np.zeros_like(O_beta)
        return np.concatenate([O_alpha, O_beta[..., None], O_b[..., None]], axis=-1)
