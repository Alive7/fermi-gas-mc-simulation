"""The exact two-body propagator rho(r, r'; tau) / rho_0 of one pair, for the
pair-product DMC step (qmc.methods.pair_product).

For H = -lap + V(r) (reduced mass m/2), rho = sum_l (2l+1) P_l(c) rho_l(r, r') /
(4 pi r r'). PairPropagator gets rho_l from a finite-difference radial
Hamiltonian (modes within 40/tau of the ground state), subtracts the same-grid
free kernel so the discretization error cancels, sums partial waves to
convergence and tabulates the ratio on (r, r', t), t mapping x = r r' (1 - c)/(2
tau) over the window where rho_0 matters. Beyond the table (r_strong + 6
sqrt(tau)) the primitive exp(-tau (V + V')/2) is used. A hard core's
planar-wall factor 1 - exp(-(r-a)(r'-a)/tau) is divided out before tabulating,
so the table is smooth up to the wall. channel='all' is a pair of
distinguishable particles (opposite spins); 'odd' a pair of identical
fermions, the ratio of the antisymmetric kernels (odd l), leaving the free
node to the fixed-node walk.
"""

import numpy as np
from scipy.linalg import eigh_tridiagonal


PP_NEAR_TAU_V = 0.05     # r_feat: the radius beyond which tau |V| < this


def _legendre_next(l, c, P_prev, P_cur):
    """P_{l+1}(c) from P_l (P_cur) and P_{l-1} (P_prev)."""
    return ((2 * l + 1) * c * P_cur - l * P_prev) / (l + 1)


class PairPropagator:
    """rho(r, r'; tau) / rho_0(r, r'; tau) for one pair, H = -lap + V(r).

    V : callable V(r) in the code's units, or None (free, or a pure hard core).
    tau : the DMC time step.
    channel : 'all' (opposite spins, every l) or 'odd' (equal spins; ratio of
        the antisymmetric kernels, odd l).
    hard_core : radius a of an infinite wall (HS); 0 for none.
    feature : the smallest length on which V varies (sets the FD step and the
        table spacing near the origin); default V.range, else a, else sqrt(tau).
    r_strong : radius beyond which the primitive form is used (with 6 sqrt(tau)
        of margin); default where tau |V| first stays below 1e-4.

    log_ratio(r, r', c) evaluates ln(rho/rho_0) for arrays; -inf inside a hard
    core."""

    def __init__(self, V, tau, channel="all", hard_core=0.0, feature=None, r_strong=None,
                 x_max=15.0, n_t=49, l_tol=1e-10, l_max_cap=600, fd_per_feature=30,
                 table_per_feature=16, table_per_sqrt_tau=12, n_r_min=60, n_r_max=320):
        if channel not in ("all", "odd"):
            raise ValueError("PairPropagator: channel must be 'all' or 'odd'")
        self.V, self.tau, self.channel = V, float(tau), channel
        self.r_lo = float(hard_core)
        st = np.sqrt(self.tau)
        if feature is None:
            feature = getattr(V, "range", None) if V is not None else None
            feature = feature if feature else (self.r_lo if self.r_lo > 0 else st)
        self.feature = float(min(feature, st))
        self.r_strong = max(float(self._strong_radius() if r_strong is None else r_strong),
                            self.r_lo)
        # where the potential is still strong on the scale of one step (tau |V| >
        # PP_NEAR_TAU_V): the pair-product step treats pairs inside it plus
        # PP_NEAR_SQRT_TAU sqrt(tau) as near
        self.r_feat = max(self._strong_radius(PP_NEAR_TAU_V), self.r_lo)
        self.x_max = float(x_max)
        # FD grid r_lo + k h; r_lo is also a node of the free grid, so both share nodes
        h = self.feature / fd_per_feature
        if self.r_lo > 0:
            h = self.r_lo / np.ceil(self.r_lo / h)
        self.h = h
        k_lo = int(round(self.r_lo / h))
        r_tab = self.r_strong + 6.0 * st
        M = int(np.ceil((r_tab + 10.0 * st - self.r_lo) / h))
        # table nodes: sinh-spaced (dense near the core, ~sqrt(tau)/12 at r_tab),
        # snapped onto FD nodes so no eigenvector is interpolated
        span = r_tab - self.r_lo
        dxi = (st / table_per_sqrt_tau) / span
        a = (self.feature / table_per_feature) / dxi
        xi_max = np.arcsinh(span / a)
        n_r = int(np.clip(np.ceil(xi_max / dxi), n_r_min, n_r_max))
        r_want = self.r_lo + a * np.sinh(np.linspace(0.0, xi_max, n_r))
        k_nodes = np.unique(np.round((r_want - self.r_lo) / h).astype(int))
        k_nodes = k_nodes[k_nodes >= (0 if self.r_lo > 0 else 1)]
        self.r_nodes = self.r_lo + h * k_nodes
        self.r_tab = float(self.r_nodes[-1])
        rn = self.r_nodes
        Ri, Rj = np.meshgrid(rn, rn, indexing="ij")
        z = Ri * Rj / (2 * self.tau)
        gap = (Ri - Rj) ** 2 / (4 * self.tau)
        m = np.minimum(2 * z, self.x_max - gap)          # range of x = z (1 - c) kept
        valid = m > 0
        m = np.where(valid, m, 0.0)
        # D_l = (rho_l - rho_l^0) / [4 pi r r' (4 pi tau)^-3/2 exp(-(r-r')^2/4tau)]
        norm = 4 * np.pi * Ri * Rj * (4 * np.pi * self.tau) ** -1.5 * np.exp(-gap)
        wall = self.r_lo > 0
        bound = np.exp(m)                                 # largest e^x a D_l is multiplied by
        D, quiet = {}, 0
        for l in (range(1, l_max_cap + 1, 2) if channel == "odd" else range(0, l_max_cap + 1)):
            rho_i = self._radial(l, V, self.r_lo, M, h, k_nodes)
            rho_0 = self._radial(l, None, 0.0, M + k_lo, h, k_nodes + k_lo)
            # divide only inside the kept window: beyond it the Gaussian in norm
            # underflows (a soft core at small tau puts grid pairs ~40 sqrt(tau)
            # apart) and the quotient of round-off by ~0 would overflow
            Dl = np.divide(rho_i - rho_0, norm, out=np.zeros_like(norm),
                           where=valid & (norm > 0))
            if wall:
                Dl[0, :] = Dl[:, 0] = 0.0
            D[l] = Dl
            quiet = quiet + 1 if np.max(np.abs((2 * l + 1) * Dl * bound)) < l_tol else 0
            if quiet >= 3:
                break
        else:
            raise RuntimeError("PairPropagator: the partial-wave sum did not converge")
        self.l_max = max(D)
        t = np.linspace(0.0, 1.0, n_t)
        self.t_nodes = t
        x = m[:, :, None] * t[None, None, :]
        zz = z[:, :, None]
        c = np.clip(1.0 - x / zz, -1.0, 1.0)
        cs = c if channel == "all" else np.where(np.abs(c) < 1e-7, np.where(c < 0, -1e-7, 1e-7), c)
        S = np.zeros(c.shape)
        P_prev, P_cur = np.ones(c.shape), cs.copy()       # P_0, P_1
        for l in range(0, self.l_max + 1):
            if l >= 2:
                P_prev, P_cur = P_cur, _legendre_next(l - 1, cs, P_prev, P_cur)
            if l in D:
                Pl = P_prev if l == 0 else P_cur
                S += (2 * l + 1) * D[l][:, :, None] * (Pl if channel == "all" else Pl / cs)
        if channel == "all":
            ratio = 1.0 + np.exp(x) * S
        else:
            # sum over odd l of (2l+1) P_l(c) e^{-z} i_l(z) = e^{-z} sinh(z c); divided by c
            ratio = 1.0 + S / (0.5 * (np.exp(zz * (cs - 1)) - np.exp(-zz * (cs + 1))) / cs)
        if wall:
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = ratio / self._wall_factor(Ri, Rj)[:, :, None]
            ratio[0, 1:, :] = 2 * ratio[1, 1:, :] - ratio[2, 1:, :]
            ratio[1:, 0, :] = 2 * ratio[1:, 1, :] - ratio[1:, 2, :]
            ratio[0, 0, :] = 2 * ratio[1, 1, :] - ratio[2, 2, :]
        self.table = np.where(valid[:, :, None], np.maximum(ratio, 0.0), np.nan).astype(np.float32)

    def _wall_factor(self, r, rp):
        return -np.expm1(-(r - self.r_lo) * (rp - self.r_lo) / self.tau)

    def _strong_radius(self, threshold=1e-4):
        if self.V is None:
            return self.r_lo
        r = np.linspace(self.r_lo, self.r_lo + 400 * np.sqrt(self.tau), 40001)[1:]
        with np.errstate(over="ignore"):
            big = np.nonzero(self.tau * np.abs(self.V(r)) > threshold)[0]
        return r[big[-1]] if len(big) else self.r_lo

    def _radial(self, l, V, r_lo, M, h, k_nodes):
        """rho_l(r_k, r_k'; tau) at grid nodes k (r = r_lo + k h, u = 0 at k = 0, M)."""
        r = r_lo + h * np.arange(1, M)
        d = 2.0 / h ** 2 + l * (l + 1) / r ** 2
        if V is not None:
            d = d + V(r)
        e = -np.ones(M - 2) / h ** 2
        E0 = eigh_tridiagonal(d, e, eigvals_only=True, select="i", select_range=(0, 0))[0]
        w, vec = eigh_tridiagonal(d, e, select="v", select_range=(E0 - 1.0, E0 + 40.0 / self.tau))
        U = np.zeros((len(w), len(k_nodes)))
        inside = k_nodes >= 1
        U[:, inside] = vec[k_nodes[inside] - 1, :].T
        return np.einsum("n,ni,nj->ij", np.exp(-self.tau * w), U, U) / h

    def primitive_log(self, r, rp):
        if self.V is None:
            return np.zeros(np.shape(r))
        return -0.5 * self.tau * (self.V(r) + self.V(rp))

    def log_ratio(self, r, rp, c):
        r, rp, c = np.broadcast_arrays(np.asarray(r, float), np.asarray(rp, float),
                                       np.asarray(c, float))
        out = np.array(self.primitive_log(r, rp), dtype=float)
        dead = ((r <= self.r_lo) | (rp <= self.r_lo)) if self.r_lo > 0 else np.zeros(r.shape, bool)
        near = (r < self.r_tab) & (rp < self.r_tab) & ~dead
        if np.any(near):
            rr = np.maximum(r[near], self.r_nodes[0])
            pp = np.maximum(rp[near], self.r_nodes[0])
            z = rr * pp / (2 * self.tau)
            m = np.minimum(2 * z, self.x_max - (rr - pp) ** 2 / (4 * self.tau))
            x = z * (1 - np.clip(c[near], -1.0, 1.0))
            ok = (m > 0) & (x <= m * (1 + 1e-12))
            val = np.full(rr.shape, np.nan)
            if np.any(ok):
                rn, n_t = self.r_nodes, len(self.t_nodes)
                ro, po = rr[ok], pp[ok]
                i0 = np.clip(np.searchsorted(rn, ro) - 1, 0, len(rn) - 2)
                j0 = np.clip(np.searchsorted(rn, po) - 1, 0, len(rn) - 2)
                ft = np.clip(x[ok] / m[ok], 0, 1) * (n_t - 1)
                k0 = np.clip(np.floor(ft).astype(int), 0, n_t - 2)
                wi = np.clip((ro - rn[i0]) / (rn[i0 + 1] - rn[i0]), 0, 1)
                wj = np.clip((po - rn[j0]) / (rn[j0 + 1] - rn[j0]), 0, 1)
                wk = ft - k0
                T, v = self.table, 0.0
                for di, a_ in ((0, 1 - wi), (1, wi)):
                    for dj, b_ in ((0, 1 - wj), (1, wj)):
                        for dk, c_ in ((0, 1 - wk), (1, wk)):
                            v = v + a_ * b_ * c_ * T[i0 + di, j0 + dj, k0 + dk]
                if self.r_lo > 0:
                    v = v * self._wall_factor(ro, po)
                val[ok] = v
            good = np.isfinite(val)
            sub = out[near]
            with np.errstate(divide="ignore"):
                sub[good] = np.log(np.maximum(val[good], 0.0))
            out[near] = sub
        out[dead] = -np.inf
        return out


def propagator_for(potential, tau, channel, **kwargs):
    """PairPropagator for a PairPotential at tau: its hard core, and its
    feature_length as the smallest length the table resolves."""
    kwargs.setdefault("feature", potential.feature_length)
    return PairPropagator(potential, tau, channel=channel,
                          hard_core=float(getattr(potential, "hard_core", 0.0) or 0.0), **kwargs)
