"""Trial wavefunctions: Psi_T = A(R) exp(U(R)).

A is the antisymmetric part, which carries the nodes (a Slater product, a BCS
determinant, ...); U = sum over channels and pairs of u(r) is the Jastrow
factor. Every evaluation is batched over the leading axis of R[w, i, a].

States. evaluate(system, R) returns a State with, per walker, sign, the log of
|Psi| (or |A|, U), and per particle the gradient of the log (grad) and lap A / A
(lap) or lap U. Single-particle moves go through propose(state, R, i, r_new),
which returns the ratio and an opaque move, and accept(state, move, mask),
which updates the chains in mask; after accepted moves the per-particle
derivatives in a state are stale, and the caller re-evaluates where it needs
them. Exchanges of two particles' positions (exchange operators, qmc.observables)
go through exchange_ratios(..., w, i, j), one triple (walker, particle,
particle) per entry.
"""

from types import SimpleNamespace

import numpy as np

from qmc.system import channel_key


class State(SimpleNamespace):
    """An evaluation's arrays, by name."""


# ---- Antisymmetric parts --------------------------------------------------------

class Antisymmetric:
    """The part of Psi_T that changes sign under exchange.

    A subclass implements evaluate, propose and accept (see the module
    docstring) and supports(composition). Parameters: params, with_params(p)
    and log_derivatives(system, state, R) -> (W, n_params), d ln|A| / dp. A part
    may also adjust a parameter vector before use (canonical, clip) and cap
    relative steps of nonlinear ones (param_caps, index -> cap), which SR
    honours."""

    def supports(self, composition):
        return True

    def evaluate(self, system, R):
        raise NotImplementedError

    def propose(self, system, state, R, i, r_new):
        raise NotImplementedError

    def accept(self, state, move, mask):
        raise NotImplementedError

    @property
    def params(self):
        return np.zeros(0)

    def with_params(self, p):
        if len(p):
            raise NotImplementedError(f"{type(self).__name__} has no parameters to set")
        return self

    def log_derivatives(self, system, state, R):
        return np.zeros((R.shape[0], 0))

    def canonical(self, p):
        return np.asarray(p, dtype=float)

    def clip(self, p):
        return np.asarray(p, dtype=float)

    def param_caps(self):
        return {}

    def kinetic(self, system):
        """The noninteracting kinetic energy T0 this part describes, where it
        has one (None otherwise)."""
        return None

    def start(self, system, rng):
        """A starting configuration (N, d) suited to this part, or None for the
        sampler's default (the geometry's lattice)."""
        return None

    def exchange_ratios(self, system, state, R, w, i, j):
        """A(R with r_i <-> r_j)/A(R) for each triple (w[k], i[k], j[k]); state is
        this part's evaluation at R. -1 for two particles of one species; else by
        re-evaluating A at the exchanged configurations (a part with a low-rank
        update overrides this)."""
        w, i, j = (np.asarray(x, dtype=int) for x in (w, i, j))
        out = -np.ones(len(w))
        x = np.flatnonzero(system.composition.species[i] != system.composition.species[j])
        if len(x):
            k = np.arange(len(x))
            Rx = R[w[x]].copy()
            Rx[k, i[x]], Rx[k, j[x]] = R[w[x], j[x]], R[w[x], i[x]]
            new = self.evaluate(system, Rx)
            out[x] = new.sign * state.sign[w[x]] * np.exp(new.logabs - state.logabs[w[x]])
        return out


def _sherman_morrison_row(inv, row, col_index, ratio):
    """Inverse after replacing row col_index of the matrix (rows: particles) by
    `row`: inv (W, n_orb, n_part), row (W, n_orb), ratio (W,) = row . inv[:, :, i]."""
    tmp = np.einsum("wj,wjk->wk", row, inv)
    col = inv[:, :, col_index]
    new = inv - col[:, :, None] * (tmp / ratio[:, None])[:, None, :]
    new[:, :, col_index] = col / ratio[:, None]
    return new


def _slogdet_inv(M):
    sign, logdet = np.linalg.slogdet(M)
    return sign, logdet, np.linalg.inv(M)


class SlaterProduct(Antisymmetric):
    """prod_s det[phi^s_j(r_i)]: one determinant per species, from that species'
    OrbitalSet (None for a species with no particles). Any composition whose
    counts match the orbital sets."""

    def __init__(self, orbitals):
        self.orbitals = tuple(orbitals)

    def supports(self, composition):
        return len(self.orbitals) == composition.n_species and all(
            (o.n if o is not None else 0) == n for o, n in zip(self.orbitals, composition.counts))

    def kinetic(self, system):
        m = system.composition.masses
        return sum(o.kinetic(m[s]) for s, o in enumerate(self.orbitals) if o is not None)

    def evaluate(self, system, R):
        comp = system.composition
        W, N, d = R.shape
        sign, logabs = np.ones(W), np.zeros(W)
        grad, lap = np.zeros((W, N, d)), np.zeros((W, N))
        inv = [None] * comp.n_species
        for s, orb in enumerate(self.orbitals):
            if orb is None or comp.counts[s] == 0:
                continue
            sl = comp.slices[s]
            Phi, gPhi, lPhi = orb.values_derivs(R[:, sl, :])
            sg, ld, Pinv = _slogdet_inv(Phi)
            sign, logabs, inv[s] = sign * sg, logabs + ld, Pinv
            grad[:, sl] = np.einsum("wijd,wji->wid", gPhi, Pinv)
            lap[:, sl] = np.einsum("wij,wji->wi", lPhi, Pinv)
        return State(sign=sign, logabs=logabs, grad=grad, lap=lap, inv=inv)

    def propose(self, system, state, R, i, r_new):
        comp = system.composition
        s = comp.species[i]
        li = i - comp.slices[s].start
        row = self.orbitals[s].values(r_new)
        ratio = np.einsum("wj,wj->w", row, state.inv[s][:, :, li])
        return ratio, (s, li, row, ratio)

    def accept(self, state, move, mask):
        s, li, row, ratio = move
        if not np.any(mask):
            return
        inv = state.inv[s]
        inv[mask] = _sherman_morrison_row(inv[mask], row[mask], li, ratio[mask])
        state.sign[mask] *= np.sign(ratio[mask])
        state.logabs[mask] += np.log(np.abs(ratio[mask]))


class BCSDeterminant(Antisymmetric):
    """det[phi(r_i - r_j')] over up particles i (rows) and down particles j'
    (columns) of two species of equal count, phi a pairing function
    (qmc.pairing.BCSPairingFunction). Moving an up particle replaces a row of
    M, moving a down particle a column."""

    def __init__(self, pairing, species=(0, 1)):
        self.pairing = pairing
        self.species = tuple(species)

    def supports(self, composition):
        u, dn = self.species
        return composition.n_species == 2 and composition.counts[u] == composition.counts[dn]

    @property
    def params(self):
        return self.pairing.params

    def with_params(self, p):
        return BCSDeterminant(self.pairing.with_params(p), self.species)

    def canonical(self, p):
        return self.pairing.canonical_params(p)

    def clip(self, p):
        return self.pairing.clip_params(p)

    def param_caps(self):
        return self.pairing.nonlinear_param_caps()

    def start(self, system, rng):
        """Each down particle a short offset from an up partner on the
        geometry's lattice: the gas starts paired."""
        comp, geo = system.composition, system.geometry
        u, dn = self.species
        up = geo.lattice(comp.counts[u], rng)
        spacing = (geo.volume / comp.counts[u]) ** (1.0 / geo.dim)
        R = np.empty((comp.N, geo.dim))
        R[comp.slices[u]] = up
        R[comp.slices[dn]] = geo.wrap(up + spacing * (0.15 + rng.uniform(-0.1, 0.1, up.shape)))
        return R

    def _geometry(self, system, R):
        u, dn = self.species
        su, sd = system.composition.slices[u], system.composition.slices[dn]
        dr = system.geometry.min_image(R[:, su, None, :] - R[:, None, sd, :])
        return su, sd, dr, np.sqrt(np.einsum("wija,wija->wij", dr, dr))

    def evaluate(self, system, R):
        W, N, dim = R.shape
        su, sd, dr, d = self._geometry(system, R)
        Fu, Fd = self.pairing.features(R[:, su]), self.pairing.features(R[:, sd])
        M, G, Lap = self.pairing.pair_values_derivs(Fu, Fd, dr, d)
        sign, logabs, Minv = _slogdet_inv(M)
        grad, lap = np.zeros((W, N, dim)), np.zeros((W, N))
        grad[:, su] = np.einsum("wijd,wji->wid", G, Minv)
        lap[:, su] = np.einsum("wij,wji->wi", Lap, Minv)
        grad[:, sd] = -np.einsum("wijd,wji->wjd", G, Minv)
        lap[:, sd] = np.einsum("wij,wji->wj", Lap, Minv)
        return State(sign=sign, logabs=logabs, grad=grad, lap=lap, inv=Minv,
                     Fu=[np.array(x) for x in Fu], Fd=[np.array(x) for x in Fd], d=d)

    def propose(self, system, state, R, i, r_new):
        comp = system.composition
        u, dn = self.species
        s = comp.species[i]
        F_new = self.pairing.features(r_new[:, None, :])
        if s == u:
            li = i - comp.slices[u].start
            other = R[:, comp.slices[dn]]
            F_other = state.Fd
        else:
            li = i - comp.slices[dn].start
            other = R[:, comp.slices[u]]
            F_other = state.Fu
        dr = system.geometry.min_image(r_new[:, None, :] - other)
        dist = np.sqrt(np.einsum("wja,wja->wj", dr, dr))
        vec = self.pairing.pair_values(F_new, F_other, dist[:, None, :])[:, 0, :]
        if s == u:      # new row li of M: ratio = vec . Minv[:, li]
            ratio = np.einsum("wj,wj->w", vec, state.inv[:, :, li])
        else:           # new column li of M: ratio = Minv[li, :] . vec
            ratio = np.einsum("wi,wi->w", state.inv[:, li, :], vec)
        return ratio, (s == u, li, vec, ratio, F_new, dist)

    def accept(self, state, move, mask):
        is_up, li, vec, ratio, F_new, dist = move
        if not np.any(mask):
            return
        Minv = state.inv
        if is_up:
            Minv[mask] = _sherman_morrison_row(Minv[mask], vec[mask], li, ratio[mask])
            for a in range(2):
                state.Fu[a][mask, li] = F_new[a][mask, 0]
            state.d[mask, li, :] = dist[mask]
        else:
            # column replacement: the transpose of a row replacement
            MT = np.swapaxes(Minv[mask], -1, -2)
            Minv[mask] = np.swapaxes(_sherman_morrison_row(MT, vec[mask], li, ratio[mask]),
                                     -1, -2)
            for a in range(2):
                state.Fd[a][mask, li] = F_new[a][mask, 0]
            state.d[mask, :, li] = dist[mask]
        state.sign[mask] *= np.sign(ratio[mask])
        state.logabs[mask] += np.log(np.abs(ratio[mask]))

    def log_derivatives(self, system, state, R):
        return self.pairing.log_derivatives(state.inv, state.Fu, state.Fd, state.d)

    def exchange_ratios(self, system, state, R, w, i, j):
        """Rank-2 update: exchanging up a with down b replaces row a of M by
        phi(r_b - r_k') and column b by phi(r_l - r_a), M_ab unchanged (phi is
        even), so the ratio is det(1 + M^-1 [e_a, v] [u, e_b]^T)."""
        comp = system.composition
        u_s, d_s = self.species
        su, sd = comp.slices[u_s], comp.slices[d_s]
        w, i, j = (np.asarray(x, dtype=int) for x in (w, i, j))
        out = -np.ones(len(w))
        cross = comp.species[i] != comp.species[j]
        if not np.any(cross):
            return out
        x = np.flatnonzero(cross)
        w = w[x]
        up_first = comp.species[i[x]] == u_s
        a = np.where(up_first, i[x], j[x]) - su.start        # the up particle, local
        b = np.where(up_first, j[x], i[x]) - sd.start        # the down one
        geo, pr = system.geometry, self.pairing
        Fu = [F[w] for F in state.Fu]                         # (P, n, K)
        Fd = [F[w] for F in state.Fd]
        k = np.arange(len(w))
        ra, rb = R[w, su][k, a], R[w, sd][k, b]              # (P, d)

        def dist(r, others):
            dr = geo.min_image(r[:, None, :] - others)
            return np.sqrt(np.einsum("pna,pna->pn", dr, dr))

        def row(F, idx):                                      # one particle's features
            return [f[k, idx][:, None, :] for f in F]

        new_row = pr.pair_values(row(Fd, b), Fd, dist(rb, R[w, sd])[:, None, :])[:, 0]
        old_row = pr.pair_values(row(Fu, a), Fd, state.d[w, a][:, None, :])[:, 0]
        new_col = pr.pair_values(Fu, row(Fu, a), dist(ra, R[w, su])[:, :, None])[:, :, 0]
        old_col = pr.pair_values(Fu, row(Fd, b), state.d[w, :, b][:, :, None])[:, :, 0]
        u, v = new_row - old_row, new_col - old_col
        u[k, b] = 0.0
        v[k, a] = 0.0
        Minv = state.inv[w]                                   # (P, down, up)
        Mv = np.einsum("pbl,pl->pb", Minv, v)
        out[x] = ((1.0 + np.einsum("pb,pb->p", u, Minv[k, :, a])) * (1.0 + Mv[k, b])
                  - np.einsum("pb,pb->p", u, Mv) * Minv[k, b, a])
        return out


# ---- The Jastrow factor ---------------------------------------------------------

class Jastrow:
    """exp(sum over channels, sum over the channel's pairs of u(r)).

    factors: channel -> PairFunction (channels as (s, t) or s for equal
    species). Parameters belong to factor objects: one object given for
    several channels (up-up and down-down, say) is one parameter set shared by
    them. The parameters are the distinct factors' in order of first channel."""

    def __init__(self, factors=None):
        self.factors = {channel_key(ch): f for ch, f in (factors or {}).items() if f is not None}
        self._order = sorted(self.factors)
        owners, seen = [], {}
        for ch in self._order:
            f = self.factors[ch]
            if id(f) not in seen:
                seen[id(f)] = len(owners)
                owners.append((f, []))
            owners[seen[id(f)]][1].append(ch)
        self._owners = owners           # [(factor, its channels)]

    def hard_core(self, ch):
        f = self.factors.get(channel_key(ch))
        return float(f.hard_core) if f is not None else 0.0

    def evaluate(self, system, R):
        """State with U (W,), grad (W, N, d) and lap (W, N) of U, the distances
        of every channel's pairs (pair_r), and valid (no pair in a hard core)."""
        comp = system.composition
        W, N, dim = R.shape
        U, valid = np.zeros(W), np.ones(W, dtype=bool)
        grad, lap = np.zeros((W, N, dim)), np.zeros((W, N))
        pair_r = {}
        for ch in self._order:
            f = self.factors[ch]
            s, t = ch
            dr, r = system.pair_geometry(R, ch)
            pair_r[ch] = r
            u, up, upp = f.u_derivs(r)
            hit = np.isneginf(u)
            valid &= ~np.any(hit, axis=-1)
            U = U + np.sum(np.where(hit, 0.0, u), axis=-1)
            rs = np.where(r > 0, r, 1.0)
            g = (up / rs)[..., None] * dr                    # u'(r) rhat per pair
            lt = upp + (dim - 1) * up / rs                   # radial Laplacian per pair
            i, j = comp.pair_indices[ch]
            if s == t:
                n, a = comp.counts[s], comp.slices[s].start
                gm = np.zeros((W, n, n, dim))
                lm = np.zeros((W, n, n))
                gm[:, i - a, j - a], gm[:, j - a, i - a] = g, -g
                lm[:, i - a, j - a] = lm[:, j - a, i - a] = lt
                grad[:, comp.slices[s]] += gm.sum(axis=2)
                lap[:, comp.slices[s]] += lm.sum(axis=2)
            else:
                ns, nt = comp.counts[s], comp.counts[t]
                g = g.reshape(W, ns, nt, dim)
                lt = lt.reshape(W, ns, nt)
                grad[:, comp.slices[s]] += g.sum(axis=2)
                grad[:, comp.slices[t]] -= g.sum(axis=1)
                lap[:, comp.slices[s]] += lt.sum(axis=2)
                lap[:, comp.slices[t]] += lt.sum(axis=1)
        U = np.where(valid, U, -np.inf)
        return State(U=U, grad=grad, lap=lap, pair_r=pair_r, valid=valid)

    def delta(self, system, R, i, r_new):
        """U(R with r_i -> r_new) - U(R) per walker, -inf where the move puts a
        pair inside a hard core."""
        s = system.composition.species[i]
        dU = np.zeros(R.shape[0])
        for ch in self._order:
            if s not in ch:
                continue
            idx = system.others(i, ch[1] if ch[0] == s else ch[0])
            if not len(idx):
                continue
            # old and new positions of i in one pass: (2, W, n_others, d)
            d = system.geometry.min_image(np.stack((R[:, i], r_new))[:, :, None, :]
                                          - R[:, idx, :])
            u_old, u_new = self.factors[ch].u(np.sqrt(np.add.reduce(d * d, axis=-1)))
            hit = np.isneginf(u_new)
            dU = dU + np.where(np.any(hit, axis=-1), -np.inf,
                               np.sum(np.where(hit, 0.0, u_new), axis=-1) - np.sum(u_old, axis=-1))
        return dU

    def exchange_delta(self, system, R, w, i, j):
        """U(R with r_i <-> r_j) - U(R) for each triple (w[k], i[k], j[k]); -inf
        where the exchange puts a pair inside a hard core. Zero within a species;
        across species, every third particle's pairs with i and j change channel."""
        comp, geo = system.composition, system.geometry
        w, i, j = (np.asarray(x, dtype=int) for x in (w, i, j))
        out = np.zeros(len(w))
        si, sj = comp.species[i], comp.species[j]
        for a, b in {(int(x), int(y)) for x, y in zip(si, sj) if x != y}:
            sel = np.flatnonzero((si == a) & (sj == b))
            ww, ii, jj = w[sel], i[sel], j[sel]
            ri, rj = R[ww, ii], R[ww, jj]
            dU, blocked = np.zeros(len(sel)), np.zeros(len(sel), dtype=bool)
            for t in range(comp.n_species):
                idx = np.arange(comp.slices[t].start, comp.slices[t].stop)
                if not len(idx):
                    continue
                keep = (idx[None, :] != ii[:, None]) & (idx[None, :] != jj[:, None])
                others = R[ww][:, idx]
                d_i = np.linalg.norm(geo.min_image(ri[:, None, :] - others), axis=-1)
                d_j = np.linalg.norm(geo.min_image(rj[:, None, :] - others), axis=-1)
                # i moves to r_j (its channel with t), j to r_i (its own channel)
                for s_, d_old, d_new in ((a, d_i, d_j), (b, d_j, d_i)):
                    f = self.factors.get(channel_key((s_, t)))
                    if f is None:
                        continue
                    u_new, u_old = np.zeros(keep.shape), np.zeros(keep.shape)
                    u_new[keep], u_old[keep] = f.u(d_new[keep]), f.u(d_old[keep])
                    hit = np.isneginf(u_new)
                    blocked |= np.any(hit, axis=-1)
                    dU += np.sum(np.where(hit, 0.0, u_new), axis=-1) - np.sum(u_old, axis=-1)
            out[sel] = np.where(blocked, -np.inf, dU)
        return out

    @property
    def params(self):
        ps = [np.asarray(f.params, dtype=float) for f, _ in self._owners]
        return np.concatenate(ps) if ps else np.zeros(0)

    def _owner_slices(self):
        out, k = [], 0
        for f, chs in self._owners:
            n = len(f.params)
            out.append((f, chs, slice(k, k + n)))
            k += n
        return out

    def param_slices(self):
        """channel -> slice of its factor's parameters (shared channels share it)."""
        return {ch: sl for _, chs, sl in self._owner_slices() for ch in chs}

    def with_params(self, p):
        p = np.asarray(p, dtype=float)
        factors = {}
        for f, chs, sl in self._owner_slices():
            g = f.with_params(p[sl]) if sl.stop > sl.start else f
            factors.update({ch: g for ch in chs})
        return Jastrow(factors)

    def clip(self, p, system):
        """p clipped into every factor's param_bounds for this geometry."""
        p = np.array(p, dtype=float)
        for f, _, sl in self._owner_slices():
            if sl.stop > sl.start:
                lo, hi = f.param_bounds(system.geometry.max_radius)
                p[sl] = np.clip(p[sl], lo, hi)
        return p

    def log_derivatives(self, system, state):
        """d U / d p_k per walker, (W, n_params), from the state's pair distances;
        a shared factor's column sums over its channels."""
        W = state.U.shape[0]
        cols = []
        for f, chs, sl in self._owner_slices():
            if sl.stop > sl.start:
                cols.append(sum(np.sum(f.dlog_dparams(state.pair_r[ch]), axis=-1).T
                                for ch in chs))
        return np.concatenate(cols, axis=1) if cols else np.zeros((W, 0))


# ---- The trial wavefunction -----------------------------------------------------

class Trial:
    """Psi_T = A exp(U): an Antisymmetric part and a Jastrow.

    Its parameters are the antisymmetric part's followed by the Jastrow's.
    evaluate gives the State methods use: sign, logpsi, grad (= grad ln|Psi|),
    the factors' pieces (gA, lA, gU, lU: grad ln|A|, lap A/A, grad U, lap U),
    pair_r and valid."""

    def __init__(self, antisymmetric, jastrow=None):
        self.antisymmetric = antisymmetric
        self.jastrow = jastrow if jastrow is not None else Jastrow()

    def check(self, system):
        """Raise unless this trial fits the system: the composition is one the
        antisymmetric part supports, and Psi_T vanishes inside every hard core
        of the Hamiltonian."""
        if not self.antisymmetric.supports(system.composition):
            raise ValueError(f"{type(self.antisymmetric).__name__} does not support "
                             f"{system.composition}")
        for ch in system.potentials:
            if system.hard_core(ch) > self.jastrow.hard_core(ch) + 1e-12:
                raise ValueError(f"channel {ch} has a hard core of {system.hard_core(ch):g} "
                                 f"but the trial's factor vanishes only inside "
                                 f"{self.jastrow.hard_core(ch):g}")
        R_max = system.geometry.max_radius
        for ch, f in self.jastrow.factors.items():
            if f.cutoff > R_max * (1 + 1e-12):
                raise ValueError(f"channel {ch}'s pair function extends to {f.cutoff:g}, "
                                 f"past the geometry's largest pair distance {R_max:g}")
        return self

    def kinetic(self, system):
        return self.antisymmetric.kinetic(system)

    def start(self, system, rng):
        """A starting configuration (N, d): the antisymmetric part's, else the
        geometry's jittered lattice with particles assigned to points at random."""
        R = self.antisymmetric.start(system, rng)
        if R is None:
            N = system.N
            R = system.geometry.lattice(N, rng)[rng.permutation(N)]
        return R

    def evaluate(self, system, R):
        A = self.antisymmetric.evaluate(system, R)
        J = self.jastrow.evaluate(system, R)
        valid = J.valid & (A.sign != 0)
        return State(sign=A.sign, logpsi=np.where(valid, A.logabs + J.U, -np.inf),
                     grad=A.grad + J.grad, gA=A.grad, lA=A.lap, gU=J.grad, lU=J.lap,
                     pair_r=J.pair_r, valid=valid, A=A, J=J)

    def propose(self, system, state, R, i, r_new):
        """(ratio Psi(R')/Psi(R) per walker, move) for moving particle i of every
        walker to r_new (W, d); the ratio is 0 where R' is inside a hard core."""
        dU = self.jastrow.delta(system, R, i, r_new)
        rA, move = self.antisymmetric.propose(system, state.A, R, i, r_new)
        hit = np.isneginf(dU)
        with np.errstate(over="ignore"):
            ratio = np.where(hit, 0.0, rA * np.exp(np.where(hit, 0.0, dU)))
        return ratio, (move, dU)

    def accept(self, state, move, mask):
        """Update the state's antisymmetric part and log|Psi| for the chains in
        mask; the caller moves the particle in R."""
        move_A, dU = move
        old = state.A.logabs.copy()
        self.antisymmetric.accept(state.A, move_A, mask)
        dU = np.where(mask, dU, 0.0)
        state.J.U = state.J.U + dU
        state.sign = state.A.sign
        state.logpsi = state.logpsi + (state.A.logabs - old) + dU

    def exchange_ratios(self, system, R, w, i, j, state=None):
        """Psi_T(R with r_i <-> r_j)/Psi_T(R), sign included, for each triple
        (w[k], i[k], j[k]); state: the evaluation at R, if the caller has it."""
        state = self.evaluate(system, R) if state is None else state
        rA = self.antisymmetric.exchange_ratios(system, state.A, R, w, i, j)
        dU = self.jastrow.exchange_delta(system, R, w, i, j)
        return np.where(np.isneginf(dU), 0.0, rA * np.exp(np.where(np.isneginf(dU), 0.0, dU)))

    @property
    def params(self):
        return np.concatenate([self.antisymmetric.params, self.jastrow.params])

    @property
    def n_antisymmetric_params(self):
        return len(self.antisymmetric.params)

    def with_params(self, p):
        p = np.asarray(p, dtype=float)
        n = self.n_antisymmetric_params
        return Trial(self.antisymmetric.with_params(p[:n]), self.jastrow.with_params(p[n:]))

    def canonical(self, p):
        p = np.array(p, dtype=float)
        n = self.n_antisymmetric_params
        p[:n] = self.antisymmetric.canonical(p[:n])
        return p

    def clip(self, p, system):
        p = np.array(p, dtype=float)
        n = self.n_antisymmetric_params
        p[:n] = self.antisymmetric.clip(p[:n])
        p[n:] = self.jastrow.clip(p[n:], system)
        return p

    def param_caps(self):
        """index -> cap on the relative step of that parameter."""
        return dict(self.antisymmetric.param_caps())

    def param_groups(self):
        """'antisymmetric' and each Jastrow channel -> indices of its parameters
        in the joint vector, for optimizing a subset."""
        n = self.n_antisymmetric_params
        out = {"antisymmetric": np.arange(n)}
        for ch, sl in self.jastrow.param_slices().items():
            out[ch] = np.arange(n + sl.start, n + sl.stop)
        return out

    def log_derivatives(self, system, state, R):
        """O_k = d ln|Psi| / d p_k per walker, (W, n_params)."""
        return np.concatenate([self.antisymmetric.log_derivatives(system, state.A, R),
                               self.jastrow.log_derivatives(system, state.J)], axis=1)


def local_energy(system, state, R):
    """E_L = sum_i -(1/2 m_i) lap_i Psi / Psi + V(R) per walker, from a full
    evaluation. lap Psi/Psi = lap A/A + 2 grad ln A . grad U + |grad U|^2 + lap U."""
    t = (state.lA + 2.0 * np.einsum("wia,wia->wi", state.gA, state.gU)
         + np.einsum("wia,wia->wi", state.gU, state.gU) + state.lU)
    kinetic = -np.sum(system.kinetic_prefactor() * t, axis=-1)
    return kinetic + system.potential_energy(R, state.pair_r)
