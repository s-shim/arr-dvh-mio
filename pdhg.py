"""Batched PDHG oracle for F(y) of the dose-volume MIO (QIHD paper eq. 1-5).

For a fixed binary y, F(y) = min_{x>=0}  sum_t [ (Dt x - Tmax)_+ + (Tmin - Dt x)_+ ]
                        s.t. Do x <= u(y),   u_i = UD (strict) or M (spared).
The slacks s, s' are eliminated (they are determined by x), so the problem is
min_{x>=0} g(Kx) with K = [Dt; Do] and g separable with closed-form proximal maps.

PDHG (Chambolle-Pock) on the Ruiz-scaled matrix, run for B candidate y's at once:
  x+ = max(0, x - tau K^T y)
  y+ = w - sigma * prox_{g/sigma}(w / sigma),   w = y + sigma K (2 x+ - x)
Every iterate is made feasible by scaling x down (dose is linear in x, so this keeps
every OAR bound and only adds target under-dose), so each candidate's reported value
is a true feasible objective, i.e. an upper bound on F(y).

Everything is dense float32: cuBLAS GEMM on the GPU, (m x n) @ (n x B).
"""
import time
import numpy as np
import jax
import jax.numpy as jnp
from functools import partial


def ruiz(K, iters=10):
    r = np.ones(K.shape[0]); c = np.ones(K.shape[1]); A = K.copy()
    for _ in range(iters):
        rmax, cmax = np.abs(A).max(1), np.abs(A).max(0)
        rr = np.where(rmax > 0, 1.0 / np.sqrt(np.where(rmax > 0, rmax, 1.0)), 1.0)   # empty rows/cols: leave unscaled
        cc = np.where(cmax > 0, 1.0 / np.sqrt(np.where(cmax > 0, cmax, 1.0)), 1.0)
        A = A * rr[:, None] * cc[None, :]
        r *= rr; c *= cc
    return A, r, c


class PDHGOracle:
    def __init__(self, P, dtype=jnp.float32, seed=0):
        self.P = P
        Dt = P.Dt.toarray()
        Dos = [o["D"].toarray() for o in P.oars]
        K = np.vstack([Dt] + Dos)
        self.nt = Dt.shape[0]
        self.no = [d.shape[0] for d in Dos]
        self.m, self.n = K.shape
        Ks, r, c = ruiz(K)
        # spectral norm by power iteration
        v = np.random.default_rng(seed).standard_normal(self.n)
        for _ in range(100):
            v = Ks.T @ (Ks @ v); v /= np.linalg.norm(v)
        self.norm = float(np.sqrt(np.linalg.norm(Ks.T @ (Ks @ v))))
        self.dtype = dtype
        self.K = jnp.asarray(Ks, dtype); self.r = jnp.asarray(r, dtype); self.c = jnp.asarray(c, dtype)
        self.Kraw_t = jnp.asarray(Dt, dtype); self.Kraw_o = jnp.asarray(np.vstack(Dos), dtype)
        self.n_solves = 0

    def bounds(self, spare_batch):
        """spare_batch: list (len B) of lists of bool masks -> (m_o, B) upper bounds."""
        P = self.P
        cols = []
        for spare in spare_batch:
            cols.append(np.concatenate([np.where(s, P.M, o["UD"]) for o, s in zip(P.oars, spare)]))
        return np.stack(cols, 1)

    # ------------------------------------------------------------------
    @partial(jax.jit, static_argnums=(0, 7))
    def _iterate(self, x, y, U, tau, sigma, rU, iters):
        K, r = self.K, self.r
        nt = self.nt
        Tmin, Tmax = self.P.Tmin, self.P.Tmax
        rt = r[:nt, None]

        def prox_g(v, lam):
            # target rows: r * prox_{(lam/r^2) h}(v / r), h = (z-Tmax)_+ + (Tmin-z)_+
            vt = v[:nt] / rt; mu = lam / rt ** 2
            pt = jnp.where(vt > Tmax + mu, vt - mu,
                 jnp.where(vt >= Tmax, Tmax,
                 jnp.where(vt >= Tmin, vt,
                 jnp.where(vt >= Tmin - mu, Tmin, vt + mu))))
            po = jnp.minimum(v[nt:], rU)           # OAR rows: v <= r*u
            return jnp.concatenate([pt * rt, po], 0)

        def body(_, carry):
            x, y, xs, ys = carry
            xn = jnp.maximum(0.0, x - tau * (K.T @ y))
            w = y + sigma * (K @ (2 * xn - x))
            yn = w - sigma * prox_g(w / sigma, 1.0 / sigma)
            return xn, yn, xs + xn, ys + yn

        z = jnp.zeros_like
        x, y, xs, ys = jax.lax.fori_loop(0, iters, body, (x, y, z(x), z(y)))
        return x, y, xs / iters, ys / iters

    @partial(jax.jit, static_argnums=(0,))
    def _evaluate(self, xs, U):
        """xs: scaled primal (n,B). Returns feasible objective after scaling repair, and x."""
        x = self.c[:, None] * xs
        do = self.Kraw_o @ x
        ratio = jnp.where(do > U, U / jnp.maximum(do, 1e-12), 1.0)
        alpha = jnp.minimum(1.0, ratio.min(0))
        x = x * alpha[None, :]
        dt = self.Kraw_t @ x
        obj = (jnp.maximum(dt - self.P.Tmax, 0) + jnp.maximum(self.P.Tmin - dt, 0)).sum(0)
        return obj, x, alpha

    def solve_batch(self, spare_batch, iters=4000, restart=400, omega=None, x0=None, y0=None):
        """Returns objs (B,), x (n,B) original units, oar_duals (m_o,B), info."""
        U = jnp.asarray(self.bounds(spare_batch), self.dtype)
        B = U.shape[1]
        rU = self.r[self.nt:, None] * U
        x = jnp.zeros((self.n, B), self.dtype) if x0 is None else x0
        y = jnp.zeros((self.m, B), self.dtype) if y0 is None else y0
        eta = 0.95 / self.norm
        om = 16.0 if omega is None else omega
        best_obj = jnp.full((B,), jnp.inf); best_x = None
        t0 = time.time()
        x_prev, y_prev = x, y
        for k in range(0, iters, restart):
            tau, sigma = eta / om, eta * om
            x, y, xa, ya = self._iterate(x, y, U, tau, sigma, rU, restart)
            # restart to the average iterate, adapt primal weight (PDLP-style, shared across batch)
            x, y = xa, ya
            dx = float(jnp.linalg.norm(x - x_prev)); dy = float(jnp.linalg.norm(y - y_prev))
            if omega is None and dx > 1e-10 and dy > 1e-10:
                om = float(np.exp(0.5 * np.log(dy / dx) + 0.5 * np.log(om)))
            x_prev, y_prev = x, y
            obj, xo, _ = self._evaluate(x, U)
            better = obj < best_obj
            best_x = xo if best_x is None else jnp.where(better[None, :], xo, best_x)
            best_obj = jnp.minimum(obj, best_obj)
        best_obj.block_until_ready()
        duals = (self.r[self.nt:, None] * y[self.nt:])     # OAR duals in original units
        self.n_solves += B
        return np.asarray(best_obj, np.float64), np.asarray(best_x, np.float64), np.asarray(duals), \
            dict(time=time.time() - t0, omega=om, x=x, y=y)
