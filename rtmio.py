"""Dose-volume MIO (QIHD paper eq. 1-5) with an LP oracle F(y), ART and ARR heuristics.

y is represented per OAR as a boolean "spare" mask (y_i = 1 -> voxel may exceed UD up to M).
Every y with |spare_o| <= k_o is feasible because target constraints are soft and x = 0 meets
all OAR bounds, so F(y) is always finite.
"""
import time
import numpy as np
import scipy.sparse as sp
import highspy

INF = highspy.kHighsInf


class Problem:
    def __init__(self, mode, Tmin, Tmax, oars, M):
        """oars: list of (name, UD, UV) with name in {'c','r'}."""
        self.Dt = sp.load_npz(f"P_{mode}_t.npz").tocsr()
        self.mats = {"c": sp.load_npz(f"P_{mode}_c.npz").tocsr(), "r": sp.load_npz(f"P_{mode}_r.npz").tocsr()}
        self.Tmin, self.Tmax, self.M = Tmin, Tmax, M
        self.oars = []
        for name, UD, UV in oars:
            Do = self.mats[name]
            self.oars.append(dict(name=name, D=Do, UD=UD, UV=UV, n=Do.shape[0], k=int(np.floor(UV * Do.shape[0]))))
        self.n = self.Dt.shape[1]
        self.nt = self.Dt.shape[0]
        self.n_bin = sum(o["n"] for o in self.oars)

    # ---------- exact objective / feasibility check for a given x (independent of the LP) ----------
    def evaluate_x(self, x, tol=1e-4):
        dt = self.Dt @ x
        obj = np.maximum(dt - self.Tmax, 0).sum() + np.maximum(self.Tmin - dt, 0).sum()
        viol = []
        for o in self.oars:
            do = o["D"] @ x
            over = int((do > o["UD"] + tol).sum())
            viol.append(dict(over=over, k=o["k"], ok=over <= o["k"] and do.max() <= self.M + tol))
        return obj, viol, dt


class LPOracle:
    """F(y) = min target deviation s.t. OAR bounds set by y. Warm-started dual simplex in HiGHS."""

    def __init__(self, P: Problem, threads=2):
        self.P = P
        n, nt = P.n, P.nt
        blocks = [sp.hstack([P.Dt, -sp.eye(nt), sp.csr_matrix((nt, nt))]),   # Dt x - s  <= Tmax
                  sp.hstack([P.Dt, sp.csr_matrix((nt, nt)), sp.eye(nt)])]    # Dt x + s' >= Tmin
        lo = [np.full(nt, -INF), np.full(nt, P.Tmin)]
        up = [np.full(nt, P.Tmax), np.full(nt, INF)]
        self.row_off = []
        r = 2 * nt
        for o in P.oars:
            blocks.append(sp.hstack([o["D"], sp.csr_matrix((o["n"], 2 * nt))]))
            lo.append(np.full(o["n"], -INF)); up.append(np.full(o["n"], o["UD"]))
            self.row_off.append(r); r += o["n"]
        A = sp.vstack(blocks).tocsc()
        A.sort_indices()
        self.nrow = A.shape[0]
        ncol = n + 2 * nt
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", threads)
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = ncol, self.nrow
        lp.col_cost_ = np.r_[np.zeros(n), np.ones(2 * nt)]
        lp.col_lower_ = np.zeros(ncol); lp.col_upper_ = np.full(ncol, INF)
        lp.row_lower_ = np.concatenate(lo); lp.row_upper_ = np.concatenate(up)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
        h.passModel(lp)
        self.h = h
        self.cur = [np.zeros(o["n"], bool) for o in P.oars]
        self.n_solves, self.t_solve = 0, 0.0
        self.first = True

    def solve(self, spare):
        """spare: list of bool masks. Returns (obj, x, oar_doses, oar_duals)."""
        P, h = self.P, self.h
        for oi, (o, s) in enumerate(zip(P.oars, spare)):
            ch = np.where(s != self.cur[oi])[0]
            if len(ch):
                ub = np.where(s[ch], P.M, o["UD"])
                h.changeRowsBounds(len(ch), (ch + self.row_off[oi]).astype(np.int32), np.full(len(ch), -INF), ub)
                self.cur[oi] = s.copy()
        h.setOptionValue("solver", "simplex"); h.setOptionValue("simplex_strategy", 1)   # warm dual simplex
        t = time.time(); h.run()
        if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:                     # rare: retry cold
            h.clearSolver(); h.setOptionValue("solver", "choose"); h.run()
        self.t_solve += time.time() - t; self.n_solves += 1
        assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal, h.modelStatusToString(h.getModelStatus())
        sol = h.getSolution()
        x = np.asarray(sol.col_value)[: P.n]
        rd = np.asarray(sol.row_dual)
        obj = h.getInfo().objective_function_value
        doses, duals = [], []
        for oi, o in enumerate(P.oars):
            doses.append(o["D"] @ x)
            duals.append(np.abs(rd[self.row_off[oi]: self.row_off[oi] + o["n"]]))
        return obj, x, doses, duals


def lp_relaxation_bound(P: Problem, threads=2):
    """Lower bound: LP relaxation of the MIO with y in [0,1] (big-M), solved once."""
    n, nt = P.n, P.nt
    nb = P.n_bin
    blocks = [sp.hstack([P.Dt, -sp.eye(nt), sp.csr_matrix((nt, nt)), sp.csr_matrix((nt, nb))]),
              sp.hstack([P.Dt, sp.csr_matrix((nt, nt)), sp.eye(nt), sp.csr_matrix((nt, nb))])]
    lo = [np.full(nt, -INF), np.full(nt, P.Tmin)]; up = [np.full(nt, P.Tmax), np.full(nt, INF)]
    off = 0
    for o in P.oars:   # D x - (M-UD) y <= UD
        Y = sp.csr_matrix((-(P.M - o["UD"]) * np.ones(o["n"]), (np.arange(o["n"]), off + np.arange(o["n"]))), shape=(o["n"], nb))
        blocks.append(sp.hstack([o["D"], sp.csr_matrix((o["n"], 2 * nt)), Y]))
        lo.append(np.full(o["n"], -INF)); up.append(np.full(o["n"], o["UD"]))
        off += o["n"]
    off = 0
    for o in P.oars:   # sum y <= k
        row = sp.csr_matrix((np.ones(o["n"]), (np.zeros(o["n"], int), off + np.arange(o["n"]))), shape=(1, nb))
        blocks.append(sp.hstack([sp.csr_matrix((1, n + 2 * nt)), row]))
        lo.append([-INF]); up.append([o["k"]]); off += o["n"]
    A = sp.vstack(blocks).tocsc(); A.sort_indices()
    h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("threads", threads)
    lp = highspy.HighsLp(); ncol = A.shape[1]
    lp.num_col_, lp.num_row_ = ncol, A.shape[0]
    lp.col_cost_ = np.r_[np.zeros(n), np.ones(2 * nt), np.zeros(nb)]
    lp.col_lower_ = np.zeros(ncol); lp.col_upper_ = np.r_[np.full(n + 2 * nt, INF), np.ones(nb)]
    lp.row_lower_ = np.concatenate([np.ravel(a) for a in lo]); lp.row_upper_ = np.concatenate([np.ravel(a) for a in up])
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
    h.passModel(lp); h.setOptionValue("solver", "ipm"); h.run()
    return h.getInfo().objective_function_value


# ----------------------------------------------------------------------------------------------
def swap_step(P, doses, duals, spare, rng=None):
    """ART update (swap form): keep spared voxels that actually exceed UD, release the rest,
    refill free slots with the highest-dual strict voxels. rng -> random tie-breaking."""
    new = []
    for o, d, du, s in zip(P.oars, doses, duals, spare):
        need = s & (d > o["UD"] + 1e-6)                     # spared and really used
        score = np.where(s, -1.0, du)                       # candidates: strict voxels by dual
        if rng is not None:
            score = score + rng.random(o["n"]) * 1e-9       # random tie-break only
        free = o["k"] - int(need.sum())
        cand = np.argsort(-score, kind="stable")
        cand = cand[~need[cand]][:max(free, 0)]
        cand = cand[score[cand] > 1e-9]                     # only voxels whose bound is binding
        ns = need.copy(); ns[cand] = True
        new.append(ns)
    return new


def art(oracle, P, max_iter=50, rng=None, log=None, t0=None):
    t0 = t0 or time.time()
    spare = [np.zeros(o["n"], bool) for o in P.oars]
    best = (np.inf, None, None)
    seen = set()
    for it in range(max_iter):
        obj, x, doses, duals = oracle.solve(spare)
        if obj < best[0] - 1e-9:
            best = (obj, x, [s.copy() for s in spare])
        if log is not None:
            log.append((time.time() - t0, best[0]))
        new = swap_step(P, doses, duals, spare, rng)
        key = tuple(np.packbits(s).tobytes() for s in new)
        if all((a == b).all() for a, b in zip(new, spare)) or key in seen:
            break
        seen.add(key); spare = new
    return best, it + 1


def round_topk(seed_list, P, rng, method):
    out = []
    for o, sd in zip(P.oars, seed_list):
        pi = rng.random(o["n"])
        ptb = sd * pi if method == 46 else sd + (1 - sd) * pi
        s = np.zeros(o["n"], bool)
        if o["k"] > 0:
            s[np.argpartition(-ptb, o["k"] - 1)[: o["k"]]] = True
        out.append(s)
    return out


def arr(oracle, P, time_limit, rng, seed0=None, polish=False, log=None, method=47, t0=None, init_best=None, trial_log=None):
    """ARR of Kim-Qiu-Shim (Alg. 2) on y.  seed0=None -> centroid 0.5 (faithful).
    polish=True -> after rounding, apply ART swap steps until fixed point (hybrid)."""
    t0 = t0 or time.time()
    cen = [np.full(o["n"], 0.5) for o in P.oars]
    seed = [s.copy() for s in (seed0 if seed0 is not None else cen)]
    base = [s.copy() for s in seed]
    best = init_best if init_best is not None else (np.inf, None, None)
    n_local, trials = 0, 0
    while time.time() - t0 < time_limit:
        rmsd = np.sqrt(np.mean(np.concatenate([(s - 0.5) ** 2 for s in seed])))
        alpha = 1.0 / (1.0 + np.exp(4 * rmsd))                             # decelerator (50)
        if best[2] is not None:
            seed = [(1 - alpha) * s + alpha * b.astype(float) for s, b in zip(seed, best[2])]   # (48)
        spare = round_topk(seed, P, rng, method)
        obj, x, doses, duals = oracle.solve(spare)
        if polish:
            for _ in range(20):
                new = swap_step(P, doses, duals, spare)
                if all((a == b).all() for a, b in zip(new, spare)):
                    break
                spare = new
                o2, x2, d2, du2 = oracle.solve(spare)
                if o2 > obj - 1e-9:
                    break
                obj, x, doses, duals = o2, x2, d2, du2
        trials += 1
        if trial_log is not None:
            trial_log.append((time.time() - t0, obj))
        if obj < best[0] - 1e-9:
            best = (obj, x, [s.copy() for s in spare]); n_local = 0
        elif best[2] is not None and all((a == b).all() for a, b in zip(spare, best[2])):
            n_local += 1
            if rng.random() < min(n_local / 20, 1) * rmsd:                  # reset rule
                seed = [s.copy() for s in base]; n_local = 0
        else:
            n_local = 0
        if log is not None:
            log.append((time.time() - t0, best[0]))
    return best, trials
