"""Batched ARR + ART polish on the GPU PDHG oracle, with independent ARR chains.

The B walkers are split into C independent ARR chains (B/C walkers each), like running
C independent ARR procedures in parallel; only the PDHG solves are batched together.
Each round, for every chain c:
  1. draw B/C roundings from chain c's seed (perturbation (47), top-k per OAR),
  2. polish all B walkers in lockstep with ART swap steps; each step is ONE batched PDHG
     solve, warm-started from the previous step; each walker keeps its best (PDHG value, y),
  3. verify chain c's best --verify walkers exactly with HiGHS simplex, and polish its top
     --finish walkers with exact (simplex) ART swaps; the chain incumbent uses exact values only,
  4. move chain c's seed toward its own incumbent (exponential smoothing + decelerator);
     reset to the centroid after --patience rounds without improvement.
The reported result is the best exact incumbent over all chains.

usage: python batch_arr.py [--B 128] [--chains 4] [--time 300] [--seed 1] [--iters0 3000]
                           [--iters 1000] [--steps 15] [--verify 2] [--finish 1]
                           [--patience 99] [--init centroid|art]
"""
import argparse, time, json
import numpy as np
from cfg import make
from pdhg import PDHGOracle
from rtmio import LPOracle, swap_step, round_topk, art

ap = argparse.ArgumentParser()
ap.add_argument("--B", type=int, default=128, help="walkers per round, over all chains")
ap.add_argument("--chains", type=int, default=4, help="independent ARR chains")
ap.add_argument("--time", type=float, default=300)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--iters0", type=int, default=3000)
ap.add_argument("--iters", type=int, default=1000)
ap.add_argument("--steps", type=int, default=15)
ap.add_argument("--verify", type=int, default=2, help="walkers per chain checked with simplex")
ap.add_argument("--finish", type=int, default=1, help="walkers per chain polished with simplex ART swaps")
ap.add_argument("--patience", type=int, default=99, help="rounds without improvement before a chain resets")
ap.add_argument("--init", default="centroid", choices=["centroid", "art"])
a = ap.parse_args()
assert a.B % a.chains == 0, "--B must be a multiple of --chains"
W = a.B // a.chains

P = make(); rng = np.random.default_rng(a.seed)
G = PDHGOracle(P); L = LPOracle(P)
off = np.cumsum([0] + [o["n"] for o in P.oars])
t0 = time.time()

def split_duals(du, b):
    return [np.abs(du[off[k]:off[k + 1], b]) for k in range(len(P.oars))]

def same(p, q):
    return all((u == v).all() for u, v in zip(p, q))

base = [np.full(o["n"], 0.5) for o in P.oars]
chains = [dict(seed=[s.copy() for s in base], best=(np.inf, None), n_local=0) for _ in range(a.chains)]
if a.init == "art":
    (bo, bx, bs), _ = art(L, P)
    for ch in chains:
        ch["best"] = (bo, bs)
    print(f"[{time.time()-t0:6.1f}s] ART start: {bo:.2f}")

log, round_no, n_lp, round_times = [], 0, 0, []
G.solve_batch([[np.zeros(o["n"], bool) for o in P.oars]] * a.B, iters=400, restart=400)   # compile
while time.time() - t0 < a.time:
    if round_times and time.time() - t0 + np.mean(round_times) > a.time:
        break                                                 # not enough time left for a full round
    t_round = time.time(); round_no += 1
    walkers = []
    for ch in chains:                                         # ARR seed move (48) with decelerator (50)
        if ch["best"][1] is not None:
            rmsd = np.sqrt(np.mean(np.concatenate([(s - 0.5) ** 2 for s in ch["seed"]])))
            alpha = 1.0 / (1.0 + np.exp(4 * rmsd))
            ch["seed"] = [(1 - alpha) * s + alpha * b.astype(float) for s, b in zip(ch["seed"], ch["best"][1])]
        walkers += [round_topk(ch["seed"], P, rng, 47) for _ in range(W)]
    obj, x, du, info = G.solve_batch(walkers, iters=a.iters0); n_lp += a.B
    wbest = [(obj[b], [s.copy() for s in walkers[b]]) for b in range(a.B)]
    active = np.ones(a.B, bool)
    for step in range(a.steps):
        if not active.any():
            break
        new = []
        for b in range(a.B):
            if not active[b]:
                new.append(walkers[b]); continue
            doses = [o["D"] @ x[:, b] for o in P.oars]
            nb = swap_step(P, doses, split_duals(du, b), walkers[b])
            if same(nb, walkers[b]):
                active[b] = False
            new.append(nb)
        walkers = new
        obj, x, du, info = G.solve_batch(walkers, iters=a.iters, x0=info["x"], y0=info["y"]); n_lp += a.B
        for b in range(a.B):
            if obj[b] < wbest[b][0]:
                wbest[b] = (obj[b], [s.copy() for s in walkers[b]])
    # per chain: exact verification and simplex ART polish
    for c, ch in enumerate(chains):
        idx = np.arange(c * W, (c + 1) * W)
        order = idx[np.argsort([wbest[b][0] for b in idx])][: a.verify]
        improved = False
        for rank, b in enumerate(order):
            m = wbest[b][1]
            ex, xs, d, dd = L.solve(m)
            if rank < a.finish:
                for _ in range(20):
                    nm = swap_step(P, d, dd, m)
                    if same(nm, m):
                        break
                    e2, x2, d2, dd2 = L.solve(nm)
                    if e2 > ex - 1e-9:
                        break
                    ex, m, d, dd = e2, nm, d2, dd2
            if ex < ch["best"][0] - 1e-6:
                ch["best"] = (ex, m); improved = True
        if improved:
            ch["n_local"] = 0
        else:
            ch["n_local"] += 1
            if ch["n_local"] >= a.patience:
                ch["seed"] = [s.copy() for s in base]; ch["n_local"] = 0
    round_times.append(time.time() - t_round)
    vals = np.array([w[0] for w in wbest]); el = time.time() - t0
    cb = [ch["best"][0] for ch in chains]
    log.append(dict(t=el, round=round_no, chain_best=cb, best_exact=min(cb), pdhg_min=float(vals.min()),
                    pdhg_median=float(np.median(vals))))
    print(f"[{el:6.1f}s] round {round_no}: PDHG best {vals.min():.2f} median {np.median(vals):.1f} | "
          f"chain incumbents {' '.join(f'{v:.2f}' for v in cb)} | best {min(cb):.2f}")

bc = min(chains, key=lambda ch: ch["best"][0])
ex, x, _, _ = L.solve(bc["best"][1])
o, viol, _ = P.evaluate_x(x)
print(f"FINAL exact {ex:.2f} (recheck {o:.2f}, DVH ok: {all(v['ok'] for v in viol)}), chains {a.chains}, "
      f"rounds {round_no}, walkers {round_no * a.B}, PDHG LPs {n_lp}, time {time.time()-t0:.0f}s")
json.dump(dict(args=vars(a), final=ex, log=log), open(f"res_batch_arr_c{a.chains}_{a.init}_{a.seed}.json", "w"), indent=1)
np.savez_compressed(f"best_batch_arr_c{a.chains}_{a.init}_{a.seed}.npz", *bc["best"][1], x=x)
