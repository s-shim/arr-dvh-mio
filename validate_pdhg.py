"""Accuracy and speed of the batched PDHG oracle against exact simplex values."""
import sys, time, numpy as np, jax
from cfg import make; from pdhg import PDHGOracle
from scipy.stats import spearmanr
P = make()
C = np.load("candidates.npz"); ref = C["objs"]; nC = len(ref)
masks = [[C[f"m{i}_{k}"] for k in range(len(P.oars))] for i in range(nC)]
print("JAX devices:", jax.devices())
t = time.time(); O = PDHGOracle(P); print("setup %.1fs  K %dx%d  ||K||=%.3f" % (time.time() - t, O.m, O.n, O.norm))
O.solve_batch(masks[:2], iters=200, restart=100)          # compile / warm up
for iters in [int(a) for a in (sys.argv[1:] or ["1000", "3000", "10000"])]:
    t = time.time(); obj, x, du, info = O.solve_batch(masks, iters=iters, restart=400); dt = time.time() - t
    rel = (obj - ref) / ref
    # feasibility check, independent of PDHG (float64)
    bad = 0
    for b in range(nC):
        o, viol, _ = P.evaluate_x(x[:, b], tol=1e-3)
        bad += not all(v["ok"] for v in viol)
        # also verify each candidate's own bounds (spared voxels may go to M)
    rho = spearmanr(ref, obj).correlation
    print(f"iters {iters:6d}: {dt:6.2f}s for {nC} LPs ({dt/nC*1000:.0f} ms/LP)  "
          f"rel.err median {np.median(rel)*100:.2f}% max {rel.max()*100:.2f}% min {rel.min()*100:.2f}%  "
          f"rank corr {rho:.4f}  omega {info['omega']:.3g}  infeasible {bad}/{nC}")
    for i in (0, 9, 13, 17, 18):
        print(f"    cand {i:2d}: simplex {ref[i]:9.2f}  pdhg {obj[i]:9.2f}")

# ART swap decisions: PDHG duals vs simplex duals (needs highspy)
try:
    from rtmio import LPOracle, swap_step
    L = LPOracle(P)
    obj, x, du, info = O.solve_batch(masks, iters=int(sys.argv[-1]) if len(sys.argv) > 1 else 3000, restart=400)
    for i in (2, 6, 10, 14, 17):
        so, sx, sd, sdu = L.solve(masks[i])
        a = swap_step(P, sd, sdu, masks[i])
        xd = x[:, i]; doses = [o["D"] @ xd for o in P.oars]
        off = np.cumsum([0] + [o["n"] for o in P.oars])
        pdu = [np.abs(du[off[k]:off[k + 1], i]) for k in range(len(P.oars))]
        b = swap_step(P, doses, pdu, masks[i])
        jac = [((p & q).sum() / max((p | q).sum(), 1)) for p, q in zip(a, b)]
        print(f"    ART step from cand {i:2d}: Jaccard(simplex, PDHG) per OAR = {np.round(jac, 3)}")
except ImportError:
    print("highspy not installed: skipping dual-ranking check")
