"""Single-swap local optimality check (and descent) for a dose-volume MIO solution.

A single swap, within one OAR, releases one spared voxel j (y_j: 1 -> 0, its dose must
drop to UD) and spares one strict voxel i (y_i: 0 -> 1, its dose may rise to M). The number
of spared voxels stays k, so every swap is feasible.

Neighbourhood:
  * Core: all swaps (26 x 234 = 6,084 for TG119).
  * Ring: all 1,325 x 7,511 swaps are too many, so the check uses the top --kin strict voxels
    by LP dual (most binding UD bounds) times the top --kout spared voxels by smallest dose
    excess over UD (cheapest to pull back), i.e. a dual/dose-guided neighbourhood.

Screening: batched PDHG warm-started from the incumbent. PDHG values are feasible objectives
(upper bounds), so a PDHG value below the incumbent is already a verified improvement. The best
--recheck swaps by PDHG value are also solved exactly with simplex, to catch small improvements
hidden by PDHG error. If an improving swap exists, the best one is applied and the check repeats
(steepest descent) until no swap in the neighbourhood improves, or --time runs out.

usage: python local_check.py [--sol results/gpu/best_batch_arr_c4_t3600_centroid_2.npz]
                             [--kin 100] [--kout 100] [--B 256] [--iters 3000] [--recheck 40] [--time 3600]
"""
import argparse, time, json, os
import numpy as np
from cfg import make
from pdhg import PDHGOracle
from rtmio import LPOracle

ap = argparse.ArgumentParser()
ap.add_argument("--sol", default="results/gpu/best_batch_arr_c4_t3600_centroid_2.npz")
ap.add_argument("--kin", type=int, default=100)
ap.add_argument("--kout", type=int, default=100)
ap.add_argument("--B", type=int, default=256)
ap.add_argument("--iters", type=int, default=3000)
ap.add_argument("--recheck", type=int, default=40)
ap.add_argument("--time", type=float, default=3600)
a = ap.parse_args()

P = make(); L = LPOracle(P); G = PDHGOracle(P)
z = np.load(a.sol); masks = [z["arr_0"].astype(bool), z["arr_1"].astype(bool)]
t0 = time.time()
history = []

def neighbourhood(masks, doses, duals):
    swaps = []                                         # (oar, j_out, i_in)
    for k, (o, m, d, du) in enumerate(zip(P.oars, masks, doses, duals)):
        spared, strict = np.where(m)[0], np.where(~m)[0]
        if len(spared) * len(strict) <= 20000:                     # small OAR: full neighbourhood
            outs, ins = spared, strict
        else:
            outs = spared[np.argsort(d[spared] - o["UD"])[: a.kout]]
            ins = strict[np.argsort(-du[strict])[: a.kin]]
        swaps += [(k, j, i) for j in outs for i in ins]
    return swaps

def apply(masks, sw):
    k, j, i = sw
    new = [m.copy() for m in masks]; new[k][j] = False; new[k][i] = True
    return new

improved_total = 0
while time.time() - t0 < a.time:
    obj0, x0, doses, duals = L.solve(masks)
    _, _, _, info = G.solve_batch([masks], iters=30000)            # warm start for the swaps
    xs0, ys0 = info["x"], info["y"]
    swaps = neighbourhood(masks, doses, duals)
    print(f"[{time.time()-t0:7.1f}s] incumbent {obj0:.4f}; screening {len(swaps)} swaps "
          f"(Core {sum(s[0]==0 for s in swaps)}, ring {sum(s[0]==1 for s in swaps)})", flush=True)
    vals = np.full(len(swaps), np.inf)
    complete = True
    for b0 in range(0, len(swaps), a.B):
        chunk = swaps[b0:b0 + a.B]
        batch = [apply(masks, s) for s in chunk]
        pad = a.B - len(batch)
        batch += [masks] * pad                                      # keep one compiled shape
        x0b = np.repeat(np.asarray(xs0), a.B, axis=1); y0b = np.repeat(np.asarray(ys0), a.B, axis=1)
        v, *_ = G.solve_batch(batch, iters=a.iters, x0=x0b, y0=y0b)
        vals[b0:b0 + len(chunk)] = v[: len(chunk)]
        if time.time() - t0 > a.time:
            complete = b0 + a.B >= len(swaps)
            break
    order = np.argsort(vals)
    n_pdhg_better = int((vals < obj0 - 1e-6).sum())
    best_ex, best_sw = obj0, None
    for r in order[: a.recheck]:                                    # exact recheck of the best few
        e, *_ = L.solve(apply(masks, swaps[r]))
        if e < best_ex - 1e-6:
            best_ex, best_sw = e, swaps[r]
    print(f"[{time.time()-t0:7.1f}s] PDHG: {n_pdhg_better} swaps below incumbent (best PDHG {vals[order[0]]:.4f}); "
          f"simplex recheck of top {a.recheck}: best {best_ex:.4f}", flush=True)
    n_screened = int(np.isfinite(vals).sum())
    history.append(dict(t=time.time() - t0, incumbent=obj0, n_swaps=len(swaps), n_screened=n_screened,
                        n_pdhg_better=n_pdhg_better, best_pdhg=float(vals[order[0]]), best_exact=best_ex))
    if best_sw is None:
        if complete:
            print("LOCAL OPTIMUM: no single swap in the neighbourhood improves the incumbent "
                  "(PDHG screen of all swaps + simplex recheck of the best ones)", flush=True)
        else:
            print(f"TIME LIMIT: only {n_screened} of {len(swaps)} swaps screened; local optimality NOT established", flush=True)
        break
    masks = apply(masks, best_sw); improved_total += 1
    print(f"   applied swap in {'Core' if best_sw[0]==0 else 'ring'}: release {best_sw[1]}, spare {best_sw[2]} -> {best_ex:.4f}", flush=True)

obj, x, _, _ = L.solve(masks)
o, viol, _ = P.evaluate_x(x)
print(f"FINAL {obj:.4f} (recheck {o:.4f}, DVH ok: {all(v['ok'] for v in viol)}), swaps applied {improved_total}, "
      f"time {time.time()-t0:.0f}s")
tag = os.path.splitext(os.path.basename(a.sol))[0]
json.dump(dict(args=vars(a), final=obj, history=history), open(f"local_check_{tag}.json", "w"), indent=1)
np.savez_compressed(f"local_check_{tag}.npz", *masks, x=x)
