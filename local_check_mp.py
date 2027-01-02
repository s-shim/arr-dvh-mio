"""Single-swap descent with EXACT simplex evaluation of every swap, parallel over CPU cores.

Same neighbourhood and descent as local_check.py, but every swap is solved exactly with
HiGHS dual simplex in one of --workers processes (one thread each). Each worker keeps its own
warm-started LP; a swap changes only the bounds of two OAR rows, so each solve takes few pivots.
No PDHG screening, so no improving swap in the neighbourhood can be missed.

Neighbourhood per OAR: all swaps if (#spared x #strict) <= 20,000 (Core: 26 x 234), otherwise the
top --kin strict voxels by LP dual x the top --kout spared voxels by smallest dose excess over UD.

usage: python local_check_mp.py --sol <npz> [--workers 128] [--kin 300] [--kout 300] [--full] [--time 7200]
Measured: about 0.033 s per swap LP per core (warm dual simplex, cloud CPU).
Intended for a 128-core CPU node (e.g. Purdue Anvil); see slurm_local_check.sh.
"""
import argparse, time, json, os
import numpy as np
import multiprocessing as mp

ap = argparse.ArgumentParser()
ap.add_argument("--sol", default="results/gpu/best_batch_arr_c4_t10800_centroid_2.npz")
ap.add_argument("--workers", type=int, default=os.cpu_count())
ap.add_argument("--kin", type=int, default=300)
ap.add_argument("--kout", type=int, default=300)
ap.add_argument("--full", action="store_true", help="all single swaps in every OAR (ring: #spared x #strict, about 10 million)")
ap.add_argument("--chunk", type=int, default=64)
ap.add_argument("--time", type=float, default=7200)
ap.add_argument("--out", default=None)

_W = {}

def _init():
    from cfg import make
    from rtmio import LPOracle
    P = make()
    _W["P"] = P
    _W["L"] = LPOracle(P, threads=1)

def _eval(args):
    masks, swaps = args
    L = _W["L"]; out = []
    for k, j, i in swaps:
        new = [m.copy() for m in masks]; new[k][j] = False; new[k][i] = True
        obj, *_ = L.solve(new)
        out.append(obj)
    return out

def main():
    a = ap.parse_args()
    from cfg import make
    from rtmio import LPOracle
    P = make(); L = LPOracle(P, threads=1)
    z = np.load(a.sol); masks = [z["arr_0"].astype(bool), z["arr_1"].astype(bool)]
    t0 = time.time(); history = []; applied = 0
    with mp.get_context("spawn").Pool(a.workers, initializer=_init) as pool:
        while time.time() - t0 < a.time:
            obj0, x0, doses, duals = L.solve(masks)
            swaps = []
            for k, (o, m, d, du) in enumerate(zip(P.oars, masks, doses, duals)):
                spared, strict = np.where(m)[0], np.where(~m)[0]
                if a.full or len(spared) * len(strict) <= 20000:
                    outs, ins = spared, strict
                else:
                    outs = spared[np.argsort(d[spared] - o["UD"])[: a.kout]]
                    ins = strict[np.argsort(-du[strict])[: a.kin]]
                swaps += [(k, int(j), int(i)) for j in outs for i in ins]
            print(f"[{time.time()-t0:7.1f}s] incumbent {obj0:.4f}; evaluating {len(swaps)} swaps exactly "
                  f"(Core {sum(s[0]==0 for s in swaps)}, ring {sum(s[0]==1 for s in swaps)}) on {a.workers} workers", flush=True)
            chunks = ((masks, swaps[c:c + a.chunk]) for c in range(0, len(swaps), a.chunk))
            vals, complete = [], True
            for res in pool.imap(_eval, chunks, chunksize=1):
                vals += res
                if time.time() - t0 > a.time:
                    complete = False; break
            vals = np.array(vals); n_eval = len(vals)
            r = int(np.argmin(vals)) if n_eval else None
            best = float(vals[r]) if n_eval else np.inf
            n_better = int((vals < obj0 - 1e-6).sum())
            print(f"[{time.time()-t0:7.1f}s] evaluated {n_eval}/{len(swaps)}; improving swaps {n_better}; best {best:.4f}", flush=True)
            history.append(dict(t=time.time() - t0, incumbent=obj0, n_swaps=len(swaps), n_evaluated=n_eval,
                                n_improving=n_better, best=best))
            if n_better == 0:
                if complete:
                    print("LOCAL OPTIMUM: every swap in the neighbourhood was solved exactly; none improves", flush=True)
                else:
                    print(f"TIME LIMIT: {n_eval} of {len(swaps)} swaps evaluated; local optimality NOT established", flush=True)
                break
            k, j, i = swaps[r]
            masks = [m.copy() for m in masks]; masks[k][j] = False; masks[k][i] = True; applied += 1
            print(f"   applied swap in {'Core' if k == 0 else 'ring'}: release {j}, spare {i} -> {best:.4f}", flush=True)
    obj, x, _, _ = L.solve(masks)
    o, viol, _ = P.evaluate_x(x)
    print(f"FINAL {obj:.4f} (recheck {o:.4f}, DVH ok: {all(v['ok'] for v in viol)}), swaps applied {applied}, "
          f"time {time.time()-t0:.0f}s", flush=True)
    tag = a.out or "local_check_mp_" + os.path.splitext(os.path.basename(a.sol))[0]
    json.dump(dict(args=vars(a), final=obj, history=history), open(tag + ".json", "w"), indent=1)
    np.savez_compressed(tag + ".npz", *masks, x=x)

if __name__ == "__main__":
    main()
