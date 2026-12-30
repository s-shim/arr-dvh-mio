"""Throughput of the batched PDHG oracle vs batch size B (candidates solved at once)."""
import sys, time, numpy as np, jax
from cfg import make; from pdhg import PDHGOracle
P = make(); C = np.load("candidates.npz"); n = len(C["objs"])
masks = [[C[f"m{i}_{k}"] for k in range(len(P.oars))] for i in range(n)]
O = PDHGOracle(P); print("devices:", jax.devices())
iters = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
for B in [1, 8, 32, 128, 512]:
    batch = [masks[i % n] for i in range(B)]
    O.solve_batch(batch, iters=400, restart=400)                     # compile for this shape
    t = time.time(); O.solve_batch(batch, iters=iters, restart=400); dt = time.time() - t
    print(f"B={B:4d}: {dt:7.2f}s for {iters} iters  ->  {dt/B*1000:8.1f} ms per LP")
