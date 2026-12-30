"""Build reference candidates y with exact simplex values: the ART path + random top-k roundings."""
import numpy as np, time
from rtmio import *; from cfg import make
P = make(); O = LPOracle(P); rng = np.random.default_rng(0)
masks, objs = [], []
spare = [np.zeros(o["n"], bool) for o in P.oars]
for it in range(30):                                  # ART path
    obj, x, d, du = O.solve(spare); masks.append([s.copy() for s in spare]); objs.append(obj)
    new = swap_step(P, d, du, spare)
    if all((a == b).all() for a, b in zip(new, spare)): break
    spare = new
art_best = [s.copy() for s in masks[int(np.argmin(objs))]]
for j in range(8):                                    # random top-k around the ART solution and at the centroid
    sd = [0.5 * np.ones(o["n"]) + (0.45 * (b.astype(float) - 0.5) if j < 4 else 0) for o, b in zip(P.oars, art_best)]
    s = round_topk(sd, P, rng, 47); obj, *_ = O.solve(s); masks.append(s); objs.append(obj)
np.savez_compressed("candidates.npz", **{f"m{i}_{k}": m[k] for i, m in enumerate(masks) for k in range(len(P.oars))}, objs=np.array(objs))
print(len(objs), "candidates; simplex objs:", np.round(objs, 1))
