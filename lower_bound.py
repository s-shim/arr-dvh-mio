"""Valid lower bounds for the dose-volume MIO by partial relaxation.

The full MIO has binaries on every OAR voxel. Relaxing a subset of them to [0,1] (Big-M LP
relaxation) gives a relaxation of the MIO, so its optimum -- or any MIP dual bound on it --
is a valid lower bound on the MIO optimum.

For one OAR, {d in [0,M]^n : at most k entries exceed UD} has convex hull
{d : d_i <= UD + (M-UD) z_i, sum z <= k, 0 <= z <= 1}, i.e. exactly the Big-M relaxation, so
relaxing an OAR this way is as strong as any convex relaxation of that OAR alone. The weakness
of the full Big-M relaxation (bound 0) comes from relaxing all OARs at once.

usage: python lower_bound.py --exact c [--time 600]     # Core binaries exact, ring relaxed
       python lower_bound.py --exact r [--time 600]     # ring binaries exact, Core relaxed
       python lower_bound.py --exact c,r                # full MIO (both exact)
"""
import argparse, time, json
import numpy as np, scipy.sparse as sp, highspy
from cfg import make

INF = highspy.kHighsInf
ap = argparse.ArgumentParser()
ap.add_argument("--exact", default="c")
ap.add_argument("--time", type=float, default=600)
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--ring_subset", type=int, default=0,
                help="keep only the N ring voxels with the highest dose in --ref (valid relaxation: a subset can hold at most k voxels above UD)")
ap.add_argument("--ref", default="results/gpu/best_batch_arr_c4_centroid_2.npz")
a = ap.parse_args()
exact = set(a.exact.split(","))

P = make()
if a.ring_subset:
    ref_x = np.load(a.ref)["x"]
    for o in P.oars:
        if o["name"] == "r":
            keep = np.sort(np.argsort(-(o["D"] @ ref_x))[: a.ring_subset])
            o["D"] = o["D"][keep]; o["n"] = len(keep)
    P.n_bin = sum(o["n"] for o in P.oars)
n, nt, nb = P.n, P.nt, P.n_bin
blocks = [sp.hstack([P.Dt, -sp.eye(nt), sp.csr_matrix((nt, nt)), sp.csr_matrix((nt, nb))]),
          sp.hstack([P.Dt, sp.csr_matrix((nt, nt)), sp.eye(nt), sp.csr_matrix((nt, nb))])]
lo = [np.full(nt, -INF), np.full(nt, P.Tmin)]; up = [np.full(nt, P.Tmax), np.full(nt, INF)]
off = 0; integ = np.zeros(n + 2 * nt + nb, dtype=np.int32)
for o in P.oars:                                   # D x - (M - UD) y <= UD
    Y = sp.csr_matrix((-(P.M - o["UD"]) * np.ones(o["n"]), (np.arange(o["n"]), off + np.arange(o["n"]))), shape=(o["n"], nb))
    blocks.append(sp.hstack([o["D"], sp.csr_matrix((o["n"], 2 * nt)), Y]))
    lo.append(np.full(o["n"], -INF)); up.append(np.full(o["n"], o["UD"]))
    if o["name"] in exact:
        integ[n + 2 * nt + off: n + 2 * nt + off + o["n"]] = 1
    off += o["n"]
off = 0
for o in P.oars:                                   # sum y <= k
    row = sp.csr_matrix((np.ones(o["n"]), (np.zeros(o["n"], int), off + np.arange(o["n"]))), shape=(1, nb))
    blocks.append(sp.hstack([sp.csr_matrix((1, n + 2 * nt)), row]))
    lo.append([-INF]); up.append([o["k"]]); off += o["n"]
A = sp.vstack(blocks).tocsc(); A.sort_indices()

h = highspy.Highs(); h.setOptionValue("output_flag", True); h.setOptionValue("threads", a.threads)
h.setOptionValue("time_limit", a.time); h.setOptionValue("mip_rel_gap", 1e-4)
lp = highspy.HighsLp(); ncol = A.shape[1]
lp.num_col_, lp.num_row_ = ncol, A.shape[0]
lp.col_cost_ = np.r_[np.zeros(n), np.ones(2 * nt), np.zeros(nb)]
lp.col_lower_ = np.zeros(ncol); lp.col_upper_ = np.r_[np.full(n + 2 * nt, INF), np.ones(nb)]
lp.row_lower_ = np.concatenate([np.ravel(v) for v in lo]); lp.row_upper_ = np.concatenate([np.ravel(v) for v in up])
lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
lp.integrality_ = [highspy.HighsVarType.kInteger if v else highspy.HighsVarType.kContinuous for v in integ]
h.passModel(lp)
t = time.time(); h.run(); el = time.time() - t
info = h.getInfo()
bound = info.mip_dual_bound if integ.any() else info.objective_function_value
primal = info.objective_function_value
print(f"\nexact={sorted(exact)} status={h.modelStatusToString(h.getModelStatus())} time={el:.0f}s "
      f"LOWER BOUND={bound:.2f}  relaxation incumbent={primal:.2f}  nodes={info.mip_node_count}")
json.dump(dict(exact=sorted(exact), time=el, bound=bound, relaxation_incumbent=primal,
               status=h.modelStatusToString(h.getModelStatus())),
          open(f"lb_{'_'.join(sorted(exact))}{'_S%d' % a.ring_subset if a.ring_subset else ''}.json", "w"), indent=1)
