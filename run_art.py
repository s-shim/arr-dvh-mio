import time, json, numpy as np, sys
from rtmio import *; from cfg import make
P = make(); print("binaries", P.n_bin, "k", [o["k"] for o in P.oars])
t=time.time(); lb = lp_relaxation_bound(P); print("LP-relaxation lower bound %.2f  (%.1fs)"%(lb, time.time()-t))
O = LPOracle(P); log=[]; t0=time.time()
(best, x, spare), it = art(O, P, log=log, t0=t0)
obj, viol, _ = P.evaluate_x(x)
print("ART obj %.2f iters %d time %.1f  recheck %.2f %s"%(best, it, time.time()-t0, obj, viol))
print([ "%.0fs:%.1f"%l for l in log])
json.dump(dict(lb=lb, art=best, art_time=time.time()-t0, art_iters=it, art_log=log), open("res_art.json","w"))
np.save("x_art.npy", x)
