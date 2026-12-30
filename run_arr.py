import sys, time, json, numpy as np
from rtmio import *; from cfg import make
variant, TL, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
P = make(); O = LPOracle(P); rng = np.random.default_rng(seed); log = []
t0 = time.time(); init = None; tl = []
if variant == "art_warm":                      # start from the ART fixed point
    (b, x, s), _ = art(O, P, t0=t0); init = (b, x, s)
    print("ART fixed point %.2f at %.1fs" % (b, time.time() - t0))
best, trials = arr(O, P, TL, rng, polish=(variant != "faithful"), log=log, t0=t0, init_best=init, trial_log=tl)
obj, viol, _ = P.evaluate_x(best[1])
print(variant, "best %.2f trials %d LPs %d time %.0f recheck %.2f %s" % (best[0], trials, O.n_solves, time.time() - t0, obj, viol))
json.dump(dict(best=best[0], trials=trials, lps=O.n_solves, log=log, trials_obj=tl), open(f"res_{variant}_{seed}.json", "w"))
np.save(f"x_{variant}_{seed}.npy", best[1])
