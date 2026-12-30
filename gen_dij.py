import time, sys, numpy as np, scipy.sparse as sp
from pyRadPlan import load_tg119, PhotonPlan, IonPlan, generate_stf, calc_dose_influence
mode = sys.argv[1]
ct, cst = load_tg119()
if mode == "photon":
    nb = 7; pln = PhotonPlan(machine="Generic")
    pln.prop_stf = {"gantry_angles": np.linspace(0, 360, nb, endpoint=False), "couch_angles": np.zeros(nb), "bixel_width": 10}
else:
    pln = IonPlan(machine="Generic")
    pln.prop_stf = {"gantry_angles": [0.0, 120.0, 240.0], "couch_angles": [0.0]*3}
t=time.time(); stf = generate_stf(ct, cst, pln)
dij = calc_dose_influence(ct, cst, stf, pln); print("dij time", time.time()-t)
D = sp.csr_matrix(dij.first_matrix())
print("D", D.shape, D.nnz, "fractions", pln.num_of_fractions)
g = dij.dose_grid_structures
print("grid", dij.dose_grid.dimensions if hasattr(dij.dose_grid,'dimensions') else dij.dose_grid)
out = {}
for v in g.vois:
    print(v.name, len(v.voxels[0]))
    out["vox_"+v.name] = v.voxels[0]
sp.save_npz(f"D_{mode}.npz", D)
np.savez(f"vox_{mode}.npz", **out)
