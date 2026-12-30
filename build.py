import numpy as np, scipy.sparse as sp, scipy.ndimage as ndi, sys
mode = sys.argv[1]; NF = 30
D = sp.load_npz(f"D_{mode}.npz").tocsc() * NF          # total dose (Gy) per unit weight
THR = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
if THR > 0:                                              # drop entries < THR * column max
    cmax = np.maximum.reduceat(D.data, D.indptr[:-1]) if D.nnz else 0
    colmax = np.repeat(cmax, np.diff(D.indptr))
    D.data[D.data < THR * colmax] = 0; D.eliminate_zeros()
D = D.tocsr()
v = np.load(f"vox_{mode}.npz")
tgt, core, body = v["vox_OuterTarget"], v["vox_Core"], v["vox_BODY"]
shape = (65,101,101); N = np.prod(shape)
m = np.zeros(N, bool); m[tgt] = True
dist = ndi.distance_transform_edt(~m.reshape(shape), sampling=5.0).ravel()
nt = np.setdiff1d(body, np.concatenate([tgt, core]))
ring = nt[dist[nt] <= 30.0]                              # normal tissue within 3 cm of target
Dt, Dc, Dr = D[tgt], D[core], D[ring]
keep = np.where(np.asarray(Dt.sum(0)).ravel() > 1e-6 * Dt.sum())[0]   # beamlets that reach target
print(mode, "target", len(tgt), "core", len(core), "ring", len(ring), "beamlets", D.shape[1], "->", len(keep))
sp.save_npz(f"P_{mode}_t.npz", Dt[:, keep].tocsr()); sp.save_npz(f"P_{mode}_c.npz", Dc[:, keep].tocsr()); sp.save_npz(f"P_{mode}_r.npz", Dr[:, keep].tocsr())
print("nnz", Dt[:,keep].nnz, Dc[:,keep].nnz, Dr[:,keep].nnz)
