# ARR for dose-volume constrained IMRT planning (TG119)

Adaptive randomized rounding (ARR, Kim–Qiu–Shim 2026) applied to the voxel-level mixed-integer
formulation of dose-volume constrained treatment planning (QIHD paper, arXiv:2611.00989, eq. 1–5),
compared with the adaptive relaxation technique (ART, Mohammadisiahroudi et al., ISE TR 25T-008),
with a simplex (HiGHS) oracle and a batched GPU PDHG oracle (JAX).

## Problem
For beamlet weights x >= 0 and binaries y on OAR voxels:

    min  sum_{i in target} (s_i + s'_i)
    s.t. Tmin - s'_i <= (Dx)_i <= Tmax + s_i            target voxels
         (Dx)_i <= UD_o + (M - UD_o) y_i                 OAR voxels
         sum_{i in OAR o} y_i <= UV_o n_o                 DVH limit per OAR

For fixed y the problem is an LP, F(y). Every y within the DVH limits is feasible (x = 0), so ARR's
rounding never produces an infeasible point. The Big-M LP relaxation gives a lower bound of 0 here.

## Instance (cfg.py)
TG119 phantom from pyRadPlan 0.11.0 (Python port of matRad), 7 photon beams, 10 mm beamlets,
5 mm dose grid, 30 fractions; dose entries below 2% of each beamlet's maximum dropped.
Target [50, 55] Gy; Core V25 <= 10% (k = 26 of 260); 3-cm normal-tissue ring V30 <= 15%
(k = 1325 of 8836); M = 65 Gy. 581 beamlets, 9,096 binaries.

## Results (300 s budget per run)
| method | oracle | hardware | runs | best objective |
|---|---|---|---|---|
| y = 0 (all OAR voxels strict) | simplex | – | – | 11,503 |
| ART (deterministic) | simplex | cloud CPU, 2 cores | 1 | 598.07 (47 s) |
| ARR as in the paper (centroid seed) | simplex | cloud CPU | 1 | 9,493 |
| ARR + ART swap polish | simplex | cloud CPU | 6 | 597.64, 596.39, 589.71, 590.99, 590.57, 606.21 |
| batched ARR + ART, single seed | PDHG + simplex check | GTX 1060 | 2 | 580.28, 580.61 |
| batched ARR + ART, single seed, reset after 2 rounds | PDHG + simplex check | GTX 1060 | 2 | 580.28, 582.54 |
| **batched ARR + ART, 4 independent chains** | PDHG + simplex check | GTX 1060 | 2 | **577.07, 562.43** |

Every reported value is an exact simplex value whose DVH feasibility was rechecked independently.
562.43 is 6.0% below ART. With no useful lower bound, the optimality gap is unknown.

PDHG oracle accuracy vs simplex (26 reference candidates, GTX 1060, float32): median / max relative error
1.15% / 1.78% at 3,000 iterations, 0.25% / 0.35% at 10,000, 0.02% / 0.07% at 30,000; all 26 solutions DVH-feasible.
Throughput at 3,000 iterations: 1,347 ms per LP alone, 32 ms per LP in batches of 128.

## Files
| file | purpose |
|---|---|
| gen_dij.py, build.py | dose influence matrix from pyRadPlan; structures, ring, sparsification -> P_photon_{t,c,r}.npz |
| cfg.py | instance definition |
| rtmio.py | problem, HiGHS LP oracle F(y), ART, ARR (paper version and ART-polished) |
| run_art.py, run_arr.py | simplex experiments |
| pdhg.py | batched PDHG oracle (JAX, dense float32) |
| gen_candidates.py, candidates.npz | reference y's with exact simplex values |
| validate_pdhg.py, bench_pdhg.py | PDHG accuracy and throughput |
| batch_arr.py | batched ARR + ART with independent chains on the PDHG oracle |
| results/simplex, results/gpu | logs (json) and best solutions (npz: y masks per OAR and x) |
| README_desktop.md | setup for a local NVIDIA GPU (WSL, jax[cuda12]) |

## Reproduce
```bash
pip install pyRadPlan highspy scipy "jax[cuda12]"      # jax[cuda13] for Turing or newer GPUs
python gen_dij.py photon && python build.py photon 0.02   # only to rebuild P_photon_*.npz
python run_art.py
python run_arr.py hybrid 300 1                            # variants: faithful | hybrid | art_warm
python batch_arr.py --B 128 --chains 4 --time 300 --seed 1
```
Note: all HiGHS instances in one process must use the same `threads` value, otherwise runs fail
with model status "Not Set".

## Next steps
- Lower bound (HiGHS MIP with a time limit, or a stronger formulation than Big-M).
- More seeds and chain counts; longer budgets; A100 runs (Jetstream2 GPU).
- Proton case (`gen_dij.py proton`, 10,682 spots).
