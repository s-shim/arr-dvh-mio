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
| ART (deterministic) | simplex | cloud CPU, 2 cores / desktop CPU | 1 | 598.07 (47 s / 35.5 s) |
| ARR as in the paper (centroid seed) | simplex | cloud CPU | 1 | 9,493 |
| ARR + ART swap polish | simplex | cloud CPU | 6 | 597.64, 596.39, 589.71, 590.99, 590.57, 606.21 |
| ARR + ART swap polish | simplex | desktop CPU (same machine as GPU runs) | 6 | 597.64, 596.39, 589.71, 590.99, 590.57, 591.39 |
| batched ARR + ART, single seed | PDHG + simplex check | GTX 1060 | 2 | 580.28, 580.61 |
| batched ARR + ART, single seed, reset after 2 rounds | PDHG + simplex check | GTX 1060 | 2 | 580.28, 582.54 |
| **batched ARR + ART, 4 independent chains** | PDHG + simplex check | GTX 1060 | 6 | **577.07, 562.43, 582.58, 572.65, 578.93, 576.48** |
| batched ARR + ART, 8 chains | PDHG + simplex check | GTX 1060 | 3 | 584.84, 579.25, 574.48 |
| batched ARR + ART, 16 chains | PDHG + simplex check | GTX 1060 | 3 | 580.32, 579.45, 588.75 |
| batched ARR + ART, 4 chains, 900 s | PDHG + simplex check | GTX 1060 | 3 | 550.27, 541.73, 542.26 |
| batched ARR + ART, 4 chains, 3600 s | PDHG + simplex check | GTX 1060 | 3 | 506.43, 503.61, 509.59 |
| **batched ARR + ART, 4 chains, 10800 s** | PDHG + simplex check | GTX 1060 | 3 | **496.91, 492.20, 494.23** |
| 3600 s seed-2 solution (503.61) + single-swap descent, 1 h | PDHG screen + simplex | GTX 1060 | 1 | 495.56 |
| 10800 s seed-2 solution (492.20) + single-swap descent, 3 h | PDHG screen + simplex | GTX 1060 | 1 | 480.50 (time limit) |
| 10800 s seed-2 solution (492.20) + exact single-swap descent | simplex, 64 cores | Anvil CPU | 1 | 479.53 (local optimum, 46 min) |
| **10800 s seed-3 solution (494.23) + exact single-swap descent** | simplex, 64 cores | Anvil CPU | 1 | **467.17 (local optimum, 77 min)** |

Summary over seeds 1–6 (300 s each):

| method | mean | sd | best | worst | mean vs ART |
|---|---|---|---|---|---|
| ARR + ART, simplex (cloud CPU, 2 cores) | 595.25 | 6.29 | 589.71 | 606.21 | −0.47% |
| ARR + ART, simplex (desktop CPU) | 592.78 | 3.35 | 589.71 | 597.64 | −0.88% |
| **batched ARR + ART, 4 chains (GTX 1060)** | **575.02** | 6.97 | **562.43** | 582.58 | **−3.85%** |

- The distributions do not overlap: the worst GPU run beats the best simplex run.
  One-sided Mann–Whitney U = 0, p = 0.001 (simplex ARR + ART vs ART alone: Wilcoxon p = 0.31).
- All six GPU solutions were re-solved with simplex and their doses recomputed: objectives match the logs,
  and both OARs use exactly their DVH allowance (Core 26/26, ring 1325/1325 voxels above threshold).
- Hardware-matched check: simplex ARR + ART rerun on the desktop that ran the GPU experiments.
  The same seeds give the same trial sequence; the faster CPU fits 7-11 trials instead of 5-9 in 300 s,
  which changed only seed 6 (606.21 -> 591.39). Against the GPU runs on the same machine the
  distributions still do not overlap (one-sided Mann-Whitney U = 0, p = 0.001; mean gap 17.76).
  The gain comes from running hundreds of trials per budget (768-896 walkers vs 7-11 trials), not from the CPU.

### Chains and time budget (seeds 1-3)
| setting | seed 1 | seed 2 | seed 3 | mean | rounds |
|---|---|---|---|---|---|
| 4 chains, 300 s | 577.07 | 562.43 | 582.58 | 574.03 | 6-7 |
| 8 chains, 300 s | 584.84 | 579.25 | 574.48 | 579.53 | 4-5 |
| 16 chains, 300 s | 580.32 | 579.45 | 588.75 | 582.84 | 3 |
| **4 chains, 900 s** | **550.27** | **541.73** | **542.26** | **544.75** | 20-21 |

- More chains did not help at 300 s: each chain adds its own simplex checks and polish per round,
  so rounds get longer and fewer. The comparison mixes "more chains" with "fewer rounds".
- A longer budget helps a lot. The 900 s runs repeat the 300 s runs for their first 300 s (same seeds),
  plateau until about round 12 (550-600 s), then improve in all three seeds over rounds 13-17
  (e.g. seed 1: 577.07 -> 550.27; seed 3: 582.58 -> 542.26), while the median PDHG walker value
  drops from about 635 to about 578. The chain seeds need about a dozen rounds to concentrate
  near their incumbents before the polish reaches the better region; 300 s stops before that.
- Mean 544.75 is 8.9% below ART; best 541.73 (9.4% below ART).

### Same machine, by elapsed time (desktop: GTX 1060 + its CPU)
ART is deterministic: it stops at its fixed point (18 LPs) and cannot use more time.

| method | time | objective |
|---|---|---|
| ART (simplex) | 35.5 s | 598.07 |
| batched ARR + ART, 4 chains: end of round 1 (6 seeds) | 44-46 s | mean 587.24 (576.48-598.31; 5 of 6 below ART) |
| same, 300 s (6 seeds) | 300 s | mean 575.02 |
| same, 900 s (3 seeds) | 900 s | mean 544.75 |
| same, 3600 s (3 seeds) | 3600 s | mean 506.54 |

At ART's own running time (35.5 s) the batched method has no result yet (its first round ends at 44-46 s,
including about 10 s of setup and compilation); from the first round on it is ahead in 5 of 6 seeds.

### Long runs (4 chains, 3600 s, seeds 1-3)
Best exact value found by each elapsed time (the first 900 s repeat the 900 s runs):

| seed | 300 s | 900 s | 1800 s | 2700 s | 3600 s | rounds |
|---|---|---|---|---|---|---|
| 1 | 577.07 | 550.27 | 526.11 | 514.17 | 506.43 | 114 |
| 2 | 562.43 | 541.73 | 521.94 | 509.74 | 503.61 | 116 |
| 3 | 582.58 | 542.26 | 527.09 | 513.59 | 509.59 | 112 |
| mean | 574.03 | 544.75 | 525.05 | 512.50 | 506.54 | |

- Still improving at 3600 s: each run found its final value in its last few rounds
  (seed 2 in its very last round). Gains per 900 s shrink (about 20, 13, 6) but have not stopped.
- At 3600 s all four chains of each run end within about 12 of each other (e.g. seed 2: 508.81, 512.49,
  503.61, 507.41), and the three seeds end within 6 of each other: the run-to-run spread shrinks with time.
- Mean 506.54 is 15.3% below ART; best 503.61 is 15.8% below ART.

### Three-hour runs (4 chains, 10800 s, seeds 1-3)
| seed | 900 s | 1800 s | 3600 s | 5400 s | 7200 s | 9000 s | 10800 s | last improvement |
|---|---|---|---|---|---|---|---|---|
| 1 | 550.27 | 526.11 | 506.43 | 498.83 | 496.91 | 496.91 | 496.91 | 6267 s (round 259 of 440) |
| 2 | 541.73 | 521.94 | 503.61 | 497.61 | 495.70 | 495.70 | 492.20 | 9994 s (round 470 of 489) |
| 3 | 542.26 | 527.09 | 510.28 | 499.62 | 496.05 | 494.23 | 494.23 | 7482 s (round 323 of 444) |

- The method levels off after about two hours: mean 494.45 at 10800 s vs 496.22 at 7200 s
  (seeds 1 and 3 made no progress in their last hour). Best 492.20, 17.7% below ART.
- The first 3600 s do not exactly repeat the 3600 s runs (e.g. seed 3: 510.28 vs 509.59): the time
  checks fall at different rounds, so the random streams drift apart.

### Single-swap descent (local_check.py)
Starting from the 3600 s seed-2 solution (503.61), each iteration screens all 6,084 Core swaps and
10,000 ring swaps (top 100 strict voxels by LP dual x top 100 spared voxels by smallest excess) with
PDHG (3,000 warm-started iterations), rechecks the best 40 with simplex, and applies the best improving swap.
In one hour (GTX 1060) it applied 6 swaps: 503.61 -> 502.02 (Core) -> 500.11 -> 498.81 -> 497.48
-> 496.39 -> 495.56 (ring); DVH ok.

- The 1-hour limit cut the 7th iteration after 1 of 63 batches, so the run ended without establishing
  local optimality (the script's "LOCAL OPTIMUM" message there was a bug, now fixed).
- Every improving swap was found by the simplex recheck, never by PDHG alone: the improvements
  (1-2 per swap) are smaller than PDHG's error at 3,000 iterations, but PDHG still ranks them into the top 40.
- One hour of descent from 503.61 reached 495.56, about what 1.5-2 more hours of ARR achieved (~495-497).

### Descent from the 3-hour solutions: GPU screen vs exact CPU
| start | method | neighbourhood per iteration | time | swaps | result |
|---|---|---|---|---|---|
| seed 2, 492.20 | local_check.py: PDHG screen (3,000 iters) + simplex recheck of top 40, GTX 1060 | 6,084 Core + 100 x 100 ring | 3 h (limit) | 19 | 480.50 |
| seed 2, 492.20 | local_check_mp.py: every swap solved exactly, 64 Anvil cores | 6,084 Core + 300 x 300 ring | 46 min | 20 | 479.53, local optimum |
| seed 3, 494.23 | local_check_mp.py, 64 Anvil cores (shared) | 6,084 Core + 300 x 300 ring | 77 min | 33 | **467.17**, local optimum |
| seed 3, 494.23 | local_check_mp.py, 128 Anvil cores (wholenode) | 6,084 Core + 300 x 300 ring | 45 min | 33 | 467.17, local optimum (same path) |

- For descent, warm-started exact simplex on CPU cores beats the GPU screen: a swap changes two row bounds,
  so dual simplex needs few pivots (about 0.09 s per swap per core on a shared Anvil node, 96,084 swaps in
  about 135 s on 64 cores), while PDHG redoes thousands of iterations per swap and its error (about 2 at the end)
  exceeds the size of each improvement (0.06-1). PDHG remains the right tool for ARR's many, very different walkers.
- Scaling: 128 cores (a whole node) took 2,718 s vs 4,646 s on 64 cores (median iteration 79.5 s vs 135.9 s),
  a 1.71x speedup (86% parallel efficiency; about 0.11 s per swap per core). The 34 incumbents and the final
  467.1724 are identical: the exact descent is deterministic and independent of the core count.
- Exact screening found many improving swaps in the ARR solutions: 199 (seed 2) and 813 (seed 3) at the first iteration.
- The ARR value does not predict the value after descent: seed 3 started 2 worse than seed 2 and ended 12 better
  (different basins), so descending several ARR solutions is worthwhile.
- "Local optimum" here means: every swap in the neighbourhood (all Core swaps; ring swaps among the top 300 strict
  voxels by LP dual x the 300 spared voxels with the smallest dose excess) was solved exactly and none improves.
  It is not local optimality over all ~10 million ring swaps (estimated about 2 h per iteration on 128 cores).

Every reported value is an exact simplex value whose DVH feasibility was rechecked independently.
The best, 467.17, is 21.9% below ART. With no useful lower bound, the optimality gap is unknown.

### Lower bounds (lower_bound.py)
Partial relaxations are valid lower bounds: relax some OAR binaries to [0,1] (for one OAR alone this
is its convex hull) or keep the DVH limit on a subset of ring voxels only. HiGHS, cloud CPU:

| relaxation | time | dual bound | best point of the relaxation |
|---|---|---|---|
| Core exact (260 binaries), ring relaxed | 540 s | 0 | 171.46 |
| Core exact + ring top-1500 voxels exact (by dose in the 562.43 solution), rest of ring dropped | 520 s | 0 | 170.66 |

The root LP bound is 0 in every case, so branch-and-bound makes no progress. Both relaxations have
points near 170, so even solved to optimality they bound the optimum by at most about 170. Most of the
objective is driven by the ring DVH limit; a useful bound needs it handled exactly (stronger
formulation, cuts or decomposition).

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
| lower_bound.py, results/lower_bound | partial-relaxation lower bounds (HiGHS MIP) |
| local_check.py, results/local_check | single-swap descent with PDHG screening and simplex recheck (GPU) |
| local_check_mp.py, slurm_local_check.sh | single-swap descent with every swap solved exactly, parallel over CPU cores (Anvil) |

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
- Exact descent from more ARR solutions (seed 1, every chain incumbent); ARR with exact single-swap polish on 128 cores.
- Full-ring neighbourhood check of the 467.17 solution (FULL=1).
- Fix the simplex work per round so that chain counts can be compared fairly.
- Lower bound: stronger formulation than Big-M for the ring DVH limit.
- A100 runs (Jetstream2 GPU); proton case.
- Proton case (`gen_dij.py proton`, 10,682 spots).
