# Batched PDHG oracle: test on the GTX 1060 desktop (WSL Ubuntu)

## 1. Setup (once)
```bash
unzip pdhg_gpu_test.zip -d pdhg_gpu_test && cd pdhg_gpu_test
conda create -n pdhg python=3.12 -y
conda activate pdhg
pip install -U "jax[cuda12]" scipy highspy      # cuda12, NOT cuda13: CUDA 13 dropped Pascal (GTX 10xx)
python -c "import jax; print(jax.devices(), jax.default_backend())"
```
Expect `[CudaDevice(id=0)] gpu`. If it prints `cpu`, send the output of
`pip list | grep -i -E "jax|nvidia"` and `nvidia-smi`.

## 2. Accuracy vs simplex (about 1-3 min)
```bash
python validate_pdhg.py 3000 10000 30000
```
Prints, for 26 reference candidates y with exact simplex values (candidates.npz):
time per LP, relative error of the PDHG objective (median / max), rank correlation with simplex,
number of candidates whose PDHG solution violates a DVH constraint (should be 0), and
agreement of the ART swap step built from PDHG duals vs simplex duals (Jaccard, 1 = identical).

## 3. Throughput vs batch size
```bash
python bench_pdhg.py 3000
```
ms per LP for B = 1, 8, 32, 128, 512 candidates solved at once.

## Reference numbers (cloud CPU, 2 cores, float32)
| iters | ms/LP (B=26) | rel. err median / max | rank corr | infeasible |
|---|---|---|---|---|
| 1,000 | 252 | 5.5% / 7.9% | 0.993 | 0/26 |
| 3,000 | 737 | 1.15% / 1.78% | 0.999 | 0/26 |
| 10,000 | 2,306 | 0.64% / 1.20% | 1.000 | 0/26 |

Throughput on CPU, 400 iters: 1,432 ms/LP at B=1, 63 ms at B=32, 51 ms at B>=128.
HiGHS warm dual simplex on the same CPU: about 2,000 ms per LP.

PDHG values are feasible objectives (upper bounds on F(y)): every solution is scaled down
until all OAR bounds hold. Use PDHG to screen many candidates, then confirm the best few with simplex.

## Files
pdhg.py (oracle), validate_pdhg.py, bench_pdhg.py, candidates.npz (26 y's + simplex values),
rtmio.py / cfg.py (problem, HiGHS oracle, ART, ARR), P_photon_*.npz (TG119 photon dose matrices).

## 4. Batched ARR + ART on the GPU (new)
```bash
conda activate pdhg
python batch_arr.py --B 128 --time 300 --seed 1
python batch_arr.py --B 128 --time 300 --seed 2      # repeat with other seeds
```
Each round: B roundings from the ARR seed -> lockstep ART polish with warm-started PDHG
(--steps 15, --iters 1000) -> exact simplex check of the best --verify 8, exact ART polish of the
top --finish 2 -> ARR seed update/reset. The incumbent is always an exact simplex value, and the
final line rechecks DVH feasibility. Results: res_batch_arr_*.json, best_batch_arr_*.npz.

Reference (300 s budget): ART 598.07; simplex ARR+ART seeds 1-6 best 589.71 (mean 595.25).
Cloud CPU smoke test, B=16, 271 s: 577.33 (DVH ok).
If a round takes more than ~100 s on the GTX 1060, lower --B to 64 or --steps to 10.

## 5. Exact single-swap descent on a 128-core CPU node (Purdue Anvil)
`local_check_mp.py` solves every swap exactly with warm-started HiGHS dual simplex, one process per
core (about 0.033 s per swap LP per core, measured on a cloud CPU), so no improving swap is missed.
```bash
# once, on an Anvil login node
module load anaconda
conda create -n arr python=3.12 numpy scipy -y && conda activate arr && pip install highspy
git clone https://github.com/s-shim/arr-dvh-mio.git && cd arr-dvh-mio
mybalance                      # account name for #SBATCH -A
# edit <ACCOUNT> in slurm_local_check.sh, then
sbatch slurm_local_check.sh              # guided: 6,084 Core + 300 x 300 ring swaps per iteration
FULL=1 sbatch slurm_local_check.sh       # all single swaps (~10 million per iteration)
```
