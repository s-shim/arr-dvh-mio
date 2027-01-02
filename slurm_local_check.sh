#!/bin/bash
# Exact single-swap descent on one 128-core CPU node (Purdue Anvil).
# Submit:  sbatch slurm_local_check.sh            (guided neighbourhood, 300 x 300 ring swaps)
#          FULL=1 sbatch slurm_local_check.sh     (all ~10 million ring swaps per iteration)
# Check the account name with `mybalance` and the partition names with `showpartitions`.
#SBATCH -A <ACCOUNT>            # e.g. the Anvil allocation for MTH260052, as listed by `mybalance`
#SBATCH -p wholenode
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH -t 04:00:00
#SBATCH -J arr-local-check
#SBATCH -o local_check_%j.log

module load anaconda 2>/dev/null || true
source activate arr 2>/dev/null || conda activate arr
cd "$SLURM_SUBMIT_DIR"
SOL=${SOL:-results/gpu/best_batch_arr_c4_t10800_centroid_2.npz}
EXTRA=""; [ "${FULL:-0}" = "1" ] && EXTRA="--full"
python -u local_check_mp.py --sol "$SOL" --workers 128 --time 13800 $EXTRA \
       --out results/local_check/anvil_$(basename "$SOL" .npz)${FULL:+_full}
